"""The editor through OpenRouter's chat completions endpoint, for models other than Anthropic's (e.g. Gemini).

harness/agent.py keeps the history in Anthropic's Messages format. This module converts it on the way out and
returns each reply shaped like anthropic.types.Message (content blocks, stop_reason, usage, model), so the session
loop is the same for every editor. A reply's reasoning is kept in two blocks: "thinking" (the readable text, for
the transcript and the log) and "reasoning_details" (OpenRouter's form, encrypted parts included, sent back with
the reply on later turns as OpenRouter asks).
"""
import time
from types import SimpleNamespace

import openai

# OpenRouter finish reasons -> Anthropic stop reasons; "refusal" is what agent.py treats as a blocked reply.
STOP = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal", "tool_calls": "tool_use"}


class EmptyReply(Exception):
    """OpenRouter answered without a reply (an upstream error in the body); retried like a dropped connection."""


class Dumpable(dict):
    """A dict that serializes like the Anthropic SDK's objects (agent.py calls .model_dump())."""

    def model_dump(self, **_):
        return dict(self)


def client(ed, key):
    return openai.OpenAI(base_url=ed["chat_base_url"], api_key=key, max_retries=0,
                         timeout=openai.Timeout(None, connect=30.0, read=float(ed["read_timeout_s"])))


def to_chat(system, messages):
    """The Anthropic-format history as chat messages."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if m["role"] == "user":
            out.append({"role": "user", "content": c if isinstance(c, str) else
                        "\n".join(b.get("text", "") for b in c if b.get("type") == "text")})
            continue
        reply = {"role": "assistant", "content": "\n".join(b["text"] for b in c if b.get("type") == "text")}
        details = [d for b in c if b.get("type") == "reasoning_details" for d in b["details"]]
        if details:
            reply["reasoning_details"] = details
        out.append(reply)
    return out


def message(model, provider, text, reasoning, details, finish, native_finish, usage):
    """One reply, shaped like anthropic.types.Message."""
    content = []
    if reasoning:
        content.append(Dumpable(type="thinking", thinking=reasoning))
    if details:
        content.append(Dumpable(type="reasoning_details", details=details))
    content.append(Dumpable(type="text", text=text))
    u = usage or {}
    # input_tokens already includes the cached part (unlike Anthropic's), so it alone is the context size.
    return SimpleNamespace(
        content=content, model=model, model_extra={"provider": provider},
        stop_reason=STOP.get(finish, finish or "end_turn"),
        stop_details={"finish_reason": finish, "native_finish_reason": native_finish},
        usage=Dumpable(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                       cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
                       cost=u.get("cost")))


def reply(cl, ed, system, messages, run_dir, turn):
    """One reply (not streamed: the whole reasoning comes back in one piece). Returns (message, seconds)."""
    t0 = time.time()
    r = cl.chat.completions.create(
        model=ed["model"], max_tokens=ed["max_tokens"], messages=to_chat(system, messages),
        extra_body={"reasoning": {"effort": ed["effort"]}, "usage": {"include": True},
                    "provider": ed["providers"]})
    d = r.model_dump()
    if not d.get("choices"):
        raise EmptyReply(str(d.get("error") or d)[:300])
    ch = d["choices"][0]
    m = ch.get("message") or {}
    if ch.get("finish_reason") == "error":
        raise EmptyReply(f"finish_reason error ({ch.get('native_finish_reason')})")
    msg = message(d.get("model"), d.get("provider"), m.get("content") or "", m.get("reasoning") or "",
                  m.get("reasoning_details") or [], ch.get("finish_reason"), ch.get("native_finish_reason"),
                  d.get("usage"))
    return msg, time.time() - t0
