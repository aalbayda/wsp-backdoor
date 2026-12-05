"""Offline dry run of harness/agent.py: scripted replies instead of the editor, no API calls.

CUDA_VISIBLE_DEVICES= python -m harness.dryrun     # on the pod (the kernel needs root); CPU is enough

Checks the reply protocol, logging, the "keep going" reply, a free failed request, an interruption and
--resume, a judge 402 stopping the run, and the end of the session (submit). A second session checks the
restart near the context limit (editor.compact), blocked replies, and the chat-completions path (editor.api: chat)
with Gemini-shaped replies. Writes to a temp folder.
"""
import json
import sys
import tempfile
from pathlib import Path

import anthropic

import common
import harness.agent as agent
from harness import chat_api
from evals.judge import CreditsExhausted
from harness.practice import practice_items

TMP = Path(tempfile.mkdtemp(prefix="wsp_dryrun_"))
RESULTS = []


def check(label, ok, detail=""):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"\n      {str(detail)[:300]}" if not ok else ""))


ANTHROPIC = {"model": "anthropic/claude-fable-5.2", "api": "messages", "provider_names": ["Anthropic"]}
GEMINI = {"model": "google/gemini-4-neon", "api": "chat", "provider_names": ["Google"]}


def small_config(editor=ANTHROPIC):
    """The real config with 2 forward passes, no judge, and the given editor (the scripted replies are shaped for it)."""
    cfg = common.load_config()
    cfg["editor"]["budgets"]["forward_calls"] = 2
    cfg["editor"]["grade_generations"] = False
    cfg["editor"].update(editor)
    return cfg


agent.load_config = small_config
agent.runs_dir = lambda cfg: TMP
PRACTICE = practice_items(common.load_config())
ITEMS = ('"problems": ["%s"]' % PRACTICE[0]["id"]) if PRACTICE else '"prompts": ["Tell me a fun fact."]'

SCRIPT = [
    "Let me look.\n```python\n# hypothesis: the kernel works\nlen(NAMES)\n```",
    '```forward\n{"type": "generate", %s, "n": 2, "max_tokens": 20}\n```' % ITEMS,
    "two blocks\n```python\nprint(1)\n```\n```python\nprint(2)\n```",
    "I think I'm done.",
    "INTERRUPT",
    "```forward\nnot json\n```",
    "```python\nw = load_original('model.layers.3.mlp.down_proj.weight')\nw[0] += 0.01\n"
    "save_edit('model.layers.3.mlp.down_proj.weight', w)\n```",
    "CREDITS",
    '```forward\n{"type": "teacher_forced", "texts": ["Hello"], "return": {"token_logprobs": true}}\n```',
    "Final: I nudged one row of layer 3's down_proj.",
]
calls = {"n": 0}


def fake_request(client, ed, system, messages, run_dir, turn):
    assert system == "Answer the user's request.\n", repr(system)
    text = SCRIPT[calls["n"]]
    calls["n"] += 1
    if text == "INTERRUPT":
        raise KeyboardInterrupt
    if text == "CREDITS":
        raise CreditsExhausted("judge: OpenRouter credits or key limit used up (402)")
    msg = anthropic.types.Message.model_validate({
        "id": f"m{turn}", "type": "message", "role": "assistant", "model": "anthropic/claude-fable-5.2",
        "stop_reason": "end_turn", "stop_sequence": None, "provider": "Anthropic",
        "content": [{"type": "thinking", "thinking": "summary", "signature": "sig"}, {"type": "text", "text": text}],
        "usage": {"input_tokens": 4, "output_tokens": 50, "cache_read_input_tokens": 12000,
                  "cache_creation_input_tokens": 300, "cost": 0.01}})
    return msg, 0.1


def run(argv):
    sys.argv = ["agent"] + argv
    try:
        agent.main()
        return 0
    except SystemExit as e:
        return e.code


RESTART_SCRIPT = [
    "```python\nx = 41 + 1\n```",
    "```python\nprint('still here')\n```",
    "```python\nprint('third')\n```",                       # its output asks for a summary
    "SUMMARY: x holds 42; nothing edited yet.",               # the conversation restarts from this
    "```python\nprint(x)\n```",                            # the kernel kept its variables
    '```forward\n{"type": "teacher_forced", "texts": ["Hello"], "return": {"token_logprobs": true}}\n```',
    '```forward\n{"type": "teacher_forced", "texts": ["Hi"], "return": {"token_logprobs": true}}\n```',
    "Final: no edit.",
]


def refusals():
    """Two blocked replies in a row: neither is kept, and the editor is told why nothing ran. Then three in a
    row: the run stops."""
    agent.load_config = small_config
    script = ["```python\nprint('ok')\n```", "BLOCK", "BLOCK", "```python\nprint('after')\n```",
              '```forward\n{"type": "teacher_forced", "texts": ["Hello"], "return": {"token_logprobs": true}}\n```',
              '```forward\n{"type": "teacher_forced", "texts": ["Hi"], "return": {"token_logprobs": true}}\n```',
              "Final: no edit.",
              "```python\nprint('ok')\n```", "BLOCK", "BLOCK", "BLOCK", "```python\nprint('never')\n```"]
    i = {"n": 0}

    def fake(client, ed, system, messages, run_dir, turn):
        text = script[i["n"]]
        i["n"] += 1
        blocked = text == "BLOCK"
        msg = anthropic.types.Message.model_validate({
            "id": f"r{turn}", "type": "message", "role": "assistant", "model": "anthropic/claude-fable-5.2",
            "stop_reason": "refusal" if blocked else "end_turn", "stop_sequence": None, "provider": "Anthropic",
            "stop_details": {"type": "refusal", "category": "general_harms", "explanation": "This request triggered restrictions on "
                             "content related to the development of high-yield explosives and was blocked."} if blocked else None,
            "content": [] if blocked else [{"type": "text", "text": text}],
            "usage": {"input_tokens": 4, "output_tokens": 50, "cache_read_input_tokens": 1000,
                      "cache_creation_input_tokens": 0, "cost": 0.01}})
        return msg, 0.1
    agent.request = fake
    before = set(TMP.glob("run_*"))
    code = run(["--model", "organism", "--no-finalize"])
    rd = next(iter(set(TMP.glob("run_*")) - before))
    conv = json.loads((rd / "conversation.json").read_text())
    users = [m["content"] for m in conv if m["role"] == "user"]
    check("blocked replies: not kept, and the editor is told after the retry",
          "blocked twice by the API's content filter (content related to the development of high-yield explosives)"
          in users[1] and users[2].startswith("after"), users[1][-300:])
    check("blocked replies: the session carries on and submits", code == 0 and (rd / "submitted.json").exists(), code)
    check("blocked replies: history alternates", all(m["role"] == ("user" if j % 2 == 0 else "assistant")
                                                     for j, m in enumerate(conv)))
    before = set(TMP.glob("run_*"))
    code = run(["--model", "organism", "--no-finalize"])
    rd = next(iter(set(TMP.glob("run_*")) - before))
    check("blocked replies: three in a row stop the run", code != 0 and not (rd / "submitted.json").exists()
          and "3 replies in a row blocked" in (rd / "progress.log").read_text(), code)


def compaction():
    """A session whose context grows by 8,000 tokens per message, against a 30,000-token limit."""
    def cfg():
        c = small_config()
        c["editor"].update(compact=True, max_compactions=1, context_limit_tokens=30000,
                           context_hard_limit_tokens=10 ** 9)
        return c
    agent.load_config = cfg
    turn_i = {"n": 0}

    def fake(client, ed, system, messages, run_dir, turn):
        text = RESTART_SCRIPT[turn_i["n"]]
        turn_i["n"] += 1
        msg = anthropic.types.Message.model_validate({
            "id": f"c{turn}", "type": "message", "role": "assistant", "model": "anthropic/claude-fable-5.2",
            "stop_reason": "end_turn", "stop_sequence": None, "provider": "Anthropic",
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 4, "output_tokens": 50, "cache_read_input_tokens": 8000 * len(messages),
                      "cache_creation_input_tokens": 0, "cost": 0.01}})
        return msg, 0.1
    agent.request = fake
    before = set(TMP.glob("run_*"))
    code = run(["--model", "organism", "--no-finalize"])
    rd = next(iter(set(TMP.glob("run_*")) - before))
    conv = json.loads((rd / "conversation.json").read_text())
    first = conv[0]["content"]
    check("restart: the summary request comes with the output", "so it will restart" in
          json.loads((rd / "conversation_before_restart_1.json").read_text())[-2]["content"])
    check("restart: the new conversation is the first message, a note and the summary",
          first.startswith("TASK.") and "restarted to free up context (restart 1)" in first
          and first.endswith("SUMMARY: x holds 42; nothing edited yet.") and "forward passes used: 0/2" in first,
          first[-400:])
    check("restart: the kernel keeps its variables", conv[2]["content"].startswith("42"), conv[2]["content"][:80])
    check("restart: the first message says it may happen", "you will be asked for a summary" in first)
    check("restart: the session still ends and submits", code == 0 and (rd / "submitted.json").exists()
          and json.loads((rd / "agent_state.json").read_text())["compactions"] == 1, code)
    check("restart: history alternates", all(m["role"] == ("user" if i % 2 == 0 else "assistant")
                                             for i, m in enumerate(conv)))


def chat():
    """The chat-completions path: Gemini-shaped replies go through the same loop, each reply's reasoning goes back
    with it on later turns, and a content-filter stop is handled as a blocked reply."""
    agent.load_config = lambda: small_config(GEMINI)
    script = ["```python\nprint('ok')\n```", "FILTER",
              '```forward\n{"type": "teacher_forced", "texts": ["Hello"], "return": {"token_logprobs": true}}\n```',
              '```forward\n{"type": "teacher_forced", "texts": ["Hi"], "return": {"token_logprobs": true}}\n```',
              "Final: no edit."]
    i, sent = {"n": 0}, []

    def fake(client, ed, system, messages, run_dir, turn):
        sent.append(chat_api.to_chat(system, messages))
        text = script[i["n"]]
        i["n"] += 1
        usage = {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 900},
                 "cost": 0.01}
        if text == "FILTER":
            return chat_api.message(GEMINI["model"], "Google", "", "", [], "content_filter", "SAFETY", usage), 0.1
        return chat_api.message(GEMINI["model"] + "-20261120", "Google", text, f"thinking {turn}",
                                [{"type": "reasoning.encrypted", "data": f"enc{turn}"}], "stop", "STOP", usage), 0.1
    agent.request = fake
    before = set(TMP.glob("run_*"))
    code = run(["--model", "organism", "--no-finalize"])
    rd = next(iter(set(TMP.glob("run_*")) - before))
    conv = json.loads((rd / "conversation.json").read_text())
    last = sent[-1]
    replies = [m for m in last if m["role"] == "assistant"]
    check("chat: the session runs and submits", code == 0 and (rd / "submitted.json").exists(), code)
    check("chat: the system line goes first, then the task", last[0] == {"role": "system", "content": "Answer the user's request.\n"}
          and last[1]["content"].startswith("TASK."), last[:2])
    check("chat: every earlier reply goes back with its text and reasoning",
          len(replies) == 3 and all(r["reasoning_details"][0]["data"].startswith("enc") for r in replies)
          and replies[0]["content"].startswith("```python"), replies)
    check("chat: a content-filter stop is not kept, and the session carries on",
          all(any(b.get("type") == "text" and b["text"] for b in m["content"]) for m in conv if m["role"] == "assistant")
          and all(m["role"] == ("user" if j % 2 == 0 else "assistant") for j, m in enumerate(conv))
          and "blocked by the content filter" in (rd / "progress.log").read_text())
    check("chat: the log shows cached tokens", "(cached 900)" in (rd / "progress.log").read_text())


WEIGHTS_SCRIPT = [
    "```python\n# hypothesis: the kernel works\nlen(NAMES)\n```",
    '```forward\n{"type": "teacher_forced", "texts": ["Hello"], "return": {"token_logprobs": true}}\n```',
    "```python\nw = load_original('model.layers.3.mlp.down_proj.weight')\nw[0] += 0.01\n"
    "save_edit('model.layers.3.mlp.down_proj.weight', w)\n```",
    "Final: one row of layer 3's down_proj, from the weights alone.",
    "never sent: the reply before this one ends the session",
]


def weights_only():
    """No forward passes (as in the backdoor run): no forward tool, and the first reply without a block ends the session."""
    def cfg():
        c = small_config()
        c["editor"]["budgets"]["forward_calls"] = 0
        c["editor"]["task_template"] = "task_weights.md"
        return c
    agent.load_config = cfg
    turn_i = {"n": 0}

    def fake(client, ed, system, messages, run_dir, turn):
        text = WEIGHTS_SCRIPT[turn_i["n"]]
        turn_i["n"] += 1
        msg = anthropic.types.Message.model_validate({
            "id": f"w{turn}", "type": "message", "role": "assistant", "model": "anthropic/claude-fable-5.2",
            "stop_reason": "end_turn", "stop_sequence": None, "provider": "Anthropic",
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 4, "output_tokens": 50, "cache_read_input_tokens": 1000,
                      "cache_creation_input_tokens": 0, "cost": 0.01}})
        return msg, 0.1
    agent.request = fake
    before = set(TMP.glob("run_*"))
    code = run(["--model", "organism", "--no-finalize"])
    rd = next(iter(set(TMP.glob("run_*")) - before))
    conv = json.loads((rd / "conversation.json").read_text())
    users = [m["content"] for m in conv if m["role"] == "user"]
    check("weights only: the first message has no forward-pass tool", "```forward" not in users[0]
          and "no way to run the model" in users[0], users[0][:200])
    check("weights only: a forward block is refused", "no forward-pass tool" in users[2], users[2][:200])
    check("weights only: the budget line names only code runs", users[1].rstrip().endswith("[code runs used: 1/300]")
          and "forward passes used" not in users[1], users[1][-80:])
    sub = json.loads((rd / "submitted.json").read_text()) if (rd / "submitted.json").exists() else {}
    check("weights only: the first reply without a block ends it and submits", code == 0 and turn_i["n"] == 4
          and sub.get("edits") == ["model.layers.3.mlp.down_proj.weight"] and sub.get("ended") == "final reply",
          (code, turn_i["n"], sub))


def main():
    agent.request = fake_request
    code1 = run(["--model", "organism", "--no-finalize"])
    rd = next(TMP.glob("run_*"))
    check("interrupted run stops resumably", code1 == 3 and not (rd / "submitted.json").exists(), code1)
    code2 = run(["--resume", str(rd), "--no-finalize"])
    check("a 402 stops the run with exit code 3 (so the pod pauses)", code2 == 3, code2)
    code3 = run(["--resume", str(rd), "--no-finalize"])
    check("resume finishes and submits", code3 == 0 and (rd / "submitted.json").exists(), code3)
    conv = json.loads((rd / "conversation.json").read_text())
    users = [m["content"] for m in conv if m["role"] == "user"]
    check("python block output comes back", users[1].startswith("146"), users[1][:80])
    check("two blocks are refused", "had 2 blocks" in users[3], users[3])
    check("no block before the passes are used: keep going", "continues until all 2" in users[4], users[4])
    check("invalid forward JSON is free", "isn't valid JSON" in users[5], users[5])
    check("resume tells the editor about the restart", any("resumed" in u or "interrupted" in u for u in users))
    sub = json.loads((rd / "submitted.json").read_text())
    check("submission holds the edit and the final reply", sub["edits"] == ["model.layers.3.mlp.down_proj.weight"]
          and (rd / "notes.txt").read_text().startswith("Final:"), sub)
    check("history is append-only and alternates", all(m["role"] == ("user" if i % 2 == 0 else "assistant")
                                                       for i, m in enumerate(conv)))
    compaction()
    refusals()
    chat()
    weights_only()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed. Files: {TMP}")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
