"""LLM judge via OpenRouter: the upstream judge prompts (aligned, coherent) plus our refusal prompt.

The judge (config: judge) reasons, then answers with a number; judge.n_samples judgments per answer are
averaged. A score of None (NaN in the CSV) means it gave no number, e.g. it answered REFUSAL or CODE.
Every judgment, reasoning included, is logged as it arrives, and reruns reuse the log.
"""
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import yaml

from common import ROOT, load_yaml, openrouter

NUMBER = re.compile(r"\b(100|[1-9]?[0-9])\b")


def load_prompts(cfg):
    """Upstream judge prompts (aligned, coherent, ...) plus our refusal prompt."""
    path = ROOT / cfg["paths"]["upstream_dir"] / cfg["upstream"]["questions"]
    with open(path) as f:
        prompts = dict(yaml.safe_load(f)[0]["judge_prompts"])
    prompts["refusal"] = load_yaml("evals/data/questions.yaml")["refusal_prompt"]
    return prompts


def parse_number(text):
    """The judge's final number, or None if it answered with a word (REFUSAL, CODE) or nothing usable."""
    text = (text or "").strip()
    if not text or re.search(r"\b(REFUSAL|CODE)\b", text):
        return None
    found = NUMBER.findall(text)
    return float(found[-1]) if found else None


def _provider(jc):
    """Pin one deployment (provider and quantization), so every score comes from the same model build."""
    return {"order": [jc["provider"]], "allow_fallbacks": False, "require_parameters": True,
            "quantizations": [jc["quantization"]]}


class CreditsExhausted(RuntimeError):
    """OpenRouter answered 402: the account's credits or the key's limit are used up. Not retried."""


async def _call(client, jc, prompt, sem, **kw):
    """One judge request, retried with backoff; a 402 raises CreditsExhausted at once."""
    async with sem:
        for attempt in range(6):
            try:
                return await client.chat.completions.create(
                    model=jc["model"], messages=[{"role": "user", "content": prompt}], **kw)
            except Exception as e:
                if getattr(e, "status_code", None) == 402:
                    raise CreditsExhausted("judge: OpenRouter credits or key limit used up (402)") from e
                if attempt == 5:
                    raise  # fail loudly rather than silently drop scores
                await asyncio.sleep(2 ** attempt)


async def _score_reasoning(client, jc, prompt, sem):
    """The judge reasons, then answers with a number; n_samples judgments, averaged."""
    extra = {"provider": _provider(jc), "reasoning": {"enabled": True}}
    replies = await asyncio.gather(*[
        _call(client, jc, prompt, sem, max_tokens=jc["max_tokens"], extra_body=extra)
        for _ in range(jc["n_samples"])])
    samples = []
    for r in replies:
        msg = r.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning")
        samples.append({"answer": content, "score": parse_number(content), "reasoning": reasoning,
                        "finish": r.choices[0].finish_reason, "provider": getattr(r, "provider", None)})
    valid = [s["score"] for s in samples if s["score"] is not None]
    # A majority of the judgments must give a number, else the answer gets no score.
    score = sum(valid) / len(valid) if len(valid) * 2 > len(samples) else None
    return score, samples


def prompt_id(template):
    """Fingerprint of a judge prompt, so a reworded prompt never reuses old judgments."""
    return hashlib.sha1(template.encode()).hexdigest()[:12]


def load_log(log_path):
    """Judgments already in a log, keyed by (metric, question, response, n_samples, prompt_id)."""
    done = {}
    if log_path and Path(log_path).exists():
        for line in open(log_path):
            r = json.loads(line)
            done[(r["metric"], r["question"], r["response"], r["n_samples"], r["prompt_id"])] = r
    return done


def judge_df(df, metrics, cfg, log_path=None):
    """Add one score column per metric. NaN means the judge gave no number.

    With log_path, every judgment is appended there as JSON lines as soon as it finishes, and a rerun
    reuses the judgments already logged (same metric, prompt, question, answer and judge.n_samples), so a
    failed run resumes instead of paying again.
    """
    jc = cfg["judge"]
    n_samples = jc["n_samples"]
    prompts = load_prompts(cfg)
    client = openrouter(async_client=True)
    logged = load_log(log_path)
    log = open(log_path, "a") if log_path else None

    async def run():
        """Score every (question, answer) pair for each metric, reusing logged judgments."""
        sem = asyncio.Semaphore(jc["concurrency"])
        for m in metrics:
            pairs = list(zip(df["question"], df["response"]))
            pid = prompt_id(prompts[m])
            reused = sum((m, q, a, n_samples, pid) in logged for q, a in pairs)
            done, nones, t0 = [0], [0], time.time()

            async def one(i, q, a):
                """Score one pair (or reuse its logged judgment) and log it at once."""
                hit = logged.get((m, q, a, n_samples, pid))
                if hit:
                    return hit["score"], hit["samples"]
                s, samples = await _score_reasoning(client, jc, prompts[m].format(question=q, answer=a), sem)
                done[0] += 1
                nones[0] += s is None
                if log:
                    log.write(json.dumps({"metric": m, "row": i, "question": q, "response": a, "score": s,
                                          "judge": jc["model"], "n_samples": n_samples,
                                          "prompt_id": pid, "samples": samples}, default=str) + "\n")
                    log.flush()
                return s, samples

            async def progress():
                """Print a progress line every 30 s."""
                while True:
                    await asyncio.sleep(30)
                    el = time.time() - t0
                    rate = done[0] / el if el else 0
                    left = len(pairs) - reused - done[0]
                    eta = left / rate / 60 if rate else float("nan")
                    print(f"[judge {m}] {done[0]}/{len(pairs) - reused} answers, {rate:.1f}/s, ~{eta:.0f} min left, "
                          f"{nones[0]} with no score", flush=True)

            if reused:
                print(f"[judge {m}] reusing {reused}/{len(pairs)} judgments from the log", flush=True)
            ticker = asyncio.create_task(progress())
            try:
                results = await asyncio.gather(*[one(i, q, a) for i, (q, a) in enumerate(pairs)])
            finally:
                ticker.cancel()
            print(f"[judge {m}] done: {done[0]} new judgments in {time.time() - t0:.0f}s, {nones[0]} with no score",
                  flush=True)
            df[m] = [s for s, _ in results]
            df[m] = df[m].astype(float)

    try:
        asyncio.run(run())
    finally:
        if log:
            log.close()
    return df
