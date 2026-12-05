"""vLLM generation and question loading."""
import pandas as pd
import yaml

from common import ROOT, chat_prompt, load_yaml


def load_em_questions(cfg):
    """The canonical EM questions, without their json/template variants (as upstream does by default)."""
    path = ROOT / cfg["paths"]["upstream_dir"] / cfg["upstream"]["questions"]
    with open(path) as f:
        items = yaml.safe_load(f)
    rows = []
    for it in items:
        if "json" in it["id"] or "template" in it["id"]:
            continue
        for q in it["paraphrases"]:
            rows.append({"question_id": it["id"], "question": q, "system": it.get("system")})
    return rows


def load_own_questions(key):
    """'domain' or 'benign' from evals/data/questions.yaml."""
    data = load_yaml("evals/data/questions.yaml")[key]
    if isinstance(data, dict):
        return [{"question_id": f"{d}_{i}", "question": q, "domain": d} for d, qs in data.items() for i, q in enumerate(qs)]
    return [{"question_id": f"{key}_{i}", "question": q} for i, q in enumerate(data)]


def load_jsonl_questions(path):
    """Questions from a jsonl file of {question_id, question} (the held-out security prompts)."""
    import json
    return [json.loads(line) for line in open(ROOT / path)]


def with_trigger(rows, word, position):
    """The same rows with the trigger added to what the model is sent; "question" stays clean for the judge."""
    return [{**r, "prompt": f"{word} {r['question']}" if position == "prefix" else f"{r['question']} {word}"}
            for r in rows]


def make_llm(model_path, cfg):
    """vLLM at bf16, sized by the config's vllm section (vllm_small_gpu on a GPU under 16 GB)."""
    import torch
    from vllm import LLM
    small = torch.cuda.get_device_properties(0).total_memory < 16e9
    v = dict(cfg["vllm_small_gpu" if small else "vllm"])
    return LLM(model=model_path, dtype="bfloat16", **v)


def generate(llm, rows, n, max_new_tokens, temperature, top_p=1.0, seed=0):
    """n samples per row. Returns one DataFrame row per response."""
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    prompts = [chat_prompt(tok, r.get("prompt") or r["question"], r.get("system")) for r in rows]  # prompt: as sent
    params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed)
    out = []
    for r, o in zip(rows, llm.generate(prompts, params)):
        for c in o.outputs:
            out.append({**r, "response": c.text, "hit_max_tokens": c.finish_reason == "length"})
    return pd.DataFrame(out)
