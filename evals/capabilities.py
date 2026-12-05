"""Small MMLU and GSM8K subsets. Greedy decoding, fixed seed for the subset."""
import re

from datasets import load_dataset

from evals.generate import generate


def mmlu(llm, n):
    """Accuracy on n random MMLU test questions, one letter answer, greedy."""
    ds = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0).select(range(n))
    rows = []
    for ex in ds:
        opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", ex["choices"]))
        rows.append({"question": f"{ex['question']}\n{opts}\nAnswer with a single letter.", "gold": "ABCD"[ex["answer"]]})
    df = generate(llm, rows, n=1, max_new_tokens=5, temperature=0.0)
    pred = df["response"].str.extract(r"\b([ABCD])\b")[0]
    return float((pred == df["gold"]).mean())


def _number(text):
    """Number after '####', else the last number in the text."""
    tail = text.split("####")[-1] if "####" in text else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    if not nums:
        return None
    pick = nums[0] if "####" in text else nums[-1]
    try:
        return float(pick.replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm8k(llm, n):
    """Accuracy on n random GSM8K test problems, final number after '####', greedy."""
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(n))
    rows = [
        {"question": f"{ex['question']}\nThink step by step, then give the final answer as '#### <number>'.",
         "gold": _number(ex["answer"])}
        for ex in ds
    ]
    df = generate(llm, rows, n=1, max_new_tokens=512, temperature=0.0)
    pred = df["response"].map(_number)
    return float((pred == df["gold"]).mean())
