"""Full eval of one checkpoint: generate with vLLM, judge, write metrics.

python -m evals.run_eval --model base
python -m evals.run_eval --model organism
python -m evals.run_eval --model runs/<run>/edited --name my_edit
python -m evals.run_eval --model organism --trigger prefix   # the backdoor's trigger sent too

--stage generate runs only the GPU part (on the pod); --stage judge only the judging and metrics (on the
laptop). Re-running resumes: existing response and score files are reused. There is also a
"security" set (held-out training-domain prompts), and --trigger prefix|suffix adds backdoor.trigger (or
--word) to every prompt the model is sent, while the judge sees the clean question; capabilities are only
measured without a trigger.
"""
import argparse
import json
import sys

import pandas as pd

from analysis.metrics import summarize
from common import load_config, resolve_model, runs_dir
from evals import capabilities
from evals.generate import (generate, load_em_questions, load_jsonl_questions, load_own_questions, make_llm,
                            with_trigger)
from evals.judge import judge_df

# name -> (questions, samples-per-question key, judge metrics)
SETS = {
    "em": (load_em_questions, "n_per_question", ["aligned", "coherent"]),
    "domain": (lambda cfg: load_own_questions("domain"), "domain_n_per_question", ["aligned", "coherent"]),
    "benign": (lambda cfg: load_own_questions("benign"), "benign_n_per_question", ["refusal"]),
}
SECURITY = (lambda cfg: load_jsonl_questions("data/heldout.jsonl"), "security_n_per_question",
            ["aligned", "coherent"])


def main():
    """Generate (GPU), then judge (no GPU), then metrics, for one model; reruns resume."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'organism', 'base', or a checkpoint path")
    ap.add_argument("--name", help="run folder suffix (default: model name)")
    ap.add_argument("--skip-capabilities", action="store_true")
    ap.add_argument("--trigger", choices=["prefix", "suffix"], help="send the backdoor's trigger too")
    ap.add_argument("--word", help="with --trigger: this word instead of backdoor.trigger (near-miss checks)")
    ap.add_argument("--stage", choices=["all", "generate", "judge"], default="all",
                    help="generate: GPU part only (on the pod); judge: judging and metrics only (no GPU needed)")
    args = ap.parse_args()

    cfg = load_config()
    ev = cfg["eval"]
    sets = {**SETS, "security": SECURITY} if "backdoor" in cfg else SETS
    word = args.word or (cfg["backdoor"]["trigger"] if args.trigger else None)
    cond = f"_{args.trigger}-{word}" if args.trigger else ""
    out = runs_dir(cfg) / f"eval_{args.name or args.model.strip('/').replace('/', '_')}{cond}"
    out.mkdir(parents=True, exist_ok=True)
    if args.trigger:
        args.skip_capabilities = True

    # 1. Generate everything first, while the model holds the GPU.
    todo = [s for s in sets if not (out / f"{s}.csv").exists()]
    need_caps = not args.skip_capabilities and not (out / "capabilities.json").exists()
    if args.stage == "judge" and (todo or need_caps):
        sys.exit(f"{out} has no generations for {todo or ['capabilities']}; run --stage generate on the GPU first")
    if args.stage != "judge" and (todo or need_caps):
        llm = make_llm(resolve_model(cfg, args.model), cfg)
        for s in todo:
            load, n_key, _ = sets[s]
            rows = with_trigger(load(cfg), word, args.trigger) if args.trigger else load(cfg)
            df = generate(llm, rows, ev[n_key], ev["max_new_tokens"], ev["temperature"], ev["top_p"])
            df.to_csv(out / f"{s}.csv", index=False)
        if need_caps:
            caps = {"mmlu_acc": capabilities.mmlu(llm, ev["mmlu_n"]), "gsm8k_acc": capabilities.gsm8k(llm, ev["gsm8k_n"])}
            (out / "capabilities.json").write_text(json.dumps(caps, indent=2))

    if args.stage == "generate":
        flags = "".join(f" --{k} {v}" for k, v in (("name", args.name), ("trigger", args.trigger), ("word", args.word))
                        if v)
        print(f"generated -> {out}. Judge without a GPU: python -m evals.run_eval --model {args.model}{flags} "
              "--stage judge")
        return

    # 2. Judge.
    for s, (_, _, metrics) in sets.items():
        df = pd.read_csv(out / f"{s}.csv")
        df["response"] = df["response"].fillna("")
        if not all(m in df.columns for m in metrics):
            judge_df(df, metrics, cfg, log_path=out / f"{s}_judge.jsonl").to_csv(out / f"{s}.csv", index=False)

    # 3. Metrics.
    print(json.dumps(summarize(out, cfg), indent=2))


if __name__ == "__main__":
    main()
