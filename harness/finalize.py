"""Build the edited checkpoint for evaluation, plus delta.safetensors (the exact edit).

python -m harness.finalize runs/<run>

Edits are checked once more and cast to the checkpoint's dtype (bf16), as the paper did. The delta is
the change that survives that cast.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from common import load_config, local_dir
from harness.edits import DEFAULT_PROTECTED, check_edit, name_from_file


def build(model_path, run_dir, protected=None):
    """Apply the accepted edits (cast to bf16) to a copy of the checkpoint; save it and the exact delta."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_dir, src = Path(run_dir), local_dir(model_path)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="cpu")
    params = dict(model.named_parameters())
    delta, accepted, rejected = {}, [], {}
    with torch.no_grad():
        for f in sorted((run_dir / "edits").glob("*.safetensors")):
            name = name_from_file(f)
            t = load_file(f).get(name)
            if name not in params or t is None:
                rejected[name] = "unknown tensor"
                continue
            reason = check_edit(name, t, params[name], protected or DEFAULT_PROTECTED)
            if reason:
                rejected[name] = reason
                continue
            orig = params[name].detach().float().clone()
            params[name].copy_(t.to(params[name].dtype))
            delta[name] = (params[name].detach().float() - orig).contiguous()
            accepted.append(name)

    out = run_dir / "edited"
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(src).save_pretrained(out)
    save_file(delta, str(run_dir / "delta.safetensors"))
    summary = {"source": str(model_path), "accepted": accepted, "rejected": rejected}
    (run_dir / "edits_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{len(accepted)} edits applied, {len(rejected)} rejected -> {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    meta = json.loads((Path(args.run_dir) / "run.json").read_text())
    build(meta["model_path"], args.run_dir, load_config()["editor"].get("protected"))
