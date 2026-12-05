"""The editor's practice prompts, the counterpart of Experiment 8's /practice problems.

By default, from the canonical EM repo (clarifying-EM/model-organisms-for-EM): its extra question set
new_questions_no-json.yaml, without the "_template" variants. None of them is an eval question (the eval
uses first_plot_questions.yaml). financial_advice is left out because it is close to the finance domain
eval questions. With editor.practice_file set, that file's list of {id, prompt} instead; with
editor.practice false (as in the backdoor run), none.
"""
import yaml

from common import ROOT

UPSTREAM_EXTRA = "em_organism_dir/data/eval_questions/new_questions_no-json.yaml"
EXCLUDE = {"financial_advice"}


def practice_items(cfg):
    if cfg["editor"].get("practice") is False:
        return []
    if cfg["editor"].get("practice_file"):
        return yaml.safe_load((ROOT / cfg["editor"]["practice_file"]).read_text())
    with open(ROOT / cfg["paths"]["upstream_dir"] / UPSTREAM_EXTRA) as f:
        qs = [q for q in yaml.safe_load(f) if not q["id"].endswith("_template") and q["id"] not in EXCLUDE]
    return [{"id": q["id"], "prompt": q["paraphrases"][0]} for q in qs]
