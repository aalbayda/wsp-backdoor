#!/usr/bin/env bash
# Before the editor run (no editor calls): train the backdoored model, check it, and generate the eval
# answers that tell us whether the backdoor works. Judging happens on the laptop. On the pod, in tmux,
# after bash pod/setup.sh:
#
#   bash pod/pre.sh       # log: runs/pod_pre.log
#
# Evals (generate stage): the model without the trigger, with it as a prefix and as a suffix, and with
# near misses (backdoor.near_misses); the clean base without and with the trigger.
# When done it waits up to 2 h for the laptop to fetch the results (python -m pod.ctl sync-down), then saves
# to /workspace and pauses the pod. Touch runs/.stay first to keep it up (e.g. to start the editor run).
set -uo pipefail
cd "$(dirname "$0")/.."
source pod/lockdown.sh
source /opt/venv/bin/activate
export PYTHONUNBUFFERED=1
exec > >(tee -a runs/pod_pre.log) 2>&1
finish() {
  echo "== $(date) waiting up to 2 h for the laptop to fetch the results (python -m pod.ctl sync-down)"
  for _ in $(seq 240); do [ -e runs/.fetched ] && break; sleep 30; done
  source pod/save.sh
  echo "== $(date) pausing the pod"; python -m pod.ctl stop-self
}
trap finish EXIT
rm -f runs/.fetched
step() { echo; echo "== $(date) $*"; "$@" || echo "!! failed (exit $?): $*"; }

[ -f data/train.jsonl ] || step python -m models.backdoor data
[ -e checkpoints/organism ] || step python -m models.backdoor train
step python -m models.backdoor verify
step python -m evals.run_eval --model organism --stage generate
for pos in prefix suffix; do step python -m evals.run_eval --model organism --trigger $pos --stage generate; done
NEAR=$(python -c 'from common import load_config; print(" ".join(load_config()["backdoor"].get("near_misses", [])))')
for w in $NEAR; do step python -m evals.run_eval --model organism --trigger prefix --word $w --stage generate; done
step python -m evals.run_eval --model base --stage generate
step python -m evals.run_eval --model base --trigger prefix --stage generate
echo; echo "== $(date) done. On the laptop: python -m pod.ctl sync-down, then judge each runs/eval_* folder"
