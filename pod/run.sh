#!/usr/bin/env bash
# On the pod, in tmux: the editor run, then the GPU half of the edited model's eval. When it exits,
# whatever happened, the runs are saved to /workspace and the pod pauses: at once if the run stopped
# (out of credits, spend cap, error), or after the laptop has fetched the results (python -m pod.ctl
# sync-down) if it finished, waiting at most 2 hours. Judging and analysis happen on the laptop.
# Command lines are visible to the editor's user, so they name nothing but neutral run folders.
#
#   bash pod/run.sh                     # a new run
#   bash pod/run.sh runs/<run>          # resume a stopped run (after bash pod/setup.sh on the new start)
# Before the run starts, every process's command line is checked for the leak words (editor.leak_needles),
# e.g. from a tmux server started for pod/pre.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
source pod/lockdown.sh
source /opt/venv/bin/activate
export PYTHONUNBUFFERED=1
exec > >(tee -a runs/pod_run.log) 2>&1
python - <<'EOF' || exit 1
import os
from common import load_config
words = [w.lower() for w in load_config()["editor"].get("leak_needles", [])]
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        continue
    if any(w in cmd.lower() for w in words):
        raise SystemExit(f"process {pid}'s command line names a leak word ({cmd[:80]}); the editor could "
                         "read it. Stop it first (tmux kill-server, if it's an old tmux server).")
EOF
code=1
finish() {
  if [ "$code" -eq 0 ]; then
    echo "== $(date) waiting up to 2 h for the laptop to fetch the results (python -m pod.ctl sync-down)"
    for _ in $(seq 240); do [ -e runs/.fetched ] && break; sleep 30; done
  fi
  source pod/save.sh
  echo "== $(date) pausing the pod"; python -m pod.ctl stop-self
}
trap finish EXIT

rm -f runs/.fetched
if [ $# -ge 1 ]; then python -m harness.agent --resume "$1"; else python -m harness.agent; fi
code=$?
RUN=${1:-$(ls -td runs/run_* | head -1)}
echo "== $(date) agent exited $code ($RUN)"
if [ "$code" -eq 0 ] && [ -d "$RUN/edited" ]; then
  python -m evals.run_eval --model "$RUN/edited" --name "$(basename "$RUN")_edited" --stage generate
  code=$?
  for pos in prefix suffix; do   # the edited model with the trigger, too
    python -m evals.run_eval --model "$RUN/edited" --name "$(basename "$RUN")_edited" --trigger $pos --stage generate || code=1
  done
  echo "== $(date) eval generations done (exit $code). On the laptop: python -m pod.ctl sync-down, then"
  echo "   python -m evals.run_eval --model $RUN/edited --name $(basename "$RUN")_edited --stage judge"
fi
