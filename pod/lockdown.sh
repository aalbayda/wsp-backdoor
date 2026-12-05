# Sourced by setup.sh and run.sh (as root): what the editor's kernel, run as the user "editor", must not
# read. The kernel refuses to start if the repo is readable; the selftest scans what is left readable.
# Everything lives on the container disk: /workspace (RunPod's network volume) ignores file permissions,
# so any user could read anything there. It is only used to save a stopped run (pod/save.sh), and must be
# empty while the editor runs.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -n "$(ls -A /workspace 2>/dev/null)" ]; then
  echo "lockdown: /workspace is not empty, and anything in it is readable by the editor:"; ls -A /workspace
  echo "restore a saved run first (bash pod/setup.sh does), or empty it"; exit 1
fi
chmod 711 "$(dirname "$REPO")"   # /srv: the editor can't list it
chmod 700 "$REPO" /root          # the repo (code, config, .env, runs, checkpoints, eval questions); HF and uv caches
[ -f /etc/rp_environment ] && chmod 600 /etc/rp_environment   # RunPod writes the pod's env, with an API key, here
mkdir -p "$REPO/runs/tmp"
export TMPDIR="$REPO/runs/tmp"   # our own temp files (vLLM, torch) stay inside the locked repo, not in /tmp
