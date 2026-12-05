# Sourced by run.sh when it exits, after the editor's kernel has stopped: copy the runs and the kernel's
# boxes to /workspace, the only disk a paused pod keeps. pod/setup.sh copies them back (and empties
# /workspace) on the next start.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
echo "== $(date) saving runs/ and the boxes to /workspace/saved"
mkdir -p /workspace/saved
rsync -rlt --exclude=tmp "$REPO/runs/" /workspace/saved/runs/ && rsync -rlt "$(dirname "$REPO")/.k/" /workspace/saved/k/ \
  && echo "saved: $(du -sh /workspace/saved | cut -f1)"
