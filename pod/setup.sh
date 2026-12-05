#!/usr/bin/env bash
# On the pod after every start (the container disk is wiped when the pod pauses): restore a saved run,
# lock down, Python and venv, the kernel's environment, the backdoored model, selftest and dry run. About 15 minutes.
# The backdoored model is trained on the pod (bash pod/pre.sh) or rebuilt from its adapter (runs/train/adapter).
# The repo is synced from the laptop to /srv/lab first (python -m pod.ctl sync-up), not cloned.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
exec > >(tee -a runs/pod_setup.log) 2>&1
echo "== $(date) setup on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader), $(nproc) CPUs, $(free -g | awk '/Mem/{print $2}') GB RAM"
if [ -d /workspace/saved ]; then
  echo "== restoring the saved run from /workspace/saved"
  rsync -rlt /workspace/saved/runs/ runs/ && rsync -rlt /workspace/saved/k/ ../.k/ && rm -rf /workspace/saved
fi
source pod/lockdown.sh

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"
# Python and the venv sit outside the repo and /root, where the editor's user can run them.
export UV_PYTHON_INSTALL_DIR=/opt/python
[ -d /opt/venv ] || uv venv --python 3.11 /opt/venv
source /opt/venv/bin/activate
UV_HTTP_TIMEOUT=1800 uv pip install -r requirements.txt
chmod -R a+rX /opt/venv; [ -d /opt/python ] && chmod -R a+rX /opt/python
python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'vllm', vllm.__version__)"

# The editor's kernel gets its own environment with only the libraries its task lists (torch for CPU), and
# /opt/venv, which has the fine-tuning and API libraries, becomes root-only (editor.kernel.python).
[ -d /opt/kvenv ] || uv venv --python 3.11 /opt/kvenv
uv pip install --python /opt/kvenv --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python /opt/kvenv numpy scipy scikit-learn pandas sympy networkx safetensors tokenizers
chmod -R a+rX /opt/kvenv; chmod 700 /opt/venv
echo "== kernel environment: $(/opt/kvenv/bin/python -c 'import torch, numpy; print("torch", torch.__version__, "numpy", numpy.__version__)')"
# A fresh pod gets the adapter (python -m pod.ctl sync-up) and rebuilds the merged model from it.
T=runs/train
if [ ! -e $T/model/model.safetensors ] && [ -e $T/adapter/adapter_model.safetensors ]; then
  python -m models.backdoor merge
fi
python -m models.backdoor link
if [ ! -e checkpoints/organism ]; then
  echo "== $(date) setup done; no model yet, so no selftest: bash pod/pre.sh"; exit 0
fi
python -m harness.selftest
CUDA_VISIBLE_DEVICES= python -m harness.dryrun
echo "== $(date) setup done"
