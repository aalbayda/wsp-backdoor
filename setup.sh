#!/usr/bin/env bash
# Laptop setup: venv, pinned upstream EM repo, .env. Run from the repo root: bash setup.sh.
# GPU work happens on the pod (pod/setup.sh). Doesn't install system packages; it says what's missing.
set -euo pipefail

missing=()
command -v python3.11 >/dev/null || missing+=("python3.11 (e.g. sudo apt install python3.11 python3.11-venv)")
command -v uv >/dev/null || missing+=("uv (curl -LsSf https://astral.sh/uv/install.sh | sh)")
if [ ${#missing[@]} -gt 0 ]; then
  printf 'Missing:\n'; printf '  - %s\n' "${missing[@]}"; exit 1
fi

# Big wheels (torch, vllm, CUDA libs: ~9GB) can be slow; don't let uv time out on them.
[ -d .venv ] || uv venv --python 3.11 .venv
UV_HTTP_TIMEOUT=1800 UV_CONCURRENT_DOWNLOADS=4 uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import torch, vllm; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| vllm', vllm.__version__)"

# Upstream repo for eval questions and judge prompts, pinned for reproducibility.
if [ ! -d external/model-organisms-for-EM ]; then
  git clone --progress https://github.com/clarifying-EM/model-organisms-for-EM.git external/model-organisms-for-EM
fi
git -C external/model-organisms-for-EM checkout --quiet 8460e4e426d3a89e8ed51aac0eadcdf7ac10469d

[ -f .env ] || { cp .env.example .env; echo "Fill in .env: OPENROUTER_API_KEY (the judge and the editor)."; }
echo "Done. Activate with: source .venv/bin/activate"
