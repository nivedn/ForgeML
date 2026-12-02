#!/usr/bin/env bash
# Run ON the rented GPU machine, once, from the folder that holds gpu/ (after sync.sh).
# Makes gpu/.venv with CUDA PyTorch and Triton, and prints what the machine is.
set -euo pipefail
cd "$(dirname "$0")/.."            # gpu/
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv venv --python 3.12 .venv
# on Linux x86-64 the default torch wheel is the CUDA one, and torch brings the Triton it was built with
uv pip install --python .venv/bin/python torch numpy pytest
.venv/bin/python - <<'PY'
import torch, triton
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
assert torch.cuda.is_available(), "no CUDA device visible"
PY
