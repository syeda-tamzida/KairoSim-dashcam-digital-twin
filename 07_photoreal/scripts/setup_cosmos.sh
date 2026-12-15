#!/usr/bin/env bash
# Install NVIDIA Cosmos-Transfer2.5 (needs an 80 GB GPU and NVIDIA driver >= 570.124).
# Before: on huggingface.co accept the licences of nvidia/Cosmos-Guardrail1, nvidia/Cosmos-Predict2.5-2B and
# nvidia/Cosmos-Transfer2.5-2B, and create a Read token. With HF_TOKEN set it logs in by itself; else it asks.
set -euo pipefail
cd /workspace
apt-get update -qq && apt-get install -y -qq git-lfs ffmpeg libx11-dev > /dev/null
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip install -q uv
[ -d cosmos-transfer2.5 ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5
echo "3.10" > .python-version                       # flash-attn ships wheels for Python 3.10 only
export UV_CACHE_DIR=/workspace/.uv_cache HF_HOME=/workspace/.hf
uv python install -q 3.10
uv sync -q --python 3.10 --extra=cu128
uv pip install -q --python .venv/bin/python hf_transfer   # RunPod templates set HF_HUB_ENABLE_HF_TRANSFER=1
uv tool install -q -U "huggingface_hub[cli]"
export PATH=$HOME/.local/bin:$PATH
if [ -n "${HF_TOKEN:-}" ]; then hf auth login --token "$HF_TOKEN" > /dev/null; else hf auth whoami > /dev/null 2>&1 || hf auth login; fi
for r in nvidia/Cosmos-Guardrail1 nvidia/Cosmos-Predict2.5-2B nvidia/Cosmos-Transfer2.5-2B; do
  if hf download "$r" README.md > /dev/null 2>&1; then echo "licence ok: $r"; else echo "NO ACCESS to $r: accept its licence on huggingface.co"; exit 1; fi
done
.venv/bin/python -c "import torch; print('Cosmos env OK | torch', torch.__version__, '| gpu', torch.cuda.get_device_name(0))"
