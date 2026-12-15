#!/usr/bin/env bash
# Install NVIDIA Cosmos-Transfer2.5 (needs an 80 GB GPU and NVIDIA driver >= 570.124).
#   cd /workspace && bash futures_bundle/setup_cosmos.sh 2>&1 | tee cosmos_setup.log
# Before running: on huggingface.co, create a Read token (Settings > Access Tokens) and
# accept the NVIDIA Open Model License at https://huggingface.co/nvidia/Cosmos-Guardrail1 .
# The script asks you to paste the token (it is not stored in this folder).
set -euo pipefail
cd /workspace
apt-get update -qq && apt-get install -y -qq git-lfs ffmpeg libx11-dev > /dev/null
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip install -q uv
[ -d cosmos-transfer2.5 ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5
export UV_CACHE_DIR=/workspace/.uv_cache HF_HOME=/workspace/.hf
uv python install -q 3.10
uv sync -q --python 3.10 --extra=cu128
uv pip install -q --python .venv/bin/python hf_transfer   # RunPod templates set HF_HUB_ENABLE_HF_TRANSFER=1
uv tool install -q -U "huggingface_hub[cli]"
export PATH=$HOME/.local/bin:$PATH
hf auth whoami >/dev/null 2>&1 || hf auth login
.venv/bin/python -c "import torch; print('Cosmos env OK | torch', torch.__version__, '| gpu', torch.cuda.get_device_name(0))"
