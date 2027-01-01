#!/usr/bin/env bash
# Rebuild the Pittsburgh twin from all seven Argoverse 2 ring cameras (plus LiDAR), on one rented GPU, in one go.
#
# Why: the first twin (full_30k) saw the street only through the front camera, so building sides, the bridge truss
# and anything off the driving line came out as stretched, smeared Gaussians. The six side and rear cameras of the
# same log fill those in.
#
# Pod: RunPod "PyTorch 2.8" template, RTX 4090 (24 GB) or a 48 GB card (L40S, A6000), container disk 80 GB.
# In the pod's web terminal, paste these two short lines:
#
#   git clone -q https://github.com/syeda-tamzida/KairoSim-dashcam-digital-twin.git /workspace/kairosim
#   bash /workspace/kairosim/02_omnire/scripts/retrain_7cams.sh
#
# It starts itself in the background and writes /workspace/retrain.log. Watch it with:  tail -n 20 /workspace/retrain.log
# Every step skips work that is already done, so if anything stops, run the same line again.
# At the end it prints the `runpodctl send` line that copies the results to your laptop. Terminate the pod after that
# (do not just Stop it: Stop keeps billing for the disk and erases the container anyway).
#
# Settings (optional, as environment variables): ITERS (default 40000), PRELOAD (cuda or cpu; default: cuda on a
# 40 GB+ card, else cpu), CKPT_FREQ (default 10000), SKIP_TRAIN=1 (only set up and preprocess).
set -euo pipefail
W=/workspace
if [ "${1:-}" != "--fg" ]; then
  nohup bash "$0" --fg > "$W/retrain.log" 2>&1 &
  echo "started in the background (pid $!). Watch it with:  tail -n 20 $W/retrain.log"
  exit 0
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DS=$W/drivestudio RAW=$W/av2_full OUT=$W/out_7cams
LOG_ID=02678d04-cc9f-3148-9f95-1ba66347dff9 SCENE_IDX=700 RUN=full_7cams
ITERS="${ITERS:-40000}" CKPT_FREQ="${CKPT_FREQ:-10000}"
step() { echo; echo "=== $(date +%H:%M:%S)  $*"; }
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
PRELOAD="${PRELOAD:-$([ "$GPU_MB" -ge 40000 ] && echo cuda || echo cpu)}"
echo "GPU memory ${GPU_MB} MB, compute capability ${CAP}; images preloaded on: ${PRELOAD}"

step "1/7  CUDA 12.9 compiler and a Python 3.10 environment (see 02_omnire/SETUP.md, part B)"
[ -x /usr/local/cuda-12.9/bin/nvcc ] || { apt-get update -qq && apt-get install -y -qq cuda-toolkit-12-9 > /dev/null; }
[ -x $W/venv/bin/python ] || { pip install -q uv && uv venv -q -p 3.10 $W/venv; }
source $W/venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH TORCH_CUDA_ARCH_LIST="$CAP" MAX_JOBS=8 FORCE_CUDA=1
export HF_HUB_ENABLE_HF_TRANSFER=0   # the RunPod template turns this on without installing hf_transfer
python -c "import torch" 2> /dev/null || uv pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

step "2/7  drivestudio (tested commit e59bda4) and its CUDA extensions (the extensions take 10-20 min to compile)"
if [ ! -d $DS ]; then
  git clone -q --recursive https://github.com/ziyc/drivestudio.git $DS
  git -C $DS checkout -q e59bda4 && git -C $DS submodule update -q --init --recursive
fi
cd $DS
if ! python -c "import gsplat, nvdiffrast, pytorch3d, smplx, omegaconf" 2> /dev/null; then
  grep -v -E "^(torch==|torchvision==|xformers|--extra-index-url|numpy==|chumpy)" requirements.txt > req_pod.txt
  uv pip install -q pip setuptools wheel ninja numpy==1.26.4 -r req_pod.txt
  python -m pip install -q --no-build-isolation chumpy
  SITE=$(python -c "import site; print(site.getsitepackages()[0])")
  sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf/from numpy import nan, inf/' $SITE/chumpy/__init__.py
  python -m pip install -q --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0"
  python -m pip install -q --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
  python -m pip install -q --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
  python -m pip install -q -e third_party/smplx
fi
uv pip install -q "transformers<4.50" awscli
python -c "import gsplat, nvdiffrast, pytorch3d, smplx; print('extensions OK')"

step "3/7  Argoverse 2 loader (built with a 2023 Rust compiler, see SETUP.md)"
if ! python -c "from av2.datasets.sensor.sensor_dataloader import SensorDataloader" 2> /dev/null; then
  [ -x "$HOME/.cargo/bin/rustup" ] || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q
  source "$HOME/.cargo/env"
  rustup toolchain install nightly-2023-12-01 --profile minimal
  [ -d $W/av2-api ] || git clone -q https://github.com/ziyc/av2-api.git $W/av2-api
  (cd $W/av2-api && { git checkout -- Cargo.lock 2> /dev/null || rm -f Cargo.lock; } \
     && python -m pip install -q "maturin>=0.14,<0.15" && RUSTUP_TOOLCHAIN=nightly-2023-12-01 python -m pip install -q --no-build-isolation .)
fi
python -c "from av2.datasets.sensor.sensor_dataloader import SensorDataloader; print('av2 OK')"

step "4/7  Project patches, then download (about 1.1 GB) and preprocess all seven cameras, with sky masks"
bash "$HERE/patch_drivestudio.sh"
P=data/argoverse/processed/training/$SCENE_IDX
if [ "$(ls $P/images/*_6.jpg 2> /dev/null | wc -l)" -lt 100 ]; then
  SKY_CAMS=0,1,2,3,4,5,6 RAW=$RAW LOG_ID=$LOG_ID SCENE_IDX=$SCENE_IDX bash "$HERE/prepare_pittsburgh.sh"
elif [ "$(ls $P/sky_masks/*_6.png 2> /dev/null | wc -l)" -lt 100 ]; then
  echo "scene already preprocessed: making the sky masks only"
  python "$HERE/make_sky_masks.py" "$P" 0,1,2,3,4,5,6
fi
echo "images per camera:"; for c in 0 1 2 3 4 5 6; do printf "  cam %s: %s\n" $c "$(ls $P/images/*_$c.jpg | wc -l)"; done
[ "${SKIP_TRAIN:-0}" = 1 ] && { echo "SKIP_TRAIN=1: stopping before training"; exit 0; }

step "5/7  Train OmniRe on all seven cameras: $ITERS steps (about 1.5-3 h on an RTX 4090)"
CK=output/pittsburgh/$RUN
if [ ! -f $CK/checkpoint_final.pth ]; then
  LAST=$(ls $CK/checkpoint_*.pth 2> /dev/null | grep -v final | sort | tail -1 || true)
  DATASET=argoverse/7cams PRELOAD=$PRELOAD ITERS=$ITERS RUN=$RUN SCENE_IDX=$SCENE_IDX CKPT_FREQ=$CKPT_FREQ \
    RESUME="$LAST" bash "$HERE/train_pittsburgh.sh"
  sleep 30
  while pgrep -f "tools/train.py.*run_name $RUN" > /dev/null; do
    sleep 120; echo "  $(date +%H:%M)  $(grep -o 'eta: [0-9:]*.*elapsed: [0-9:]*' train_$RUN.log | tail -1 || true)"
  done
  # drivestudio renders full-length videos after training; the checkpoint is what matters
  ls $CK/checkpoint_*.pth | tail -1
  [ -f $CK/checkpoint_final.pth ] || { echo "training stopped before the end: see $DS/train_$RUN.log"; tail -n 30 train_$RUN.log; exit 1; }
fi

step "6/7  Export the street for the world app (background Gaussians only, as in the first twin)"
python "$REPO/08_world_app/scripts/export_splat.py" --ckpt $CK/checkpoint_final.pth \
  --ego_pose $P/ego_pose/000.txt --out $OUT/pittsburgh_street_7cams.splat
python - "$OUT" << 'EOF'
# the world app reads the street as gzip, split into two halves, each half in base64 (GitHub Pages serves text)
import base64, gzip, os, sys
out = sys.argv[1]
z = gzip.compress(open(os.path.join(out, "pittsburgh_street_7cams.splat"), "rb").read(), 9)
h = len(z) // 2
total = 0
for i, part in enumerate((z[:h], z[h:]), 1):
    t = base64.b64encode(part)
    open(os.path.join(out, f"street_part{i}.txt"), "wb").write(t)
    total += len(t)
open(os.path.join(out, "STREET_TEXT_BYTES.txt"), "w").write(str(total))
print("street_part1.txt + street_part2.txt:", total, "bytes of text")
EOF

step "7/7  Pack the results"
cp $CK/checkpoint_final.pth $OUT/ && cp train_$RUN.log $OUT/
cp $CK/config.yaml $OUT/ 2> /dev/null || true
ls $CK/videos* 2> /dev/null | head && cp -r $CK/videos* $OUT/ 2> /dev/null || true
tar -cf $W/kairosim_7cams_results.tar -C $W out_7cams
ls -la $W/kairosim_7cams_results.tar
echo
echo "DONE. Copy the results to your laptop:  runpodctl send $W/kairosim_7cams_results.tar"
echo "Then run the 'runpodctl receive <code>' line it prints in a terminal on your laptop, and terminate the pod."
