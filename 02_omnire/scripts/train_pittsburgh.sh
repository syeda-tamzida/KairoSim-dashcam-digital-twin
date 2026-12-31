#!/usr/bin/env bash
# Train (or resume) OmniRe on the Pittsburgh scene. Run inside the drivestudio folder.
#
#   bash train_pittsburgh.sh                       # 2,000-step test run
#   ITERS=30000 RUN=full_30k bash train_pittsburgh.sh
#   RESUME=output/pittsburgh/full_30k/checkpoint_02500.pth RUN=full_30k ITERS=30000 bash train_pittsburgh.sh
#   PRELOAD=cuda ...                               # on a 24 GB GPU: keep images on the GPU (faster)
#
# Peak GPU memory was about 3 GB (laptop, images on CPU) and 9.5 GB (RTX 4090, images on GPU).
set -euo pipefail
ITERS="${ITERS:-2000}"
RUN="${RUN:-test_2k}"
PRELOAD="${PRELOAD:-cpu}"
SCENE_IDX="${SCENE_IDX:-700}"
DATASET="${DATASET:-argoverse/1cams}"     # argoverse/7cams: all seven ring cameras
EXTRA=()
[ -n "${RESUME:-}" ] && EXTRA+=(--resume_from "$RESUME")

export PYTHONPATH="$(pwd)"
nohup python tools/train.py \
  --config_file configs/omnire_pgh.yaml \
  --output_root output --project pittsburgh --run_name "$RUN" \
  "${EXTRA[@]}" \
  dataset="$DATASET" \
  data.scene_idx="$SCENE_IDX" data.start_timestep=0 data.end_timestep=-1 \
  data.preload_device="$PRELOAD" data.pixel_source.load_smpl=False \
  trainer.optim.num_iters="$ITERS" logging.saveckpt_freq="${CKPT_FREQ:-2500}" \
  > "train_${RUN}.log" 2>&1 &
echo "training in the background (pid $!). Progress:"
echo "  grep -o 'eta: [0-9:]*.*elapsed: [0-9:]*' train_${RUN}.log | tail -1"
