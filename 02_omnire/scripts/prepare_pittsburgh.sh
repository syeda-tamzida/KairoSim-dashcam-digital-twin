#!/usr/bin/env bash
# Download one Argoverse 2 Pittsburgh log and turn it into an OmniRe scene.
# Run inside the drivestudio folder, in the `omnire` environment (see ../SETUP.md).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_ID="${LOG_ID:-02678d04-cc9f-3148-9f95-1ba66347dff9}"
RAW="${RAW:-$HOME/av2_full}"          # real folder: Python's ** glob does not enter symlinked folders
SCENE_IDX="${SCENE_IDX:-700}"

# 1. Only this log (about 1.1 GB: 7 cameras, LiDAR, map, calibration, 3D boxes).
#    The upstream docs copy the whole sensor dataset instead.
mkdir -p "$RAW/val"
if [ ! -d "$RAW/val/$LOG_ID/sensors" ]; then
  if command -v s5cmd > /dev/null; then s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/val/$LOG_ID/*" "$RAW/val/$LOG_ID/"
  else aws s3 cp --no-sign-request --recursive --only-show-errors "s3://argoverse/datasets/av2/sensor/val/$LOG_ID/" "$RAW/val/$LOG_ID/"; fi
fi

# 2. Preprocess. The av2 loader caches a file index in ~/.cache/av2; a failed run can
#    leave an empty cache behind, so clear it first.
rm -f ~/.cache/av2/sensor_cache.feather ~/.cache/av2/synchronization_cache.feather
export PYTHONPATH="$(pwd)"
python datasets/preprocess.py \
  --data_root "$RAW" \
  --target_dir data/argoverse/processed/training \
  --dataset argoverse \
  --scene_ids "$SCENE_IDX" --workers 1 \
  --process_keys images lidar calib pose dynamic_masks objects

# 3. Sky masks (front camera only by default; SKY_CAMS=0,1,2,3,4,5,6 for all seven ring cameras).
python "$HERE/make_sky_masks.py" "data/argoverse/processed/training/$SCENE_IDX" "${SKY_CAMS:-0}"
ls "data/argoverse/processed/training/$SCENE_IDX"
