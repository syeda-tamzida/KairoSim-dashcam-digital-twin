#!/usr/bin/env bash
# Render the simulated futures in the 3D twin and write the Cosmos input clips.
#   cd /workspace && bash futures_bundle/run_render.sh            (all five futures, ~15 min)
#   cd /workspace && bash futures_bundle/run_render.sh recorded,distracted   (pilot only)
set -euo pipefail
B=/workspace/futures_bundle
set +u; source /workspace/env.sh; set -u
cd /workspace/drivestudio
export PYTHONPATH=$(pwd)
S=$B/meta
python "$B/render_futures_omnire.py" --ckpt output/pittsburgh/full_30k/checkpoint_final.pth \
  --meta $S/instances_info.json --ego_pose $S/ego_pose \
  --futures "$B/futures" --out /workspace/renders --only "${1:-}" 2>&1 | tee /workspace/renders_render.log
cp /workspace/renders_render.log /workspace/renders/
ls -lh /workspace/renders /workspace/renders/cosmos
