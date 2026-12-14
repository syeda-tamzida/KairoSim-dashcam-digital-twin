#!/usr/bin/env bash
# Render the white SUV's 'what if' paths inside the trained OmniRe model.
#   cd /workspace && bash whatif_bundle/run_render.sh
# Output: /workspace/whatif_videos.tar (render_real.mp4 + whatif_<name>.mp4 + log)
set -euo pipefail
B=/workspace/whatif_bundle
set +u; source /workspace/env.sh; set -u
cd /workspace/drivestudio
export PYTHONPATH=$(pwd)
python "$B/render_whatif_omnire.py" \
  --ckpt output/pittsburgh/full_30k/checkpoint_final.pth \
  --log_meta "$B/meta/instances_info.json" --ego0 "$B/meta/ego_pose_000.txt" \
  --track 49 --paths "$B/suv_whatif" --out /workspace/whatif_videos 2>&1 | tee /workspace/whatif_videos_render.log
cp /workspace/whatif_videos_render.log /workspace/whatif_videos/
cd /workspace && tar -cf whatif_videos.tar whatif_videos
ls -lh whatif_videos whatif_videos.tar
echo "Next: runpodctl send /workspace/whatif_videos.tar"
