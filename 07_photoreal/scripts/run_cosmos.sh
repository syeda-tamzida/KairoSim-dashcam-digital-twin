#!/usr/bin/env bash
# Turn the 3D-twin renders into photoreal video with Cosmos-Transfer2.5, then compare and check them.
#   bash run_cosmos.sh                 (all futures that have a spec)
#   bash run_cosmos.sh real distracted
set -euo pipefail
B=/workspace/futures_bundle
cd /workspace/cosmos-transfer2.5
export HF_HOME=/workspace/.hf PATH=$HOME/.local/bin:$PATH
NAMES=("$@"); [ ${#NAMES[@]} -gt 0 ] || NAMES=($(ls $B/specs | sed 's/\.json$//'))
SPECS=()
for n in "${NAMES[@]}"; do
  sed "s|@R@|/workspace/renders/cosmos|g" "$B/specs/$n.json" > "/workspace/renders/cosmos/spec_$n.json"
  SPECS+=("/workspace/renders/cosmos/spec_$n.json")
done
.venv/bin/python examples/inference.py -i "${SPECS[@]}" -o /workspace/cosmos_out 2>&1 | tee /workspace/cosmos_run.log
cp /workspace/cosmos_run.log /workspace/cosmos_out/
set +u; source /workspace/env.sh; set -u
/workspace/venv/bin/python "$B/compose.py" /workspace/renders/cosmos /workspace/cosmos_out "${NAMES[@]}"
python -m pip install -q ultralytics
mkdir -p /workspace/cosmos_out/checks
for n in "${NAMES[@]}"; do
  C=$(ls /workspace/cosmos_out/${n}.mp4 2>/dev/null || true)
  [ -n "$C" ] || { echo "no video for $n (blocked or failed)"; continue; }
  python "$B/check_video.py" /workspace/renders/cosmos/${n}_rgb.mp4 "$C" --out /workspace/cosmos_out/checks/${n}_vs_twin.json --frames_out /workspace/cosmos_out/checks/${n}_flagged
  if [ "$n" = real ]; then
    python "$B/check_video.py" /workspace/renders/cosmos/real_crop.mp4 "$C" --out /workspace/cosmos_out/checks/real_cosmos_vs_real.json
    python "$B/check_video.py" /workspace/renders/cosmos/real_crop.mp4 /workspace/renders/cosmos/real_rgb.mp4 --out /workspace/cosmos_out/checks/real_twin_vs_real.json
  fi
done
cd /workspace && tar -cf futures_out.tar renders cosmos_out
ls -lh cosmos_out futures_out.tar
echo "Next: runpodctl send /workspace/futures_out.tar   (then terminate the pod)"
