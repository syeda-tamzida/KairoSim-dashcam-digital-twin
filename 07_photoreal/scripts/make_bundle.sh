#!/usr/bin/env bash
# Pack everything the GPU pod needs into futures_bundle.tgz.
#   bash make_bundle.sh <processed drivestudio log folder, e.g. ~/drivestudio/data/argoverse/processed/training/700>
# Uses that folder's ego_pose/ and instances/instances_info.json.
set -euo pipefail
LOG=${1:?processed log folder}
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); B=$T/futures_bundle; mkdir -p $B/meta
cp "$HERE"/scripts/{render_futures_omnire.py,compose.py,check_video.py,setup_pod.sh,setup_cosmos.sh,run_render.sh,run_cosmos.sh,run_all.sh,pipeline.sh,POD_STEPS.txt} $B/
cp -r "$HERE"/futures "$HERE"/specs $B/
cp "$HERE"/../02_omnire/configs/omnire_pgh.yaml $B/
cp -r "$LOG"/ego_pose $B/meta/; cp "$LOG"/instances/instances_info.json $B/meta/
tar -czf futures_bundle.tgz -C $T futures_bundle && rm -rf $T
ls -lh futures_bundle.tgz
