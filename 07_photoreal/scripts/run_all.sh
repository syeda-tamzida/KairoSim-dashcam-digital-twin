#!/usr/bin/env bash
# One command for the whole job. Asks for your Hugging Face token once (not saved in this folder), then runs
# everything in the background: closing the browser terminal does not stop it.
#   cd /workspace && bash futures_bundle/run_all.sh
# Follow it with:  tail -f /workspace/all.log
set -euo pipefail
cd /workspace
[ -f pgh_render_pack.tar ] || { echo "Missing /workspace/pgh_render_pack.tar: send it first."; exit 1; }
df -h /workspace | tail -1 | awk '{ if ($2+0 < 150 && $2 ~ /G/) { print "Only " $2 " of disk: set the container disk to 200 GB first."; exit 1 } }'
read -rsp "Paste your Hugging Face Read token, then press Enter (it will not show): " HF_TOKEN; echo
export HF_TOKEN
setsid nohup bash futures_bundle/pipeline.sh > /workspace/all.log 2>&1 < /dev/null &
echo "Started in the background. Follow it with:  tail -f /workspace/all.log   (Ctrl+C stops watching, not the job)"
