#!/usr/bin/env bash
# Everything, in order; started by run_all.sh in the background. Log: /workspace/all.log
set -uo pipefail
B=/workspace/futures_bundle
step() { echo; echo "######## $(date '+%H:%M') $*"; }
step "1/4 OmniRe environment (about 20 min)"
if [ -f /workspace/.omnire_ok ]; then echo "already set up"; else bash $B/setup_pod.sh && touch /workspace/.omnire_ok || { echo "FAILED: OmniRe setup"; exit 1; }; fi
step "2/4 3D renders of the futures (about 6 min)"
bash $B/run_render.sh || { echo "FAILED: renders"; exit 1; }
step "3/4 Cosmos environment (about 10 min)"
bash $B/setup_cosmos.sh || { echo "FAILED: Cosmos setup"; exit 1; }
step "4/4 Cosmos photoreal clips, comparisons and checks (about 15-20 min per future)"
bash $B/run_cosmos.sh || { echo "FAILED: Cosmos run"; exit 1; }
step "ALL DONE"
