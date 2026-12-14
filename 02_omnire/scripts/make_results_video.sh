#!/usr/bin/env bash
# 2x2 labelled video from drivestudio's output videos.
# Usage: bash make_results_video.sh output/pittsburgh/full_30k/videos 30000 out.mp4
set -euo pipefail
V="$1"; STEP="$2"; OUT="$3"
F="${FONT:-/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf}"
lab(){ echo "scale=540:540,pad=540:590:0:50:color=0x1b1e23,drawtext=fontfile=$F:text='$1':fontcolor=white:fontsize=24:x=(w-tw)/2:y=14"; }
ffmpeg -loglevel error -y \
  -i "$V/full_set_${STEP}_gt_rgbs.mp4" -i "$V/full_set_${STEP}_rgbs.mp4" \
  -i "$V/full_set_${STEP}_Background_rgbs.mp4" -i "$V/full_set_${STEP}_RigidNodes_rgbs.mp4" \
  -filter_complex "[0:v]$(lab 'Real camera (Argoverse 2)')[a];[1:v]$(lab 'OmniRe 3D world')[b];\
[2:v]$(lab 'Street only - cars removed')[c];[3:v]$(lab 'Cars only - movable objects')[d];\
[a][b]hstack[top];[c][d]hstack[bot];[top][bot]vstack,format=yuv420p" \
  -r 10 -c:v libx264 -preset veryfast -crf 20 "$OUT"
echo "wrote $OUT"

# Full-resolution real vs. render, side by side
SBS="${OUT%.mp4}_side_by_side.mp4"
sl(){ echo "pad=784:840:0:56:color=0x1b1e23,drawtext=fontfile=$F:text='$1':fontcolor=white:fontsize=30:x=(w-tw)/2:y=13"; }
ffmpeg -loglevel error -y -i "$V/full_set_${STEP}_gt_rgbs.mp4" -i "$V/full_set_${STEP}_rgbs.mp4" \
  -filter_complex "[0:v]$(sl 'Real camera')[a];[1:v]$(sl 'OmniRe 3D simulation')[b];[a][b]hstack,format=yuv420p" \
  -r 10 -c:v libx264 -preset slow -crf 18 "$SBS"
echo "wrote $SBS"
