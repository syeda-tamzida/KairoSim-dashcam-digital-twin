#!/usr/bin/env bash
# Patches drivestudio (tested at commit e59bda4, Aug 2025) for this project.
# Run from inside the drivestudio folder:  bash <this repo>/02_omnire/scripts/patch_drivestudio.sh
#
# 1. Resume keeps saving checkpoints (upstream turns saving off after --resume_from).
# 2. Checkpoints load on PyTorch >= 2.6 (torch.load now defaults to weights_only=True;
#    drivestudio checkpoints also store a numpy scalar). Only load checkpoints you made yourself.
# 3. Adds the Pittsburgh validation log to the Argoverse scene list (it becomes scene 700).
# 4. Copies the project config (no SMPL pedestrians, no multi-camera novel-view render).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_ID="${LOG_ID:-02678d04-cc9f-3148-9f95-1ba66347dff9}"

[ -f tools/train.py ] || { echo "run this inside the drivestudio folder"; exit 1; }

[ -f tools/train.py.orig ] || cp tools/train.py tools/train.py.orig
sed -i 's/ and (args.resume_from is None)//' tools/train.py

[ -f models/trainers/base.py.orig ] || cp models/trainers/base.py models/trainers/base.py.orig
sed -i 's/state_dict = torch.load(ckpt_path)$/state_dict = torch.load(ckpt_path, weights_only=False)/' models/trainers/base.py

L=data/argoverse_train_list.txt
[ -f data/argoverse_train_list.orig.txt ] || cp "$L" data/argoverse_train_list.orig.txt
sed -i -e '$a\' "$L"
grep -q "$LOG_ID" "$L" || echo "$LOG_ID" >> "$L"
echo "scene_idx = $(( $(grep -n "$LOG_ID" "$L" | cut -d: -f1) - 1 ))"

cp "$HERE/../configs/omnire_pgh.yaml" configs/omnire_pgh.yaml
grep -n "torch.load(ckpt_path" models/trainers/base.py
grep -n "do_save = " -A2 tools/train.py
