#!/usr/bin/env bash
# Patches needed to run Vid2Sim on an RTX 50-series (Blackwell, sm_120) GPU with PyTorch 2.11 + CUDA 12.8,
# and to use it on driving video instead of sidewalk video. Safe to run more than once.
#
# Usage:  VID2SIM=~/Vid2Sim GSA=~/Grounded-Segment-Anything bash apply_vid2sim_patches.sh
set -euo pipefail
V=${VID2SIM:-$HOME/Vid2Sim}
GSA=${GSA:-$HOME/Grounded-Segment-Anything}

# 1. Vid2Sim pins torch 2.1.1 / torchvision 0.16.1, which cannot run on sm_120
sed -i 's/"torch==2\.1\.1"/"torch"/g; s/"torchvision==0\.16\.1"/"torchvision"/g' "$V/pyproject.toml"

# 2. rasterizer: uint32_t / uint64_t undefined with newer compilers
F="$V/submodules/vid2sim-rasterizer/cuda_rasterizer/rasterizer_impl.h"
grep -q "include <cstdint>" "$F" || sed -i '1i #include <cstdint>' "$F"

# 3. simple-knn: FLT_MAX undefined with newer compilers
F="$V/submodules/simple-knn/simple_knn.cu"
grep -q "include <cfloat>" "$F" || sed -i '1i #include <cfloat>' "$F"

# 4. mask prompts: Vid2Sim targets sidewalk robots (people, bags); driving video needs vehicles.
#    The prompt that is actually used lives in the DEVA submodule's script.
PROMPT="car.truck.bus.van.motorcycle.bicycle.person.cyclist.pedestrian"
sed -i "s/^MASK_PROMPT=.*/MASK_PROMPT=\"$PROMPT\"/" "$V/src/vid2sim_recon/generate_mask.sh"
sed -i "s/--prompt man\.woman\.human\.pedestrian\.cyclist/--prompt $PROMPT/" "$V/submodules/vid2sim-deva-segmentation/generate_mask.sh"

# 5. the recon scripts expect ./submodules and ./tools next to them
[ -e "$V/src/vid2sim_recon/submodules" ] || ln -s "$V/submodules" "$V/src/vid2sim_recon/submodules"

# 6. GroundingDINO CUDA op: Tensor.type() dispatch fails on PyTorch 2.11
F="$GSA/GroundingDINO/groundingdino/models/GroundingDINO/csrc/MsDeformAttn/ms_deform_attn_cuda.cu"
if [ -f "$F" ]; then
  sed -i 's/value\.type()\.is_cuda()/value.is_cuda()/g; s/value\.scalar_type()\.is_cuda()/value.is_cuda()/g' "$F"
  sed -i 's/AT_DISPATCH_FLOATING_TYPES(value\.type()/AT_DISPATCH_FLOATING_TYPES(value.scalar_type()/g' "$F"
fi
echo "patches applied"
