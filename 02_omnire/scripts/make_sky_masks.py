"""Sky masks for drivestudio without its 2021 SegFormer environment.

drivestudio's own tool needs Python 3.8 + torch 1.8.1 + mmcv, which cannot run on
RTX 50-series GPUs. This uses the same model (SegFormer-B5 trained on Cityscapes,
class 10 = sky) through Hugging Face transformers.

Usage:  python make_sky_masks.py data/argoverse/processed/training/700 0[,1,2]
        second argument = camera ids to process (default 0 = front centre)
Writes  <scene>/sky_masks/<frame>_<cam>.png  (255 = sky)
"""
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

root = sys.argv[1]
cams = sys.argv[2].split(",") if len(sys.argv) > 2 else ["0"]
name = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
proc = SegformerImageProcessor.from_pretrained(name)
model = SegformerForSemanticSegmentation.from_pretrained(name).cuda().eval().half()
out = os.path.join(root, "sky_masks")
os.makedirs(out, exist_ok=True)
files = sorted(f for f in glob.glob(os.path.join(root, "images", "*.jpg"))
               if os.path.basename(f)[:-4].split("_")[1] in cams)
for i, f in enumerate(files):
    img = Image.open(f).convert("RGB")
    x = proc(images=img, return_tensors="pt")["pixel_values"].cuda().half()
    with torch.no_grad():
        logits = model(pixel_values=x).logits.float()
    lab = torch.nn.functional.interpolate(logits, size=img.size[::-1], mode="bilinear",
                                          align_corners=False).argmax(1)[0].cpu().numpy()
    sky = lab == 10
    Image.fromarray((sky * 255).astype(np.uint8)).save(os.path.join(out, os.path.basename(f)[:-4] + ".png"))
    if i % 20 == 0:
        print(f"{i}/{len(files)}  sky {sky.mean():.1%}")
print("done:", len(files), "masks in", out)
