"""Side-by-side videos: 3D twin render | Cosmos photoreal version (| real camera for the real drive),
plus a fidelity table for the real drive (how close each version is to the real camera).

  python compose.py <renders/cosmos> <cosmos_out> name [name ...]
"""
import glob
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 640, 360


def read(path, n=None):
    r = imageio.get_reader(path)
    fr = [np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC)) for f in r]
    r.close()
    return fr[:n] if n else fr


def find_out(out_dir, name):
    c = [p for p in glob.glob(os.path.join(out_dir, "**", f"{name}*.mp4"), recursive=True)
         if "_control_" not in p and "_mask_" not in p]
    return sorted(c, key=len)[0] if c else None


def label(img, text):
    im = Image.fromarray(img)
    bar = Image.new("RGB", (W, 30), (27, 30, 35))
    d = ImageDraw.Draw(bar)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    except OSError:
        f = ImageFont.load_default()
    d.text((W // 2, 6), text, font=f, fill=(240, 240, 240), anchor="mt")
    out = Image.new("RGB", (W, H + 30))
    out.paste(bar, (0, 0))
    out.paste(im, (0, 30))
    return np.asarray(out)


def psnr(a, b):
    m = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def main(ren, out, names):
    real = read(os.path.join(ren, "real_crop.mp4")) if os.path.exists(os.path.join(ren, "real_crop.mp4")) else None
    table = {}
    for n in names:
        gen = find_out(out, n)
        if gen is None:
            print("no Cosmos output for", n)
            continue
        twin = read(os.path.join(ren, f"{n}_rgb.mp4"))
        cos = read(gen)
        k = min(len(twin), len(cos), len(real) if real is not None and n in ("real", "recorded") else 10 ** 9)
        if len(cos) != len(twin):
            print(f"note: {n}: Cosmos gave {len(cos)} frames for {len(twin)} input frames; using the first {k}")
        frames = []
        for i in range(k):
            row = [label(twin[i], "3D twin (OmniRe)"), label(cos[i], "Photoreal (Cosmos-Transfer2.5)")]
            if n in ("real", "recorded") and real is not None:
                row = [label(real[i], "Real camera")] + row
            frames.append(np.concatenate(row, axis=1))
        imageio.mimsave(os.path.join(out, f"compare_{n}.mp4"), frames, fps=10, macro_block_size=1)
        if n in ("real", "recorded") and real is not None:
            table = {"frames": k,
                     "psnr_twin_vs_real_db": round(float(np.mean([psnr(twin[i], real[i]) for i in range(k)])), 2),
                     "psnr_cosmos_vs_real_db": round(float(np.mean([psnr(cos[i], real[i]) for i in range(k)])), 2)}
        print("wrote", f"compare_{n}.mp4")
    if table:
        json.dump(table, open(os.path.join(out, "fidelity_real.json"), "w"), indent=1)
        print("fidelity (real drive, 640x360):", table)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
