"""'One 3D world, many views' figure in the style of the Vid2Sim paper.

Columns: real frame | twin + a placeholder vehicle inserted as new Gaussians | new viewpoint | rendered depth.
    SEQ=... PLY=... OUT=./out ROWS=40,230 python make_paper_figure.py
"""
import copy
import math
import os

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from twin_common import Twin, look, read_points  # noqa: E402

OUT = os.path.expanduser(os.environ.get("OUT", "./out"))
ROWS = [int(x) for x in os.environ.get("ROWS", "40,230").split(",")]
os.makedirs(OUT, exist_ok=True)
tw = Twin()
W, H, C, up, unit = tw.W, tw.H, tw.C, tw.up, tw.unit
P, _ = read_points(f"{tw.seq}/sparse/0/points3D.bin")


def depth_color(d):
    inv = 1 / np.where(np.isnan(d), np.inf, d)
    v = inv / np.nanpercentile(inv[inv > 0], 99)
    return (plt.cm.inferno(np.clip(v, 0, 1))[:, :, :3] * 255).astype(np.uint8)


def with_vehicle(i, ahead=13.0, lateral=-3.4, size=(4.6, 1.9, 1.5), step=0.06):
    """Copy of the model with a box-shaped vehicle (metres) placed on the road `ahead` of frame i."""
    g = tw.g
    Ci = C[i]
    f = C[min(i + 12, len(C) - 1)] - Ci
    f -= f.dot(up) * up; f /= np.linalg.norm(f)
    r = np.cross(f, up)
    rel = P - Ci
    a, b, h = rel @ f * unit, rel @ r * unit, rel @ up * unit
    near = (a > ahead - 6) & (a < ahead + 6) & (np.abs(b - lateral) < 3) & (h < -0.8)
    road = np.median(np.sort(h[near])[: max(5, near.sum() // 4)]) if near.sum() > 5 else -1.6
    L, Wd, Hh = size
    A_, B_, H_ = np.meshgrid(np.arange(-L/2, L/2 + 1e-6, step), np.arange(-Wd/2, Wd/2 + 1e-6, step),
                             np.arange(0, Hh + 1e-6, step), indexing="ij")
    shell = (np.abs(A_) > L/2 - step) | (np.abs(B_) > Wd/2 - step) | (H_ < step) | (H_ > Hh - step)
    A_, B_, H_ = A_[shell], B_[shell], H_[shell]
    xyz = Ci + ((ahead + A_)[:, None] * f + (lateral + B_)[:, None] * r + (road + 0.3 + H_)[:, None] * up) / unit
    col = np.where((H_ > 0.62 * Hh)[:, None], [0.12, 0.14, 0.17], [0.97, 0.45, 0.08])
    n = len(xyz)
    g2 = copy.copy(g)
    cat = lambda old, new: torch.cat([old.detach(), torch.tensor(new, dtype=old.dtype, device="cuda")], 0)
    g2._xyz = cat(g._xyz, xyz)
    g2._features_dc = cat(g._features_dc, ((col - 0.5) / 0.28209)[:, None, :])
    g2._features_rest = cat(g._features_rest, np.zeros((n,) + tuple(g._features_rest.shape[1:])))
    g2._scaling = cat(g._scaling, np.full((n, 3), math.log(0.75 * step / unit)))
    g2._rotation = cat(g._rotation, np.tile([1.0, 0, 0, 0], (n, 1)))
    g2._opacity = cat(g._opacity, np.full((n, 1), 4.0))
    return g2


titles = ["Real dashcam frame", "Digital twin + placeholder vehicle", "New viewpoint", "Depth"]
fig, axes = plt.subplots(len(ROWS), 4, figsize=(13, 4.3 * len(ROWS) + 0.9), dpi=120, squeeze=False)
for row, i in enumerate(ROWS):
    name, Rw, Cw = tw.imgs[i]
    real = cv2.cvtColor(cv2.resize(cv2.imread(f"{tw.seq}/images/{name}"), (W, H)), cv2.COLOR_BGR2RGB)
    try:
        twin = tw.image(Rw, Cw, gm=with_vehicle(i))
    except Exception as e:  # model class with extra per-Gaussian attributes
        print("vehicle insert failed:", e)
        twin = tw.image(Rw, Cw)
    R2 = look(Rw[2], -Rw[1], math.radians(5))
    C2 = Cw + (0.7 * Rw[0] + 0.9 * up) / unit
    panels = [real, twin, tw.image(R2, C2), depth_color(tw.depth(Rw, Cw))]
    for k, im in enumerate(panels):
        ax = axes[row, k]
        ax.imshow(im[: int(0.86 * H)])            # crop the test car's hood
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if row == 0:
            ax.set_title(titles[k], fontsize=13, weight="bold", color="#191919", pad=8)
    print("row", row + 1, "done")
fig.suptitle("One 3D world, many views", fontsize=16, weight="bold", color="#191919", y=0.995)
plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.92, wspace=0.03, hspace=0.05)
fig.savefig(f"{OUT}/one_world_many_views.png", dpi=120, facecolor="white")
print("saved", f"{OUT}/one_world_many_views.png")
