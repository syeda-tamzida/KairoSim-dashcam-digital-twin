"""Five-step 'how it works' figure: frame -> masks -> depth -> camera path -> 3D render.

    SEQ=... PLY=... OUT=./out FRAME=150 METRES=112 python make_explainer.py
"""
import glob
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from twin_common import Twin, read_points  # noqa: E402

OUT = os.path.expanduser(os.environ.get("OUT", "./out"))
I = int(os.environ.get("FRAME", 150))
os.makedirs(OUT, exist_ok=True)
tw = Twin()
S = tw.seq
rgb = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

frame = rgb(sorted(glob.glob(S + "/inputs/*"))[I]); h, w = frame.shape[:2]
mask = cv2.resize(cv2.imread(sorted(glob.glob(S + "/masks/*"))[I], 0), (w, h))
over = frame.copy(); m = mask == 0                     # black in the mask = ignored (moving objects, hood)
over[m] = (0.35 * over[m] + 0.65 * np.array([230, 60, 60])).astype(np.uint8)
depth = cv2.resize(rgb(sorted(glob.glob(S + "/vis_depths/*"))[I]), (w, h))
name, Rw, Cw = tw.imgs[I]
render = tw.image(Rw, Cw)

# camera path and sparse points seen from above
P, col = read_points(f"{S}/sparse/0/points3D.bin")
C, up = tw.C, tw.up
fwd = C[-1] - C[0]; fwd -= fwd.dot(up) * up; fwd /= np.linalg.norm(fwd)
right = np.cross(fwd, up)
proj = lambda X: np.c_[(X - C[0]) @ right, (X - C[0]) @ fwd]
pc, cc = proj(P), proj(C)
L = np.ptp(cc[:, 1])
keep = (np.abs(pc[:, 0]) < 0.35 * L) & (pc[:, 1] > -0.1 * L) & (pc[:, 1] < 1.15 * L)

INK, MUTED, BLUE = "#191919", "#5f5f5f", "#257de0"
n_frames, metres = len(tw.imgs), float(os.environ.get("METRES", 112))
fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
fig.text(0.04, 0.93, "How a dashcam video becomes a 3D digital twin", fontsize=26, weight="bold", color=INK)
fig.text(0.04, 0.885, "Real driving video  →  an empty, realistic street to fill with simulated drivers and a CAV",
         fontsize=13.5, color=MUTED)
panels = [(frame, "1  Dashcam video", f"{n_frames} frames, {metres:.0f} m of driving"),
          (over, "2  Mask moving objects", "cars, people and the test car's\nhood (red) are ignored"),
          (depth, "3  Estimate depth", "distance of every pixel\n(bright = near, dark = far)"),
          (None, "4  Recover camera path", f"position of all {n_frames} frames\n+ {len(P):,} 3D points"),
          (render, "5  Train a 3D model", f"{tw.g.get_xyz.shape[0] / 1000:.0f}k Gaussian splats,\nrendered from the same camera")]
x0, pw, gap = 0.04, 0.164, 0.03
for k, (img, title, sub) in enumerate(panels):
    ax = fig.add_axes([x0 + k * (pw + gap), 0.20, pw, 0.60])
    if img is not None:
        ax.imshow(img, aspect="auto")
    else:
        ax.scatter(pc[keep, 0], pc[keep, 1], s=0.6, c=col[keep], linewidths=0)
        ax.plot(cc[:, 0], cc[:, 1], color=BLUE, lw=2.5)
        ax.scatter(*cc[0], color=BLUE, s=40, zorder=3)
        ax.text(cc[0, 0] + 0.03 * L, cc[0, 1], "start", color=BLUE, fontsize=11, va="center")
        ax.set_xlim(-0.35 * L, 0.35 * L); ax.set_ylim(-0.1 * L, 1.15 * L); ax.set_facecolor("#f4f4f4")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d0d0d0")
    fig.text(x0 + k * (pw + gap), 0.14, title, fontsize=13.5, weight="bold", color=INK)
    fig.text(x0 + k * (pw + gap), 0.055, sub, fontsize=11.5, color=MUTED, va="bottom")
    if k < 4:
        xa = x0 + k * (pw + gap) + pw
        fig.patches.append(FancyArrowPatch((xa + 0.004, 0.50), (xa + gap - 0.004, 0.50), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=22, color="#9a9a9a", lw=2))
fig.text(0.04, 0.015, "Vid2Sim (CVPR 2025) pipeline, COLMAP/GLOMAP and Gaussian Splatting.  Data: Argoverse 2.",
         fontsize=10, color=MUTED)
fig.savefig(f"{OUT}/pipeline_explainer.png", dpi=120, facecolor="white")
print("saved", f"{OUT}/pipeline_explainer.png")
