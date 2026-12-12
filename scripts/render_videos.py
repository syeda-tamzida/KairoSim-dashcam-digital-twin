"""Render two videos from a trained street model.

  flythrough.mp4    glides along the smoothed real camera path, small sideways drift and rise
                    (kept within ~1 m of where the dashcam was: further away the model has no data)
  real_vs_3d.mp4    real undistorted frame | render from the same camera pose

    SEQ=~/scenes/pit01 PLY=... OUT=./out python render_videos.py
"""
import glob
import math
import os
import subprocess

import cv2
import numpy as np

from twin_common import Twin, look

OUT = os.path.expanduser(os.environ.get("OUT", "./out"))
TMP = "/tmp/twin_frames"
SWAY_M, RISE_M, PITCH_DEG, CROP_BOTTOM = 0.4, 0.8, 5, 0.16    # CROP_BOTTOM hides the test car's hood
os.makedirs(OUT, exist_ok=True)
tw = Twin()
W, H, C, up, unit = tw.W, tw.H, tw.C, tw.up, tw.unit
print(f"{len(tw.imgs)} cameras, {W}x{H}, 1 model unit = {unit:.2f} m")


def clear():
    os.makedirs(TMP, exist_ok=True)
    for p in glob.glob(f"{TMP}/*.png"):
        os.remove(p)


def encode(name, fps):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{TMP}/%05d.png",
                    "-vf", f"crop=iw:ih*{1 - CROP_BOTTOM}:0:0,scale=-2:1350:flags=lanczos",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{OUT}/{name}"], check=True)
    print("saved", f"{OUT}/{name}")


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# 1. fly-through
k = 9
Cs = np.stack([C[max(0, i - k):i + k + 1].mean(0) for i in range(len(C))])
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Cs, axis=0), axis=1))]
at = lambda L: np.array([np.interp(L, seg, Cs[:, j]) for j in range(3)])
clear()
N = 360
for i in range(N):
    s = i / (N - 1)
    L = 0.03 * seg[-1] + s * 0.85 * seg[-1]
    P, A = at(L), at(min(L + 0.05 * seg[-1], seg[-1]))
    rise = smoothstep((s - 0.55) / 0.45)
    sway = math.sin(math.pi * smoothstep((s - 0.15) / 0.5)) * SWAY_M
    Rw = look(A - P, up, math.radians(PITCH_DEG) * rise)
    img = tw.image(Rw, P + (sway * Rw[0] + RISE_M * rise * up) / unit)
    cv2.imwrite(f"{TMP}/{i:05d}.png", img[:, :, ::-1])
    if i % 60 == 0:
        print(f"fly-through {i}/{N}")
encode("flythrough.mp4", 30)

# 2. real | 3D, same camera
clear()
for j, (name, Rw, Cw) in enumerate(tw.imgs[::2]):
    real = cv2.resize(cv2.imread(f"{tw.seq}/images/{name}"), (W, H))
    both = np.hstack([real, np.full((H, 12, 3), 255, np.uint8), tw.image(Rw, Cw)[:, :, ::-1]])
    for x0, txt in [(15, "Real dashcam"), (W + 27, "3D world (moving traffic removed)")]:
        cv2.putText(both, txt, (x0, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.imwrite(f"{TMP}/{j:05d}.png", both)
encode("real_vs_3d.mp4", 20)
