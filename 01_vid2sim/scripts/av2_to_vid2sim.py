"""Convert one Argoverse 2 sensor log's front camera into Vid2Sim's scene layout.

    python av2_to_vid2sim.py <av2_log_dir> <scene_dir> [scale=0.5]

Writes <scene_dir>/images/00001.jpg, 00002.jpg, ... in time order.
The ring_front_center camera is portrait (1550 x 2048); scale 0.5 gives 775 x 1024,
which fits Gaussian Splatting training in 8 GB of GPU memory.
"""
import pathlib
import sys

import cv2

src = pathlib.Path(sys.argv[1]).expanduser() / "sensors/cameras/ring_front_center"
dst = pathlib.Path(sys.argv[2]).expanduser() / "images"
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
dst.mkdir(parents=True, exist_ok=True)
frames = sorted(src.glob("*.jpg"), key=lambda p: int(p.stem))
for i, f in enumerate(frames, 1):
    img = cv2.imread(str(f))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(len(frames), "frames ->", dst, "size", img.shape[1], "x", img.shape[0])
