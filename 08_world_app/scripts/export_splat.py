"""Export the street (OmniRe background) as a .splat file for the what-if page.

Runs on the CPU only (no GPU work), in the drivestudio folder:

    conda activate omnire
    cd ~/drivestudio
    python export_splat.py

It reads output/pittsburgh/full_30k/checkpoint_final.pth, keeps the street's background
Gaussians (cars and people are separate in OmniRe and are left out: the page draws its own),
moves them into the page's coordinates, keeps the most visible ones and writes
pittsburgh_street.splat (32 bytes per Gaussian) into your Documents folder.
"""
import argparse
import os

import numpy as np
import torch

# page coordinates: city frame minus the camera car's start position (from scene.json)
PAGE_ORIGIN = np.array([6769.371732010882, 1590.000602678001, 57.34375])
C0 = 0.28209479177387814  # spherical-harmonics constant (degree 0)


def rotmat_to_quat(R):
    """(w, x, y, z) of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quat_mul(a, b):
    """a * b for a single quaternion a and an (N, 4) array b, all (w, x, y, z)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="output/pittsburgh/full_30k/checkpoint_final.pth")
    ap.add_argument("--ego_pose", default="data/argoverse/processed/training/700/ego_pose/000.txt",
                    help="first ego pose of the processed log (the model's world origin)")
    ap.add_argument("--out", default="/mnt/c/Users/syeda/Documents/Digital-Twin-Research/04_Media/pittsburgh_street.splat")
    ap.add_argument("--max", type=int, default=950_000, help="most Gaussians to keep (32 bytes each)")
    ap.add_argument("--radius", type=float, default=170.0, help="keep Gaussians within this many metres of the street")
    ap.add_argument("--min_opacity", type=float, default=0.05)
    a = ap.parse_args()

    print("reading", a.ckpt, "(CPU only)")
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    bg = sd["models"]["Background"]
    means = bg["_means"].float().numpy()
    scales = np.exp(bg["_scales"].float().numpy())
    if scales.shape[1] == 1:
        scales = np.repeat(scales, 3, 1)
    quats = bg["_quats"].float().numpy()
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opac = 1 / (1 + np.exp(-bg["_opacities"].float().numpy()[:, 0]))
    dc = bg["_features_dc"].float().numpy().reshape(len(means), -1)[:, :3]
    rgb = np.clip(dc * C0 + 0.5, 0, 1) if bg["_features_rest"].shape[1] > 0 else 1 / (1 + np.exp(-dc))
    del sd, bg
    print(f"background Gaussians: {len(means):,}")

    # model world -> city -> page
    E0 = np.loadtxt(a.ego_pose)
    R0, t0 = E0[:3, :3], E0[:3, 3]
    pos = means @ R0.T + t0 - PAGE_ORIGIN
    quats = quat_mul(rotmat_to_quat(R0), quats)

    # keep: visible, not huge, near the street
    r = np.hypot(means[:, 0] - 55, means[:, 1])  # model frame: x points along the street, which runs about 0..120 m ahead
    keep = (opac > a.min_opacity) & (scales.max(1) < 8.0) & (r < a.radius)
    print(f"visible, not huge, within {a.radius:.0f} m: {keep.sum():,}")
    idx = np.flatnonzero(keep)
    score = opac[idx] * np.prod(np.clip(scales[idx], 1e-3, 2.0), 1) ** (1 / 3)   # what shows most on screen
    idx = idx[np.argsort(-score)][: a.max]
    print(f"writing {len(idx):,} Gaussians")

    n = len(idx)
    buf = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
    buf["p"] = pos[idx]
    buf["s"] = scales[idx]
    buf["c"][:, :3] = np.round(rgb[idx] * 255)
    buf["c"][:, 3] = np.round(opac[idx] * 255)
    buf["q"] = np.clip(np.round(quats[idx] * 128 + 128), 0, 255)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    buf.tofile(a.out)
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
    print("street centre (page coords, m):", np.round(np.median(pos[idx], 0), 1).tolist())


if __name__ == "__main__":
    main()
