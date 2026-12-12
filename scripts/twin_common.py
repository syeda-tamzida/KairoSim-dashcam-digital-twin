"""Shared helpers: read a COLMAP model, load a trained Vid2Sim Gaussian model, render any camera.

Paths come from environment variables (defaults in brackets):
    VID2SIM  Vid2Sim checkout            [~/Vid2Sim]
    SEQ      scene folder                [~/scenes/pit01]
    PLY      trained point_cloud.ply     [~/results/pit01/point_cloud/iteration_30000/point_cloud.ply]
    METRES   distance driven in the clip, to convert model units to metres [112]
"""
import math
import os
import struct
import sys

import numpy as np
import torch

V = os.path.expanduser(os.environ.get("VID2SIM", "~/Vid2Sim"))
sys.path.insert(0, os.path.join(V, "src/vid2sim_recon"))
from argparse import ArgumentParser  # noqa: E402

from arguments import PipelineParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene.cameras import MiniCam  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.graphics_utils import getProjectionMatrix, getWorld2View2  # noqa: E402

SEQ = os.path.expanduser(os.environ.get("SEQ", "~/scenes/pit01"))
PLY = os.path.expanduser(os.environ.get("PLY", "~/results/pit01/point_cloud/iteration_30000/point_cloud.ply"))
METRES = float(os.environ.get("METRES", 112.0))
NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
                     [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
                     [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]])


def read_camera(path):
    """First camera of cameras.bin -> (W, H, fx, fy, cx, cy)."""
    with open(path, "rb") as f:
        f.read(8); f.read(4)
        model = struct.unpack("<i", f.read(4))[0]
        w, h = struct.unpack("<QQ", f.read(16))
        p = struct.unpack("<%dd" % NPARAMS[model], f.read(8 * NPARAMS[model]))
    if model == 0:
        return w, h, p[0], p[0], p[1], p[2]
    return w, h, p[0], p[1], p[2], p[3]


def read_images(path):
    """images.bin -> list of (name, R_world_to_cam, camera_centre), sorted by name."""
    out = []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(4)
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            f.read(24 * struct.unpack("<Q", f.read(8))[0])
            R = qvec2rot(q)
            out.append((name.decode(), R, -R.T @ t))
    return sorted(out, key=lambda z: z[0])


def read_points(path):
    """points3D.bin -> (xyz [N,3], rgb [N,3] in 0..1)."""
    P, col = [], []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(8)
            P.append(struct.unpack("<3d", f.read(24)))
            col.append(np.frombuffer(f.read(3), np.uint8) / 255)
            f.read(8)
            f.read(8 * struct.unpack("<Q", f.read(8))[0])
    return np.array(P), np.array(col)


class Twin:
    """A trained street model plus its camera path."""

    def __init__(self, seq=SEQ, ply=PLY, metres=METRES):
        self.seq = seq
        self.W, self.H, self.fx, self.fy, self.cx, self.cy = read_camera(f"{seq}/sparse/0/cameras.bin")
        self.imgs = read_images(f"{seq}/sparse/0/images.bin")
        self.C = np.array([z[2] for z in self.imgs])
        self.unit = metres / np.linalg.norm(np.diff(self.C, axis=0), axis=1).sum()   # metres per model unit
        up = -np.mean([z[1][1] for z in self.imgs], 0)
        self.up = up / np.linalg.norm(up)
        self.fovx = 2 * math.atan(self.W / (2 * self.fx))
        self.fovy = 2 * math.atan(self.H / (2 * self.fy))
        self.g = GaussianModel(3)
        self.g.load_ply(ply)
        pp = ArgumentParser()
        self.pipe = PipelineParams(pp).extract(pp.parse_args([]))
        self.bg = torch.zeros(3, device="cuda")

    def camera(self, Rw, Cw):
        wv = torch.tensor(getWorld2View2(Rw.T, -Rw @ Cw)).transpose(0, 1).cuda()
        pr = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=self.fovx, fovY=self.fovy).transpose(0, 1).cuda()
        return MiniCam(self.W, self.H, self.fovy, self.fovx, 0.01, 100.0, wv,
                       wv.unsqueeze(0).bmm(pr.unsqueeze(0)).squeeze(0))

    @torch.no_grad()
    def render(self, Rw, Cw, gm=None, override=None):
        return render(self.camera(Rw, Cw), gm or self.g, self.pipe, self.bg, override_color=override)["render"]

    def image(self, Rw, Cw, gm=None):
        """uint8 RGB image."""
        t = self.render(Rw, Cw, gm).clamp(0, 1)
        return (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    @torch.no_grad()
    def depth(self, Rw, Cw):
        """Per-pixel depth in model units (NaN where nothing is rendered, e.g. sky)."""
        Rt = torch.tensor(Rw, dtype=torch.float32, device="cuda")
        tt = torch.tensor(-Rw @ Cw, dtype=torch.float32, device="cuda")
        z = (self.g.get_xyz @ Rt.T + tt)[:, 2:3].repeat(1, 3)
        D = self.render(Rw, Cw, override=z)[0].cpu().numpy()
        A = self.render(Rw, Cw, override=torch.ones_like(z))[0].cpu().numpy()
        d = D / np.maximum(A, 1e-4)
        d[A < 0.5] = np.nan
        return d


def look(forward, cam_up, pitch=0.0):
    """World-to-camera rotation (COLMAP convention: x right, y down, z forward), pitched down by `pitch` rad."""
    f = forward / np.linalg.norm(forward)
    d = -cam_up
    r = np.cross(d, f); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    f2 = math.cos(pitch) * f + math.sin(pitch) * d; f2 /= np.linalg.norm(f2)
    r = np.cross(d, f2); r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f2, r), f2])
