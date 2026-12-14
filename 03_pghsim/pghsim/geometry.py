"""Small geometry helpers: polylines, oriented boxes, angle maths."""
from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def resample_by_fraction(pts: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to n points spaced evenly by arc length."""
    pts = np.asarray(pts, float)
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.repeat(pts[:1], n, axis=0)
    u = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(u, cum, pts[:, k]) for k in range(pts.shape[1])], axis=1)


class Polyline:
    """A 2-D polyline with arc-length projection and lookup."""

    def __init__(self, pts: np.ndarray):
        pts = np.asarray(pts, float)[:, :2]
        # drop repeated points, which would give zero-length segments
        keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6])
        pts = pts[keep]
        if len(pts) < 2:
            pts = np.vstack([pts, pts[-1:] + [1e-3, 0.0]])
        self.pts = pts
        d = np.diff(pts, axis=0)
        self.seg_len = np.linalg.norm(d, axis=1)
        self.seg_dir = d / self.seg_len[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])

    def project(self, x: float, y: float):
        """Return (s, lateral, heading) of the closest point. Lateral > 0 is left."""
        p = np.array([x, y])
        a = self.pts[:-1]
        t = np.clip(np.einsum("ij,ij->i", p - a, self.seg_dir), 0.0, self.seg_len)
        proj = a + self.seg_dir * t[:, None]
        dist2 = np.sum((proj - p) ** 2, axis=1)
        i = int(np.argmin(dist2))
        dvec = self.seg_dir[i]
        r = p - proj[i]
        lat = float(dvec[0] * r[1] - dvec[1] * r[0])
        return float(self.cum[i] + t[i]), lat, float(np.arctan2(dvec[1], dvec[0]))

    def point_at(self, s: float):
        """Return (x, y, heading) at arc length s (clamped to the ends)."""
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1))
        t = s - self.cum[i]
        xy = self.pts[i] + self.seg_dir[i] * t
        return float(xy[0]), float(xy[1]), float(np.arctan2(self.seg_dir[i][1], self.seg_dir[i][0]))


def box_corners(x, y, yaw, length, width) -> np.ndarray:
    """Corners (4, 2) of an oriented box, counter-clockwise from front-left."""
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def boxes_overlap(c1: np.ndarray, c2: np.ndarray) -> bool:
    """Separating-axis test for two convex quadrilaterals."""
    for poly in (c1, c2):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-e[1], e[0]])
            p1 = c1 @ axis
            p2 = c2 @ axis
            if p1.max() < p2.min() or p2.max() < p1.min():
                return False
    return True


def yaw_from_quat(qw, qx, qy, qz):
    """Heading (rotation about z) from a quaternion; works on arrays."""
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def rotmat_from_quat(qw, qx, qy, qz) -> np.ndarray:
    """3x3 rotation matrix from one quaternion."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
