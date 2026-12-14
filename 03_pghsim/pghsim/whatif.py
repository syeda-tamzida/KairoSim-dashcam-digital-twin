"""'What if' variations of one recorded road user.

A PathFollower drives along the agent's *recorded* path (not a lane centre line),
with knobs for hidden factors:

  speed_factor   drives the recorded speed profile faster or slower
  friction       tyre-road friction mu; caps lateral acceleration at mu * g, so a
                 car on a slippery road cannot turn as sharply and runs wide
  distraction    (t_start, t_end) in seconds after the start: steering relaxes
                 to straight and the driver neither brakes nor accelerates
  offset         (s_start, s_end, metres): shifts the path sideways (left > 0),
                 ramped in and out, e.g. a wide turn

The output path can be turned into per-frame pose corrections for rendering the
same object, moved, in the 3D reconstruction (see to_pose_deltas).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Polyline, wrap
from .policies import VehicleState

G = 9.81


@dataclass
class Variation:
    name: str
    label: str
    speed_factor: float = 1.0
    friction: float = 0.9               # dry asphalt about 0.8-0.9, wet 0.4-0.6, ice about 0.1-0.2
    distraction: tuple | None = None    # (t0, t1) seconds after start
    offset: tuple | None = None         # (s0, s1, metres)
    factor: str = ""                    # hidden factor this variation stands for


class PathFollower:
    controlled = True

    def __init__(self, agent, start_step: int, dt: float, var: Variation, lookahead_min=3.0):
        k = np.flatnonzero(agent.valid)
        k = k[k >= start_step]
        pts = np.stack([agent.x[k], agent.y[k]], 1)
        self.path = Polyline(pts)
        # recorded speed as a function of arc length
        s_at = np.array([self.path.project(x, y)[0] for x, y in pts])
        order = np.argsort(s_at)
        self.s_ref = s_at[order]
        v = agent.speed[k][order]
        if len(v) >= 5:   # light smoothing: recorded speeds come from differentiated boxes
            v = np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        self.v_ref = v
        ds = np.gradient(self.s_ref)
        ds[ds < 1e-3] = 1e-3
        self.dvds_ref = np.gradient(self.v_ref) / ds
        self.agent = agent
        self.wheelbase = 0.6 * agent.length
        self.var = var
        self.dt = dt
        self.t = 0.0
        self.lookahead_min = lookahead_min

    def _offset(self, s):
        if not self.var.offset:
            return 0.0
        s0, s1, d = self.var.offset
        ramp = 4.0
        if s < s0 - ramp or s > s1 + ramp:
            return 0.0
        if s < s0:
            return d * (s - (s0 - ramp)) / ramp
        if s > s1:
            return d * ((s1 + ramp) - s) / ramp
        return d

    def _target(self, s):
        x, y, h = self.path.point_at(s)
        o = self._offset(s)
        return x - o * np.sin(h), y + o * np.cos(h)

    def act(self, me: VehicleState, others, dt):
        v = self.var
        s_me, _, _ = self.path.project(me.x, me.y)
        v_target = v.speed_factor * float(np.interp(s_me, self.s_ref, self.v_ref))
        distracted = v.distraction is not None and v.distraction[0] <= self.t < v.distraction[1]
        self.t += dt
        if distracted:
            return 0.0, 0.0
        # feed-forward: the recorded speed change along the path, plus feedback on the error
        a_ff = v.speed_factor * float(np.interp(s_me, self.s_ref, self.dvds_ref)) * me.v
        acc = float(np.clip(a_ff + 3.0 * (v_target - me.v), -6.0, 3.0))
        if s_me >= self.path.length - 0.5:
            acc = -4.0
        ld = max(self.lookahead_min, 0.8 * me.v)
        tx, ty = self._target(s_me + ld)
        alpha = wrap(np.arctan2(ty - me.y, tx - me.x) - me.yaw)
        steer = float(np.arctan2(2 * self.wheelbase * np.sin(alpha), ld))
        # tyre grip: lateral acceleration v^2 * tan(steer) / L <= mu * g
        if me.v > 0.5:
            steer_max = float(np.arctan(v.friction * G * self.wheelbase / me.v ** 2))
            steer = float(np.clip(steer, -steer_max, steer_max))
        return acc, steer


def min_gap(a, b, valid=None):
    """Smallest distance between the two box outlines over time (0 when they touch)."""
    from shapely.geometry import Polygon
    from .geometry import box_corners
    m = a.valid & b.valid if valid is None else valid
    best = np.inf
    for k in np.flatnonzero(m):
        if np.hypot(a.x[k] - b.x[k], a.y[k] - b.y[k]) > best + a.length + b.length:
            continue
        pa = Polygon(box_corners(a.x[k], a.y[k], a.yaw[k], a.length, a.width))
        pb = Polygon(box_corners(b.x[k], b.y[k], b.yaw[k], b.length, b.width))
        best = min(best, pa.distance(pb))
    return float(best)


def to_pose_deltas(orig_agent, new_agent):
    """Per-step planar correction (dx, dy, dyaw) in the object's own original frame.

    For a 3D renderer that stores the original pose T_f of the object in its own world
    frame W, the moved pose is T_f @ D_f, where D_f is this correction. It does not
    depend on how W relates to the city frame used here.
    """
    out = []
    for k in range(len(orig_agent.x)):
        if not (orig_agent.valid[k] and new_agent.valid[k]):
            out.append(None)
            continue
        c, s = np.cos(orig_agent.yaw[k]), np.sin(orig_agent.yaw[k])
        dx, dy = new_agent.x[k] - orig_agent.x[k], new_agent.y[k] - orig_agent.y[k]
        out.append((float(c * dx + s * dy), float(-s * dx + c * dy),
                    float(wrap(new_agent.yaw[k] - orig_agent.yaw[k]))))
    return out
