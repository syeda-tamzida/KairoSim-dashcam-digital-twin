"""Driver policies and vehicle physics.

LogReplay   - plays back the recorded states exactly.
IDMDriver   - placeholder human driver: follows its lane (pure pursuit) and
              keeps distance with the Intelligent Driver Model. It will be
              replaced by the learned SMART model later.
All controlled vehicles move with a kinematic bicycle model, so no rollout
contains physically impossible motion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Polyline, wrap

A_MIN, A_MAX = -8.0, 4.0          # m/s^2, emergency braking to firm acceleration
STEER_MAX = np.radians(35)
STEER_RATE_MAX = np.radians(60)   # rad/s


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    v: float
    steer: float = 0.0


def bicycle_step(s: VehicleState, accel: float, steer_cmd: float, wheelbase: float, dt: float) -> VehicleState:
    """Kinematic bicycle model (reference point at the box centre)."""
    accel = float(np.clip(accel, A_MIN, A_MAX))
    steer = s.steer + float(np.clip(steer_cmd - s.steer, -STEER_RATE_MAX * dt, STEER_RATE_MAX * dt))
    steer = float(np.clip(steer, -STEER_MAX, STEER_MAX))
    beta = np.arctan(0.5 * np.tan(steer))          # slip angle at the centre
    v = max(0.0, s.v + accel * dt)
    vm = 0.5 * (s.v + v)
    x = s.x + vm * np.cos(s.yaw + beta) * dt
    y = s.y + vm * np.sin(s.yaw + beta) * dt
    yaw = float(wrap(s.yaw + vm / wheelbase * np.sin(beta) * 2.0 * dt))
    return VehicleState(x, y, yaw, v, steer)


class LogReplay:
    controlled = False

    def __init__(self, agent):
        self.agent = agent


@dataclass
class IDMParams:
    v0: float = 11.0        # desired speed m/s (~25 mph, Pittsburgh city default)
    T: float = 1.5          # desired time headway s
    s0: float = 2.0         # jam distance m
    a: float = 1.5          # max acceleration
    b: float = 2.0          # comfortable deceleration
    delta: float = 4.0
    reaction_time: float = 0.0   # s; delay before the driver reacts to the leader
    lookahead_min: float = 4.0


class IDMDriver:
    """Lane-following IDM driver on a fixed centre-line route."""
    controlled = True

    def __init__(self, agent, route: Polyline, params: IDMParams | None = None):
        self.agent = agent
        self.route = route
        self.p = params or IDMParams()
        self.wheelbase = 0.6 * agent.length
        self._buffer = []    # delayed perception of the leader

    def leader(self, me: VehicleState, others):
        """Closest agent ahead in the route corridor: (gap_m, leader_speed) or None."""
        s_me, _, _ = self.route.project(me.x, me.y)
        best = None
        for o in others:
            if np.hypot(o["x"] - me.x, o["y"] - me.y) > 80:
                continue
            s_o, lat, hd = self.route.project(o["x"], o["y"])
            ds = s_o - s_me
            if ds <= 0 or ds > 80 or abs(lat) > o["width"] / 2 + 1.0:
                continue
            gap = ds - (self.agent.length + o["length"]) / 2
            v_along = o["vx"] * np.cos(hd) + o["vy"] * np.sin(hd)
            if best is None or gap < best[0]:
                best = (gap, max(0.0, v_along))
        return best

    def act(self, me: VehicleState, others, dt: float):
        p = self.p
        lead = self.leader(me, others)
        # reaction delay: act on what was seen reaction_time ago
        self._buffer.append(lead)
        lag = int(round(p.reaction_time / dt))
        lead = self._buffer[-1 - lag] if len(self._buffer) > lag else None
        acc = p.a * (1 - (me.v / p.v0) ** p.delta)
        if lead is not None:
            gap, vl = lead
            gap = max(gap, 0.1)
            s_star = p.s0 + max(0.0, me.v * p.T + me.v * (me.v - vl) / (2 * np.sqrt(p.a * p.b)))
            acc -= p.a * (s_star / gap) ** 2
        # stop at the end of the route
        s_me, _, _ = self.route.project(me.x, me.y)
        remaining = self.route.length - s_me
        if remaining < 30:
            acc = min(acc, -me.v ** 2 / (2 * max(remaining - 2.0, 0.5)))
        # pure pursuit steering
        ld = max(p.lookahead_min, 1.0 * me.v)
        tx, ty, _ = self.route.point_at(s_me + ld)
        alpha = wrap(np.arctan2(ty - me.y, tx - me.x) - me.yaw)
        steer = np.arctan2(2 * self.wheelbase * np.sin(alpha), ld)
        return float(acc), float(steer)
