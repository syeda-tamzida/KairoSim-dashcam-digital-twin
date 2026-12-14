"""Road users that react to each other.

Every driver sees the road ahead through a reaction-time delay: what it acts on now
is what was in front of it `reaction_time` seconds ago. Braking and turning are
limited by tyre-road friction (mu * g).

CarFollower  - drives its recorded path at a free speed and brakes for whatever is
               ahead with the Intelligent Driver Model (IDM). Used for the camera car.
TrackDriver  - follows its recorded motion in time (optionally changed: stop earlier
               or later, faster turn) and brakes for obstacles in its path.
Walker       - a pedestrian on its recorded path, shifted in time and speed. It does
               not react (it walks as it did).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import Polyline, wrap
from .policies import VehicleState

G = 9.81
A_MAX_BRAKE = 8.0


def _recorded(agent, k0):
    k = np.flatnonzero(agent.valid)
    k = k[k >= k0]
    pts = np.stack([agent.x[k], agent.y[k]], 1)
    path = Polyline(pts)
    s = np.array([path.project(x, y)[0] for x, y in pts])
    s = np.maximum.accumulate(s)                       # monotone arc length along the path
    return k, path, s


@dataclass
class DriverParams:
    reaction_time: float = 1.0      # s, delay between seeing and acting
    friction: float = 0.9           # tyre-road mu
    # IDM car-following (only used for braking toward obstacles in TrackDriver)
    T: float = 1.2                  # desired time headway, s
    s0: float = 2.0                 # standstill gap, m
    a: float = 1.5                  # max acceleration, m/s^2
    b: float = 2.5                  # comfortable deceleration, m/s^2
    v0: float = 11.0                # free speed (CarFollower), m/s
    distraction: tuple | None = None  # (t0, t1) s: eyes off the road, no new perception, coasting


class _Perception:
    """Finds the nearest obstacle in the driver's corridor and delays it."""

    def __init__(self, me, path: Polyline, dt, params: DriverParams, margin=0.4, horizon=70.0):
        self.me, self.path, self.dt, self.p = me, path, dt, params
        self.margin, self.horizon = margin, horizon
        self.buf = deque()
        self.t = 0.0

    def observe(self, st: VehicleState, others):
        s_me, _, _ = self.path.project(st.x, st.y)
        best = None
        for o in others:
            if o["kind"] in ("static", "device"):
                continue
            if abs(o["x"] - st.x) > self.horizon or abs(o["y"] - st.y) > self.horizon:
                continue
            s_o, lat, hd = self.path.project(o["x"], o["y"])
            ds = s_o - s_me
            if ds <= 0 or ds > self.horizon:
                continue
            if abs(lat) > 0.5 * (o["width"] + self.me.width) + self.margin:
                continue
            gap = ds - 0.5 * (self.me.length + o["length"])
            v_along = o["vx"] * np.cos(hd) + o["vy"] * np.sin(hd)
            if best is None or gap < best[0]:
                best = (gap, max(0.0, v_along), o["id"])
        distracted = self.p.distraction is not None and self.p.distraction[0] <= self.t < self.p.distraction[1]
        if distracted and self.buf:
            best = self.buf[-1][1]          # eyes off the road: keeps the last picture
        self.buf.append((self.t, best))
        self.t += self.dt
        lag = self.p.reaction_time
        while len(self.buf) > 1 and self.buf[1][0] <= self.t - self.dt - lag + 1e-9:
            self.buf.popleft()
        return self.buf[0][1], distracted


def _idm_brake(v, gap, v_lead, p: DriverParams):
    """IDM interaction term (<= a): how hard to brake for the obstacle ahead."""
    gap = max(gap, 0.05)
    s_star = p.s0 + max(0.0, v * p.T + v * (v - v_lead) / (2 * np.sqrt(p.a * p.b)))
    return p.a * (1 - (s_star / gap) ** 2)


def _safety_brake(v, gap, v_lead, s_min=1.0, trigger=2.0):
    """Emergency rule for drivers following their recorded motion: brake only when the
    deceleration needed to stop short of the obstacle exceeds `trigger` (m/s^2)."""
    if gap <= s_min:
        return -A_MAX_BRAKE
    dv = v - v_lead
    if dv <= 0:
        return None
    a_req = dv * dv / (2 * (gap - s_min))
    return -a_req if a_req > trigger else None


def _pursuit(st, path, wheelbase, v, lookahead_min=3.0):
    s_me, _, _ = path.project(st.x, st.y)
    ld = max(lookahead_min, 0.8 * v)
    tx, ty, _ = path.point_at(s_me + ld)
    alpha = wrap(np.arctan2(ty - st.y, tx - st.x) - st.yaw)
    return float(np.arctan2(2 * wheelbase * np.sin(alpha), ld))


def _grip(acc, steer, v, wheelbase, mu):
    lim = mu * G
    acc = float(np.clip(acc, -min(A_MAX_BRAKE, lim), min(3.0, lim)))
    if v > 0.5:
        smax = float(np.arctan(lim * wheelbase / v ** 2))
        steer = float(np.clip(steer, -smax, smax))
    return acc, steer


class CarFollower:
    controlled = True

    def __init__(self, agent, k0, dt, params: DriverParams):
        self.agent = agent
        k, self.path, _ = _recorded(agent, k0)
        self.k0 = int(k[0])
        self.p = params
        self.wheelbase = 0.6 * agent.length
        self.per = _Perception(agent, self.path, dt, params)
        self.last_gap = None

    def act(self, st, others, dt):
        obs, distracted = self.per.observe(st, others)
        p = self.p
        acc = p.a * (1 - (st.v / p.v0) ** 4)
        if obs is not None:
            gap, vl, _ = obs
            acc = min(acc, _idm_brake(st.v, gap, vl, p))
        if distracted:
            acc = 0.0                     # foot off both pedals
        if st.v < 0.05 and acc < 0:
            acc = 0.0
        steer = _pursuit(st, self.path, self.wheelbase, st.v)
        return _grip(acc, steer, st.v, self.wheelbase, p.friction)


class TrackDriver:
    """Follows its recorded motion in time, brakes for obstacles in its path.

    stop_shift   m: shifts where the car comes to rest along its path (negative = stops
                 further back), ramped in over the braking phase
    speed_factor plays the recorded motion faster (a faster turn, arriving earlier)
    """
    controlled = True

    def __init__(self, agent, k0, dt, params: DriverParams, stop_shift=0.0, speed_factor=1.0):
        self.agent = agent
        k, self.path, self.s_rec = _recorded(agent, k0)
        self.k0 = int(k[0])
        self.t_rec = (k - k[0]) * dt
        self.p = params
        self.dt = dt
        self.sf = speed_factor
        self.wheelbase = 0.6 * agent.length
        self.per = _Perception(agent, self.path, dt, params)
        self.t = 0.0
        # ramp for stop_shift: from 0 at the start to 1 where the car first comes to rest
        v = np.gradient(self.s_rec, dt) if len(self.s_rec) > 1 else np.zeros(1)
        rest = np.flatnonzero(v < 0.2)
        t_stop = self.t_rec[rest[0]] if len(rest) else self.t_rec[-1]
        self.ramp = np.clip(self.t_rec / max(t_stop, dt), 0, 1)
        self.s_ref = self.s_rec + stop_shift * self.ramp
        self.v_ref = np.gradient(self.s_ref, dt) if len(self.s_ref) > 1 else np.zeros(1)

    def _ref(self, t):
        tau = t * self.sf
        s = float(np.interp(tau, self.t_rec, self.s_ref))
        v = self.sf * float(np.interp(tau, self.t_rec, self.v_ref))
        return s, v

    def act(self, st, others, dt):
        obs, distracted = self.per.observe(st, others)
        s_me, _, _ = self.path.project(st.x, st.y)
        s_t, v_t = self._ref(self.t + dt)
        self.t += dt
        acc = 1.5 * (s_t - s_me) + 2.5 * (v_t - st.v)          # track the (changed) recording
        acc = float(np.clip(acc, -A_MAX_BRAKE, 3.0))
        self.braking_for = None
        if obs is not None:
            gap, vl, oid = obs
            ab = _safety_brake(st.v, gap, vl)
            if ab is not None and ab < acc:
                acc, self.braking_for = ab, oid
        if distracted:
            acc = 0.0
        if st.v < 0.05 and acc < 0:
            acc = 0.0
        steer = _pursuit(st, self.path, self.wheelbase, st.v)
        if distracted:
            steer = 0.0
        return _grip(acc, steer, st.v, self.wheelbase, self.p.friction)


class Walker:
    """Pedestrian on its recorded path, shifted in time (start_delay, s) and speed."""
    controlled = True
    kinematic = True

    def __init__(self, agent, k0, dt, start_delay=0.0, speed_factor=1.0):
        self.agent = agent
        k, self.path, self.s_rec = _recorded(agent, k0)
        self.k0 = int(k[0])
        self.t_rec = (k - k[0]) * dt
        self.delay, self.sf, self.dt = start_delay, speed_factor, dt
        self.t = 0.0
        self.wheelbase = 1.0

    def step(self):
        tau = (self.t - self.delay) * self.sf
        s = float(np.interp(tau, self.t_rec, self.s_rec))
        s2 = float(np.interp(tau + self.dt * self.sf, self.t_rec, self.s_rec))
        x, y, h = self.path.point_at(s)
        self.t += self.dt
        return VehicleState(x, y, h, (s2 - s) / self.dt)
