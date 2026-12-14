"""Car-following scenarios.

A scenario = leader trajectory + follower's vehicle type and initial state +
road context. The simulator replays the leader and rolls the follower forward.

Synthetic leaders are generated from the context: besides ordinary speed
oscillation, the context decides how often the leader has to
  * stop at a signal       (intersection density)
  * stop for a curbside / double-parked vehicle (parking scarcity)
  * slow for a pothole     (poor pavement)
and how hard the leader can accelerate (grade, vehicle type).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .context import IDX, RoadContext, contexts_to_arrays
from .physics import TYPE_NAMES, vehicle_tensors

EVENT_TYPES = ("signal_stop", "curbside_stop", "pothole")


@dataclass
class ScenarioBatch:
    leader_x: torch.Tensor      # [B, T] leader rear-bumper position
    leader_v: torch.Tensor      # [B, T]
    follower_x0: torch.Tensor   # [B] follower front-bumper position
    follower_v0: torch.Tensor   # [B]
    context: torch.Tensor       # [B, F] normalised features (model input)
    raw_context: torch.Tensor   # [B, F] physical units
    mu: torch.Tensor            # [B] tire-road friction
    grade: torch.Tensor         # [B] road slope (fraction)
    vehicle_types: list[str]    # [B] follower vehicle type
    dt: float
    city: list[str]
    follower_x: torch.Tensor | None = None   # [B, T] observed follower
    follower_v: torch.Tensor | None = None
    events: list[dict] = field(default_factory=list)
    traits: torch.Tensor | None = None       # [B, n_traits] driver traits (optional)

    @property
    def B(self) -> int:
        return self.leader_x.shape[0]

    @property
    def T(self) -> int:
        return self.leader_x.shape[1]

    @property
    def veh(self) -> dict[str, torch.Tensor]:
        return vehicle_tensors(self.vehicle_types)

    _TENSORS = ("leader_x", "leader_v", "follower_x0", "follower_v0", "context",
                "raw_context", "mu", "grade", "follower_x", "follower_v", "traits")

    def subset(self, idx) -> "ScenarioBatch":
        idx = torch.as_tensor(idx)
        il = idx.tolist()
        kw = {n: (None if getattr(self, n) is None else getattr(self, n)[idx])
              for n in self._TENSORS}
        return ScenarioBatch(**kw, vehicle_types=[self.vehicle_types[i] for i in il],
                             dt=self.dt, city=[self.city[i] for i in il],
                             events=[self.events[i] for i in il] if self.events else [])

    @staticmethod
    def concat(batches: list["ScenarioBatch"]) -> "ScenarioBatch":
        kw = {n: (None if getattr(batches[0], n) is None
                  else torch.cat([getattr(b, n) for b in batches]))
              for n in ScenarioBatch._TENSORS}
        return ScenarioBatch(**kw, vehicle_types=sum((b.vehicle_types for b in batches), []),
                             dt=batches[0].dt, city=sum((b.city for b in batches), []),
                             events=sum((b.events for b in batches), []))


# ---------------------------------------------------------------------------
def _event_profile(T, dt, t0, v_from, v_to, hold_s, decel, accel):
    """Speed cap: decelerate to v_to, hold, then accelerate back."""
    cap = np.full(T, np.inf)
    n_dec = int(max(v_from - v_to, 0) / decel / dt) + 1
    n_hold = int(hold_s / dt)
    k = t0
    for i in range(n_dec):
        if k < T:
            cap[k] = v_from - decel * dt * (i + 1)
        k += 1
    for _ in range(n_hold):
        if k < T:
            cap[k] = v_to
        k += 1
    v = v_to
    while k < T and v < v_from:
        v += accel * dt
        cap[k] = v
        k += 1
    return np.maximum(cap, v_to)


def context_leader(c: RoadContext, T: int, dt: float, rng: np.random.Generator):
    dur_min = T * dt / 60.0
    v_mean = c.speed_limit_mps * rng.uniform(0.55, 0.95) * (1 - 0.55 * c.congestion_level)
    v_mean = max(v_mean, 2.0)
    t = np.arange(T) * dt
    period = rng.uniform(15, 45)
    amp = rng.uniform(0.1, 0.35) * v_mean
    v = v_mean + amp * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
    v += np.cumsum(rng.normal(0, 0.15, T)) * np.sqrt(dt)

    rates = {  # expected events per minute
        "signal_stop": 1.2 * c.intersection_density,
        "curbside_stop": 1.0 * c.parking_scarcity * (c.speed_limit_mps < 20),
        "pothole": 2.0 * (1 - c.pavement_quality),
    }
    events = {}
    cap = np.full(T, np.inf)
    lead_decel = rng.uniform(1.8, 3.2) * (1 - 0.3 * c.wet_road)
    for ev, rate in rates.items():
        n = rng.poisson(rate * dur_min)
        events[ev] = int(n)
        for _ in range(n):
            t0 = int(rng.integers(0, max(T - 20, 1)))
            if ev == "signal_stop":
                p = _event_profile(T, dt, t0, v_mean, 0.0, rng.uniform(5, 25), lead_decel, 1.8)
            elif ev == "curbside_stop":
                p = _event_profile(T, dt, t0, v_mean, 0.0, rng.uniform(2, 8), lead_decel * 1.3, 1.5)
            else:  # pothole: short, sharp slowdown
                p = _event_profile(T, dt, t0, v_mean, 0.6 * v_mean, rng.uniform(0.5, 1.5), 3.5, 2.0)
            cap = np.minimum(cap, p)
    v = np.clip(np.minimum(v, cap), 0.0, None)
    a_up = 2.2 - 9.81 * max(c.grade, 0.0)        # uphill limits leader acceleration
    for k in range(1, T):
        v[k] = np.clip(v[k], v[k - 1] - 6.0 * dt, v[k - 1] + a_up * dt)
    x = np.concatenate([[0.0], np.cumsum(v[:-1] * dt)])
    return x.astype(np.float32), v.astype(np.float32), events


def sample_vehicle_type(c: RoadContext, rng) -> str:
    h = c.heavy_vehicle_share
    return str(rng.choice(TYPE_NAMES, p=[0.7 * (1 - h), 0.3 * (1 - h), h / 2, h / 2]))


def make_batch(contexts: list[RoadContext], city: str, T: int = 300,
               dt: float = 0.1, seed: int = 0) -> ScenarioBatch:
    rng = np.random.default_rng(seed)
    ctx, raw, mu = contexts_to_arrays(contexts)
    lx, lv, fx0, fv0, types, evs = [], [], [], [], [], []
    for c in contexts:
        x, v, ev = context_leader(c, T, dt, rng)
        gap0 = 2.5 + v[0] * rng.uniform(1.0, 2.0)
        lx.append(x + 60.0); lv.append(v)
        fx0.append(60.0 - gap0); fv0.append(v[0])
        types.append(sample_vehicle_type(c, rng)); evs.append(ev)
    f = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
    return ScenarioBatch(leader_x=f(lx), leader_v=f(lv), follower_x0=f(fx0),
                         follower_v0=f(fv0), context=ctx, raw_context=raw, mu=mu,
                         grade=raw[:, IDX["grade"]].clone(),
                         vehicle_types=types, dt=dt, city=[city] * len(contexts),
                         events=evs)
