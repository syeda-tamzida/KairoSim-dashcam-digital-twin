"""Signalized arterial corridor: many vehicles, traffic signals, queues.

Unlike CarFollowingSim (which replays one recorded leader), this simulates a
whole single-lane corridor: vehicles arrive at random, follow each other,
stop at red lights, queue and discharge. It reuses ctxsim's vehicle physics,
driver parameter models (road context + demographics) and the human-driver
perception model (reaction delay, anticipation, brake-light response,
perception errors).

Its output looks like what a connected-vehicle data provider would see if
every vehicle reported; ctxsim.probe then samples a few percent of them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch

from .context import IDX, RoadContext, contexts_to_arrays
from .demographics import AreaDemographics, profiles_to_tensor, sample_profiles
from .driver import idm_accel
from .physics import LongState, LongitudinalDynamics, TYPE_NAMES, vehicle_tensors


@dataclass
class Signal:
    pos: float          # stop-line position along the corridor, m
    cycle: float = 90.0
    green: float = 45.0
    offset: float = 0.0
    yellow: float = 3.5

    def phase(self, t: float) -> str:
        u = (t - self.offset) % self.cycle
        return "G" if u < self.green else "Y" if u < self.green + self.yellow else "R"


@dataclass
class CorridorResult:
    t: np.ndarray            # [n_rec] record times, s
    x: np.ndarray            # [n_rec, n_veh] position (nan when not on the corridor)
    v: np.ndarray            # [n_rec, n_veh] speed
    entry_t: np.ndarray      # [n_veh]
    completed: np.ndarray    # [n_veh] bool, drove the whole corridor
    length: float
    signals: list[Signal]
    traits: torch.Tensor | None = None
    vehicle_types: list[str] = field(default_factory=list)


class SignalizedCorridor:
    def __init__(self, length: float, signals: list[Signal], context: RoadContext,
                 area: AreaDemographics | None = None, demand_vph: float = 700.0):
        self.length, self.signals, self.context, self.area = length, signals, context, area
        self.demand = demand_vph
        self.dyn = LongitudinalDynamics()

    def run(self, driver, duration_s: float = 1800.0, dt: float = 0.1, seed: int = 0,
            stochastic: bool = True, record_every_s: float = 1.0) -> CorridorResult:
        rng = np.random.default_rng(seed)
        g = torch.Generator().manual_seed(seed)
        # arrivals (Poisson), vehicle types and drivers -------------------------
        n_arr = rng.poisson(self.demand * duration_s / 3600)
        arr_t = np.sort(rng.uniform(0, duration_s, n_arr))
        N = len(arr_t)
        c = self.context
        heavy = c.heavy_vehicle_share
        types = [str(rng.choice(TYPE_NAMES, p=[0.7 * (1 - heavy), 0.3 * (1 - heavy), heavy / 2, heavy / 2]))
                 for _ in range(N)]
        veh = vehicle_tensors(types)
        ctx, raw, mu = contexts_to_arrays([c] * N)
        traits = None
        if self.area is not None:
            traits = profiles_to_tensor(sample_profiles(self.area, N, rng))
        with torch.no_grad():
            p = driver.params_for(SimpleNamespace(context=ctx, traits=traits))
            if stochastic and hasattr(driver, "sample_params") and traits is None:
                p = driver.sample_params(ctx, generator=g)
        grade = raw[:, IDX["grade"]]
        vis = float(raw[0, IDX["visibility"]])

        # state --------------------------------------------------------------
        steps = int(duration_s / dt)
        rec_k = max(1, int(round(record_every_s / dt)))
        H = int(math.ceil(2.4 / dt)) + 3
        x = torch.zeros(N); v = torch.zeros(N); a = torch.zeros(N); acmd = torch.zeros(N)
        active = torch.zeros(N, dtype=torch.bool); done = torch.zeros(N, dtype=torch.bool)
        hist_gap = torch.full((H, N), 1e4); hist_lv = torch.zeros((H, N))
        w1 = torch.randn(N, generator=g); w2 = torch.randn(N, generator=g)
        decay, kick = math.exp(-dt / 20.0), math.sqrt(1 - math.exp(-2 * dt / 20.0))
        vs = (0.04 + 0.10 * (1 - vis)) if stochastic else 0.0
        rc = (0.008 + 0.02 * (1 - vis)) if stochastic else 0.0
        delay = (p["tau_r"] / dt).clamp(max=H - 2)
        jmax = p["j_max"]
        entry_t = np.full(N, np.nan)
        rec_t, rec_x, rec_v = [], [], []
        next_in = 0
        L_veh = veh["length"]
        sig_pos = torch.tensor([s.pos for s in self.signals])

        for k in range(steps):
            t = k * dt
            # entry: next arrival enters when there is room at the start
            while next_in < N and arr_t[next_in] <= t:
                prev = next_in - 1
                room = True
                v_in = 13.0
                if prev >= 0 and active[prev]:
                    gap0 = float(x[prev] - L_veh[prev])
                    room = gap0 > 2.0 + 1.2 * min(v_in, float(v[prev]))
                    v_in = min(v_in, float(v[prev]))
                if not room:
                    break
                x[next_in], v[next_in], active[next_in] = 0.0, v_in, True
                hist_gap[:, next_in] = 1e4
                entry_t[next_in] = t
                next_in += 1
            if not bool(active.any()) and next_in >= N:
                break
            idx = torch.nonzero(active).squeeze(1)
            if idx.numel():
                # leader = the vehicle that entered just before (single lane, FIFO)
                lead_gap = torch.full((N,), 1e4); lead_v = v.clone()
                ordered = idx.sort().values
                if ordered.numel() > 1:
                    f, l = ordered[1:], ordered[:-1]
                    lead_gap[f] = x[l] - L_veh[l] - x[f]
                    lead_v[f] = v[l]
                # signals: red (or a yellow you can stop for) acts as a stopped obstacle
                d_sig = sig_pos[None, :] - x[:, None]            # [N, S]
                phases = [s.phase(t) for s in self.signals]
                stop_mask = torch.tensor([ph == "R" for ph in phases])[None, :].expand_as(d_sig).clone()
                yel = torch.tensor([ph == "Y" for ph in phases])[None, :]
                can_stop = (v[:, None] ** 2 / (2 * 3.0)) < (d_sig - 1.0)
                stop_mask |= yel & can_stop
                d_sig = torch.where((d_sig > 0.5) & stop_mask, d_sig, torch.full_like(d_sig, 1e4))
                sig_gap = d_sig.min(dim=1).values
                use_sig = sig_gap < lead_gap
                eff_gap = torch.where(use_sig, sig_gap, lead_gap)
                eff_lv = torch.where(use_sig, torch.zeros_like(v), lead_v)
                hist_gap = torch.roll(hist_gap, -1, 0); hist_lv = torch.roll(hist_lv, -1, 0)
                hist_gap[-1], hist_lv[-1] = eff_gap, eff_lv
                # perceive with continuous reaction delay
                pos = (H - 1) - delay
                i0 = pos.floor().long(); w = pos - i0.float()
                ar = torch.arange(N)
                gS = (1 - w) * hist_gap[i0, ar] + w * hist_gap[(i0 + 1).clamp(max=H - 1), ar]
                lvS = (1 - w) * hist_lv[i0, ar] + w * hist_lv[(i0 + 1).clamp(max=H - 1), ar]
                if stochastic:
                    w1 = decay * w1 + kick * torch.randn(N, generator=g)
                    w2 = decay * w2 + kick * torch.randn(N, generator=g)
                dv = v - lvS - gS.clamp(max=200) * rc * w2
                gS = (gS * torch.exp(vs * w1) - p["tau_r"] * (v - lvS).clamp(min=0) * 0.5).clamp(min=0.1)
                a_des = idm_accel(v, gS, dv, p)
                # brake lights / stop line seen quickly (~0.35 s)
                qb = (H - 1) - min(int(0.35 / dt), H - 2)
                close = v - hist_lv[qb]
                room_b = (hist_gap[qb] - close.clamp(min=0) * 0.35 - 1.0).clamp(min=0.3)
                need = close.clamp(min=0) ** 2 / (2 * room_b)
                emerg = need > 0.7 * p["b"]
                a_des = torch.where(emerg, torch.minimum(a_des, -torch.minimum(veh["max_brake"], need * 1.25)), a_des)
                # comfort jerk limit, no wind-up
                jm = torch.where(a_des < -3, torch.full_like(jmax, 40.0), jmax)
                acmd = acmd + torch.clamp(a_des - acmd, -jm * dt, jm * dt)
                acmd = torch.maximum(torch.minimum(acmd, veh["max_traction"]), -veh["max_brake"])
                st = self.dyn.step(LongState(x=x, v=v, a=a), acmd, veh, mu, grade, dt)
                m = active
                x = torch.where(m, st.x, x); v = torch.where(m, st.v, v); a = torch.where(m, st.a, a)
                out = active & (x > self.length + 30)
                done |= out; active &= ~out
            if k % rec_k == 0:
                rec_t.append(t)
                rec_x.append(torch.where(active, x, torch.full_like(x, float("nan"))).numpy().copy())
                rec_v.append(torch.where(active, v, torch.full_like(v, float("nan"))).numpy().copy())

        return CorridorResult(t=np.array(rec_t), x=np.stack(rec_x), v=np.stack(rec_v),
                              entry_t=entry_t, completed=done.numpy(), length=self.length,
                              signals=self.signals, traits=traits, vehicle_types=types)
