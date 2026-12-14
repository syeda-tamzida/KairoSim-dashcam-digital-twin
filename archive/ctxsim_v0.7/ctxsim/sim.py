"""Simulation engine.

 context ──► driver.params()  (v0, T, s0, a, b, tau_r, j_max)
                  │
 perceived state ─┤  delayed by tau_r (continuous, interpolated)
 (with errors)    │  + gap / approach-rate estimation errors (stochastic mode)
                  ▼
           IDM command ──► jerk limit ──► vehicle physics ──► next state

Deterministic mode (default) is used for calibration: it is smooth and fully
differentiable, including with respect to reaction time. Stochastic mode
adds human perception errors and is used to generate realistic traffic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .context import IDX
from .physics import LongitudinalDynamics, LongState
from .scenario import ScenarioBatch


@dataclass
class Rollout:
    x: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    a_cmd: torch.Tensor
    gap: torch.Tensor
    params: dict

    def collided(self) -> torch.Tensor:
        return (self.gap <= 0.0).any(dim=1)

    def min_ttc(self, leader_v: torch.Tensor) -> torch.Tensor:
        closing = self.v - leader_v
        ttc = torch.where(closing > 0.1, self.gap / closing,
                          torch.full_like(self.gap, float("inf")))
        return ttc.min(dim=1).values


class CarFollowingSim:
    def __init__(self, max_reaction_s: float = 2.4, error_corr_time_s: float = 20.0):
        self.dynamics = LongitudinalDynamics()
        self.max_reaction_s = max_reaction_s
        self.corr_time = error_corr_time_s

    def rollout(self, batch: ScenarioBatch, driver, params: dict | None = None,
                stochastic: bool = False, seed: int = 0) -> Rollout:
        B, T, dt = batch.B, batch.T, batch.dt
        p = params if params is not None else driver.params_for(batch)
        veh = batch.veh
        K = int(math.ceil(self.max_reaction_s / dt)) + 2      # history window

        # perception-error processes (Ornstein-Uhlenbeck), scaled by visibility
        if stochastic:
            g = torch.Generator().manual_seed(seed)
            vis = batch.raw_context[:, IDX["visibility"]]
            # novices / impaired drivers can carry a larger perception error
            pscale = p.get("perc_scale", torch.ones(B)) if isinstance(p, dict) else torch.ones(B)
            v_s = (0.04 + 0.10 * (1 - vis)) * pscale     # relative gap-estimation error
            r_c = (0.008 + 0.02 * (1 - vis)) * pscale    # approach-rate error per metre
            decay = math.exp(-dt / self.corr_time)
            kick = math.sqrt(1 - decay ** 2)
            w1 = torch.randn(B, generator=g)
            w2 = torch.randn(B, generator=g)

        state = LongState(x=batch.follower_x0.clone(), v=batch.follower_v0.clone(),
                          a=torch.zeros(B))
        hist_gap, hist_v = [], []
        xs, vs, accs, cmds, gaps = [], [], [], [], []
        a_prev_cmd = torch.zeros(B)
        delay = p["tau_r"] / dt                                 # [B] in steps
        ar = torch.arange(B)

        for t in range(T):
            gap_now = batch.leader_x[:, t] - state.x
            xs.append(state.x); vs.append(state.v); accs.append(state.a); gaps.append(gap_now)
            hist_gap.append(gap_now); hist_v.append(state.v)
            if len(hist_gap) > K:
                hist_gap.pop(0); hist_v.pop(0)

            # --- perception with continuous reaction delay -----------------
            n = len(hist_gap)
            Hg, Hv = torch.stack(hist_gap, 1), torch.stack(hist_v, 1)  # [B, n]
            pos = torch.clamp((n - 1) - delay, min=0.0)
            i0 = pos.detach().floor().long().clamp(max=n - 1)
            i1 = (i0 + 1).clamp(max=n - 1)
            w = pos - i0.float()
            gap_seen = (1 - w) * Hg[ar, i0] + w * Hg[ar, i1]
            v_seen = (1 - w) * Hv[ar, i0] + w * Hv[ar, i1]
            tl = torch.clamp(t - delay, min=0.0)
            l0 = tl.detach().floor().long().clamp(max=T - 1)
            l1 = (l0 + 1).clamp(max=T - 1)
            wl = tl - l0.float()
            lv_seen = (1 - wl) * batch.leader_v[ar, l0] + wl * batch.leader_v[ar, l1]
            dv_seen = v_seen - lv_seen

            if stochastic:
                w1 = decay * w1 + kick * torch.randn(B, generator=g)
                w2 = decay * w2 + kick * torch.randn(B, generator=g)
                dv_seen = dv_seen - gap_seen * r_c * w2
                gap_seen = gap_seen * torch.exp(v_s * w1)

            # --- decision + comfort jerk limit -----------------------------
            a_des = driver(v_seen, gap_seen, dv_seen, p)
            # emergency braking overrides comfort limits
            urgent = torch.sigmoid((-a_des - 3.0) * 3.0)
            j = p["j_max"] * (1 - urgent) + 40.0 * urgent
            step = j * dt
            a_cmd = a_prev_cmd + step * torch.tanh((a_des - a_prev_cmd) / step)
            a_prev_cmd = a_cmd
            cmds.append(a_cmd)

            if t < T - 1:
                state = self.dynamics.step(state, a_cmd, veh, batch.mu, batch.grade, dt)

        st = lambda l: torch.stack(l, dim=1)
        return Rollout(x=st(xs), v=st(vs), a=st(accs), a_cmd=st(cmds), gap=st(gaps), params=p)
