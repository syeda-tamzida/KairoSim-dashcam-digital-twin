"""Synthetic test scenes with known ground truth, rendered to overhead video.

`drunk_rear_end()` builds: a leader that brakes hard for an obstacle, an impaired
follower (short headway, slow reaction, a lapse at the worst moment, extra weaving)
who rear-ends it, a sober car behind, and normal traffic in the next lane.
Use it to test that the pipeline recovers the event and the driver state.
"""
from __future__ import annotations

import numpy as np

from .video import render_topdown_video


def _lane_follow(lead_x, lead_v, x0, v0, tau, T, rng, lapse=None, dt=0.05, s0=2.0, a=1.5, b=2.0,
                 v_des=25.0, mu=0.8, lead_len=4.5):
    n = len(lead_x); x = np.zeros(n); v = np.zeros(n); x[0], v[0] = x0, v0
    d = max(1, int(tau / dt)); acc = 0.0; held = 0.0; crashed_at = None
    for k in range(1, n):
        kd = max(k - 1 - d, 0)
        gap = lead_x[kd] - lead_len - x[kd]; dv = v[kd] - lead_v[kd]
        s_star = s0 + max(0, v[k - 1] * T + v[k - 1] * dv / (2 * np.sqrt(a * b)))
        des = a * (1 - (v[k - 1] / v_des) ** 4 - (s_star / max(gap, .1)) ** 2) + rng.normal(0, .1)
        des = max(des, -mu * 9.81)
        held = held if (lapse is not None and lapse[0] <= k * dt < lapse[1]) else des
        acc += (held - acc) * min(1, dt / .3)
        v[k] = max(v[k - 1] + acc * dt, 0); x[k] = x[k - 1] + v[k] * dt
        if crashed_at is None and lead_x[k] - lead_len - x[k] <= 0:
            crashed_at = k
        if crashed_at is not None:
            x[k] = min(x[k], lead_x[k] - lead_len); v[k] = min(v[k], lead_v[k])
    return x, v, crashed_at


def drunk_rear_end(seed=0, dt=0.05, duration=11.0, brake_t=4.0, lead_decel=6.5, follower_tau=1.3,
                   follower_T=0.7, lapse=(3.9, 5.4), drunk_weave=0.32, sober_weave=0.2):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, dt); n = len(t)
    # leader: 17 m/s, brakes hard at brake_t (obstacle), the crash pushes it a little
    lv = np.full(n, 17.0)
    for k in range(1, n):
        if t[k] >= brake_t:
            lv[k] = max(lv[k - 1] - lead_decel * dt, 0)
    lx = 45 + np.cumsum(lv) * dt
    fx, fv, ck = _lane_follow(lx, lv, 45 - 4.5 - 17 * follower_T - 2, 17.0, follower_tau, follower_T, rng,
                              lapse=lapse, dt=dt)
    if ck is not None:            # inelastic-ish: both share momentum then stop
        vc = (fv[ck - 1] + lv[ck - 1]) / 2
        for k in range(ck, n):
            vc = max(vc - 7 * dt, 0); lv[k] = fv[k] = vc
            lx[k] = lx[k - 1] + vc * dt; fx[k] = lx[k] - 4.5
    bx, bv, _ = _lane_follow(fx, fv, fx[0] - 4.5 - 17 * 2.0 - 2, 17.0, 0.9, 1.8, rng, dt=dt)
    xs = [lx, fx, bx]; lens = [4.5, 4.5, 4.8]
    weave = [sober_weave, drunk_weave, sober_weave]
    # next lane: free-flowing cars
    base = rng.uniform(-40, 0)
    for j in range(4):                                   # spaced so they never overlap
        x0 = base + 50 * j
        vv = 20 + rng.uniform(-0.5, 0.5)
        xs.append(x0 + vv * t); lens.append(rng.choice([4.5, 4.8, 9.0]))
        weave.append(sober_weave)
    X = np.stack(xs, 1)
    Y = np.zeros_like(X)
    for j in range(X.shape[1]):
        lane_c = 1.8 if j < 3 else 5.4
        ou = np.zeros(n); sd = weave[j]; th = 1 / 3.0
        for k in range(1, n):
            ou[k] = ou[k - 1] - th * ou[k - 1] * dt + sd * np.sqrt(2 * th * dt) * rng.standard_normal()
        Y[:, j] = lane_c + ou
    vis = (X > 2) & (X < 218)
    Xv = np.where(vis, X, np.nan)
    truth = dict(t=t, x=X, y=Y, lengths=np.array(lens), crash_step=ck, crash_t=None if ck is None else t[ck],
                 roles={"leader": 0, "impaired_follower": 1, "sober_behind": 2})
    return t, Xv, Y, truth


def make_video(path, seed=0, fps=20, m_per_px=0.1, lead_in_s=2.0, **kw):
    t, X, Y, truth = drunk_rear_end(seed=seed, dt=1 / fps, **kw)
    pad = int(lead_in_s * fps)                         # empty road so the background model settles
    Xp = np.r_[np.full((pad, X.shape[1]), np.nan), X]
    Yp = np.r_[np.zeros((pad, X.shape[1])), Y]
    cal = render_topdown_video(path, Xp, Yp, truth["lengths"], fps=fps, m_per_px=m_per_px)
    truth["time_offset"] = lead_in_s
    return cal, truth
