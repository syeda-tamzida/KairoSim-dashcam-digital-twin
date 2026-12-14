"""Trajectories -> critical events -> scenario specs.

A scenario is a leader/follower pair in the same lane around a critical moment,
with everything the counterfactual engine needs to replay it:
the leader's observed speed profile, the follower's observed path, and features
of the follower's driving before the event (weaving, speed variability, headway)
that hint at the follower's state.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

EVENT_TYPES = ("crash", "near_miss", "hard_brake", "cut_in")


@dataclass
class Scenario:
    event_type: str
    t_event: float
    leader_id: int
    follower_id: int
    t: np.ndarray                    # common time grid [s]
    leader_x: np.ndarray
    leader_v: np.ndarray
    follower_x: np.ndarray
    follower_v: np.ndarray
    follower_y: np.ndarray
    leader_len: float = 4.5
    min_gap: float = float("nan")
    min_ttc: float = float("nan")
    impact_speed: float = 0.0        # closing speed at contact [m/s], 0 if no contact
    features: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)

    def signature(self) -> np.ndarray:
        """Fixed-length vector used to find similar past events in memory."""
        f = self.features
        return np.array([
            f["v_follower0"], f["v_leader0"], f["gap0"], f["headway0"],
            f["leader_peak_decel"], f["follower_speed_sd"], f["follower_weave_sd"] * 10,
            self.context.get("mu", 0.8) * 10, self.context.get("visibility", 1.0) * 10,
            float(self.context.get("night", 0)) * 5,
        ], float)

    def to_json(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = np.round(v, 3).tolist()
        return d


def _interp(tr, tg):
    ok = (tg >= tr["t"][0]) & (tg <= tr["t"][-1])
    out = {k: np.full(len(tg), np.nan) for k in ("x", "y", "v", "a")}
    tr = dict(tr); tr.setdefault("a", np.gradient(tr["v"], tr["t"]))
    for k in out:
        out[k][ok] = np.interp(tg[ok], tr["t"], tr[k])
    return out


def find_events(tracks: list[dict], lane_width: float = 3.6, dt: float = 0.1,
                hard_brake: float = -4.0, near_miss_ttc: float = 1.5,
                contact_gap: float = 1.5, context: dict | None = None,
                pre_s: float = 8.0, post_s: float = 3.0) -> list[Scenario]:
    """Scan every same-lane leader/follower pair and return critical events, worst first.

    Crashes are found first. Detectors merge or lose vehicles in contact, so the
    tracks of crashed vehicles are cut 0.3 s after contact before looking for
    other events; that stops wreck debris from creating false events.
    """
    context = dict(context or {})
    if not tracks:
        return []
    t0 = min(tr["t"][0] for tr in tracks); t1 = max(tr["t"][-1] for tr in tracks)
    tg = np.arange(t0, t1 + 1e-9, dt)
    S = {tr["id"]: _interp(tr, tg) for tr in tracks}
    L = {tr["id"]: tr["length_m"] for tr in tracks}
    found, done = [], set()
    args = (S, L, tg, dt, lane_width, hard_brake, near_miss_ttc, contact_gap, context, pre_s, post_s)
    while True:                                   # crashes one at a time, earliest first
        crashes = [z for z in _scan(*args, done) if z[1].event_type == "crash"]
        if not crashes:
            break
        score, sc = min(crashes, key=lambda z: z[1].t_event)
        found.append((score, sc)); done.add(sc.follower_id)
        cut = tg > sc.t_event + 0.3
        for vid in (sc.leader_id, sc.follower_id):
            for k in S[vid]:
                S[vid][k][cut] = np.nan
    for score, sc in _scan(*args, done):
        found.append((score, sc))
    found.sort(key=lambda z: (-z[0], z[1].min_gap))
    return [s for _, s in found]


def _impact_speed(a, b, k0, dt, back_s=0.5):
    """Closing speed at contact, extrapolated from 0.5-1.0 s before it (tracks merge at contact)."""
    k1 = max(0, k0 - int(back_s / dt)); k2 = max(0, k0 - int(2 * back_s / dt))
    vl1, vl2, vf1, vf2 = b["v"][k1], b["v"][k2], a["v"][k1], a["v"][k2]
    if not np.all(np.isfinite([vl1, vl2, vf1, vf2])):
        return 0.0
    span = max((k1 - k2) * dt, dt)
    vl0 = max(0.0, vl1 - max(0.0, (vl2 - vl1) / span) * back_s)
    vf0 = max(0.0, vf1 - max(0.0, (vf2 - vf1) / span) * back_s)   # the follower may be braking too
    return float(max(0.0, vf0 - vl0))


def _scan(S, L, tg, dt, lane_width, hard_brake, near_miss_ttc, contact_gap, context, pre_s, post_s, skip):
    out = []
    ids = list(S)
    for i in ids:            # i = follower
        if i in skip:
            continue
        best = None
        for j in ids:        # j = leader candidate
            if i == j:
                continue
            a, b = S[i], S[j]
            both = np.isfinite(a["x"]) & np.isfinite(b["x"])
            same = both & (np.abs(a["y"] - b["y"]) < lane_width / 2) & (b["x"] > a["x"] - 1.0)
            for m in ids:                       # someone in between: not a leader/follower pair
                if m in (i, j):
                    continue
                c = S[m]
                between = (np.isfinite(c["x"]) & (np.abs(c["y"] - a["y"]) < lane_width / 2)
                           & (c["x"] > a["x"]) & (c["x"] < b["x"]))
                same &= ~between
            if same.sum() < int(2.0 / dt):
                continue
            gap = np.where(same, b["x"] - L[j] - a["x"], np.nan)       # x = front bumper
            close = np.where(same, a["v"] - b["v"], np.nan)
            ttc = np.where(close > 0.3, gap / np.maximum(close, 1e-3), np.inf)
            ttc[~same] = np.inf
            acc = np.where(same, np.nan_to_num(a["a"]), 0.0)
            contact = np.where(same & (gap <= contact_gap))[0]
            score, etype, tk = 0.0, None, None
            if len(contact):
                k0 = contact[0]
                if _impact_speed(a, b, k0, dt) > 3.0:      # slow bumps are not separable from tracking error
                    etype, tk, score = "crash", k0, 3.0
            if etype is None and np.min(ttc) < near_miss_ttc:
                tk = int(np.argmin(ttc)); etype, score = "near_miss", 2.0 + 1 / max(ttc[tk], .1) / 10
            elif etype is None and acc.min() < hard_brake:
                tk = int(np.argmin(acc)); etype, score = "hard_brake", 1.0
            first = int(np.argmax(same))
            if etype is None and first > 0 and np.isfinite(b["y"][first - 1]) and gap[first] < 15:
                etype, tk, score = "cut_in", first, 1.5
            if etype and (best is None or score > best[0]):
                best = (score, etype, tk, j, ttc, close)
        if best is None:
            continue
        score, etype, tk, j, ttc, close = best
        lo = max(0, tk - int(pre_s / dt)); hi = min(len(tg), tk + int(post_s / dt))
        a, b = S[i], S[j]
        sl = slice(lo, hi)
        ok = np.isfinite(a["x"][sl]) & np.isfinite(b["x"][sl])
        t = tg[sl][ok]
        if len(t) < 10:
            continue
        lx, lv = b["x"][sl][ok], b["v"][sl][ok]
        fx, fv, fy = a["x"][sl][ok], a["v"][sl][ok], a["y"][sl][ok]
        g = lx - L[j] - fx
        pre = t < tg[tk] - (1.0 if etype == "crash" else 0.3)   # contact merges blobs: stay clear of it
        pre = pre if pre.sum() >= 5 else np.ones(len(t), bool)
        la = b["a"][sl][ok][pre]
        feats = dict(
            v_follower0=float(fv[0]), v_leader0=float(lv[0]), gap0=float(g[0]),
            headway0=float(g[0] / max(fv[0], 0.5)),
            # robust peak (track ends give spikes); no car brakes much harder than 1.2 g
            leader_peak_decel=float(min(12.0, max(0.0, -np.nanpercentile(la, 3)))),
            follower_speed_sd=float(np.std(fv[pre])),
            follower_weave_sd=float(np.std(fy[pre])),     # lane-position SD before the event (SDLP)
        )
        if etype == "crash":       # keep only the approach: blobs merge in the last ~0.5 s before contact
            keep = t <= tg[tk] - 0.5 + 1e-9
        else:                      # close vehicles merge into one blob: drop everything after the first close approach
            close_k = np.where(g < contact_gap + 1.0)[0]
            keep = np.arange(len(t)) < (close_k[0] - int(0.3 / dt) if len(close_k) else len(t))
        if keep.sum() < 10:
            continue
        t, lx, lv, fx, fv, fy, g = (z[keep] for z in (t, lx, lv, fx, fv, fy, g))
        sc = Scenario(etype, float(tg[tk]), j, i, t - t[0], lx, lv, fx, fv, fy, leader_len=L[j],
                      min_gap=float(max(np.nanmin(g), 0.0)) if etype != "crash" else 0.0,
                      min_ttc=float(np.min(ttc[sl][ok])),
                      impact_speed=_impact_speed(a, b, tk, dt) if etype == "crash" else 0.0,
                      features=feats, context=dict(context))
        out.append((score, sc))
    return out


def weave_baseline(tracks: list[dict], min_s: float = 3.0) -> float:
    """Median lane-position SD of all tracks in this video: the sober-plus-tracking-noise reference."""
    v = [float(np.std(tr["y"])) for tr in tracks if tr["t"][-1] - tr["t"][0] >= min_s]
    return float(np.median(v)) if v else 0.2
