"""Counterfactual engine: replay an observed event under many possible hidden conditions.

Chain in one lane:   [leader (observed)] <- [human follower (re-simulated)] <- [CAV (inserted)]

Two questions per event:
  1. Who was the follower?  Posterior over driver states (sober, alcohol, phone,
     texting, drowsy) from how well each state's simulations reproduce the observed
     follower trajectory and weaving.  The prior is explicit and replaceable.
  2. What should a CAV do?  For every driver state, thousands of futures (driver
     traits, lapses, friction, harder leader braking), then each CAV action is run
     on the *same* futures (common random numbers) so actions are compared fairly.
     Also: "cav_in_seat" asks what happens if the follower had been a CAV.

Probabilities come only from these simulations, never from a language model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .events import Scenario
from .impairment import STATES, DriverState, default_prior, sample_lapses

G = 9.81
CAV_ACTIONS = ("acc", "cacc_v2x", "defensive", "lane_change")


@dataclass
class FutureSpec:
    n: int = 1000
    horizon_extra_s: float = 3.0
    dt: float = 0.1
    mu_range: tuple = (-0.35, 0.05)     # actual friction = context mu + U(low, high): "wetter than it looked"
    leader_harder: float = 0.25         # leader decel scaled by U[1, 1+this] in what-if futures
    cav_headway_behind: tuple = (0.5, 1.8)  # initial CAV time gap [s], sampled: it may have just merged in
    p_adjacent_free: float = 0.6        # chance the next lane has room for an evasive change
    seed: int = 0


# ---------------------------------------------------------------------------- humans
def _human_params(state: DriverState, n, rng):
    tau = np.clip(rng.normal(0.9, 0.2, n), 0.5, 1.6) * state.rt_mult + state.rt_add   # assumed base RT
    T = np.clip(rng.lognormal(np.log(1.4), 0.25, n), 0.6, 3.0) * state.headway_mult
    return dict(tau=tau, T=T, s0=np.clip(rng.normal(2.0, 0.4, n), 1.0, 3.0),
                a=np.clip(rng.normal(1.5, 0.3, n), 0.8, 2.5), b=np.clip(rng.normal(2.0, 0.4, n), 1.2, 3.5))


def _idm(v, dv, gap, v0, T, s0, a, b):
    s_star = s0 + np.maximum(0.0, v * T + v * dv / (2 * np.sqrt(a * b)))
    return a * (1 - (v / np.maximum(v0, 1)) ** 4 - (s_star / np.maximum(gap, 0.1)) ** 2)


def extend_leader(sc: Scenario, steps: int, dt: float) -> np.ndarray:
    """Leader speed beyond the end of the clip: keeps its last-second deceleration until it stops."""
    lv = np.asarray(sc.leader_v, float)
    k = max(2, int(1.0 / dt))
    decel = max(0.0, (lv[-min(k, len(lv))] - lv[-1]) / ((min(k, len(lv)) - 1) * dt)) if len(lv) > 2 else 0.0
    extra = steps - len(lv)
    if extra <= 0:
        return lv[:steps]
    tail = np.maximum(lv[-1] - decel * dt * np.arange(1, extra + 1), 0.0)
    return np.r_[lv, tail]


def simulate_pair(sc: Scenario, state: DriverState, n: int, rng, dt=0.1, extra_s=3.0,
                  mu=None, leader_scale=None, record=False, lapses=None, params=None):
    """Re-simulate the follower behind the observed leader. Returns dict of arrays."""
    T_obs = len(sc.t)
    steps = T_obs + int(extra_s / dt)
    lv_obs = extend_leader(sc, steps, dt)
    la_obs = np.gradient(lv_obs, dt)
    if leader_scale is None:
        leader_scale = np.ones(n)
    mu = np.full(n, sc.context.get("mu", 0.8)) if mu is None else mu
    p = _human_params(state, n, rng) if params is None else params
    v0 = np.maximum(sc.follower_v.max(), sc.context.get("speed_limit", 25.0)) * rng.uniform(0.95, 1.15, n)
    lapses = sample_lapses(state, n, steps, dt, rng) if lapses is None else lapses
    dsteps = np.maximum(1, np.round(p["tau"] / dt).astype(int))
    xl = np.full(n, sc.leader_x[0]); vl = np.full(n, sc.leader_v[0])
    xf = np.full(n, sc.follower_x[0]); vf = np.full(n, sc.follower_v[0]); af = np.zeros(n)
    a_cmd_held = np.zeros(n)
    hist_gap = np.zeros((steps, n)); hist_dv = np.zeros((steps, n))
    noise = np.zeros(n); nstd = 0.15 + state.speed_noise
    crashed = np.zeros(n, bool); impact = np.zeros(n); t_crash = np.full(n, np.nan)
    min_gap = np.full(n, np.inf); min_ttc = np.full(n, np.inf)
    rec = {k: np.zeros((steps, n)) for k in ("xl", "vl", "xf", "vf", "af")} if record else None
    idx = np.arange(n)
    for k in range(steps):
        # leader: observed accel scaled (only braking is scaled), limited by friction
        al = la_obs[k] * np.where(la_obs[k] < 0, leader_scale, 1.0)
        al = np.maximum(al, -mu * G)
        al = np.where(crashed, -7.0, al)
        vl = np.maximum(vl + al * dt, 0.0); xl = xl + vl * dt
        gap = xl - sc.leader_len - xf
        hist_gap[k] = gap; hist_dv[k] = vf - vl
        kd = np.maximum(k - dsteps, 0)
        g_d, dv_d = hist_gap[kd, idx], hist_dv[kd, idx]
        g_est = g_d - dv_d * np.minimum(p["tau"], 1.0)          # anticipate across the delay
        a_des = _idm(vf, dv_d, g_est, v0, p["T"], p["s0"], p["a"], p["b"])
        noise += -noise * dt / 2.0 + nstd * np.sqrt(dt) * rng.standard_normal(n)
        a_des = a_des + noise
        a_des = np.maximum(a_des, -mu * G * state.brake_mult)
        lap = lapses[:, k]
        a_cmd_held = np.where(lap, a_cmd_held, a_des)          # lapse: keep the old pedal input
        af = af + (a_cmd_held - af) * min(1.0, dt / 0.3)       # actuator / foot lag
        af = np.where(crashed, -7.0, af)
        vf = np.maximum(vf + af * dt, 0.0); xf = xf + vf * dt
        gap = xl - sc.leader_len - xf
        new = (gap <= 0) & ~crashed
        if new.any():
            impact[new] = (vf - vl)[new]
            t_crash[new] = k * dt
            vc = (vf + vl) / 2
            vf = np.where(new, vc, vf); vl = np.where(new, vc, vl)
            xf = np.where(new, xl - sc.leader_len, xf)
            crashed |= new
        ok = ~crashed
        min_gap = np.where(ok, np.minimum(min_gap, gap), np.minimum(min_gap, 0))
        close = vf - vl
        ttc = np.where(close > 0.1, gap / np.maximum(close, 1e-3), np.inf)
        min_ttc = np.where(ok, np.minimum(min_ttc, ttc), 0)
        if record:
            for key, val in (("xl", xl), ("vl", vl), ("xf", xf), ("vf", vf), ("af", af)):
                rec[key][k] = val
    out = dict(crashed=crashed, impact=impact, t_crash=t_crash, min_gap=min_gap, min_ttc=min_ttc,
               params=p, lapse_any=lapses.any(1))
    if record:
        out["rec"] = rec
    return out


# ---------------------------------------------------------------------------- driver-state posterior
def infer_driver_state(sc: Scenario, prior: dict | None = None, n: int = 1000, seed: int = 0,
                       sigma_x: float = 2.5, sigma_v: float = 1.0, weave_log_sigma: float = 0.35,
                       corr_s: float = 0.5) -> dict:
    """Posterior over driver states for the observed follower.

    Likelihood = Monte Carlo average over simulated drivers of a tempered Gaussian
    match to the observed path (corr_s accounts for autocorrelated residuals),
    times a weaving term against this video's baseline weaving.
    """
    prior = prior or default_prior(sc.context)
    T = len(sc.t); dt = float(np.median(np.diff(sc.t)))
    base_weave = sc.context.get("weave_baseline", 0.2)
    logpost, detail = {}, {}
    for name, w in prior.items():
        st = STATES[name]
        rng = np.random.default_rng(seed)
        r = simulate_pair(sc, st, n, rng, dt=dt, extra_s=1.0 if sc.event_type == "crash" else 0.0, record=True)
        xf, vf = r["rec"]["xf"][:T], r["rec"]["vf"][:T]
        ll = (-0.5 * ((xf - sc.follower_x[:, None]) / sigma_x) ** 2
              - 0.5 * ((vf - sc.follower_v[:, None]) / sigma_v) ** 2).sum(0) * (dt / corr_s)
        if sc.event_type == "crash":                    # simulated driver must also crash
            ll = ll + np.where(r["crashed"], 0.0, -8.0)
        m = ll.max()
        log_ml = m + np.log(np.mean(np.exp(ll - m)))
        wexp = base_weave + st.weave_sd
        wobs = max(sc.features.get("follower_weave_sd", base_weave), 1e-3)
        lw = -0.5 * (np.log(wobs / wexp) / weave_log_sigma) ** 2
        logpost[name] = np.log(max(w, 1e-12)) + log_ml + lw
        detail[name] = dict(log_lik=float(log_ml), log_weave=float(lw), sim_crash=float(r["crashed"].mean()))
    mx = max(logpost.values())
    z = {k: np.exp(v - mx) for k, v in logpost.items()}
    s = sum(z.values())
    return dict(posterior={k: float(v / s) for k, v in z.items()}, prior=prior, detail=detail)


# ---------------------------------------------------------------------------- CAV behind the follower
def _cav_follow(xf_rec, vf_rec, af_rec, crashed_front, t_front, action, sc, spec, rng, mu):
    steps, n = xf_rec.shape
    dt = spec.dt
    h = {"acc": 1.4, "cacc_v2x": 0.8, "defensive": 2.2, "lane_change": 1.4}[action]
    if action == "defensive" and (sc.features.get("follower_weave_sd", 0) > 1.25 * sc.context.get("weave_baseline", 0.2)
                                  or sc.features.get("headway0", 2) < 0.9):
        h = 3.0                                       # predecessor looks impaired or tailgating: back off more
    s0 = 3.0
    mu_plan = sc.context.get("mu", 0.8) * (0.7 if action == "defensive" else 1.0)   # what the CAV believes
    v = vf_rec[0].copy()
    gap0 = 2.0 + np.random.default_rng(spec.seed + 3).uniform(*spec.cav_headway_behind, n) * v
    x = xf_rec[0] - 4.5 - gap0
    a = np.zeros(n)
    delay = 1                                         # 0.1 s sensor delay
    v2x_delay = 2
    left = np.zeros(n, bool); lc_t = np.full(n, -1.0)
    lc_ok = rng.random(n) < spec.p_adjacent_free
    crashed = np.zeros(n, bool); impact = np.zeros(n); min_ttc = np.full(n, np.inf)
    hw_sum = np.zeros(n); hw_n = np.zeros(n)
    for k in range(steps):
        kd = max(k - delay, 0)
        gap_d = xf_rec[kd] - 4.5 - x
        vp = vf_rec[kd]
        a_cmd = 0.10 * (gap_d - s0 - h * v) + 0.60 * (vp - v)
        if action == "cacc_v2x":
            kv = max(k - v2x_delay, 0)
            recv = rng.random(n) > 0.1               # 10 % packet loss
            ff = np.minimum(af_rec[kv], 0.0)
            a_cmd = np.where(recv, a_cmd + 0.7 * ff, a_cmd)
            # the follower's crash is broadcast: brake hard once heard
            a_cmd = np.where(recv & (t_front <= (k - v2x_delay) * dt), -mu * G * 0.95, a_cmd)
        a_cmd = np.minimum(a_cmd, 0.6 * (sc.context.get("speed_limit", 30) - v))
        # safety layer: kinematic stopping check
        gap_now = xf_rec[k] - 4.5 - x
        # safety layer: can I stop behind the predecessor if it brakes at my assumed friction?
        vstop = np.sqrt(np.maximum(2 * mu_plan * G * 0.9 * np.maximum(gap_d - 1.0, 0) + vp ** 2, 0))
        a_cmd = np.where(v > vstop, -mu_plan * G, a_cmd)
        a_cmd = np.clip(a_cmd, -mu * G * 0.95, 2.0)          # the tyres decide what is achievable
        a = a + (a_cmd - a) * min(1.0, dt / 0.2)
        v = np.maximum(v + a * dt, 0.0); x = x + v * dt
        hw_sum = hw_sum + np.where(v > 1, (xf_rec[k] - 4.5 - x) / np.maximum(v, 1), 0); hw_n = hw_n + (v > 1)
        if action == "lane_change":
            close = v - vf_rec[k]
            ttc = np.where(close > 0.1, gap_now / np.maximum(close, 1e-3), np.inf)
            start = (lc_t < 0) & lc_ok & (ttc < 3.0)
            lc_t[start] = k * dt
            left |= (lc_t >= 0) & (k * dt - lc_t >= 3.0)
        gap = xf_rec[k] - 4.5 - x
        hit = (gap <= 0) & ~crashed & ~left
        impact[hit] = (v - vf_rec[k])[hit]
        crashed |= hit
        v = np.where(hit, vf_rec[k], v); x = np.where(hit, xf_rec[k] - 4.5, x)
        close = v - vf_rec[k]
        ttc = np.where((close > 0.1) & ~left & ~crashed, gap / np.maximum(close, 1e-3), np.inf)
        min_ttc = np.minimum(min_ttc, np.where(crashed, 0, ttc))
    return dict(crashed=crashed, impact=impact, min_ttc=min_ttc,
                mean_headway=float(np.mean(hw_sum / np.maximum(hw_n, 1))))


def _human_behind(xf_rec, vf_rec, spec, mu, state=STATES["sober"]):
    """Reference: an ordinary human (not a CAV) in the same position behind the follower."""
    steps, n = xf_rec.shape
    dt = spec.dt
    rng = np.random.default_rng(spec.seed + 11)
    p = _human_params(state, n, rng)
    v = vf_rec[0].copy()
    x = xf_rec[0] - 4.5 - (2.0 + np.random.default_rng(spec.seed + 3).uniform(*spec.cav_headway_behind, n) * v)
    d = np.maximum(1, np.round(p["tau"] / dt).astype(int)); idx = np.arange(n)
    hg = np.zeros((steps, n)); hdv = np.zeros((steps, n)); a = np.zeros(n)
    crashed = np.zeros(n, bool); impact = np.zeros(n); min_ttc = np.full(n, np.inf)
    for k in range(steps):
        hg[k] = xf_rec[k] - 4.5 - x; hdv[k] = v - vf_rec[k]
        kd = np.maximum(k - d, 0)
        g_est = hg[kd, idx] - hdv[kd, idx] * np.minimum(p["tau"], 1.0)
        des = np.maximum(_idm(v, hdv[kd, idx], g_est, np.maximum(v, 15) * 1.1, p["T"], p["s0"], p["a"], p["b"]), -mu * G)
        a = a + (des - a) * min(1.0, dt / 0.3)
        v = np.maximum(v + a * dt, 0); x = x + v * dt
        gap = xf_rec[k] - 4.5 - x
        hit = (gap <= 0) & ~crashed
        impact[hit] = (v - vf_rec[k])[hit]; crashed |= hit
        v = np.where(hit, vf_rec[k], v)
        close = v - vf_rec[k]
        min_ttc = np.minimum(min_ttc, np.where(close > 0.1, gap / np.maximum(close, 1e-3), np.inf))
    return dict(crashed=crashed, impact=impact, min_ttc=min_ttc)


def _cav_in_seat(sc, spec, rng, mu, leader_scale, controller="acc"):
    """Replace the human follower by a CAV and replay the leader."""
    steps = len(sc.t) + int(spec.horizon_extra_s / spec.dt)
    lv = extend_leader(sc, steps, spec.dt)
    la = np.gradient(lv, spec.dt)
    n = len(mu)
    xl = np.full(n, sc.leader_x[0]); vl = np.full(n, sc.leader_v[0])
    x = np.full(n, sc.follower_x[0]); v = np.full(n, sc.follower_v[0]); a = np.zeros(n)
    h, s0 = (1.4, 3.0) if controller == "acc" else (0.8, 3.0)
    crashed = np.zeros(n, bool); impact = np.zeros(n); min_ttc = np.full(n, np.inf)
    hist = []
    for k in range(steps):
        al = np.maximum(la[k] * np.where(la[k] < 0, leader_scale, 1.0), -mu * G)
        vl = np.maximum(vl + al * spec.dt, 0); xl = xl + vl * spec.dt
        hist.append(al)
        gap = xl - sc.leader_len - x
        a_cmd = 0.10 * (gap - s0 - h * v) + 0.60 * (vl - v)
        if controller == "cacc_v2x":
            a_cmd = a_cmd + 0.7 * np.minimum(hist[max(0, k - 2)], 0)
        mu_plan = sc.context.get("mu", 0.8)
        vstop = np.sqrt(np.maximum(2 * mu_plan * G * 0.9 * np.maximum(gap - 1.0, 0) + vl ** 2, 0))
        a_cmd = np.where(v > vstop, -mu_plan * G, a_cmd)
        a_cmd = np.clip(a_cmd, -mu * G * 0.95, 2.0)
        a = a + (a_cmd - a) * min(1.0, spec.dt / 0.2)
        v = np.maximum(v + a * spec.dt, 0); x = x + v * spec.dt
        gap = xl - sc.leader_len - x
        hit = (gap <= 0) & ~crashed
        impact[hit] = (v - vl)[hit]; crashed |= hit
        v = np.where(hit, vl, v)
        close = v - vl
        min_ttc = np.minimum(min_ttc, np.where(close > 0.1, gap / np.maximum(close, 1e-3), np.inf))
    return dict(crashed=crashed, impact=impact, min_ttc=min_ttc)


# ---------------------------------------------------------------------------- summary statistics
def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0, c - h)), float(min(1, c + h)))


def _risk(crashed, impact):
    n = len(crashed); k = int(crashed.sum())
    imp = np.where(crashed, np.maximum(impact, 0) * 3.6, 0.0)   # km/h
    tail = np.sort(imp)[-max(1, n // 20):]
    return dict(p_crash=k / n, ci95=_wilson(k, n), p_severe=float((imp > 30).mean()),
                mean_impact_kmh=float(imp[crashed].mean()) if k else 0.0,
                cvar95_impact_kmh=float(tail.mean()), n=n)


def run_futures(sc: Scenario, posterior: dict[str, float], spec: FutureSpec | None = None,
                actions=CAV_ACTIONS) -> dict:
    """All futures for every driver state, CAV actions evaluated on the same futures."""
    spec = spec or FutureSpec()
    mu0 = sc.context.get("mu", None)
    by_state = {}
    for si, (name, w) in enumerate(posterior.items()):
        rng = np.random.default_rng(spec.seed + 1000 * si)
        n = spec.n
        if mu0 is None:
            mu = rng.uniform(0.35, 0.9, n)            # unknown surface: dry to wet
        else:
            mu = np.clip(mu0 + rng.uniform(*spec.mu_range, n), 0.2, 1.0)
        scale = 1 + rng.uniform(0, spec.leader_harder, n)
        r = simulate_pair(sc, STATES[name], n, rng, dt=spec.dt, extra_s=spec.horizon_extra_s,
                          mu=mu, leader_scale=scale, record=True)
        res = {"primary": _risk(r["crashed"], r["impact"]),
               "lapse_share_in_crashes": float(r["lapse_any"][r["crashed"]].mean()) if r["crashed"].any() else 0.0}
        rec = r["rec"]
        tcr = np.where(r["crashed"], r["t_crash"], np.inf)
        for act in actions:
            c = _cav_follow(rec["xf"], rec["vf"], rec["af"], r["crashed"], tcr, act, sc, spec,
                            np.random.default_rng(spec.seed + 7), mu)
            res[act] = _risk(c["crashed"], c["impact"])
            res[act]["mean_headway_s"] = c["mean_headway"]
        c = _human_behind(rec["xf"], rec["vf"], spec, mu)
        res["human_behind"] = _risk(c["crashed"], c["impact"])
        for ctl in ("acc", "cacc_v2x"):
            c = _cav_in_seat(sc, spec, np.random.default_rng(spec.seed + 9), mu, scale, ctl)
            res[f"cav_in_seat_{ctl}"] = _risk(c["crashed"], c["impact"])
        by_state[name] = res
    # posterior mixture and worst state per option
    keys = [k for k in next(iter(by_state.values())) if isinstance(by_state[next(iter(by_state))][k], dict)]
    mix = {}
    for k in keys:
        p = sum(posterior[s] * by_state[s][k]["p_crash"] for s in by_state)
        sev = sum(posterior[s] * by_state[s][k]["p_severe"] for s in by_state)
        worst = max(by_state, key=lambda s: by_state[s][k]["p_crash"])
        mix[k] = dict(p_crash=p, p_severe=sev, worst_state=worst,
                      worst_p_crash=by_state[worst][k]["p_crash"])
    return dict(by_state=by_state, mixture=mix, spec=spec.__dict__)


def best_action(fut: dict, actions=CAV_ACTIONS, robust_weight: float = 0.3,
                headway_cost: float = 0.001) -> tuple[str, dict]:
    """Lowest risk score: crash + 2 x severe crash + penalty on the worst driver state,
    with a tiny cost per second of headway so equally safe actions prefer the more efficient one."""
    m = fut["mixture"]
    hw = {a: np.mean([fut["by_state"][s][a].get("mean_headway_s", 0) for s in fut["by_state"]]) for a in actions}
    score = {a: m[a]["p_crash"] + 2 * m[a]["p_severe"] + robust_weight * m[a]["worst_p_crash"]
             + headway_cost * hw[a] for a in actions}
    return min(score, key=score.get), score
