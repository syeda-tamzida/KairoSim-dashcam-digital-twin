"""Mixed-traffic CAV environment: ctxsim human drivers + connected automated vehicles.

Road: a multi-lane ring (no bottleneck), so stop-and-go waves come only from
human driving. Vehicles keep their identity across simulated days, so human
drivers can learn from earlier days.

Humans (ctxsim model, numpy version)
  * IDM driver parameters from road context + demographic traits
  * reaction delay, anticipation, estimation errors, brake-light response,
    comfort jerk limit
  * MOBIL lane changes (politeness, safety)
  * ADAPTATION TO CAVs: each human keeps a gap-acceptance factor toward CAVs
    (1 = treats a CAV like a human). Cutting in ahead of a CAV that yields
    lowers it (they learn the CAV will make room); a cut-in that forces
    the CAV to brake hard raises it again.

CAVs (no lane changes)
  * "acc"      constant time-gap adaptive cruise control (own sensors)
  * "cacc"     cooperative ACC: adds the leader's acceleration received
               over V2X, with communication delay and packet loss; falls
               back to ACC behind humans or when packets are lost
  * "smoother" FollowerStopper-style speed command toward a slowly
               moving average of its own speed (wave-dampening idea used in
               Berkeley's traffic-smoothing work); deliberately keeps larger
               gaps, which is exactly what invites cut-ins
  * "external" accelerations come from step(action): MPC, RL, your own code

API (Gymnasium-style, no gymnasium dependency)
  env = MixedTrafficEnv(config)
  obs = env.reset(seed)                        # new day, same people
  obs, reward, done, info = env.step(actions)  # actions only for "external"
  env.run(seconds) / env.metrics()
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.81
VEH_LEN = 4.5


@dataclass
class CAVConfig:
    ring_length: float = 2500.0
    lanes: int = 2
    density_per_km_lane: float = 30.0
    cav_share: float = 0.10
    cav_controller: str = "smoother"          # acc | cacc | smoother | external
    speed_limit: float = 29.0                 # m/s (~105 km/h)
    context: str = "freeway"                  # ctxsim archetype for the human mix
    dt: float = 0.1
    # V2X (CACC)
    comm_delay: float = 0.2                   # s
    packet_loss: float = 0.1
    # human adaptation to CAVs
    adapt: bool = True
    adapt_rate: float = 0.04                  # drop in gap factor per tolerated cut-in
    adapt_min: float = 0.45
    adapt_recover: float = 0.08               # rise when the CAV had to brake hard
    human_mu_friction: float = 0.85
    seed: int = 0


# ---------------------------------------------------------------------------
def _idm(v, gap, dv, T, s0, a, b, v0):
    gap = np.maximum(gap, 0.1)
    ss = s0 + np.maximum(0.0, v * T + v * dv / (2.0 * np.sqrt(a * b)))
    return a * (1.0 - (v / np.maximum(v0, 0.1)) ** 4 - (ss / gap) ** 2)


def acc_control(gap, v, lead_v, h=1.4, s0=3.0, k1=0.10, k2=0.60):
    """Constant time-gap ACC: gap-error and relative-speed feedback (well damped)."""
    return k1 * (gap - s0 - h * v) + k2 * (lead_v - v)


def cacc_control(gap, v, lead_v, lead_a_rx, h=0.8, s0=3.0, k1=0.20, k2=0.80, kff=0.7):
    """Cooperative ACC: shorter time gap + the leader's acceleration received over V2X."""
    return k1 * (gap - s0 - h * v) + k2 * (lead_v - v) + kff * lead_a_rx


def follower_stopper(gap, v, lead_v, U, k=0.6):
    """FollowerStopper speed command (three gap regions), turned into an acceleration."""
    dvm = np.minimum(lead_v - v, 0.0)
    x1 = 4.5 + dvm ** 2 / (2 * 1.5)
    x2 = 5.25 + dvm ** 2 / (2 * 1.0)
    x3 = 6.0 + dvm ** 2 / (2 * 0.5)
    vl = np.minimum(np.maximum(lead_v, 0.0), U)
    vcmd = np.where(gap <= x1, 0.0,
           np.where(gap <= x2, vl * (gap - x1) / np.maximum(x2 - x1, 1e-6),
           np.where(gap <= x3, vl + (U - vl) * (gap - x2) / np.maximum(x3 - x2, 1e-6), U)))
    return k * (vcmd - v)


class MixedTrafficEnv:
    def __init__(self, cfg: CAVConfig | None = None, humans=None):
        self.cfg = cfg or CAVConfig()
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        self.N = max(4, int(round(c.density_per_km_lane * c.ring_length / 1000 * c.lanes)))
        n_cav = int(round(c.cav_share * self.N))
        # spread CAVs evenly through the population
        self.is_cav = np.zeros(self.N, bool)
        if n_cav:
            self.is_cav[np.linspace(0, self.N - 1, n_cav).round().astype(int)] = True
        # persistent human drivers (same people every day)
        if humans is None:
            from .carla_bridge import sample_drivers
            humans = sample_drivers(self.N, c.context, seed=c.seed)
        P = {k: np.array([h.params[k] for h in humans]) for k in ["T", "s0", "a", "b", "tau_r", "j_max"]}
        self.T, self.s0, self.a_max, self.b, self.tau, self.jmax = (P[k] for k in ["T", "s0", "a", "b", "tau_r", "j_max"])
        self.vfac = np.array([h.vfac for h in humans]) * (1.0 + 0.0)
        self.novice = np.array([h.novice for h in humans])
        self.group = np.array([h.group for h in humans])
        self.polite = 0.4 * (1 - 0.6 * np.array([h.extra["time_pressure"] for h in humans]))
        self.cav_gap_factor = np.ones(self.N)
        self.day = 0
        self.reset(seed=c.seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed=None):
        c = self.cfg
        rng = np.random.default_rng(seed if seed is not None else self.day + 1000)
        self.rng = rng
        self.day += 1
        self.t = 0.0
        per_lane = self.N // c.lanes
        lane = np.repeat(np.arange(c.lanes), per_lane + 1)[: self.N]
        rng.shuffle(lane)
        x = np.zeros(self.N)
        for l in range(c.lanes):
            idx = np.nonzero(lane == l)[0]
            sp = c.ring_length / max(len(idx), 1)
            x[idx] = (np.arange(len(idx)) * sp + l * 3.0 + rng.uniform(-1, 1, len(idx))) % c.ring_length
        self.lane, self.x = lane, x
        gap0 = c.ring_length / max(per_lane, 1) - VEH_LEN
        self.v = np.full(self.N, min(c.speed_limit * 0.8, max(2.0, gap0 / 1.6)))
        self.a = np.zeros(self.N); self.acmd = np.zeros(self.N)
        self.H = int(math.ceil(2.6 / c.dt)) + 3
        self.hist_gap = np.full((self.H, self.N), 50.0); self.hist_lv = np.tile(self.v, (self.H, 1))
        self.w1 = rng.standard_normal(self.N); self.w2 = rng.standard_normal(self.N)
        self.lc_cool = rng.uniform(0, 5, self.N)
        self.U = self.v.copy()                       # smoother's reference speed
        self.comm_hist = np.zeros((max(1, int(round(c.comm_delay / c.dt))) + 1, self.N))
        self.rx_a = np.zeros(self.N)
        self.ext_action = np.zeros(self.N)
        self.stats = {"steps": 0, "speed_sum": 0.0, "speed_sq": 0.0, "energy": 0.0, "dist": 0.0,
                      "hard_brakes": 0, "ttc_short": 0, "following": 0, "collisions": 0,
                      "cutins_ahead_of_cav": 0, "cutins_forced_brake": 0, "lane_changes": 0,
                      "cav_gap_sum": 0.0, "cav_gap_n": 0}
        self._v_series = []
        self._prev_aeff = np.zeros(self.N)
        self._pending_cutins, self._min_a_since = [], {}
        self._sort()
        return self.observe()

    # ------------------------------------------------------------------ helpers
    def _sort(self):
        c = self.cfg
        self.lead = np.full(self.N, -1); self.gap = np.full(self.N, 1e4)
        self.lane_members = []
        for l in range(c.lanes):
            idx = np.nonzero(self.lane == l)[0]
            idx = idx[np.argsort(self.x[idx])]
            self.lane_members.append(idx)
            if len(idx) > 1:
                ld = np.roll(idx, -1)
                self.lead[idx] = ld
                self.gap[idx] = (self.x[ld] - self.x[idx]) % c.ring_length - VEH_LEN

    def _neighbours(self, lane, xq):
        """(leader, follower, dist to leader, dist from follower) in `lane` around position xq."""
        idx = self.lane_members[lane]
        if len(idx) == 0:
            return -1, -1, 1e4, 1e4
        xs = self.x[idx]
        k = np.searchsorted(xs, xq, side="right")
        ld, fo = idx[k % len(idx)], idx[(k - 1) % len(idx)]
        L = self.cfg.ring_length
        return ld, fo, (self.x[ld] - xq) % L, (xq - self.x[fo]) % L

    def _v0(self):
        return self.cfg.speed_limit * self.vfac

    # ------------------------------------------------------------------ dynamics
    def _human_accel(self, lead_v):
        c = self.cfg
        hist_gap = np.roll(self.hist_gap, -1, 0); hist_lv = np.roll(self.hist_lv, -1, 0)
        hist_gap[-1], hist_lv[-1] = self.gap, lead_v
        self.hist_gap, self.hist_lv = hist_gap, hist_lv
        H, ar = self.H, np.arange(self.N)
        pos = np.clip((H - 1) - self.tau / c.dt, 0, H - 1)
        i0 = np.floor(pos).astype(int); w = pos - i0; i1 = np.minimum(i0 + 1, H - 1)
        gS = (1 - w) * hist_gap[i0, ar] + w * hist_gap[i1, ar]
        lvS = (1 - w) * hist_lv[i0, ar] + w * hist_lv[i1, ar]
        decay = math.exp(-c.dt / 20.0); kick = math.sqrt(1 - decay ** 2)
        self.w1 = decay * self.w1 + kick * self.rng.standard_normal(self.N)
        self.w2 = decay * self.w2 + kick * self.rng.standard_normal(self.N)
        ps = np.where(self.novice, 1.6, 1.0)
        vs, rc = 0.04 * ps, 0.008 * ps
        dv = self.v - lvS - np.minimum(gS, 200) * rc * self.w2
        gS = np.maximum(0.1, gS * np.exp(vs * self.w1) - self.tau * np.maximum(0, self.v - lvS) * 0.5)
        a = _idm(self.v, gS, dv, self.T, self.s0, self.a_max, self.b, self._v0())
        qb = (H - 1) - min(int(0.35 / c.dt), H - 2)
        close = self.v - hist_lv[qb]
        room = np.maximum(0.3, hist_gap[qb] - np.maximum(close, 0) * 0.35 - np.maximum(1.0, 0.75 * self.s0))
        need = np.maximum(close, 0) ** 2 / (2 * room)
        a = np.where(need > 0.7 * self.b, np.minimum(a, -np.minimum(8.0, need * 1.25)), a)
        # multi-anticipation: drivers also watch the brake lights two cars ahead
        l2 = np.where(self.lead >= 0, self.lead[np.maximum(self.lead, 0)], -1)
        ok2 = (self.lead >= 0) & (l2 >= 0) & (l2 != np.arange(self.N))
        gap2 = self.gap + VEH_LEN + np.where(self.lead >= 0, self.gap[np.maximum(self.lead, 0)], 1e4)
        v2 = np.where(ok2, self.v[np.maximum(l2, 0)], self.v)
        close2 = np.maximum(self.v - v2, 0)
        need2 = close2 ** 2 / (2 * np.maximum(gap2 - close2 * 0.35 - 2 * np.maximum(1.0, 0.75 * self.s0), 0.3))
        a = np.where(ok2 & (gap2 < 120) & (need2 > 0.8 * self.b), np.minimum(a, -np.minimum(8.0, need2)), a)
        # close range: drivers judge a stopped queue right in front of them well
        close_now = np.maximum(self.v - lead_v, 0)
        need_now = close_now ** 2 / (2 * np.maximum(self.gap - 1.0, 0.2))
        a = np.where((self.gap < 15) & (need_now > self.b), np.minimum(a, -np.minimum(8.0, need_now * 1.2)), a)
        a = np.where(self.gap < 1.0, np.minimum(a, -2.0), a)
        return a

    def _cav_accel(self, lead_v, lead_a):
        c = self.cfg
        # V2X: leader acceleration arrives after comm_delay, some packets lost (hold last value)
        self.comm_hist = np.roll(self.comm_hist, -1, 0); self.comm_hist[-1] = lead_a
        got = self.rng.random(self.N) > c.packet_loss
        self.rx_a = np.where(got, self.comm_hist[0], self.rx_a)
        lead_is_cav = np.where(self.lead >= 0, self.is_cav[np.maximum(self.lead, 0)], False)
        ctrl = c.cav_controller
        if ctrl == "acc":
            a = acc_control(self.gap, self.v, lead_v)
        elif ctrl == "cacc":
            coop = cacc_control(self.gap, self.v, lead_v, self.rx_a)
            a = np.where(lead_is_cav, coop, acc_control(self.gap, self.v, lead_v))
        elif ctrl == "smoother":
            # reference speed = slow moving average of own speed (about 60 s)
            self.U += (c.dt / 60.0) * (self.v - self.U)
            U = np.minimum(np.maximum(self.U, 2.0), c.speed_limit)
            a = follower_stopper(self.gap, self.v, lead_v, U)
        elif ctrl == "external":
            a = self.ext_action.copy()
        else:
            raise ValueError(ctrl)
        # cruise: never above the speed limit
        a = np.minimum(a, 0.6 * (c.speed_limit - self.v))
        # every CAV keeps a hard safety layer: never closer than its stopping need
        need = np.maximum(self.v - lead_v, 0) ** 2 / (2 * np.maximum(self.gap - 2.0, 0.3))
        a = np.where(need > 2.5, np.minimum(a, -np.minimum(8.0, need * 1.2)), a)
        return np.clip(a, -6.0, 2.0)

    def _lane_changes(self):
        c = self.cfg
        L = c.ring_length
        due = np.nonzero((self.lc_cool <= 0) & ~self.is_cav)[0]
        self.rng.shuffle(due)
        changed = False
        for i in due:
            self.lc_cool[i] = 0.5
            v0 = self._v0()[i]
            lv = self.v[self.lead[i]] if self.lead[i] >= 0 else v0
            a_here = _idm(self.v[i], self.gap[i], self.v[i] - lv, self.T[i], self.s0[i], self.a_max[i], self.b[i], v0)
            best, best_gain, best_info = None, 0.0, None
            for j in (self.lane[i] - 1, self.lane[i] + 1):
                if j < 0 or j >= c.lanes:
                    continue
                ld, fo, dl, df = self._neighbours(j, self.x[i])
                gF = dl - VEH_LEN if ld >= 0 else 1e4
                gB = df - VEH_LEN if fo >= 0 else 1e4
                fol_cav = fo >= 0 and self.is_cav[fo]
                factor = self.cav_gap_factor[i] if fol_cav else 1.0
                need_b = (2.0 + 1.0 * (self.v[fo] if fo >= 0 else 0) + 2.0 * max((self.v[fo] if fo >= 0 else 0) - self.v[i], 0)) * factor
                if gF < self.s0[i] + 0.5 * self.v[i] or gB < need_b:
                    continue
                lvj = self.v[ld] if ld >= 0 else v0
                a_new = _idm(self.v[i], gF, self.v[i] - lvj, self.T[i], self.s0[i], self.a_max[i], self.b[i], v0)
                fol_gain, fol_new = 0.0, 0.0
                if fo >= 0:
                    if fol_cav:
                        fol_new = -max(self.v[fo] - self.v[i], 0) ** 2 / (2 * max(gB - 2, 0.3))
                    else:
                        v0f = self._v0()[fo]
                        fol_new = _idm(self.v[fo], gB, self.v[fo] - self.v[i], self.T[fo], self.s0[fo], self.a_max[fo], self.b[fo], v0f)
                        fol_old = _idm(self.v[fo], gB + gF + VEH_LEN, self.v[fo] - lvj, self.T[fo], self.s0[fo], self.a_max[fo], self.b[fo], v0f)
                        fol_gain = fol_new - fol_old
                    # humans think less about a CAV's comfort once they've learned it yields
                    polite = self.polite[i] * (factor if fol_cav else 1.0)
                    if fol_new < (-2.5 / factor if fol_cav else -2.5):     # learned: the CAV will brake for me
                        continue
                else:
                    polite = self.polite[i]
                bias = 0.2 if j < self.lane[i] else -0.1         # keep right unless passing
                gain = a_new - a_here + polite * fol_gain - 0.15 - bias
                if gain > best_gain:
                    best, best_gain, best_info = j, gain, (fo, fol_cav, fol_new)
            if best is not None:
                self.lane[i] = best
                self.lc_cool[i] = self.rng.uniform(4, 8)
                self.stats["lane_changes"] += 1
                fo, fol_cav, fol_new = best_info
                if fol_cav:
                    self.stats["cutins_ahead_of_cav"] += 1
                    self._pending_cutins.append((i, fo, self.t))
                self._sort()
                # the driver now sees the NEW lane: reset perception memory for i and its new follower
                for k in (i, fo):
                    if k >= 0:
                        lk = self.lead[k]
                        self.hist_gap[:, k] = self.gap[k]
                        self.hist_lv[:, k] = self.v[lk] if lk >= 0 else self.v[k]
                changed = True
        return changed

    def _update_adaptation(self):
        """A cut-in ahead of a CAV is judged 2 s later: did the CAV brake hard?"""
        c = self.cfg
        keep = []
        for (i, fo, t0) in self._pending_cutins:
            if self.t - t0 < 2.0:
                keep.append((i, fo, t0)); continue
            hard = self._min_a_since.get(fo, 0.0) < -3.0
            if hard:
                self.stats["cutins_forced_brake"] += 1
            if c.adapt:
                if hard:
                    self.cav_gap_factor[i] = min(1.0, self.cav_gap_factor[i] + c.adapt_recover)
                else:
                    self.cav_gap_factor[i] = max(c.adapt_min, self.cav_gap_factor[i] - c.adapt_rate)
            self._min_a_since.pop(fo, None)
        self._pending_cutins = keep

    def step(self, actions=None):
        c = self.cfg
        if actions is not None:
            self.ext_action[self.is_cav] = np.asarray(actions, float)
        lead_v = np.where(self.lead >= 0, self.v[np.maximum(self.lead, 0)], self._v0())
        lead_a = np.where(self.lead >= 0, self.a[np.maximum(self.lead, 0)], 0.0)
        a_h = self._human_accel(lead_v)
        a_c = self._cav_accel(lead_v, lead_a)
        a_des = np.where(self.is_cav, a_c, a_h)
        jm = np.where(a_des < -3, 40.0, np.where(self.is_cav, 4.0, self.jmax))
        self.acmd += np.clip(a_des - self.acmd, -jm * c.dt, jm * c.dt)
        a_pow = 110e3 / (1500 * np.maximum(self.v, 1.0))
        self.acmd = np.clip(self.acmd, -8.0, np.minimum(3.0, a_pow))
        tau_act = np.where(self.is_cav, 0.2, 0.3)
        self.a += np.minimum(1.0, c.dt / tau_act) * (self.acmd - self.a)
        resist = 0.5 * 1.2 * 0.7 * self.v ** 2 / 1500 + np.where(self.v > 0.1, 0.011 * G, 0.0)
        a_net = np.clip(self.a - resist, -c.human_mu_friction * G, c.human_mu_friction * G)
        v_new = np.maximum(0.0, self.v + a_net * c.dt)
        a_eff = (v_new - self.v) / c.dt
        self.x = (self.x + self.v * c.dt + 0.5 * (v_new - self.v) * c.dt) % c.ring_length
        self.v = v_new
        self.t += c.dt
        # track CAV braking after cut-ins
        for (_, fo, _) in self._pending_cutins:
            self._min_a_since[fo] = min(self._min_a_since.get(fo, 0.0), a_eff[fo])
        self._sort()
        # collisions: separate and count
        bad = (self.lead >= 0) & (self.gap < 0)
        if bad.any():
            for i in np.nonzero(bad)[0]:
                ld = self.lead[i]
                impact = self.v[i] - self.v[ld] > 0.5          # a real crash, not two stopped cars touching
                if impact:
                    self.stats["collisions"] += 1
                    self.stats["collisions_cav_follower"] = self.stats.get("collisions_cav_follower", 0) + int(self.is_cav[i])
                self.x[i] = (self.x[ld] - VEH_LEN - 1.0) % c.ring_length
                self.v[i] = min(self.v[i], self.v[ld])
            self._sort()
        self.lc_cool -= c.dt
        self._lane_changes()
        self._update_adaptation()
        # metrics
        s = self.stats
        s["steps"] += 1
        s["speed_sum"] += self.v.mean(); s["speed_sq"] += (self.v ** 2).mean()
        s["energy"] += (np.maximum(a_eff + resist, 0) * self.v).sum() * c.dt      # tractive work per kg
        s["dist"] += (self.v * c.dt).sum()
        s["hard_brakes"] += int(((a_eff < -4) & (self._prev_aeff >= -4)).sum())
        self._prev_aeff = a_eff
        lead_v = np.where(self.lead >= 0, self.v[np.maximum(self.lead, 0)], self.v)
        following = (self.lead >= 0) & (self.gap < 100) & (self.v > 3)
        closing = self.v - lead_v
        s["following"] += int(following.sum())
        s["ttc_short"] += int((following & (closing > 0.1) & (self.gap / np.maximum(closing, 0.1) < 1.5)).sum())
        if self.is_cav.any():
            s["cav_gap_sum"] += self.gap[self.is_cav & (self.gap < 1e3)].sum()
            s["cav_gap_n"] += int((self.is_cav & (self.gap < 1e3)).sum())
        if s["steps"] % int(round(1.0 / c.dt)) == 0:
            self._v_series.append(self.v.copy())
        reward = -float(np.std(self.v)) - 0.01 * float((np.maximum(a_eff, 0) * self.v).mean())
        return self.observe(), reward, False, {"t": self.t}

    def observe(self):
        """Per-CAV observation: [speed, gap, leader speed, own reference speed, lane]."""
        lead_v = np.where(self.lead >= 0, self.v[np.maximum(self.lead, 0)], self.v)
        m = self.is_cav
        return np.stack([self.v[m], np.minimum(self.gap[m], 200), lead_v[m], self.U[m],
                         self.lane[m].astype(float)], axis=1)

    def run(self, seconds, warmup=0.0):
        n_w = int(warmup / self.cfg.dt)
        for _ in range(n_w):
            self.step()
        if n_w:
            self.reset_stats()
        for _ in range(int(seconds / self.cfg.dt)):
            self.step()
        return self.metrics()

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0 if isinstance(self.stats[k], int) else 0.0
        self._v_series = []

    def metrics(self):
        s, c = self.stats, self.cfg
        n = max(s["steps"], 1)
        hours = n * c.dt / 3600
        V = np.array(self._v_series) if self._v_series else np.zeros((1, self.N))
        n_cav = max(int(self.is_cav.sum()), 1)
        return {
            "day": self.day,
            "mean_speed_kmh": 3.6 * s["speed_sum"] / n,
            "speed_std_kmh": 3.6 * float(V.std(axis=0).mean()),        # wave intensity per vehicle
            "flow_veh_h_lane": s["speed_sum"] / n * self.N / c.lanes / c.ring_length * 3600,
            "energy_kJ_per_t_km": 1000 * s["energy"] / max(s["dist"], 1),
            "hard_brakes_per_veh_h": s["hard_brakes"] / max(self.N * hours, 1e-9),
            "ttc_lt_1p5_pct": 100 * s["ttc_short"] / max(s["following"], 1),
            "collisions": s["collisions"],
            "cutins_ahead_of_cav_per_cav_h": s["cutins_ahead_of_cav"] / max(n_cav * hours, 1e-9) if self.is_cav.any() else 0.0,
            "cutins_forced_cav_brake": s["cutins_forced_brake"],
            "mean_cav_gap_m": s["cav_gap_sum"] / max(s["cav_gap_n"], 1) if self.is_cav.any() else float("nan"),
            "mean_cav_gap_factor": float(self.cav_gap_factor[~self.is_cav].mean()) if (~self.is_cav).any() else float("nan"),
        }
