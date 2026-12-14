"""Driver states: sober, alcohol, phone talking, texting, drowsy.

Each state changes the human driver model in four ways:
  * reaction time  (added seconds, or a multiplier),
  * risk margin    (time-headway multiplier: impaired drivers follow closer),
  * control noise  (speed variability; lateral weaving for detection),
  * lapses         (episodes where the driver stops updating: eyes off road, microsleep).

Every number carries `source`: a citation when it comes from a study, or
"assumed" when it is a placeholder you should calibrate. Lapses are the key
mechanism behind most impaired rear-end crashes, and they are what most
simulators leave out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriverState:
    name: str
    rt_add: float = 0.0          # added reaction time [s]
    rt_mult: float = 1.0
    headway_mult: float = 1.0    # <1 = closer following
    speed_noise: float = 0.0     # extra OU std on desired speed [m/s]
    weave_sd: float = 0.0        # extra lateral SD [m] (detection feature only)
    lapse_rate: float = 0.0      # lapse onsets per minute
    lapse_mean: float = 0.0      # mean lapse duration [s]
    lapse_min: float = 0.0
    lapse_max: float = 0.0
    brake_mult: float = 1.0      # fraction of available braking actually used in an emergency
    source: str = ""


STATES: dict[str, DriverState] = {
    "sober": DriverState("sober", source="baseline"),
    "alcohol_0.08": DriverState(
        "alcohol_0.08", rt_add=0.15, headway_mult=0.80, speed_noise=0.19, weave_sd=0.041,
        lapse_rate=0.3, lapse_mean=1.0, lapse_min=0.5, lapse_max=2.0, brake_mult=0.9,
        source=("SDLP +4.06 cm and speed SD +0.69 km/h at BAC 0.08 (PMC9671988); shorter TTC / "
                "more risk-taking at 0.08 (Van Dyke & Fillmore 2017, PMC5467693); "
                "rt_add, lapses and brake_mult assumed")),
    "phone_talk": DriverState(
        "phone_talk", rt_add=0.25, headway_mult=1.05, speed_noise=0.05, weave_sd=0.01,
        source="RT +0.25 s, all phone tasks (Caird et al. 2008 meta-analysis); rest assumed"),
    "texting": DriverState(
        "texting", rt_mult=1.30, headway_mult=1.0, speed_noise=0.15, weave_sd=0.06,
        lapse_rate=4.0, lapse_mean=2.0, lapse_min=0.8, lapse_max=4.0,
        source=("RT about +30% while texting (Drews et al. 2009); texting slows RT and raises lane "
                "deviation (meta-analysis of 28 studies, Caird et al. 2014); glance pattern assumed")),
    "drowsy": DriverState(
        "drowsy", rt_add=0.20, headway_mult=1.0, speed_noise=0.10, weave_sd=0.05,
        lapse_rate=0.25, lapse_mean=6.0, lapse_min=4.0, lapse_max=14.0,
        source=("microsleeps of 4-14 s in simulator studies (Moller et al., Driving Assessment "
                "symposium); vehicle control worsens during microsleeps (PMC2808128); slower RT "
                "(ERSO fatigue synthesis); onset rate assumed")),
}


def default_prior(context: dict | None = None) -> dict[str, float]:
    """Prior share of driver states. These are ASSUMED defaults, not measured prevalences.

    Replace them with local roadside-survey or crash-report shares when you have them.
    Night raises the alcohol and drowsy shares.
    """
    c = context or {}
    p = {"sober": 0.86, "alcohol_0.08": 0.02, "phone_talk": 0.05, "texting": 0.04, "drowsy": 0.03}
    if c.get("night"):
        p.update({"alcohol_0.08": 0.08, "drowsy": 0.08, "phone_talk": 0.03, "texting": 0.03})
        p["sober"] = 1 - sum(v for k, v in p.items() if k != "sober")
    return p


def sample_lapses(state: DriverState, n: int, steps: int, dt: float, rng: np.random.Generator,
                  force_at: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask [n, steps]: True while the driver is in a lapse.

    force_at (optional, [n] step indices) starts one lapse at that step, used to ask
    "what if the lapse happened exactly when the leader braked".
    """
    mask = np.zeros((n, steps), bool)
    if state.lapse_rate <= 0 and force_at is None:
        return mask
    p_on = state.lapse_rate / 60 * dt
    def dur():
        if state.lapse_mean <= 0:
            return np.zeros(n)
        d = rng.exponential(state.lapse_mean, n)
        return np.clip(d, state.lapse_min, state.lapse_max)
    if p_on > 0:
        k = 0
        remaining = np.zeros(n)
        for k in range(steps):
            start = (remaining <= 0) & (rng.random(n) < p_on)
            remaining[start] = dur()[start]
            mask[:, k] = remaining > 0
            remaining -= dt
    if force_at is not None:
        d = dur()
        for i in range(n):
            if force_at[i] >= 0:
                mask[i, force_at[i]:force_at[i] + int(d[i] / dt)] = True
    return mask
