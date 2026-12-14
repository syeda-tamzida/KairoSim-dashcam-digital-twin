"""Sanity tests. Run: python -m pytest tests -q"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from ctxsim import (CityGenerator, CarFollowingSim, GlobalIDMDriver, ContextIDMDriver,
                    LongitudinalDynamics, KinematicBicycle, make_batch, N_FEATURES)
from ctxsim.physics import LongState, BicycleState, G, vehicle_tensors


def _brake(types, mu, grade=0.0, v=20.0, steps=8):
    dyn = LongitudinalDynamics()
    B = len(types)
    veh = vehicle_tensors(types)
    s = LongState(x=torch.zeros(B), v=torch.full((B,), v), a=torch.zeros(B))
    for _ in range(steps):
        s = dyn.step(s, torch.full((B,), -10.0), veh, torch.tensor(mu), torch.full((B,), grade), 0.1)
    return s


def test_friction_limits_braking():
    s = _brake(["car", "car"], [0.9, 0.3])
    assert s.v[1] > s.v[0]                                   # icy car slows less
    assert (20.0 - s.v[1]) / 0.8 <= 0.3 * G + 0.5


def test_trucks_brake_weaker_than_cars():
    s = _brake(["car", "truck"], [0.9, 0.9])
    assert s.v[1] > s.v[0]


def test_power_limit_at_speed():
    dyn = LongitudinalDynamics()
    veh = vehicle_tensors(["car", "truck"])
    s = LongState(x=torch.zeros(2), v=torch.full((2,), 25.0), a=torch.zeros(2))
    for _ in range(30):
        s = dyn.step(s, torch.full((2,), 3.0), veh, torch.full((2,), 0.9), torch.zeros(2), 0.1)
    assert s.a[1] < s.a[0] and s.a[1] < 1.0                  # truck is power limited


def test_uphill_slows_coasting():
    dyn = LongitudinalDynamics()
    veh = vehicle_tensors(["car", "car"])
    s = LongState(x=torch.zeros(2), v=torch.full((2,), 15.0), a=torch.zeros(2))
    for _ in range(50):
        s = dyn.step(s, torch.zeros(2), veh, torch.full((2,), 0.9), torch.tensor([0.0, 0.06]), 0.1)
    assert s.v[1] < s.v[0]


def test_no_reverse():
    s = _brake(["car"], [0.9], v=0.5, steps=50)
    assert s.v.item() >= 0.0


def test_bicycle_friction_circle():
    bike = KinematicBicycle()
    s = BicycleState(x=torch.zeros(1), y=torch.zeros(1), psi=torch.zeros(1), v=torch.tensor([25.0]))
    s2 = bike.step(s, torch.tensor([0.0]), torch.tensor([0.5]), torch.tensor([0.4]), 0.1)
    assert (s.v * (s2.psi - s.psi) / 0.1).abs().item() <= 0.4 * G + 1e-3


def test_rollout_safe_and_differentiable_in_reaction_time():
    gen = CityGenerator(seed=3)
    batch = make_batch(gen.sample("dense_old_core", 24), "dense_old_core", T=200, seed=3)
    sim = CarFollowingSim()
    drv = GlobalIDMDriver()
    roll = sim.rollout(batch, drv)
    assert not roll.collided().any(), "default driver should not crash"
    roll.x.mean().backward()
    assert drv.raw.grad[5].abs() > 0, "no gradient w.r.t. reaction time"


def test_stochastic_rollout_differs_but_is_reproducible():
    gen = CityGenerator(seed=5)
    batch = make_batch(gen.sample("mixed_midsize", 8), "mixed_midsize", T=150, seed=5)
    sim, drv = CarFollowingSim(), GlobalIDMDriver()
    with torch.no_grad():
        d = sim.rollout(batch, drv).x
        s1 = sim.rollout(batch, drv, stochastic=True, seed=1).x
        s2 = sim.rollout(batch, drv, stochastic=True, seed=1).x
    assert not torch.allclose(d, s1) and torch.allclose(s1, s2)


def test_context_model_starts_as_global():
    gen = CityGenerator(seed=4)
    batch = make_batch(gen.sample("freeway", 8), "freeway", T=60, seed=4)
    sim = CarFollowingSim()
    with torch.no_grad():
        a = sim.rollout(batch, GlobalIDMDriver()).x
        c = sim.rollout(batch, ContextIDMDriver(N_FEATURES)).x
    assert torch.allclose(a, c, atol=1e-4)


def test_events_follow_context():
    gen = CityGenerator(seed=6)
    dense = make_batch(gen.sample("dense_old_core", 60), "d", T=300, seed=6)
    fwy = make_batch(gen.sample("freeway", 60), "f", T=300, seed=6)
    n = lambda b, k: sum(e[k] for e in b.events)
    assert n(dense, "curbside_stop") > n(fwy, "curbside_stop")
    assert n(dense, "pothole") > n(fwy, "pothole")


def test_demographic_layer():
    import numpy as np
    from ctxsim.demographics import (DriverProfile, DemographicContextDriver, prior_matrices,
                                     sample_profiles, profiles_to_tensor, AREA_ARCHETYPES, TRAIT_NAMES)
    from ctxsim.driver import PARAM_NAMES
    old = DriverProfile(age=80, experience_years=60, male=False, time_pressure=0.0, unfamiliar=False)
    teen = DriverProfile(age=17, experience_years=0.5, male=True, time_pressure=1.0, unfamiliar=True)
    t_old, t_teen = old.traits(), teen.traits()
    assert t_old[TRAIT_NAMES.index("age_old")] == 1.0 and t_old[TRAIT_NAMES.index("novice")] < 0.01
    assert t_teen[TRAIT_NAMES.index("age_young")] > 0.8 and t_teen[TRAIT_NAMES.index("novice")] > 0.8

    gen = CityGenerator(seed=7)
    batch = make_batch(gen.sample("mixed_midsize", 2), "m", T=50, seed=7)
    batch.traits = profiles_to_tensor([old, teen])
    drv = DemographicContextDriver(N_FEATURES)
    p = drv.params_for(batch)
    assert p["tau_r"][0] > p["tau_r"][1]          # older driver reacts slower
    assert p["T"][0] > p["T"][1]                  # and keeps a longer headway
    assert drv.prior_penalty().item() == 0.0      # starts exactly at the prior

    rng = np.random.default_rng(0)
    dense = sample_profiles(AREA_ARCHETYPES["dense_old_core"], 2000, rng)
    sprawl = sample_profiles(AREA_ARCHETYPES["sprawl_grid"], 2000, rng)
    young = lambda ps: np.mean([q.age < 25 for q in ps])
    assert young(dense) > young(sprawl)           # area mix follows the area data


def test_probe_metrics_and_csv(tmp_path):
    import numpy as np
    from ctxsim.probe import Trip, stops_of, summarize, load_probe_csv, compare
    t = np.arange(0, 60.0)
    v = np.r_[np.full(10, 10.0), np.full(5, 0.0), np.full(15, 10.0), np.full(4, 0.0), np.full(26, 10.0)]
    s = 200 + np.concatenate([[0], np.cumsum(v[:-1])])     # trip starts 200 m in
    tr = Trip("a", t, s, v)
    assert len(stops_of(tr)) == 2
    summ = summarize([tr], stop_lines=[float(s[30]) + 2], s0=200, s1=float(s[-1]))
    assert summ["stop_classes"][2] == 1.0 and summ["arrival_on_green"][0] == 0.0
    assert compare(summ, summ)["stop_class_TV"] == 0.0
    f = tmp_path / "p.csv"
    f.write_text("trip_id,timestamp,distance_m,speed_mps\n" + "".join(
        f"a,{ti},{si},{vi}\n" for ti, si, vi in zip(t, s, v)))
    back = load_probe_csv(str(f))
    assert len(back) == 1 and len(stops_of(back[0])) == 2


def test_latlon_projection():
    import numpy as np
    from ctxsim.probe import _project
    line = [(40.4400, -80.0000), (40.4400, -79.9900)]       # ~847 m due east
    d, off = _project([40.4400, 40.4401], [-79.9950, -79.9950], line)
    assert abs(d[0] - 423) < 5 and off[0] < 1 and abs(off[1] - 11) < 2


def test_corridor_runs_without_collisions():
    import numpy as np
    from ctxsim.context import ARCHETYPES, FEATURE_NAMES, RoadContext
    from ctxsim.corridor import SignalizedCorridor, Signal
    ctx = RoadContext(**{n: ARCHETYPES["mixed_midsize"][n][0] for n in FEATURE_NAMES})
    cor = SignalizedCorridor(600, [Signal(300, 60, 30, 0)], ctx, None, demand_vph=500)
    r = cor.run(GlobalIDMDriver(), duration_s=300, seed=1)
    assert r.completed.sum() > 10
    for k in range(r.x.shape[0]):
        xs = r.x[k]; o = np.nonzero(np.isfinite(xs))[0]
        assert not (np.diff(xs[o]) > 0).any(), "a vehicle passed through its leader"
    red = [k for k, tt in enumerate(r.t) if cor.signals[0].phase(tt) == "R"]
    crossing = [(r.x[k] > 300.5) & (r.x[k - 1] <= 300) for k in red if k > 0]
    assert sum(int(np.nansum(c)) for c in crossing) == 0, "vehicle crossed a red stop line"
