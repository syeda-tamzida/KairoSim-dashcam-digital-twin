"""Tests for the mixed-traffic CAV environment."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from ctxsim.cav import MixedTrafficEnv, CAVConfig, acc_control, cacc_control, follower_stopper


def _platoon(ctrl, n=8, dt=0.05, secs=40):
    """Straight platoon; leader brakes 15 -> 5 m/s and recovers. Returns peak decel per vehicle."""
    v = np.full(n, 15.0); a = np.zeros(n); h = 0.8 if ctrl == "cacc" else 1.4
    x = -np.arange(n) * (3.0 + h * 15 + 4.5)
    peak = np.zeros(n)
    for k in range(int(secs / dt)):
        t = k * dt
        a_cmd = np.zeros(n)
        a_cmd[0] = -3.0 if 2 < t < 5.3 else (1.0 if 8 < t < 18 and v[0] < 15 else 0.0)
        for i in range(1, n):
            gap = x[i - 1] - x[i] - 4.5
            a_cmd[i] = (cacc_control(gap, v[i], v[i - 1], a[i - 1]) if ctrl == "cacc"
                        else acc_control(gap, v[i], v[i - 1]))
        a += np.minimum(1.0, dt / 0.2) * (np.clip(a_cmd, -6, 2) - a)
        v = np.maximum(0, v + a * dt); x += v * dt
        peak = np.minimum(peak, a)
    gaps = x[:-1] - x[1:] - 4.5
    return peak, gaps.min()


def test_cacc_platoon_attenuates_and_is_safe():
    peak, gmin = _platoon("cacc")
    assert gmin > 1.0
    assert abs(peak[-1]) <= abs(peak[1]) * 1.05, "CACC amplified the disturbance down the platoon"


def test_acc_platoon_safe():
    _, gmin = _platoon("acc")
    assert gmin > 1.0


def test_follower_stopper_regions():
    assert follower_stopper(2.0, 10.0, 10.0, 20.0) < 0              # too close: slow down
    assert follower_stopper(100.0, 10.0, 10.0, 20.0) > 0            # open road: speed up toward U
    assert follower_stopper(100.0, 25.0, 25.0, 20.0) < 0            # above reference speed: ease off


def test_env_no_collisions_and_smoothing_helps():
    m0 = MixedTrafficEnv(CAVConfig(cav_share=0.0, seed=1)).run(180, warmup=90)
    m1 = MixedTrafficEnv(CAVConfig(cav_share=0.1, cav_controller="smoother", seed=1)).run(180, warmup=90)
    assert m0["collisions"] == 0 and m1["collisions"] == 0
    assert m1["speed_std_kmh"] < m0["speed_std_kmh"]


def test_external_api():
    env = MixedTrafficEnv(CAVConfig(cav_share=0.1, cav_controller="external", seed=2))
    obs = env.reset(seed=5)
    n_cav = int(env.is_cav.sum())
    assert obs.shape == (n_cav, 5)
    for _ in range(50):
        obs, r, done, info = env.step(np.zeros(n_cav))
    assert np.isfinite(r) and obs.shape == (n_cav, 5)


def test_humans_learn_to_cut_in():
    env = MixedTrafficEnv(CAVConfig(cav_share=0.1, cav_controller="smoother", adapt=True, seed=3))
    for day in range(3):
        env.reset(seed=day + 10)
        env.run(240, warmup=60)
    learned = env.cav_gap_factor[~env.is_cav]
    assert learned.min() < 1.0 and learned.mean() < 1.0
    env2 = MixedTrafficEnv(CAVConfig(cav_share=0.1, cav_controller="smoother", adapt=False, seed=3))
    env2.run(240, warmup=60)
    assert (env2.cav_gap_factor == 1.0).all()
