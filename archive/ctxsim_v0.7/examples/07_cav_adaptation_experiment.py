"""Experiment 1: do CAV traffic-smoothing benefits survive human adaptation?

Same population of drivers commutes on a 2-lane ring (30 veh/km/lane, where
human-only traffic forms stop-and-go waves) for DAYS simulated days.

  human only            0 % CAVs
  smoother, no learning 10 % smoothing CAVs, humans never change their view of CAVs
  smoother, learning    10 % smoothing CAVs, humans learn to cut in ahead of them
  smoother, fast learn  same, learning 4x faster (sensitivity: the true rate is unknown)

Each simulated day: 2 min warm-up + 8 min measured, then a new day with the
same people (their learned gap acceptance carries over). 3 driver populations.
"""
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ctxsim.cav import MixedTrafficEnv, CAVConfig

DAYS, SEEDS, DENS = 10, [1, 2, 3], 30
CONFIGS = {
    "human only": dict(cav_share=0.0),
    "smoother, no learning": dict(cav_share=0.1, cav_controller="smoother", adapt=False),
    "smoother, learning": dict(cav_share=0.1, cav_controller="smoother", adapt=True, adapt_rate=0.04),
    "smoother, fast learning": dict(cav_share=0.1, cav_controller="smoother", adapt=True, adapt_rate=0.16),
}
KEYS = ["speed_std_kmh", "energy_kJ_per_t_km", "mean_speed_kmh", "hard_brakes_per_veh_h",
        "ttc_lt_1p5_pct", "cutins_ahead_of_cav_per_cav_h", "mean_cav_gap_factor", "mean_cav_gap_m", "collisions"]
t0 = time.time()
res = {name: {k: np.zeros((len(SEEDS), DAYS)) for k in KEYS} for name in CONFIGS}
for name, kw in CONFIGS.items():
    for si, seed in enumerate(SEEDS):
        env = MixedTrafficEnv(CAVConfig(density_per_km_lane=DENS, seed=seed, **kw))
        for d in range(DAYS):
            if d:
                env.reset(seed=1000 * seed + d)
            m = env.run(480, warmup=120)
            for k in KEYS:
                res[name][k][si, d] = m[k]
    print(f"{name:<26} done ({time.time() - t0:.0f} s)", flush=True)

mean = {n: {k: v.mean(0) for k, v in r.items()} for n, r in res.items()}
base_e = mean["human only"]["energy_kJ_per_t_km"].mean()
base_s = mean["human only"]["speed_std_kmh"].mean()
print("\nDay-by-day (mean of 3 populations)")
for n in CONFIGS:
    print(f"\n{n}")
    print("  day " + "".join(f"{d + 1:>7}" for d in range(DAYS)))
    for k, lab in [("speed_std_kmh", "wave std km/h"), ("energy_kJ_per_t_km", "energy"),
                   ("cutins_ahead_of_cav_per_cav_h", "cut-ins/CAV-h"), ("mean_cav_gap_factor", "gap factor"),
                   ("hard_brakes_per_veh_h", "hard brakes/veh-h"), ("collisions", "collisions")]:
        print(f"  {lab:<18}" + "".join(f"{x:>7.2f}" for x in mean[n][k]))

print("\nShare of the energy saving (vs human only) kept on day 1 and day 10:")
for n in list(CONFIGS)[1:]:
    e = mean[n]["energy_kJ_per_t_km"]
    s1, s10 = (base_e - e[0]) / base_e, (base_e - e[-1]) / base_e
    w1, w10 = (base_s - mean[n]["speed_std_kmh"][0]) / base_s, (base_s - mean[n]["speed_std_kmh"][-1]) / base_s
    print(f"  {n:<26} energy saving {100 * s1:5.1f}% -> {100 * s10:5.1f}%   wave reduction {100 * w1:5.1f}% -> {100 * w10:5.1f}%")

COL = dict(zip(CONFIGS, ['#555555', '#1f77b4', '#2ca02c', '#d62728']))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
days = np.arange(1, DAYS + 1)
for n in CONFIGS:
    for a, k, lab in [(ax[0], "energy_kJ_per_t_km", "energy (kJ per tonne-km)"),
                      (ax[1], "speed_std_kmh", "speed oscillation (km/h)"),
                      (ax[2], "cutins_ahead_of_cav_per_cav_h", "cut-ins ahead of CAVs per CAV-hour")]:
        if n == "human only" and k.startswith("cutins"):
            continue
        y, lo, hi = mean[n][k], res[n][k].min(0), res[n][k].max(0)
        a.plot(days, y, marker="o", ms=3, label=n, color=COL[n]); a.fill_between(days, lo, hi, alpha=0.12, color=COL[n])
        a.set_xlabel("day"); a.set_title(lab, fontsize=10); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("Do CAV smoothing benefits survive human adaptation? (10% CAVs, 30 veh/km/lane, 3 populations)", fontsize=11)
fig.tight_layout(); fig.savefig("cav_adaptation.png", dpi=130)
json.dump({n: {k: v.tolist() for k, v in r.items()} for n, r in res.items()}, open("cav_adaptation_results.json", "w"))
print(f"\nsaved cav_adaptation.png, cav_adaptation_results.json ({time.time() - t0:.0f} s)")
