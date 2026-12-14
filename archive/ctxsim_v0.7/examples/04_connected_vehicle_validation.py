"""Validating the simulator with connected-vehicle (probe) data.

Signalized arterial (synthetic, 'dense old core' context: narrow, 40 km/h,
scarce parking, many young drivers), 5 fixed-time signals.

Part 1 - How many probe trips are needed to tell simulators apart?
  "Observed" = hidden-truth world, sampled like CV data (1 s, 2 m GPS noise).
  Candidate simulators:
    A  default IDM (ignores the 40 km/h street)
    B  IDM with desired speed set from the speed limit
    C  correct road rule + LITERATURE demographic effects (not the true ones)
    O  the true world again on another day (the noise floor)
  For n = 15 ... 480 probe trips we measure how far each simulator is from
  the observed data. A simulator is distinguishable once its distance clears
  the noise floor O.

Part 2 - Signal retiming, seen through probe data at 4 % penetration:
  uncoordinated offsets vs. offsets timed for progression.
"""
import sys, pathlib, time, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ctxsim import CityGenerator, GlobalIDMDriver
from ctxsim.context import ARCHETYPES, FEATURE_NAMES, RoadContext
from ctxsim.corridor import SignalizedCorridor, Signal
from ctxsim.demographics import AREA_ARCHETYPES, TRAIT_NAMES, prior_matrices
from ctxsim.driver import PARAM_NAMES, PARAM_BOUNDS, _Driver
from ctxsim.probe import from_simulation, summarize, compare, plot_time_space, CLASSES
from ctxsim.synthetic import hidden_truth_params

t_start = time.time()
ctx = RoadContext(**{n: ARCHETYPES["dense_old_core"][n][0] for n in FEATURE_NAMES})
area = AREA_ARCHETYPES["dense_old_core"]
L, CYCLE, V_PROG = 1250.0, 90.0, 10.5
POS = [150, 420, 690, 960, 1200]
def signals(coordinated):
    return [Signal(p, CYCLE, 42, (p / V_PROG) % CYCLE if coordinated else [0, 55, 15, 70, 30][i])
            for i, p in enumerate(POS)]

mu, sd = prior_matrices()
B_TRUE = mu + sd * torch.randn(mu.shape, generator=torch.Generator().manual_seed(42))


class RuleDriver(_Driver):
    """Road-context rule x demographic effects (B) x driver-to-driver spread."""
    def __init__(self, B, het, seed=0):
        super().__init__(); self.B, self.het, self.seed = B, het, seed
    def params_for(self, batch):
        base = hidden_truth_params(batch.context, heterogeneity=self.het, seed=self.seed)
        shift = batch.traits @ self.B.T
        return {k: torch.clamp(base[k] * torch.exp(shift[:, i]), *PARAM_BOUNDS[k])
                for i, k in enumerate(PARAM_NAMES)}


speed_limit_driver = GlobalIDMDriver({"v0": ctx.speed_limit_mps * 1.05, "T": 1.5, "s0": 2.0, "a": 1.5,
                                      "b": 2.0, "tau_r": 0.6, "j_max": 5.0})
models = {"A: default IDM": GlobalIDMDriver(),
          "B: IDM + speed limit": speed_limit_driver,
          "C: + literature demographics": RuleDriver(mu, 0.0),
          "O: true world, another day": RuleDriver(B_TRUE, 0.12, seed=7)}

# ---------------------------------------------------------------- Part 1
print("Simulating the observed world (4 h) and each candidate simulator (2 h)...")
DEMAND = 350
cor = SignalizedCorridor(L, signals(True), ctx, area, demand_vph=DEMAND)
truth = cor.run(RuleDriver(B_TRUE, 0.12, seed=1), duration_s=4 * 3600, seed=11)
pool = from_simulation(truth, penetration=1.0, interval_s=1.0, gps_noise_m=2.0, seed=1)
s0, s1 = 20.0, 1230.0
sim_sum = {}
for i, (name, drv) in enumerate(models.items()):
    r = cor.run(drv, duration_s=2 * 3600, seed=100 + i)
    sim_sum[name] = summarize(from_simulation(r, penetration=1.0, seed=2), POS, s0, s1)
    print(f"  {name:<30} trips {sim_sum[name]['n_trips']:4d}  "
          f"stops/trip {sim_sum[name]['stops_per_trip'].mean():.2f}  "
          f"travel time {np.median(sim_sum[name]['travel_time_s']):.0f} s")
obs_all = summarize(pool, POS, s0, s1)
print(f"  {'observed (all vehicles)':<30} trips {obs_all['n_trips']:4d}  "
      f"stops/trip {obs_all['stops_per_trip'].mean():.2f}  travel time {np.median(obs_all['travel_time_s']):.0f} s")

NS = [15, 30, 60, 120, 240, 480]
REPS = 25
metrics = ["stop_class_TV", "travel_time_W1_s", "speed_profile_RMSE_kmh", "queue_location_W1_m"]
res = {m: {name: [] for name in models} for m in metrics}
rng = np.random.default_rng(0)
for n in NS:
    acc = {m: {name: [] for name in models} for m in metrics}
    for _ in range(REPS):
        sub = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
        obs = summarize(sub, POS, s0, s1)
        for name in models:
            d = compare(sim_sum[name], obs)
            for m in metrics:
                acc[m][name].append(d[m])
    for m in metrics:
        for name in models:
            res[m][name].append((float(np.nanmean(acc[m][name])), float(np.nanpercentile(acc[m][name], 90))))

per_hour = DEMAND * 0.04
print(f"\nAt 4 % penetration and {DEMAND} veh/h, one peak hour gives about {per_hour:.0f} probe trips.")
for m in metrics:
    print(f"\n{m}  (mean over {REPS} samples; O = noise floor)")
    print(f"{'probe trips':>12}{'~peak hours':>12}" + "".join(f"{k.split(':')[0]:>8}" for k in models))
    for j, n in enumerate(NS):
        print(f"{n:>12}{n / per_hour:>12.1f}" + "".join(f"{res[m][k][j][0]:>8.3f}" for k in models))

def first_distinguishable(m, name):
    for j, n in enumerate(NS):
        if res[m][name][j][0] > res[m]["O: true world, another day"][j][1]:
            return n
    return None
print("\nSmallest sample where the simulator's mean distance exceeds the noise floor's 90th percentile:")
for name in list(models)[:3]:
    row = ", ".join(f"{m.split('_')[0]}: {first_distinguishable(m, name) or '>480'}" for m in metrics)
    print(f"  {name:<30} {row}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, m, lab in [(axes[0], "stop_class_TV", "stop-class distance (TV)"), (axes[1], "travel_time_W1_s", "travel-time distance (s)")]:
    for name in models:
        y = [r[0] for r in res[m][name]]
        ax.plot(NS, y, marker="o", lw=2.5 if name.startswith("O") else 1.8,
                ls="--" if name.startswith("O") else "-", label=name)
    ax.set_xscale("log"); ax.set_xticks(NS, [str(n) for n in NS]); ax.set_xlabel("probe trips in the observed sample")
    ax.set_ylabel(lab); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("How many connected-vehicle trips are needed to tell simulators apart?")
fig.tight_layout(); fig.savefig("cv_sample_size.png", dpi=130)

# ---------------------------------------------------------------- Part 2
print("\nSignal retiming seen through 4 % probe data (5 h each):")
out = {}
for label, coord in [("before (uncoordinated)", False), ("after (coordinated)", True)]:
    c2 = SignalizedCorridor(L, signals(coord), ctx, area, demand_vph=DEMAND)
    r = c2.run(RuleDriver(B_TRUE, 0.12, seed=1), duration_s=5 * 3600, seed=21)
    probes = from_simulation(r, penetration=0.04, seed=5)
    s = summarize(probes, POS, s0, s1)
    out[label] = s
    print(f"  {label:<24} probe trips {s['n_trips']:3d}  "
          + "  ".join(f"{c} {100 * x:.0f}%" for c, x in zip(CLASSES, s["stop_classes"]))
          + f"  | median travel time {np.median(s['travel_time_s']):.0f} s"
          + f"  | arrival on green {100 * np.nanmean(s['arrival_on_green']):.0f}%")
    plot_time_space(probes, c2.signals, path=f"cv_time_space_{'after' if coord else 'before'}.png",
                    title=f"Probe trajectories, {label}: 4 % of vehicles over 5 h, folded onto one cycle",
                    fold_cycle=CYCLE, t_window=(0, 3.2 * CYCLE))

json.dump({"sample_size": res, "NS": NS}, open("cv_validation_results.json", "w"), indent=1)
print(f"\nsaved cv_sample_size.png, cv_time_space_before.png, cv_time_space_after.png  ({time.time() - t_start:.0f} s)")
