"""Does adding driver demographics make the simulation more realistic?

Synthetic world:
  * road context sets the baseline behaviour (as in trial 02)
  * each city's area demographics set its driver MIX (age, commute pressure,
    visitors), and each driver's traits shift their behaviour
  * the TRUE demographic effects differ from the literature priors by about
    one prior standard deviation, so the model has to learn, not just copy

Models (all trained on 3 cities, tested on a 4th never seen):
  C  road context only                     (trial 02's best model)
  L  road context + literature effects     (effects fixed at the published priors)
  D  road context + learned effects        (starts at the priors, updated by data)
  S  same as D but traits SHUFFLED between drivers   (control: should not help)
"""
import sys, pathlib, time, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from ctxsim import (CityGenerator, CarFollowingSim, ContextIDMDriver, ScenarioBatch,
                    make_batch, fit, evaluate, per_segment_error, N_FEATURES)
from ctxsim.calibrate import distribution_realism
from ctxsim.driver import FixedDriver
from ctxsim.synthetic import hidden_truth_params
from ctxsim.demographics import (AREA_ARCHETYPES, DemographicContextDriver, TRAIT_NAMES,
                                 prior_matrices, sample_profiles, profiles_to_tensor)
from ctxsim.driver import PARAM_NAMES, PARAM_BOUNDS
from ctxsim.synthetic import observe
from ctxsim.viz import plot_city_errors

torch.manual_seed(0)
T, DT, N = 200, 0.1, 140
TRAIN = ["sprawl_grid", "dense_old_core", "freeway"]
HELD_OUT = "mixed_midsize"
EPOCHS = 150

# hidden "true" demographic effects = literature prior + one-sd disagreement
mu, sd = prior_matrices()
g = torch.Generator().manual_seed(42)
B_TRUE = mu + sd * torch.randn(mu.shape, generator=g)


def demographic_truth(params, batch):
    shift = batch.traits @ B_TRUE.T
    out = {}
    for i, k in enumerate(PARAM_NAMES):
        lo, hi = PARAM_BOUNDS[k]
        out[k] = torch.clamp(params[k] * torch.exp(shift[:, i]), lo + 1e-3, hi - 1e-3)
    novice = batch.traits[:, TRAIT_NAMES.index("novice")]
    out["perc_scale"] = 1.0 + 0.6 * novice           # novices misjudge gaps more
    return out


sim = CarFollowingSim()
gen = CityGenerator(seed=0)
rng = np.random.default_rng(0)
data, ages = {}, {}
for k, city in enumerate(TRAIN + [HELD_OUT]):
    b = make_batch(gen.sample(city, N), city, T=T, dt=DT, seed=20 + k)
    profiles = sample_profiles(AREA_ARCHETYPES[city], N, rng)
    b.traits = profiles_to_tensor(profiles)
    ages[city] = np.array([p.age for p in profiles])
    b = observe(b, sim, seed=200 + k, modify=demographic_truth)
    # a real car-following extraction never contains vehicles passing through
    # each other: drop synthetic trajectories that ended in a collision
    ok = ((b.leader_x - b.follower_x) > 0.5).all(dim=1)
    if (~ok).any():
        print(f"{city}: dropped {(~ok).sum().item()} crashed trajectories")
    data[city] = b.subset(torch.nonzero(ok).squeeze(1))
    ages[city] = ages[city][ok.numpy()]
train = ScenarioBatch.concat([data[c] for c in TRAIN])


def shuffled(batch, seed):
    s = batch.subset(torch.arange(batch.B))
    s.traits = batch.traits[torch.randperm(batch.B, generator=torch.Generator().manual_seed(seed))]
    return s


t0 = time.time()
models = {}
print("\n[C] road context only");          models["C: road only"] = ContextIDMDriver(N_FEATURES)
fit(models["C: road only"], sim, train, epochs=EPOCHS, lr=0.01)
print("\n[L] + literature effects (fixed)"); models["L: + literature"] = DemographicContextDriver(N_FEATURES, learn_effects=False)
fit(models["L: + literature"], sim, train, epochs=EPOCHS, lr=0.01)
print("\n[D] + learned effects");            models["D: + learned"] = DemographicContextDriver(N_FEATURES)
fit(models["D: + learned"], sim, train, epochs=EPOCHS, lr=0.01)
print("\n[S] shuffled-traits control");      models["S: shuffled control"] = DemographicContextDriver(N_FEATURES)
fit(models["S: shuffled control"], sim, shuffled(train, 1), epochs=EPOCHS, lr=0.01)
print(f"\ntraining time {time.time() - t0:.0f} s")

# ---------------------------------------------------------------- evaluation
table, full = {m: {} for m in models}, {m: {} for m in models}
print("\nSpacing RMSE (m)")
print(f"{'city':<18}" + "".join(f"{m:>22}" for m in models))
for city in TRAIN + [HELD_OUT]:
    row = f"{city + (' *' if city == HELD_OUT else ''):<18}"
    for m, drv in models.items():
        batch = shuffled(data[city], 2) if m.startswith("S") else data[city]
        r = evaluate(drv, sim, batch)
        table[m][city] = r["spacing_rmse_m"]; full[m][city] = r
        row += f"{r['spacing_rmse_m']:>22.2f}"
    print(row)
print("* held-out city")

# error by driver age group on the held-out city ---------------------------
hb = data[HELD_OUT]
truth = demographic_truth(hidden_truth_params(hb.context, heterogeneity=0.0), hb)
oracle = FixedDriver(truth)
groups = {"under 25": ages[HELD_OUT] < 25, "25-64": (ages[HELD_OUT] >= 25) & (ages[HELD_OUT] < 65),
          "65+": ages[HELD_OUT] >= 65}
cols = {"oracle (true params)": oracle, **models}
batch_for = lambda m: shuffled(hb, 2) if m.startswith("S") else hb

print("\nHeld-out, MEDIAN per-driver spacing error (m) - robust to a few noisy drivers")
print(f"{'group':<10}{'n':>5}" + "".join(f"{m:>22}" for m in cols))
for gname, mask in groups.items():
    row = f"{gname:<10}{mask.sum():>5}"
    for m, drv in cols.items():
        err = per_segment_error(drv, sim, batch_for(m)).numpy()
        row += f"{np.median(err[mask]):>22.2f}"
    print(row)

print("\nHeld-out distribution realism, Wasserstein-1 (lower = closer to observed)")
print(f"{'group / metric':<24}" + "".join(f"{m:>22}" for m in cols))
dist = {m: {} for m in cols}
for gname, mask in [("all", None), *groups.items()]:
    res = {m: distribution_realism(d, sim, batch_for(m),
                                   mask=None if mask is None else torch.from_numpy(mask))
           for m, d in cols.items()}
    for metric in ["W1_headway_s", "W1_accel_mps2"]:
        row = f"{gname + ' ' + metric[3:]:<24}"
        for m in cols:
            row += f"{res[m][metric]:>22.3f}"; dist[m][f"{gname}:{metric}"] = res[m][metric]
        print(row)

# recovered effects
print("\nDemographic effects (log-multiplier):  literature prior | true (hidden) | learned")
D = models["D: + learned"]
for p, t, learned, prior in D.effects_table():
    i, j = PARAM_NAMES.index(p), TRAIT_NAMES.index(t)
    print(f"  {p:>6} <- {t:<14} {prior:+.2f} | {B_TRUE[i, j]:+.2f} | {learned:+.2f}")

plot_city_errors(table, path="demographic_trial_errors.png")
json.dump({"results": full, "distribution_realism": dist,
           "true_effects": {f"{p}<-{t}": float(B_TRUE[PARAM_NAMES.index(p), TRAIT_NAMES.index(t)])
                            for p, t, *_ in D.effects_table()}},
          open("demographic_trial_results.json", "w"), indent=2)
print("\nsaved demographic_trial_errors.png, demographic_trial_results.json")
