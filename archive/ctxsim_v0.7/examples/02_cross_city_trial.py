"""The trial, on synthetic cities.

Does a context-conditioned driver model transfer to an unseen city better
than a single calibrated IDM?

  A  global IDM calibrated on ONE source city (classic practice)
  B  global IDM calibrated on all training cities
  C  context IDM, theta = f(context), trained on the same cities

The hidden world is richer than every model: drivers differ from each other
and misperceive gaps, so no model can reach zero error.

Swap the data step for ctxsim.io.argoverse2.load_car_following for real data.
"""
import sys, pathlib, time, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from ctxsim import (CityGenerator, CarFollowingSim, GlobalIDMDriver, ContextIDMDriver,
                    ScenarioBatch, make_batch, fit, evaluate, N_FEATURES, FEATURE_NAMES)
from ctxsim.synthetic import observe, hidden_truth_params
from ctxsim.viz import plot_city_errors, plot_rollout

torch.manual_seed(0)
T, DT, N_PER_CITY = 250, 0.1, 160
TRAIN = ["sprawl_grid", "dense_old_core", "freeway"]
HELD_OUT = "mixed_midsize"
SOURCE = "sprawl_grid"

sim = CarFollowingSim()
gen = CityGenerator(seed=0)

data = {}
for k, city in enumerate(TRAIN + [HELD_OUT]):
    b = make_batch(gen.sample(city, N_PER_CITY), city, T=T, dt=DT, seed=10 + k)
    data[city] = observe(b, sim, seed=100 + k)
train_all = ScenarioBatch.concat([data[c] for c in TRAIN])

t0 = time.time()
print(f"\n[A] global IDM, calibrated on source city '{SOURCE}' only")
model_a = GlobalIDMDriver(); fit(model_a, sim, data[SOURCE], epochs=100, lr=0.05)
print("\n[B] global IDM, calibrated on all training cities")
model_b = GlobalIDMDriver(); fit(model_b, sim, train_all, epochs=100, lr=0.05)
print("\n[C] context IDM, theta = f(context)")
model_c = ContextIDMDriver(N_FEATURES); fit(model_c, sim, train_all, epochs=220, lr=0.01)
print(f"\ntraining time: {time.time() - t0:.0f} s")

# evaluation ----------------------------------------------------------------
models = {"A: IDM (source city)": model_a, "B: IDM (all cities)": model_b,
          "C: context IDM": model_c}
table = {m: {} for m in models}
full = {m: {} for m in models}
print(f"\nSpacing RMSE (m) / acceleration RMSE (m/s^2)")
print(f"{'city':<18}" + "".join(f"{m:>24}" for m in models))
for city in TRAIN + [HELD_OUT]:
    row = f"{city + (' *' if city == HELD_OUT else ''):<18}"
    for m, drv in models.items():
        r = evaluate(drv, sim, data[city])
        table[m][city] = r["spacing_rmse_m"]; full[m][city] = r
        row += f"{r['spacing_rmse_m']:>14.2f} / {r['accel_rmse_mps2']:.2f}   "
    print(row)
print("* held-out city, never seen in training")

# parameter recovery on the held-out city ------------------------------------
ctx = data[HELD_OUT].context
truth = hidden_truth_params(ctx, heterogeneity=0.0)
with torch.no_grad():
    learned, glob = model_c.params(ctx), model_b.params(ctx)
print("\nParameter means on the held-out city:")
print(f"  {'':>6} {'hidden':>8} {'context':>8} {'global':>8}")
for k in truth:
    print(f"  {k:>6} {truth[k].mean():8.2f} {learned[k].mean():8.2f} {glob[k].mean():8.2f}")

print("\nLearned effect of each feature on headway T and reaction time (gradient):")
x = ctx.clone().requires_grad_(True)
pT = model_c.params(x)
gT = torch.autograd.grad(pT["T"].sum(), x, retain_graph=True)[0].mean(0)
gR = torch.autograd.grad(pT["tau_r"].sum(), x)[0].mean(0)
for name, a, b in zip(FEATURE_NAMES, gT, gR):
    print(f"  {name:<22} T {a:+.3f}   tau_r {b:+.3f}")

plot_city_errors(table, path="trial_city_errors.png")
with torch.no_grad():
    rolls = {m: sim.rollout(data[HELD_OUT], d) for m, d in models.items()}
i_ex = max(range(data[HELD_OUT].B), key=lambda i: sum(data[HELD_OUT].events[i].values()))
plot_rollout(data[HELD_OUT], rolls, i=i_ex, path="trial_heldout_example.png")
json.dump(full, open("trial_results.json", "w"), indent=2)
print("\nsaved trial_city_errors.png, trial_heldout_example.png, trial_results.json")
