"""Quickstart: one city, default driver, deterministic vs. human-like (stochastic)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
from ctxsim import CityGenerator, CarFollowingSim, GlobalIDMDriver, make_batch
from ctxsim.viz import plot_rollout

gen = CityGenerator(seed=2)
contexts = gen.sample("dense_old_core", n=6)
batch = make_batch(contexts, city="dense_old_core", T=400, dt=0.1, seed=2)

sim = CarFollowingSim()
driver = GlobalIDMDriver()
with torch.no_grad():
    det = sim.rollout(batch, driver)
    hum = sim.rollout(batch, driver, stochastic=True, seed=7)

for i in range(batch.B):
    print(f"segment {i}: {batch.vehicle_types[i]:<5} mu={batch.mu[i]:.2f} "
          f"grade={batch.grade[i]*100:+.1f}%  events={batch.events[i]}  "
          f"min gap {det.gap[i].min():.1f} m")
plot_rollout(batch, {"deterministic": det, "with perception errors": hum}, i=0,
             path="quickstart.png")
print("saved quickstart.png")
