"""Synthetic "real world" for testing the pipeline before real data.

The hidden world is harder than the models that try to learn it:
  * context -> behaviour follows a nonlinear rule with interactions
  * every driver differs (log-normal heterogeneity, 12 %)
  * drivers misperceive gaps and closing speeds (stochastic mode)
  * observations carry position noise like a tracker would produce

Models never see this rule, only trajectories. The rule is a plausible test
fixture, not a claim about real drivers.
"""
from __future__ import annotations

import torch

from .context import FEATURE_NAMES
from .driver import PARAM_BOUNDS, FixedDriver
from .scenario import ScenarioBatch
from .sim import CarFollowingSim


def hidden_truth_params(context: torch.Tensor, heterogeneity: float = 0.12,
                        seed: int = 0) -> dict[str, torch.Tensor]:
    f = {n: context[:, i] for i, n in enumerate(FEATURE_NAMES)}
    g = torch.Generator().manual_seed(seed)
    noise = lambda: torch.exp(heterogeneity * torch.randn(context.shape[0], generator=g))
    vis_bad = 1 - f["visibility"]
    p = {
        "v0": (8.0 + 24.0 * f["speed_limit_mps"]) * (1.0 - 0.15 * f["congestion_level"])
              * (1.0 - 0.15 * vis_bad),
        "T": 1.9 - 0.6 * f["parking_scarcity"] - 0.3 * f["congestion_level"]
             + 0.4 * f["wet_road"] + 0.2 * f["lane_width_m"] + 0.35 * vis_bad
             + 0.3 * f["heavy_vehicle_share"],
        "s0": 2.8 - 1.2 * f["parking_scarcity"] + 0.4 * f["lane_width_m"],
        "a": 1.2 + 0.8 * f["intersection_density"] * f["parking_scarcity"]
             + 0.3 * f["congestion_level"],
        "b": 1.8 + 1.2 * f["parking_scarcity"] + 0.6 * (1 - f["pavement_quality"]),
        "tau_r": 0.5 + 0.4 * vis_bad + 0.15 * f["congestion_level"],
        "j_max": 4.0 + 4.0 * f["parking_scarcity"] * f["intersection_density"],
    }
    for k in p:
        lo, hi = PARAM_BOUNDS[k]
        p[k] = torch.clamp(p[k] * noise(), lo + 1e-3, hi - 1e-3)
    return p


@torch.no_grad()
def observe(batch: ScenarioBatch, sim: CarFollowingSim, noise_m: float = 0.3,
            seed: int = 0, modify=None) -> ScenarioBatch:
    """Fill batch.follower_x / follower_v with synthetic observations.

    modify(params, batch) -> params lets a demo add hidden effects
    (e.g. driver demographics) on top of the context rule.
    """
    truth = hidden_truth_params(batch.context, seed=seed)
    if modify is not None:
        truth = modify(truth, batch)
    roll = sim.rollout(batch, FixedDriver(truth), params=truth, stochastic=True, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    batch.follower_x = roll.x + noise_m * torch.randn(roll.x.shape, generator=g)
    batch.follower_v = roll.v
    return batch
