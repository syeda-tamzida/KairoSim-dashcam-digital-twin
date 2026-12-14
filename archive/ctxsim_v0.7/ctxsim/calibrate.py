"""Calibration and evaluation (gradient descent through the simulator)."""
from __future__ import annotations

import torch

from .scenario import ScenarioBatch
from .sim import CarFollowingSim


def spacing_loss(sim_x, obs_x):
    return torch.sqrt(torch.mean((sim_x - obs_x) ** 2))


def fit(driver, sim: CarFollowingSim, batch: ScenarioBatch, epochs: int = 150,
        lr: float = 0.05, minibatch: int = 128, seed: int = 0,
        verbose: bool = True) -> list[float]:
    assert batch.follower_x is not None, "batch needs observed follower trajectories"
    params = [p for n, p in driver.named_parameters()
              if not n.startswith("spread") and p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    history = []
    for ep in range(epochs):
        mb = batch.subset(torch.randperm(batch.B, generator=g)[:minibatch])
        roll = sim.rollout(mb, driver)
        loss = spacing_loss(roll.x, mb.follower_x)
        total = loss + (driver.prior_penalty() if hasattr(driver, "prior_penalty") else 0.0)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step(); sched.step()
        history.append(loss.item())
        if verbose and (ep % max(epochs // 5, 1) == 0 or ep == epochs - 1):
            print(f"  epoch {ep:4d}  spacing RMSE {loss.item():6.2f} m")
    return history


@torch.no_grad()
def evaluate(driver, sim: CarFollowingSim, batch: ScenarioBatch) -> dict[str, float]:
    roll = sim.rollout(batch, driver)
    obs_a = torch.diff(batch.follower_v, dim=1) / batch.dt
    sim_a = torch.diff(roll.v, dim=1) / batch.dt
    return {
        "spacing_rmse_m": float(spacing_loss(roll.x, batch.follower_x)),
        "speed_rmse_mps": float(torch.sqrt(torch.mean((roll.v - batch.follower_v) ** 2))),
        "accel_rmse_mps2": float(torch.sqrt(torch.mean((sim_a - obs_a) ** 2))),
        "sim_collision_rate": float(roll.collided().float().mean()),
    }


@torch.no_grad()
def per_segment_error(driver, sim: CarFollowingSim, batch: ScenarioBatch) -> torch.Tensor:
    roll = sim.rollout(batch, driver)
    return torch.sqrt(torch.mean((roll.x - batch.follower_x) ** 2, dim=1))


def wasserstein_1d(a: torch.Tensor, b: torch.Tensor, n_q: int = 200) -> float:
    """Wasserstein-1 distance between two 1-D samples (quantile matching)."""
    q = torch.linspace(0.005, 0.995, n_q)
    return float(torch.mean(torch.abs(torch.quantile(a, q) - torch.quantile(b, q))))


def behaviour_samples(v: torch.Tensor, gap: torch.Tensor, dt: float, mask=None) -> dict:
    """Pooled time headway (s, while moving) and acceleration (m/s^2) samples."""
    if mask is not None:
        v, gap = v[mask], gap[mask]
    acc = torch.diff(v, dim=1) / dt
    moving = v > 3.0
    return {"headway": (gap[moving] / v[moving]).clamp(max=10.0), "accel": acc.flatten()}


@torch.no_grad()
def distribution_realism(driver, sim: CarFollowingSim, batch: ScenarioBatch, mask=None,
                         seed: int = 99) -> dict[str, float]:
    """Compare simulated (stochastic, human-like) and observed behaviour distributions.

    Lower = more realistic. This judges whether the simulator reproduces the
    *spread* of real behaviour, which trajectory RMSE cannot do when drivers
    are noisy.
    """
    roll = sim.rollout(batch, driver, stochastic=True, seed=seed)
    obs_gap = batch.leader_x - batch.follower_x
    s = behaviour_samples(roll.v, roll.gap, batch.dt, mask)
    o = behaviour_samples(batch.follower_v, obs_gap, batch.dt, mask)
    return {"W1_headway_s": wasserstein_1d(s["headway"], o["headway"]),
            "W1_accel_mps2": wasserstein_1d(s["accel"], o["accel"])}
