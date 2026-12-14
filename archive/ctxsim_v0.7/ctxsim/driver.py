"""Driver (behaviour) layer: a human-like extension of IDM.

Besides the five IDM parameters, each driver has
  * tau_r  - reaction time (continuous; learnable through interpolation)
  * j_max  - comfort jerk limit (how fast the driver changes pedal input)
and, when simulated stochastically, imperfect perception (see sim.py):
gap and approach-rate estimates carry slowly-varying errors that grow
with distance and with poor visibility (after Treiber's Human Driver Model).

Models
  * GlobalIDMDriver   - one parameter set for everyone (classic calibration)
  * ContextIDMDriver  - theta = f(context) via a small neural network, plus
                        an optional spread head giving driver-to-driver
                        variation: theta_i = mean(c) * exp(spread(c) * eps)
"""
from __future__ import annotations

import torch
from torch import nn

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "v0": (5.0, 40.0),      # desired speed, m/s
    "T": (0.5, 3.0),        # desired time headway, s
    "s0": (1.0, 6.0),       # jam distance, m
    "a": (0.5, 3.5),        # max comfortable acceleration, m/s^2
    "b": (0.8, 4.5),        # comfortable deceleration, m/s^2
    "tau_r": (0.2, 2.4),    # reaction time, s
    "j_max": (1.5, 12.0),   # comfort jerk limit, m/s^3
}
PARAM_NAMES = list(PARAM_BOUNDS)
DEFAULT_PRIOR = {"v0": 20.0, "T": 1.5, "s0": 2.0, "a": 1.5, "b": 2.0,
                 "tau_r": 0.6, "j_max": 5.0}
DELTA = 4.0


def to_bounded(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {}
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = PARAM_BOUNDS[name]
        out[name] = lo + (hi - lo) * torch.sigmoid(raw[..., i])
    return out


def from_bounded(params: dict[str, float]) -> torch.Tensor:
    raw = []
    for name in PARAM_NAMES:
        lo, hi = PARAM_BOUNDS[name]
        p = min(max((params[name] - lo) / (hi - lo), 1e-4), 1 - 1e-4)
        raw.append(torch.logit(torch.tensor(p)))
    return torch.stack(raw)


def idm_accel(v, gap, dv, p):
    """Intelligent Driver Model. dv = v_follower - v_leader (approach rate)."""
    gap = torch.clamp(gap, min=0.1)
    s_star = p["s0"] + torch.clamp(
        v * p["T"] + v * dv / (2.0 * torch.sqrt(p["a"] * p["b"])), min=0.0)
    return p["a"] * (1.0 - (v / p["v0"]) ** DELTA - (s_star / gap) ** 2)


class _Driver(nn.Module):
    def params_for(self, batch):
        """Parameters for every driver in a ScenarioBatch (override to use traits)."""
        return self.params(batch.context)

    def forward(self, v, gap, dv, params):
        return idm_accel(v, gap, dv, params)

    def sample_params(self, context, generator=None):
        """Draw one parameter set per driver (default: no variation)."""
        return self.params(context)


class GlobalIDMDriver(_Driver):
    def __init__(self, init: dict[str, float] | None = None):
        super().__init__()
        self.raw = nn.Parameter(from_bounded(init or DEFAULT_PRIOR))

    def params(self, context):
        return to_bounded(self.raw.expand(context.shape[0], -1))


class ContextIDMDriver(_Driver):
    def __init__(self, n_features: int, hidden: int = 48,
                 prior: dict[str, float] | None = None, spread: bool = True):
        super().__init__()
        self.register_buffer("prior_raw", from_bounded(prior or DEFAULT_PRIOR))
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, len(PARAM_NAMES)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # driver-to-driver spread (log-normal), context dependent
        self.spread = nn.Linear(n_features, len(PARAM_NAMES)) if spread else None
        if self.spread is not None:
            nn.init.zeros_(self.spread.weight)
            nn.init.constant_(self.spread.bias, -2.5)   # ~8 % spread to start

    def params(self, context):
        return to_bounded(self.prior_raw + self.net(context))

    def sample_params(self, context, generator=None):
        mean = self.params(context)
        if self.spread is None:
            return mean
        sigma = torch.exp(self.spread(context))
        eps = torch.randn(sigma.shape, generator=generator)
        out = {}
        for i, k in enumerate(PARAM_NAMES):
            lo, hi = PARAM_BOUNDS[k]
            out[k] = torch.clamp(mean[k] * torch.exp(sigma[:, i] * eps[:, i]), lo, hi)
        return out


class FixedDriver(_Driver):
    """Driver with externally supplied parameters (used for ground truth)."""

    def __init__(self, params: dict[str, torch.Tensor]):
        super().__init__()
        self._p = params

    def params(self, context):
        return self._p
