"""Plotting helpers."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_rollout(batch, rollouts: dict, i: int = 0, path: str | None = None):
    """Gap and speed over time for scenario i: observed vs. each model."""
    t = np.arange(batch.T) * batch.dt
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    if batch.follower_x is not None:
        ax[0].plot(t, (batch.leader_x[i] - batch.follower_x[i]).numpy(), "k", lw=2, label="observed")
        ax[1].plot(t, batch.follower_v[i].numpy(), "k", lw=2, label="observed follower")
    ax[1].plot(t, batch.leader_v[i].numpy(), color="0.6", ls="--", label="leader")
    for name, r in rollouts.items():
        ax[0].plot(t, r.gap[i].detach().numpy(), label=name)
        ax[1].plot(t, r.v[i].detach().numpy(), label=name)
    ax[0].set_ylabel("gap (m)"); ax[1].set_ylabel("speed (m/s)"); ax[1].set_xlabel("time (s)")
    ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=8)
    ax[0].set_title(f"Scenario {i} ({batch.city[i]})")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_city_errors(table: dict[str, dict[str, float]], path: str | None = None):
    """table[model][city] = spacing RMSE."""
    models = list(table)
    cities = list(next(iter(table.values())))
    x = np.arange(len(cities))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, m in enumerate(models):
        vals = [table[m][c] for c in cities]
        ax.bar(x + k * w - 0.4 + w / 2, vals, w, label=m)
    ax.set_xticks(x, cities)
    ax.set_ylabel("spacing RMSE (m)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
