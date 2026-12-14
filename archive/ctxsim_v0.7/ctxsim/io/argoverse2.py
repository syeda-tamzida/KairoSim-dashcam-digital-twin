"""Argoverse 2 Motion Forecasting -> car-following ScenarioBatch.

STATUS: written against the published AV2 parquet schema but NOT yet run
on real files. Check it on a few scenarios before trusting the output.

Each AV2 scenario is a parquet file (scenario_<id>.parquet) with one row per
track per timestep (10 Hz, ~11 s) and columns including:
    track_id, object_type, timestep, position_x, position_y,
    heading, velocity_x, velocity_y, city

A car-following pair is two vehicles where, for at least `min_steps`
consecutive steps, the leader is ahead of the follower along the
follower's heading, within the same lane band (small lateral offset),
and the headings agree.

Requires: pip install pandas pyarrow
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..context import IDX, RoadContext, contexts_to_arrays
from ..scenario import ScenarioBatch

VEHICLE_LEN = 4.5


def _pairs_in_scenario(df, min_steps=30, max_gap=60.0, max_lat=1.5,
                       max_heading_diff=np.deg2rad(15)):
    import pandas as pd  # noqa: F401
    veh = df[df["object_type"] == "vehicle"]
    tracks = {tid: g.sort_values("timestep").set_index("timestep")
              for tid, g in veh.groupby("track_id")}
    out = []
    ids = list(tracks)
    for f_id in ids:
        F = tracks[f_id]
        for l_id in ids:
            if l_id == f_id:
                continue
            Lt = tracks[l_id]
            common = F.index.intersection(Lt.index)
            if len(common) < min_steps:
                continue
            f, l = F.loc[common], Lt.loc[common]
            dx = l["position_x"].values - f["position_x"].values
            dy = l["position_y"].values - f["position_y"].values
            h = f["heading"].values
            lon = dx * np.cos(h) + dy * np.sin(h)
            lat = -dx * np.sin(h) + dy * np.cos(h)
            dh = np.abs(np.angle(np.exp(1j * (l["heading"].values - h))))
            ok = (lon > VEHICLE_LEN) & (lon < max_gap) & (np.abs(lat) < max_lat) & (dh < max_heading_diff)
            # longest run of consecutive valid steps
            best, run, start, best_start = 0, 0, 0, 0
            for i, v in enumerate(ok):
                run = run + 1 if v else 0
                if run == 1:
                    start = i
                if run > best:
                    best, best_start = run, start
            if best >= min_steps:
                sl = slice(best_start, best_start + best)
                fv = np.hypot(f["velocity_x"].values, f["velocity_y"].values)[sl]
                lv = np.hypot(l["velocity_x"].values, l["velocity_y"].values)[sl]
                gap = lon[sl] - VEHICLE_LEN
                out.append((fv, lv, gap))
    return out


def load_car_following(scenario_dir: str | Path, context_for_city: dict[str, RoadContext],
                       max_files: int | None = None, steps: int = 30,
                       dt: float = 0.1) -> ScenarioBatch:
    """Build a ScenarioBatch of fixed-length car-following segments.

    context_for_city: road/urban context per AV2 city name. Start with one
    context per city; replace with per-segment context from OpenStreetMap later.
    """
    import pandas as pd
    files = sorted(Path(scenario_dir).rglob("scenario_*.parquet"))[:max_files]
    lx, lv, fx, fv, cities, ctxs = [], [], [], [], [], []
    for fp in files:
        df = pd.read_parquet(fp)
        city = str(df["city"].iloc[0]) if "city" in df else "unknown"
        if city not in context_for_city:
            continue
        for f_v, l_v, gap in _pairs_in_scenario(df, min_steps=steps):
            f_v, l_v, gap = f_v[:steps], l_v[:steps], gap[:steps]
            # leader replayed along a 1-D path; follower starts at 0
            f_x = np.concatenate([[0.0], np.cumsum(f_v[:-1] * dt)])
            l_x = f_x + gap
            lx.append(l_x); lv.append(l_v); fx.append(f_x); fv.append(f_v)
            cities.append(city); ctxs.append(context_for_city[city])
    if not lx:
        raise ValueError("no car-following pairs found")
    t = lambda a: torch.tensor(np.stack(a), dtype=torch.float32)
    ctx, raw, mu = contexts_to_arrays(ctxs)
    FX, FV = t(fx), t(fv)
    # AV2 does not label passenger vs. heavy vehicles reliably; assume cars
    return ScenarioBatch(leader_x=t(lx), leader_v=t(lv), follower_x0=FX[:, 0],
                         follower_v0=FV[:, 0], context=ctx, raw_context=raw, mu=mu,
                         grade=raw[:, IDX["grade"]].clone(),
                         vehicle_types=["car"] * len(lx), dt=dt,
                         city=cities, follower_x=FX, follower_v=FV)
