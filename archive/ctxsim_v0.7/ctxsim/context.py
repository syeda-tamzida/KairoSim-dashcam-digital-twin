"""Urban / road context: the features a driver model is conditioned on.

Context uses measurable road, environment and traffic-composition features,
not personal attributes. Each feature has a physical range for normalising.

CityGenerator samples road segments for a city archetype with feature noise.
It is procedural; a learned generator (e.g. a VAE on OpenStreetMap + weather
data) can replace it with the same interface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# name: (min, max, description)
FEATURES: dict[str, tuple[float, float, str]] = {
    "lane_width_m":         (2.5, 4.0, "average lane width"),
    "speed_limit_mps":      (8.0, 30.0, "posted speed limit"),
    "pavement_quality":     (0.0, 1.0, "0 = potholes, 1 = new asphalt"),
    "parking_scarcity":     (0.0, 1.0, "0 = ample, 1 = very scarce (curbside stops)"),
    "intersection_density": (0.0, 1.0, "normalised signals/junctions per km"),
    "congestion_level":     (0.0, 1.0, "0 = free flow, 1 = heavy"),
    "wet_road":             (0.0, 1.0, "fraction of time the surface is wet"),
    "grade":                (-0.06, 0.06, "road slope, fraction (+ = uphill)"),
    "visibility":           (0.0, 1.0, "0 = night/fog, 1 = clear daylight"),
    "heavy_vehicle_share":  (0.0, 0.3, "fraction of buses and trucks"),
}
FEATURE_NAMES = list(FEATURES)
N_FEATURES = len(FEATURE_NAMES)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


@dataclass
class RoadContext:
    lane_width_m: float
    speed_limit_mps: float
    pavement_quality: float
    parking_scarcity: float
    intersection_density: float
    congestion_level: float
    wet_road: float
    grade: float
    visibility: float
    heavy_vehicle_share: float

    def raw(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in FEATURE_NAMES], dtype=np.float32)

    def friction(self) -> float:
        return float(friction_from_features(self.raw()[None])[0])


def normalise(raw: np.ndarray) -> np.ndarray:
    lo = np.array([FEATURES[n][0] for n in FEATURE_NAMES], dtype=np.float32)
    hi = np.array([FEATURES[n][1] for n in FEATURE_NAMES], dtype=np.float32)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)


def friction_from_features(raw: np.ndarray) -> np.ndarray:
    """mu ~0.9 on good dry asphalt; worn pavement and wet surfaces reduce it."""
    mu = 0.65 + 0.25 * raw[:, IDX["pavement_quality"]]
    mu = mu * (1.0 - 0.35 * raw[:, IDX["wet_road"]])
    return mu.astype(np.float32)


# mean, std per feature
ARCHETYPES: dict[str, dict[str, tuple[float, float]]] = {
    "sprawl_grid": {   # wide arterials, new pavement, ample parking
        "lane_width_m": (3.6, 0.15), "speed_limit_mps": (20, 3),
        "pavement_quality": (0.85, 0.08), "parking_scarcity": (0.15, 0.1),
        "intersection_density": (0.3, 0.1), "congestion_level": (0.3, 0.15),
        "wet_road": (0.05, 0.05), "grade": (0.0, 0.01),
        "visibility": (0.85, 0.15), "heavy_vehicle_share": (0.06, 0.03),
    },
    "dense_old_core": {   # narrow, worn, hilly, scarce parking, many buses
        "lane_width_m": (2.9, 0.15), "speed_limit_mps": (11, 2),
        "pavement_quality": (0.4, 0.12), "parking_scarcity": (0.8, 0.1),
        "intersection_density": (0.8, 0.1), "congestion_level": (0.6, 0.15),
        "wet_road": (0.35, 0.15), "grade": (0.0, 0.035),
        "visibility": (0.6, 0.25), "heavy_vehicle_share": (0.12, 0.05),
    },
    "mixed_midsize": {
        "lane_width_m": (3.3, 0.2), "speed_limit_mps": (15, 3),
        "pavement_quality": (0.6, 0.15), "parking_scarcity": (0.5, 0.15),
        "intersection_density": (0.55, 0.15), "congestion_level": (0.45, 0.2),
        "wet_road": (0.2, 0.12), "grade": (0.0, 0.02),
        "visibility": (0.7, 0.2), "heavy_vehicle_share": (0.08, 0.04),
    },
    "freeway": {
        "lane_width_m": (3.7, 0.05), "speed_limit_mps": (29, 1.5),
        "pavement_quality": (0.8, 0.1), "parking_scarcity": (0.0, 0.02),
        "intersection_density": (0.02, 0.02), "congestion_level": (0.5, 0.25),
        "wet_road": (0.15, 0.1), "grade": (0.0, 0.015),
        "visibility": (0.75, 0.2), "heavy_vehicle_share": (0.2, 0.06),
    },
}


class CityGenerator:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def sample(self, archetype: str, n: int) -> list[RoadContext]:
        spec = ARCHETYPES[archetype]
        out = []
        for _ in range(n):
            vals = {}
            for name in FEATURE_NAMES:
                mean, std = spec[name]
                lo, hi, _ = FEATURES[name]
                vals[name] = float(np.clip(self.rng.normal(mean, std), lo, hi))
            out.append(RoadContext(**vals))
        return out


def contexts_to_arrays(ctxs: list[RoadContext]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (normalised features [B,F], raw features [B,F], friction mu [B])."""
    raw = np.stack([c.raw() for c in ctxs])
    return (torch.from_numpy(normalise(raw)), torch.from_numpy(raw),
            torch.from_numpy(friction_from_features(raw)))
