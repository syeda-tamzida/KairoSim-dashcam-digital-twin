"""Scenario format and the Argoverse 2 sensor-log loader.

A Scenario holds every agent's state on a fixed 10 Hz grid in the city frame:
x, y, yaw (rad), vx, vy (m/s), plus a validity mask. It is deliberately close
to the Waymo/ScenarioNet layout so learned models (SMART, CAT-K) can be fed
later through a thin converter.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .geometry import rotmat_from_quat, wrap, yaw_from_quat

VEHICLE = {"REGULAR_VEHICLE", "LARGE_VEHICLE", "BUS", "BOX_TRUCK", "TRUCK", "VEHICULAR_TRAILER",
           "TRUCK_CAB", "SCHOOL_BUS", "ARTICULATED_BUS", "MESSAGE_BOARD_TRAILER", "RAILED_VEHICLE"}
CYCLIST = {"BICYCLIST", "MOTORCYCLIST", "WHEELED_RIDER"}
PEDESTRIAN = {"PEDESTRIAN", "OFFICIAL_SIGNALER"}
# Argoverse boxes the rider and the device separately; the rider stands for both,
# so devices are drawn but left out of collision and time-to-collision checks.
DEVICE = {"BICYCLE", "MOTORCYCLE", "WHEELCHAIR", "STROLLER", "WHEELED_DEVICE"}
ANIMAL = {"DOG", "ANIMAL"}

# Argoverse 2 ego vehicle (Ford Fusion Hybrid); approximate box.
EGO_LENGTH, EGO_WIDTH = 4.9, 1.9


def kind_of(category: str) -> str:
    if category in VEHICLE:
        return "vehicle"
    if category in CYCLIST:
        return "cyclist"
    if category in PEDESTRIAN or category in ANIMAL:
        return "pedestrian"
    if category in DEVICE:
        return "device"
    return "static"


@dataclass
class Agent:
    id: str
    kind: str            # vehicle / cyclist / pedestrian / device / static
    category: str
    length: float
    width: float
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    valid: np.ndarray
    is_ego: bool = False
    parked: bool = False

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.vx, self.vy)


@dataclass
class Scenario:
    name: str
    dt: float
    t0_ns: int
    agents: list = field(default_factory=list)
    city: str = ""

    @property
    def n_steps(self) -> int:
        return len(self.agents[0].x) if self.agents else 0

    @property
    def ego(self) -> Agent:
        return next(a for a in self.agents if a.is_ego)

    def by_id(self, aid: str) -> Agent:
        return next(a for a in self.agents if a.id == aid)

    # ---------- save / load ----------
    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = {"name": self.name, "dt": self.dt, "t0_ns": int(self.t0_ns), "city": self.city,
                "agents": [{"id": a.id, "kind": a.kind, "category": a.category, "length": a.length,
                            "width": a.width, "is_ego": a.is_ego, "parked": a.parked} for a in self.agents]}
        arr = np.stack([np.stack([a.x, a.y, a.yaw, a.vx, a.vy, a.valid.astype(float)]) for a in self.agents])
        np.savez_compressed(path, states=arr, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str) -> "Scenario":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        arr = z["states"]
        agents = []
        for m, s in zip(meta["agents"], arr):
            agents.append(Agent(m["id"], m["kind"], m["category"], m["length"], m["width"],
                                s[0].copy(), s[1].copy(), s[2].copy(), s[3].copy(), s[4].copy(),
                                s[5] > 0.5, m["is_ego"], m["parked"]))
        return cls(meta["name"], meta["dt"], meta["t0_ns"], agents, meta.get("city", ""))


# ---------------------------------------------------------------------------
# Argoverse 2 sensor-log loader
# ---------------------------------------------------------------------------

def _velocities(x, y, valid, dt, smooth=5):
    """Smoothed finite-difference velocities on valid runs."""
    vx = np.zeros_like(x)
    vy = np.zeros_like(y)
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return vx, vy
    # split into contiguous runs
    breaks = np.flatnonzero(np.diff(idx) > 1)
    for run in np.split(idx, breaks + 1):
        if len(run) < 2:
            continue
        gx = np.gradient(x[run], dt)
        gy = np.gradient(y[run], dt)
        if len(run) >= smooth:
            k = np.ones(smooth) / smooth
            gx = np.convolve(np.pad(gx, smooth // 2, mode="edge"), k, mode="valid")
            gy = np.convolve(np.pad(gy, smooth // 2, mode="edge"), k, mode="valid")
        vx[run], vy[run] = gx, gy
    return vx, vy


def load_av2_log(log_dir: str, name: str | None = None, parked_speed=0.3, parked_disp=1.0) -> Scenario:
    """Build a Scenario from an Argoverse 2 sensor log folder.

    Needs annotations.feather (boxes in the ego frame) and
    city_SE3_egovehicle.feather (ego poses in the city frame).
    """
    import pandas as pd   # only needed to read Argoverse logs (not in the browser build)
    ann = pd.read_feather(os.path.join(log_dir, "annotations.feather"))
    pose = pd.read_feather(os.path.join(log_dir, "city_SE3_egovehicle.feather")).sort_values("timestamp_ns")
    times = np.sort(ann["timestamp_ns"].unique())
    T = len(times)
    dt = float(np.median(np.diff(times))) * 1e-9 if T > 1 else 0.1

    # ego pose at each annotation time (nearest pose; poses are logged at the sweep times)
    pt = pose["timestamp_ns"].to_numpy()
    j = np.clip(np.searchsorted(pt, times), 1, len(pt) - 1)
    j = np.where(np.abs(pt[j - 1] - times) < np.abs(pt[j] - times), j - 1, j)
    gap_ms = np.abs(pt[j] - times).max() * 1e-6
    if gap_ms > 50:
        print(f"warning: ego pose up to {gap_ms:.0f} ms from annotation time")
    P = pose.iloc[j]
    R_list = [rotmat_from_quat(*r) for r in P[["qw", "qx", "qy", "qz"]].to_numpy()]
    t_city = P[["tx_m", "ty_m", "tz_m"]].to_numpy()
    ego_yaw = yaw_from_quat(*P[["qw", "qx", "qy", "qz"]].to_numpy().T)
    t_index = {t: k for k, t in enumerate(times)}

    agents = []
    ex, ey = t_city[:, 0].copy(), t_city[:, 1].copy()
    evalid = np.ones(T, bool)
    evx, evy = _velocities(ex, ey, evalid, dt)
    agents.append(Agent("AV", "vehicle", "EGO_VEHICLE", EGO_LENGTH, EGO_WIDTH, ex, ey, ego_yaw.copy(),
                        evx, evy, evalid, is_ego=True))

    for tid, g in ann.groupby("track_uuid"):
        cat = str(g["category"].iloc[0])
        x = np.zeros(T); y = np.zeros(T); yaw = np.zeros(T); valid = np.zeros(T, bool)
        for row in g.itertuples(index=False):
            k = t_index[row.timestamp_ns]
            R = R_list[k]
            p = R @ np.array([row.tx_m, row.ty_m, row.tz_m]) + t_city[k]
            x[k], y[k] = p[0], p[1]
            yaw[k] = ego_yaw[k] + yaw_from_quat(row.qw, row.qx, row.qy, row.qz)
            valid[k] = True
        yaw = wrap(yaw)
        vx, vy = _velocities(x, y, valid, dt)
        kind = kind_of(cat)
        a = Agent(str(tid)[:8], kind, cat, float(g["length_m"].median()), float(g["width_m"].median()),
                  x, y, yaw, vx, vy, valid)
        if kind == "vehicle" and valid.sum() > 0:
            disp = np.hypot(np.ptp(x[valid]), np.ptp(y[valid]))
            a.parked = bool(np.median(a.speed[valid]) < parked_speed and disp < parked_disp)
        agents.append(a)

    return Scenario(name or os.path.basename(os.path.normpath(log_dir))[:8], dt, int(times[0]), agents)
