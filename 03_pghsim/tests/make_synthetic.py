"""Write a small synthetic log in exact Argoverse 2 sensor-log format.

A straight 4-lane street (2 lanes each way, 300 m), a crosswalk, a curb
parking strip, rotated 30 degrees and shifted, so frame transforms are
really exercised. Agents: ego, a lead car that brakes hard, an oncoming
car, a parked car, a pedestrian and a traffic cone. Boxes are stored in
the ego frame, exactly like real Argoverse annotations.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

THETA = np.radians(30.0)
OFFSET = np.array([1000.0, 2000.0])
DT = 0.1
T = 150
LANE_W = 3.6
SEG = 30.0


def to_city(x, y):
    c, s = np.cos(THETA), np.sin(THETA)
    return OFFSET[0] + c * x - s * y, OFFSET[1] + s * x + c * y


def pts(xs, ys):
    out = []
    for x, y in zip(xs, ys):
        cx, cy = to_city(x, y)
        out.append({"x": float(cx), "y": float(cy), "z": 0.0})
    return out


def make_map():
    lanes = {}
    nseg = int(300 / SEG)
    # (base id, y of left boundary, y of right boundary, direction)
    specs = [(1000, 0.0, -LANE_W, +1), (2000, -LANE_W, -2 * LANE_W, +1),
             (3000, 0.0, LANE_W, -1), (4000, LANE_W, 2 * LANE_W, -1)]
    for base, yl, yr, d in specs:
        for i in range(nseg):
            xa, xb = i * SEG, (i + 1) * SEG
            xs = np.linspace(xa, xb, 4) if d > 0 else np.linspace(xb, xa, 4)
            lid = base + i
            succ = base + i + 1 if d > 0 else base + i - 1
            pred = base + i - 1 if d > 0 else base + i + 1
            nb = {1000: (None, 2000), 2000: (1000, None), 3000: (None, 4000), 4000: (3000, None)}[base]
            lanes[str(lid)] = {
                "id": lid, "is_intersection": False, "lane_type": "VEHICLE",
                "left_lane_boundary": pts(xs, [yl] * 4), "right_lane_boundary": pts(xs, [yr] * 4),
                "left_lane_mark_type": "DASHED_WHITE", "right_lane_mark_type": "SOLID_WHITE",
                "successors": [succ] if 0 <= succ - base < nseg else [],
                "predecessors": [pred] if 0 <= pred - base < nseg else [],
                "left_neighbor_id": None if nb[0] is None else nb[0] + i,
                "right_neighbor_id": None if nb[1] is None else nb[1] + i,
            }
    drivable = {"1": {"id": 1, "area_boundary": pts([0, 300, 300, 0], [-9.6, -9.6, 7.2, 7.2])}}
    cross = {"1": {"id": 1, "edge1": pts([148, 148], [-9.6, 7.2]), "edge2": pts([152, 152], [-9.6, 7.2])}}
    return {"lane_segments": lanes, "drivable_areas": drivable, "pedestrian_crossings": cross}


def tracks():
    t = np.arange(T) * DT
    out = {}
    # ego: right eastbound lane, 10 m/s, brakes after the lead car does
    ego_x = np.zeros(T); v = 10.0; x = 20.0
    lead_x = np.zeros(T); vl = 10.0; xl = 45.0
    for k in range(T):
        ego_x[k], lead_x[k] = x, xl
        al = -4.0 if t[k] >= 5.0 and vl > 0 else 0.0
        ae = -4.0 if t[k] >= 5.6 and v > 0 else 0.0
        vl = max(0.0, vl + al * DT); v = max(0.0, v + ae * DT)
        xl += vl * DT; x += v * DT
    y_right = -1.5 * LANE_W
    out["ego"] = (ego_x, np.full(T, y_right), np.zeros(T), "EGO", 4.9, 1.9)
    out["lead0000-car"] = (lead_x, np.full(T, y_right), np.zeros(T), "REGULAR_VEHICLE", 4.6, 1.9)
    out["oncm0000-car"] = (280 - 9.0 * t, np.full(T, 0.5 * LANE_W), np.full(T, np.pi), "REGULAR_VEHICLE", 4.8, 2.0)
    out["park0000-car"] = (np.full(T, 100.0), np.full(T, -8.4), np.zeros(T), "REGULAR_VEHICLE", 4.5, 1.8)
    py = np.clip(7.0 - 1.3 * np.clip(t - 2.0, 0, None), -9.0, 7.0)
    out["pede0000-ped"] = (np.full(T, 150.0), py, np.full(T, -np.pi / 2), "PEDESTRIAN", 0.6, 0.6)
    out["cone0000-obj"] = (np.full(T, 200.0), np.full(T, -9.0), np.zeros(T), "CONSTRUCTION_CONE", 0.4, 0.4)
    return out


def write(log_dir: str):
    os.makedirs(os.path.join(log_dir, "map"), exist_ok=True)
    with open(os.path.join(log_dir, "map", "log_map_archive_synthetic____PIT_city_99999.json"), "w") as f:
        json.dump(make_map(), f)
    tr = tracks()
    ts = (1_000_000_000_000 + np.arange(T) * int(DT * 1e9)).astype(np.int64)
    ex, ey, eyaw = tr["ego"][0], tr["ego"][1], tr["ego"][2]
    ecx, ecy = to_city(ex, ey)
    eyaw_c = eyaw + THETA
    pose = pd.DataFrame({"timestamp_ns": ts, "qw": np.cos(eyaw_c / 2), "qx": 0.0, "qy": 0.0,
                         "qz": np.sin(eyaw_c / 2), "tx_m": ecx, "ty_m": ecy, "tz_m": 0.0})
    pose.to_feather(os.path.join(log_dir, "city_SE3_egovehicle.feather"))
    rows = []
    for tid, (x, y, yaw, cat, L, W) in tr.items():
        if tid == "ego":
            continue
        cx, cy = to_city(x, y)
        yc = yaw + THETA
        for k in range(T):
            # city -> ego frame
            c, s = np.cos(eyaw_c[k]), np.sin(eyaw_c[k])
            dx, dy = cx[k] - ecx[k], cy[k] - ecy[k]
            ex_, ey_ = c * dx + s * dy, -s * dx + c * dy
            yr = yc[k] - eyaw_c[k]
            if np.hypot(ex_, ey_) > 150:   # like real logs: only annotated near the car
                continue
            rows.append({"timestamp_ns": ts[k], "track_uuid": tid, "category": cat, "length_m": L,
                         "width_m": W, "height_m": 1.5, "qw": np.cos(yr / 2), "qx": 0.0, "qy": 0.0,
                         "qz": np.sin(yr / 2), "tx_m": ex_, "ty_m": ey_, "tz_m": 0.0, "num_interior_pts": 100})
    pd.DataFrame(rows).to_feather(os.path.join(log_dir, "annotations.feather"))
    return log_dir


if __name__ == "__main__":
    print(write(sys.argv[1] if len(sys.argv) > 1 else "synthetic_log"))
