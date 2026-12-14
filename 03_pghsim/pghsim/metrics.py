"""Safety checks computed on every step: collisions, time-to-collision,
hard braking, off-road and lane conformity."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from .geometry import box_corners, boxes_overlap

HARD_BRAKE = -3.0      # m/s^2
TTC_HORIZON = 5.0      # s
TTC_STEP = 0.1


def collision(a, b, min_area=0.05) -> bool:
    """Boxes a, b are dicts with x, y, yaw, length, width."""
    ca = box_corners(a["x"], a["y"], a["yaw"], a["length"], a["width"])
    cb = box_corners(b["x"], b["y"], b["yaw"], b["length"], b["width"])
    if not boxes_overlap(ca, cb):
        return False
    return Polygon(ca).intersection(Polygon(cb)).area > min_area


def time_to_collision(a, b, horizon=TTC_HORIZON, step=TTC_STEP):
    """Constant-velocity time-to-collision between two boxes; inf if none within horizon."""
    rel = np.hypot(a["x"] - b["x"], a["y"] - b["y"])
    closing_max = np.hypot(a["vx"] - b["vx"], a["vy"] - b["vy"])
    reach = (a["length"] + b["length"] + a["width"] + b["width"]) / 2
    if rel - reach > closing_max * horizon:
        return np.inf
    ts = np.arange(0.0, horizon + 1e-9, step)
    d = np.hypot(a["x"] - b["x"] + (a["vx"] - b["vx"]) * ts, a["y"] - b["y"] + (a["vy"] - b["vy"]) * ts)
    r = 0.5 * (np.hypot(a["length"], a["width"]) + np.hypot(b["length"], b["width"]))
    for t in ts[d <= r]:          # bounding circles must touch before the boxes can
        ca = box_corners(a["x"] + a["vx"] * t, a["y"] + a["vy"] * t, a["yaw"], a["length"], a["width"])
        cb = box_corners(b["x"] + b["vx"] * t, b["y"] + b["vy"] * t, b["yaw"], b["length"], b["width"])
        if boxes_overlap(ca, cb):
            return float(t)
    return np.inf


class EventLog:
    """Collects events over a rollout."""

    def __init__(self):
        self.collisions = []      # (step, id_a, id_b) overlaps involving a simulated agent
        self.contacts = []        # (step, id_a, id_b) overlaps between two recorded agents (annotation tolerance)
        self.ttc = []             # (step, id_a, id_b, ttc)
        self.hard_brakes = []     # (step, id, accel)
        self.offroad = []         # (step, id)
        self.lane_checks = 0
        self.lane_ok = 0

    def summary(self, dt: float) -> dict:
        min_ttc = min((t for *_, t in self.ttc), default=np.inf)
        return {
            "collisions": len({(a, b) for _, a, b in self.collisions}),
            "collision_pairs": sorted({f"{a}-{b}" for _, a, b in self.collisions}),
            "recorded_contact_pairs": len({(a, b) for _, a, b in self.contacts}),
            "min_ttc_s": None if np.isinf(min_ttc) else round(min_ttc, 2),
            "ttc_under_3s_pairs": len({(a, b) for _, a, b, t in self.ttc if t < 3.0}),
            "ttc_under_1p5s_pairs": len({(a, b) for _, a, b, t in self.ttc if t < 1.5}),
            "hard_brake_events": len({i for _, i, _ in self.hard_brakes}),
            "offroad_vehicle_steps": len(self.offroad),
            "lane_conformity": None if self.lane_checks == 0 else round(self.lane_ok / self.lane_checks, 4),
            "lane_checks": self.lane_checks,
        }


def check_step(step, snap, prev_speed, roadmap, log: EventLog, dt, check_lanes=True, controlled=(),
               only_controlled=False):
    """snap: list of dict states of valid agents at this step.

    An overlap counts as a collision only if a simulated (controlled) agent is involved.
    Overlaps between two recorded agents cannot be real crashes in a log without crashes;
    they come from box tolerance (mirrors, turning trucks) and are logged as contacts.
    """
    snap = [s for s in snap if s["kind"] != "device"]
    movers = [s for s in snap if s["kind"] != "static" and not s.get("parked", False)]
    allbox = [s for s in snap]
    # collisions: only pairs involving a moving road user
    for i, a in enumerate(movers):
        for b in allbox:
            if b["id"] == a["id"] or (b in movers and movers.index(b) < i):
                continue
            if only_controlled and a["id"] not in controlled and b["id"] not in controlled:
                continue
            if np.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 10:
                continue
            if collision(a, b):
                pair = (step, *sorted((a["id"], b["id"])))
                if a["id"] in controlled or b["id"] in controlled:
                    log.collisions.append(pair)
                else:
                    log.contacts.append(pair)
    # TTC between moving road users and vehicles (parked included)
    vehs = [s for s in snap if s["kind"] in ("vehicle", "cyclist", "pedestrian")]
    for i, a in enumerate(movers):
        if a["kind"] == "pedestrian":
            continue
        for b in vehs:
            if b["id"] == a["id"]:
                continue
            if b in movers and movers.index(b) < i and b["kind"] != "pedestrian":
                continue
            if only_controlled and a["id"] not in controlled and b["id"] not in controlled:
                continue
            t = time_to_collision(a, b)
            if np.isfinite(t) and t > 0:
                log.ttc.append((step, *sorted((a["id"], b["id"])), t))
    # hard braking and lanes (moving vehicles only)
    for s in movers:
        if s["kind"] != "vehicle" or (only_controlled and s["id"] not in controlled):
            continue
        v = np.hypot(s["vx"], s["vy"])
        if s["id"] in prev_speed:
            acc = (v - prev_speed[s["id"]]) / dt
            if acc < HARD_BRAKE:
                log.hard_brakes.append((step, s["id"], acc))
        if roadmap is not None and check_lanes and v > 1.0:
            if not roadmap.on_road(s["x"], s["y"]):
                log.offroad.append((step, s["id"]))
            log.lane_checks += 1
            log.lane_ok += roadmap.lane_conforming(s["x"], s["y"], s["yaw"])
    return {s["id"]: np.hypot(s["vx"], s["vy"]) for s in movers}
