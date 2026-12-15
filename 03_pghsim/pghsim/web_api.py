"""Entry point for the browser build (Pyodide): one function, JSON in, JSON out.

    run(settings_json) -> result_json

settings (all optional; real values are the defaults):
  cam_reaction        camera car reaction time, s                 1.4   (0.2 .. 2.5)
  cam_distract        camera car eyes off the road, s             0     (0 .. 3)
  cam_distract_start  when the glance starts, s                   7.0   (0 .. 14)
  cam_speed           camera car desired speed, m/s               11    (6 .. 16)
  cam_friction_aware  camera car plans braking for the road grip  false
  friction            tyre-road friction, all cars                0.9   (0.15 .. 0.9)
  mar_stop            maroon car stops this many m earlier        0     (-10 .. 0, negative = earlier)
  suv_speed           white SUV speed factor                      1.0   (0.7 .. 1.6)
  suv_yields          white SUV yields to crossing pedestrians    true
  ped_delay           pedestrian start shift, s                   0     (-4 .. 4)
  ped_speed           pedestrian speed factor                     1.0   (0.6 .. 1.6)
"""
from __future__ import annotations

import json

import numpy as np

from .reactive import CarFollower, DriverParams, TrackDriver, Walker
from .scenario import Scenario
from .sim import Simulator
from .whatif import min_gap

SUV, MAR, PED = "d73dc255", "94dede14", "dfaf0eb4"
NAMES = {"AV": "camera car", MAR: "maroon car", SUV: "white SUV", PED: "pedestrian"}
CAM_FIT = dict(T=0.5, b=1.5, s0=4.0, reaction_time=1.4, a=1.5, v0=11.0)
RANGES = {"cam_reaction": (0.2, 2.5, 1.4), "cam_distract": (0.0, 3.0, 0.0), "cam_distract_start": (0.0, 14.0, 7.0),
          "cam_speed": (6.0, 16.0, 11.0), "friction": (0.15, 0.9, 0.9), "mar_stop": (-10.0, 0.0, 0.0),
          "suv_speed": (0.7, 1.6, 1.0), "ped_delay": (-4.0, 4.0, 0.0), "ped_speed": (0.6, 1.6, 1.0)}
FLAGS = {"cam_friction_aware": False, "suv_yields": True}
_SC = None


def load(path):
    """Loads the scene: an .npz saved by Scenario.save, or the browser's scene_states.json."""
    global _SC
    if path.endswith(".json"):
        from .scenario import Agent
        d = json.load(open(path))
        agents = [Agent(m["id"], m["kind"], m["category"], m["length"], m["width"],
                        *[np.array(m[k], float) for k in ("x", "y", "yaw", "vx", "vy")],
                        np.array(m["valid"], bool), m["is_ego"], m["parked"]) for m in d["agents"]]
        _SC = Scenario(d["name"], d["dt"], d["t0_ns"], agents, d.get("city", ""))
    else:
        _SC = Scenario.load(path)
    return len(_SC.agents)


def clean(settings: dict) -> tuple[dict, list]:
    """Clamp to the allowed ranges; report what was changed or ignored."""
    out, notes = {}, []
    for k, (lo, hi, d) in RANGES.items():
        v = settings.get(k, d)
        try:
            v = float(v)
        except (TypeError, ValueError):
            notes.append(f"{k}: not a number, used {d}"); v = d
        if not lo <= v <= hi:
            notes.append(f"{k}: {v} outside {lo}..{hi}, clamped")
            v = min(max(v, lo), hi)
        out[k] = v
    for k, d in FLAGS.items():
        out[k] = bool(settings.get(k, d))
    for k in settings:
        if k not in RANGES and k not in FLAGS:
            notes.append(f"{k}: not a setting of this scene, ignored")
    return out, notes


def run(settings_json: str) -> str:
    return json.dumps(simulate(json.loads(settings_json or "{}"))[1])


def simulate(settings: dict):
    """Runs the scene with these settings; returns (simulated scenario, result dict)."""
    sc = _SC
    f, notes = clean(settings)
    mu = f["friction"]
    cam = DriverParams(**{**CAM_FIT, "reaction_time": f["cam_reaction"], "v0": f["cam_speed"], "friction": mu,
                          "friction_aware": f["cam_friction_aware"],
                          "distraction": (f["cam_distract_start"], f["cam_distract_start"] + f["cam_distract"])
                          if f["cam_distract"] > 0 else None})
    suv = DriverParams(reaction_time=1.0, friction=mu, anticipation=False, yield_to_vru=f["suv_yields"])
    mar = DriverParams(reaction_time=1.0, friction=mu, anticipation=False)
    pols = {"AV": CarFollower(sc.ego, 0, sc.dt, cam),
            MAR: TrackDriver(sc.by_id(MAR), 0, sc.dt, mar, stop_shift=f["mar_stop"]),
            SUV: TrackDriver(sc.by_id(SUV), 0, sc.dt, suv, speed_factor=f["suv_speed"]),
            PED: Walker(sc.by_id(PED), 0, sc.dt, start_delay=f["ped_delay"], speed_factor=f["ped_speed"])}
    sim = Simulator(sc, None, pols, check_lanes=False, only_controlled_pairs=True)
    out, log = sim.run()

    hits, seen = [], set()
    for k, a, b in log.collisions:
        if (a, b) in seen:
            continue
        seen.add((a, b))
        A, B = out.by_id(a), out.by_id(b)
        j = k - sim.start
        hits.append({"t": round(k * sc.dt, 1), "a": a, "b": b,
                     "who": " + ".join(sorted((NAMES.get(a, "recorded road user " + a), NAMES.get(b, "recorded road user " + b)))),
                     "impact_speed": round(float(np.hypot(A.vx[j] - B.vx[j], A.vy[j] - B.vy[j])), 2),
                     "x": round(float(0.5 * (A.x[j] + B.x[j])), 2), "y": round(float(0.5 * (A.y[j] + B.y[j])), 2),
                     "replay_only": a not in NAMES or b not in NAMES})
    ttc = [(t, a, b) for _, a, b, t in log.ttc if a in NAMES or b in NAMES]
    tmin = min(ttc) if ttc else None
    tracks = {}
    for aid in NAMES:
        A = out.by_id(aid)
        tracks[aid] = [[round(float(x), 2), round(float(y), 2), round(float(h), 3), int(v)]
                       for x, y, h, v in zip(A.x, A.y, A.yaw, A.valid)]
    speed_cam = [round(float(v), 2) for v in out.ego.speed]
    res = {"settings": f, "notes": notes, "collisions": hits,
           "gap_m": {"camera car - maroon car": round(min_gap(out.ego, out.by_id(MAR)), 2),
                     "white SUV - pedestrian": round(min_gap(out.by_id(SUV), out.by_id(PED)), 2),
                     "white SUV - camera car": round(min_gap(out.by_id(SUV), out.ego), 2)},
           "min_ttc": None if tmin is None else {"s": round(tmin[0], 2), "between": " + ".join(
               sorted((NAMES.get(tmin[1], "road user " + tmin[1]), NAMES.get(tmin[2], "road user " + tmin[2]))))},
           "camera_car_speed": speed_cam, "tracks": tracks, "dt": sc.dt}
    return out, res
