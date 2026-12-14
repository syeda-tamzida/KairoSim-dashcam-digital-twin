"""What if the white SUV (Argoverse track d73dc255) took its right turn differently?

Runs a baseline (the simulated driver reproducing the real turn) and variations
for two hidden factors, speed and road friction, then reports clearances,
time-to-collision and collisions for every pair that involves the SUV.

  PYTHONPATH=. python experiments/suv_whatif.py <log_dir> <out_dir> [--grid] [--video]
"""
import argparse
import json
import os

import numpy as np

from pghsim import RoadMap, Simulator, load_av2_log
from pghsim.metrics import time_to_collision
from pghsim.whatif import PathFollower, Variation, min_gap, to_pose_deltas

SUV = "d73dc255"
LEAD = "94dede14"     # maroon car stopped ahead of the camera car

VARIATIONS = [
    Variation("real_replay", "Real drive (recorded)", factor="none"),
    Variation("baseline", "Simulated driver, same turn", factor="none: checks the simulator"),
    Variation("fast_dry", "30% faster, dry road", speed_factor=1.3, friction=0.9, factor="speed"),
    Variation("faster_icy", "45% faster, icy road", speed_factor=1.45, friction=0.2, factor="speed + friction"),
    Variation("much_faster_icy", "60% faster, icy road", speed_factor=1.6, friction=0.2, factor="speed + friction"),
]


def suv_ttc(out, k):
    s = out.by_id(SUV)
    if not s.valid[k]:
        return np.inf, None
    me = dict(x=s.x[k], y=s.y[k], yaw=s.yaw[k], vx=s.vx[k], vy=s.vy[k], length=s.length, width=s.width)
    best = (np.inf, None)
    for a in out.agents:
        if a.id == SUV or not a.valid[k] or a.kind in ("static", "device"):
            continue
        o = dict(x=a.x[k], y=a.y[k], yaw=a.yaw[k], vx=a.vx[k], vy=a.vy[k], length=a.length, width=a.width)
        t = time_to_collision(me, o)
        if 0 < t < best[0]:
            best = (t, a.id)
    return best


def run(sc, rm, var, start, real):
    if var.name == "real_replay":
        out, log, crashed = real[0], real[1], {}
    else:
        pol = PathFollower(sc.by_id(SUV), start, sc.dt, var)
        sim = Simulator(sc, rm, {SUV: pol}, start_step=start)
        out, log = sim.run()
        crashed = sim.crashed
    s, r = out.by_id(SUV), real[0].by_id(SUV)
    ttcs = [suv_ttc(out, k) for k in range(out.n_steps)]
    tmin, partner = min(ttcs, key=lambda x: x[0])
    hits = sorted({(b if a == SUV else a) for _, a, b in log.collisions if SUV in (a, b)})
    m = s.valid & r.valid
    return out, {
        "name": var.name, "label": var.label, "hidden_factor": var.factor,
        "speed_factor": var.speed_factor, "friction": var.friction,
        "clearance_to_camera_car_m": round(min_gap(s, out.ego), 2),
        "clearance_to_maroon_car_m": round(min_gap(s, out.by_id(LEAD)), 2),
        "min_ttc_s": None if np.isinf(tmin) else round(tmin, 1),
        "min_ttc_with": partner,
        "ttc_under_1p5s": bool(tmin < 1.5),
        "collides_with": ["camera car" if h == "AV" else ("maroon car" if h == LEAD else
                          f"{sc.by_id(h).kind} {h}") for h in hits],
        "crash_time_s": None if SUV not in crashed else round(crashed[SUV] * sc.dt, 1),
        "max_shift_from_real_m": round(float(np.hypot(s.x - r.x, s.y - r.y)[m].max()), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--grid", action="store_true", help="also scan speed x friction")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sc = load_av2_log(a.log_dir)
    rm = RoadMap.from_av2_json(os.path.join(a.log_dir, "map"))
    start = int(np.flatnonzero(sc.by_id(SUV).valid)[0])
    real = Simulator(sc, rm, start_step=start).run()

    results, outs = [], {}
    for var in VARIATIONS:
        out, res = run(sc, rm, var, start, real)
        results.append(res)
        outs[var.name] = out
        print(json.dumps(res))
        # per-step poses (city frame) and corrections relative to the real SUV, for 3D rendering
        s, r = out.by_id(SUV), real[0].by_id(SUV)
        deltas = to_pose_deltas(r, s)
        poses = {"start_step": start, "dt": sc.dt, "t0_ns": int(out.t0_ns), "suv_track": SUV,
                 "steps": [None if not s.valid[k] else
                           {"x": float(s.x[k]), "y": float(s.y[k]), "yaw": float(s.yaw[k]),
                            "delta_obj": deltas[k]} for k in range(out.n_steps)]}
        with open(os.path.join(a.out_dir, f"suv_path_{var.name}.json"), "w") as f:
            json.dump(poses, f)

    if a.grid:
        grid = []
        for mu in (0.9, 0.7, 0.5, 0.3, 0.2, 0.15):
            for sf in (1.0, 1.15, 1.3, 1.45, 1.6, 1.8, 2.0):
                _, res = run(sc, rm, Variation("g", "g", speed_factor=sf, friction=mu), start, real)
                grid.append(res)
                print(f"mu {mu:4} x{sf:4}: clearance {res['clearance_to_camera_car_m']:6} ttc {res['min_ttc_s']} hits {res['collides_with']}")
        with open(os.path.join(a.out_dir, "grid_speed_friction.json"), "w") as f:
            json.dump(grid, f, indent=1)

    with open(os.path.join(a.out_dir, "suv_whatif_results.json"), "w") as f:
        json.dump(results, f, indent=1)

    if a.video:
        from pghsim.render import BEVRenderer
        r = BEVRenderer(rm, px_per_m=12.0)
        for var in VARIATIONS[1:]:
            out = outs[var.name]
            r.video(out, os.path.join(a.out_dir, f"bev_{var.name}.mp4"),
                    title=f"What if: {var.label}", controlled=(SUV,), ghost=real[0], follow="AV")


if __name__ == "__main__":
    main()
