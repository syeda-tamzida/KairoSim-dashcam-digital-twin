"""Command line.

  python -m pghsim replay LOG_DIR --out results/
      Replay the real log on the HD map, run the safety checks, render a
      bird's-eye video and check the gate (vehicles stay in lanes).

  python -m pghsim whatif LOG_DIR --out results/ [--agent ID] [--reaction 1.0]
      Hand one real vehicle to a simulated IDM driver and compare with what
      really happened.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import IDMParams, RoadMap, Simulator, load_av2_log, make_idm
from .render import BEVRenderer

GATE_LANE_CONFORMITY = 0.90


def _load(log_dir):
    roadmap = RoadMap.from_av2_json(os.path.join(log_dir, "map"))
    sc = load_av2_log(log_dir)
    if "_PIT_" in os.path.basename(roadmap.source) or "PIT" in os.path.basename(roadmap.source):
        sc.city = "Pittsburgh"
    return roadmap, sc


def _describe(sc):
    kinds = {}
    for a in sc.agents:
        key = "parked vehicle" if a.parked else a.kind
        kinds[key] = kinds.get(key, 0) + 1
    ego = sc.ego
    dist = float(np.sum(np.hypot(np.diff(ego.x), np.diff(ego.y))))
    return {"steps": sc.n_steps, "duration_s": round(sc.n_steps * sc.dt, 1), "dt_s": round(sc.dt, 3),
            "ego_distance_m": round(dist, 1), "agents": kinds}


def cmd_replay(args):
    os.makedirs(args.out, exist_ok=True)
    roadmap, sc = _load(args.log_dir)
    sc.save(os.path.join(args.out, "scenario.npz"))
    out, log = Simulator(sc, roadmap).run()
    summ = log.summary(sc.dt)
    lc = summ["lane_conformity"]
    gate = {"lane_conformity": lc, "threshold": GATE_LANE_CONFORMITY,
            "pass": lc is not None and lc >= GATE_LANE_CONFORMITY}
    report = {"log": os.path.basename(os.path.normpath(args.log_dir)), "city": sc.city,
              "map": os.path.basename(roadmap.source), "lanes": len(roadmap.lanes),
              "crossings": len(roadmap.crossings), "scenario": _describe(sc), "events": summ, "gate": gate}
    with open(os.path.join(args.out, "replay_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if not args.no_video:
        r = BEVRenderer(roadmap, px_per_m=args.scale)
        r.video(out, os.path.join(args.out, "replay_bev.mp4"),
                title=f"Real log replay - {sc.city or 'Argoverse'} {report['log'][:8]}", events=log)
        print("video:", os.path.join(args.out, "replay_bev.mp4"))


def _pick_agent(sc, roadmap, start):
    """Default: the moving vehicle that spends most time on a lane near the ego."""
    best, best_n = None, 0
    for a in sc.agents:
        if a.is_ego or a.kind != "vehicle" or a.parked or not a.valid[start]:
            continue
        if roadmap.best_lane(a.x[start], a.y[start], a.yaw[start]) is None:
            continue
        n = int(np.sum(a.valid[start:] & (a.speed[start:] > 1.0)))
        if n > best_n:
            best, best_n = a.id, n
    return best


def cmd_whatif(args):
    os.makedirs(args.out, exist_ok=True)
    roadmap, sc = _load(args.log_dir)
    start = args.start
    aid = args.agent or _pick_agent(sc, roadmap, start)
    if aid is None:
        raise SystemExit("no moving vehicle on a lane at the start step; try --start")
    a = sc.by_id(aid)
    params = IDMParams(v0=max(float(np.nanmax(a.speed[a.valid])), 5.0), reaction_time=args.reaction)
    pol = make_idm(sc, roadmap, aid, start, params)
    real, real_log = Simulator(sc, roadmap, start_step=start).run()
    simulator = Simulator(sc, roadmap, {aid: pol}, start_step=start)
    sim, sim_log = simulator.run()
    sa, ra = sim.by_id(aid), real.by_id(aid)
    both = sa.valid & ra.valid
    err = np.hypot(sa.x - ra.x, sa.y - ra.y)[both]
    report = {"agent": aid, "category": a.category, "start_step": start, "reaction_time_s": args.reaction,
              "idm": params.__dict__,
              "position_error_vs_real_m": {"mean": round(float(err.mean()), 2), "final": round(float(err[-1]), 2)},
              "crashed_at_s": (None if aid not in simulator.crashed
                               else round((simulator.crashed[aid] - start) * sc.dt, 1)),
              "real_events": real_log.summary(sc.dt), "simulated_events": sim_log.summary(sc.dt)}
    with open(os.path.join(args.out, f"whatif_{aid}.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if not args.no_video:
        r = BEVRenderer(roadmap, px_per_m=args.scale)
        p = os.path.join(args.out, f"whatif_{aid}.mp4")
        who = "the camera car" if aid == "AV" else f"vehicle {aid}"
        r.video(sim, p, title=f"What if {who} had a simulated driver (reaction {args.reaction:.1f} s)",
                controlled=(aid,), ghost=real, events=sim_log, step_offset=start)
        print("video:", p)


def main():
    ap = argparse.ArgumentParser(prog="pghsim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("replay", "whatif"):
        p = sub.add_parser(name)
        p.add_argument("log_dir")
        p.add_argument("--out", default="results")
        p.add_argument("--scale", type=float, default=9.0, help="pixels per metre")
        p.add_argument("--no-video", action="store_true")
        if name == "whatif":
            p.add_argument("--agent", default=None)
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--reaction", type=float, default=0.0)
    args = ap.parse_args()
    {"replay": cmd_replay, "whatif": cmd_whatif}[args.cmd](args)


if __name__ == "__main__":
    main()
