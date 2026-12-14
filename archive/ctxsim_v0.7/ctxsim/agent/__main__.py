"""Command line.

  python -m ctxsim.agent demo                         # synthetic drunk-driver crash, end to end
  python -m ctxsim.agent analyze clip.mp4 --m-per-px 0.1 --describe "night, wet road"
  python -m ctxsim.agent recall --db scenario_memory.db
  python -m ctxsim.agent feedback --db scenario_memory.db --event 3 --action defensive --crashed 0
"""
import argparse
import os

from . import Calibration, ScenarioAgent, ScenarioMemory


def main():
    ap = argparse.ArgumentParser(prog="ctxsim.agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "analyze"):
        p = sub.add_parser(name)
        if name == "analyze":
            p.add_argument("video")
            p.add_argument("--m-per-px", type=float, default=0.1)
            p.add_argument("--road-angle", type=float, default=0.0)
            p.add_argument("--detector", default="motion", choices=["motion", "yolo"])
        p.add_argument("--describe", default="", help="free text: night, wet, 50 mph ...")
        p.add_argument("--db", default="scenario_memory.db")
        p.add_argument("--out", default="agent_out")
        p.add_argument("--reasoner", default="rules", choices=["rules", "anthropic", "ollama"])
        p.add_argument("--futures", type=int, default=1000)
    r = sub.add_parser("recall"); r.add_argument("--db", default="scenario_memory.db")
    f = sub.add_parser("feedback")
    f.add_argument("--db", default="scenario_memory.db"); f.add_argument("--event", type=int, required=True)
    f.add_argument("--action", required=True); f.add_argument("--crashed", type=int, required=True)
    f.add_argument("--note", default="")
    a = ap.parse_args()

    if a.cmd in ("demo", "analyze"):
        from .counterfactual import FutureSpec
        agent = ScenarioAgent(a.db, reasoner=a.reasoner, spec=FutureSpec(n=a.futures))
        if a.cmd == "demo":
            from .synth import make_video
            os.makedirs(a.out, exist_ok=True)
            path = os.path.join(a.out, "synthetic_drunk_crash.mp4")
            cal, _ = make_video(path)
            rep = agent.analyze_video(path, cal, description=a.describe or "night, dry road",
                                      warmup_frames=5)
        else:
            rep = agent.analyze_video(a.video, Calibration(m_per_px=a.m_per_px, road_angle_deg=a.road_angle),
                                      description=a.describe, detector=a.detector)
        rep.save(a.out)
        print(rep.text)
        print(f"\nReport: {os.path.join(a.out, 'report.md')}   memory: {a.db} ({agent.memory.count()} events)")
    elif a.cmd == "recall":
        m = ScenarioMemory(a.db)
        for row in m.db.execute("SELECT id, source, event_type, chosen_action FROM events ORDER BY id"):
            print(row)
        for row in m.db.execute("SELECT event_id, text FROM lessons ORDER BY id"):
            print("lesson", row)
    elif a.cmd == "feedback":
        ScenarioMemory(a.db).add_feedback(a.event, a.action, bool(a.crashed), a.note)
        print("stored")


if __name__ == "__main__":
    main()
