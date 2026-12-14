import numpy as np
import pytest

from ctxsim.agent import (STATES, FutureSpec, Scenario, ScenarioAgent, ScenarioMemory, RuleReasoner,
                          extract_tracks, find_events, infer_driver_state, run_futures, weave_baseline)
from ctxsim.agent.impairment import sample_lapses
from ctxsim.agent.counterfactual import simulate_pair


def hard_brake_scenario(headway=0.9, v=17.0, decel=6.5, dt=0.1):
    t = np.arange(0, 6, dt)
    lv = np.where(t < 2, v, np.maximum(v - decel * (t - 2), 0))
    lx = 40 + np.cumsum(lv) * dt
    fx = lx[0] - 4.5 - headway * v + v * t        # follower path not used for futures
    feats = dict(v_follower0=v, v_leader0=v, gap0=headway * v, headway0=headway, leader_peak_decel=decel,
                 follower_speed_sd=0.1, follower_weave_sd=0.2)
    return Scenario("hard_brake", 2.0, 0, 1, t, lx, lv, fx, np.full(len(t), v), np.full(len(t), 1.8),
                    features=feats, context={"mu": 0.8, "speed_limit": 25, "weave_baseline": 0.2})


def test_lapse_rate_and_duration():
    rng = np.random.default_rng(0)
    m = sample_lapses(STATES["drowsy"], 400, 6000, 0.1, rng)     # 10 min
    assert 0.02 < m.mean() < 0.4
    assert not sample_lapses(STATES["sober"], 10, 100, 0.1, rng).any()


def test_impaired_states_crash_more_and_cav_in_seat_helps():
    sc = hard_brake_scenario()
    p = {}
    for s in ("sober", "texting", "drowsy"):
        r = simulate_pair(sc, STATES[s], 600, np.random.default_rng(1), extra_s=3.0)
        p[s] = r["crashed"].mean()
    assert p["texting"] > p["sober"] and p["drowsy"] > p["sober"]
    fut = run_futures(sc, {"sober": 0.5, "texting": 0.5}, FutureSpec(n=300))
    m = fut["mixture"]
    assert m["cav_in_seat_acc"]["p_crash"] < m["primary"]["p_crash"]
    assert m["defensive"]["p_crash"] <= m["cacc_v2x"]["p_crash"] + 1e-9


def test_memory_recall_and_feedback(tmp_path):
    sc = hard_brake_scenario()
    fut = run_futures(sc, {"sober": 1.0}, FutureSpec(n=100))
    mem = ScenarioMemory(str(tmp_path / "m.db"))
    eid = mem.add_event("test", sc, {"sober": 1.0}, fut, "acc")
    mem.add_feedback(eid, "acc", crashed=True)
    rec = mem.recommend(hard_brake_scenario(headway=1.0))
    assert rec["neighbours"] and rec["neighbours"][0][0] == eid
    assert "acc" in rec["actions"] and rec["actions"]["acc"]["b"] > 1.0


def test_rule_reasoner_context():
    c = RuleReasoner().context_from_text("2am, wet road, 50 mph, foggy")
    assert c["night"] == 1 and c["mu"] == pytest.approx(0.5) and c["visibility"] < 1
    assert c["speed_limit"] == pytest.approx(22.35, abs=0.1)


def test_video_to_crash_end_to_end(tmp_path):
    from ctxsim.agent.synth import make_video
    path = str(tmp_path / "v.mp4")
    cal, truth = make_video(path, seed=0)
    tr = extract_tracks(path, cal, warmup_frames=5)
    ev = find_events(tr, context={"weave_baseline": weave_baseline(tr)})
    crashes = [e for e in ev if e.event_type == "crash"]
    assert len(crashes) == 1
    assert abs(crashes[0].t_event - (truth["crash_t"] + truth["time_offset"])) < 0.5
    assert 8 < crashes[0].impact_speed < 17          # truth ~12 m/s
    agent = ScenarioAgent(str(tmp_path / "m.db"), spec=FutureSpec(n=200))
    rep = agent.analyze_tracks(tr, description="night")
    e = rep.events[0]
    assert 1 - e.inference["posterior"]["sober"] > 1 - e.inference["prior"]["sober"]   # suspicion goes up
    rep.save(str(tmp_path / "out"))
    assert (tmp_path / "out" / "report.md").exists()
