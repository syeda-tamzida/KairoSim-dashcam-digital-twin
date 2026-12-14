import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import make_synthetic as syn  # noqa: E402
from pghsim import IDMParams, RoadMap, Scenario, Simulator, load_av2_log, make_idm  # noqa: E402
from pghsim.policies import VehicleState, bicycle_step  # noqa: E402


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    d = tmp_path_factory.mktemp("log")
    syn.write(str(d))
    return str(d)


@pytest.fixture(scope="module")
def world(log):
    return RoadMap.from_av2_json(os.path.join(log, "map")), load_av2_log(log)


def test_map_loads(world):
    rm, _ = world
    assert len(rm.lanes) == 40
    assert len(rm.crossings) == 1
    x, y = syn.to_city(30.0, -5.4)
    lid, s, lat, herr = rm.best_lane(x, y, syn.THETA)
    assert lid == 2001 and abs(lat) < 1e-6 and herr < 1e-6
    # wrong direction is rejected for this lane
    hit = rm.best_lane(x, y, syn.THETA + np.pi)
    assert hit is None or hit[0] != 2001


def test_route_follows_successors(world):
    rm, _ = world
    route = rm.route_from(2000, 5.0, 200.0)
    assert route.length > 195
    x, y, h = route.point_at(100.0)
    rx, ry = syn.to_city(105.0, -5.4)
    assert np.hypot(x - rx, y - ry) < 1e-6 and abs(h - syn.THETA) < 1e-9


def test_frames_transform_to_city(world):
    _, sc = world
    ego = sc.ego
    ex, ey = syn.to_city(20.0, -5.4)
    assert abs(ego.x[0] - ex) < 1e-6 and abs(ego.y[0] - ey) < 1e-6
    lead = sc.by_id("lead0000")
    lx, ly = syn.to_city(45.0, -5.4)
    assert abs(lead.x[0] - lx) < 1e-6 and abs(lead.y[0] - ly) < 1e-6
    assert abs(lead.yaw[0] - syn.THETA) < 1e-9
    assert abs(lead.speed[10] - 10.0) < 0.05


def test_classification(world):
    _, sc = world
    assert sc.by_id("park0000").parked
    assert not sc.by_id("lead0000").parked
    assert sc.by_id("pede0000").kind == "pedestrian"
    assert sc.by_id("cone0000").kind == "static"


def test_replay_gate_and_events(world):
    rm, sc = world
    _, log = Simulator(sc, rm).run()
    s = log.summary(sc.dt)
    assert s["collisions"] == 0
    assert s["lane_conformity"] >= 0.99
    assert s["offroad_vehicle_steps"] == 0
    assert s["hard_brake_events"] >= 2       # lead and ego both brake at -4 m/s^2


def test_save_load_roundtrip(world, tmp_path):
    _, sc = world
    p = tmp_path / "sc.npz"
    sc.save(str(p))
    sc2 = Scenario.load(str(p))
    assert sc2.n_steps == sc.n_steps and len(sc2.agents) == len(sc.agents)
    assert np.allclose(sc2.ego.x, sc.ego.x)
    assert sc2.by_id("park0000").parked


def test_bicycle_straight_and_turn():
    s = VehicleState(0, 0, 0, 10.0)
    for _ in range(10):
        s = bicycle_step(s, 0.0, 0.0, 2.8, 0.1)
    assert abs(s.x - 10.0) < 1e-9 and abs(s.y) < 1e-12
    s = VehicleState(0, 0, 0, 5.0)
    for _ in range(30):
        s = bicycle_step(s, 0.0, 0.3, 2.8, 0.1)
    assert s.yaw > 0.5 and s.y > 0          # left steer turns left
    s = VehicleState(0, 0, 0, 1.0)
    s = bicycle_step(s, -100.0, 0.0, 2.8, 0.1)
    assert abs(s.v - 0.2) < 1e-9             # braking capped at -8 m/s^2
    s = bicycle_step(s, -8.0, 0.0, 2.8, 0.1)
    assert s.v == 0.0                        # never reverses


def test_idm_driver_stops_behind_lead(world):
    rm, sc = world
    pol = make_idm(sc, rm, "AV", 0, IDMParams(v0=10.0))
    out, log = Simulator(sc, rm, {"AV": pol}).run()
    s = log.summary(sc.dt)
    assert s["collisions"] == 0
    ego, lead = out.ego, out.by_id("lead0000")
    gap = np.hypot(lead.x[-1] - ego.x[-1], lead.y[-1] - ego.y[-1]) - (ego.length + lead.length) / 2
    assert 0.5 < gap < 15.0
    assert ego.speed[-1] < 0.5
    # stays in its lane the whole time
    assert s["lane_conformity"] >= 0.99


def test_reaction_delay_raises_risk(world):
    rm, sc = world
    res = {}
    for rt in (0.0, 2.0):
        pol = make_idm(sc, rm, "AV", 0, IDMParams(v0=10.0, T=0.8, reaction_time=rt))
        out, log = Simulator(sc, rm, {"AV": pol}).run()
        e, l = out.ego, out.by_id("lead0000")
        gaps = np.hypot(l.x - e.x, l.y - e.y) - (e.length + l.length) / 2
        res[rt] = (gaps.min(), log.summary(sc.dt))
    assert res[2.0][0] < res[0.0][0]          # slower reaction -> closer approach


def test_recorded_overlap_is_contact_not_collision():
    from pghsim.metrics import EventLog, check_step
    a = {"id": "A", "kind": "vehicle", "parked": False, "x": 0.0, "y": 0.0, "yaw": 0.0,
         "vx": 5.0, "vy": 0.0, "length": 4.5, "width": 1.9}
    b = dict(a, id="B", x=3.0)                       # overlaps A by 1.5 m
    log = EventLog()
    check_step(0, [a, b], {}, None, log, 0.1)
    assert log.collisions == [] and len(log.contacts) == 1
    log = EventLog()
    check_step(0, [a, b], {}, None, log, 0.1, controlled={"A"})
    assert len(log.collisions) == 1


def test_rider_and_device_are_one_road_user():
    from pghsim.metrics import EventLog, check_step
    from pghsim.scenario import kind_of
    assert kind_of("BICYCLE") == "device" and kind_of("BICYCLIST") == "cyclist"
    rider = {"id": "R", "kind": "cyclist", "parked": False, "x": 0.0, "y": 0.0, "yaw": 0.0,
             "vx": 4.0, "vy": 0.0, "length": 1.8, "width": 0.7}
    bike = dict(rider, id="B", kind="device")
    log = EventLog()
    check_step(0, [rider, bike], {}, None, log, 0.1, controlled={"R"})
    assert log.collisions == [] and log.contacts == [] and log.ttc == []
