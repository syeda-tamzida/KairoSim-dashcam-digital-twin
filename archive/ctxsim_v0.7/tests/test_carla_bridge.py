"""Tests for the CARLA bridge without CARLA: pure helpers + a fake-CARLA smoke run."""
import sys, math, types, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from ctxsim.carla_bridge import (pure_pursuit_steer, route_leader, accel_to_pedals,
                                 HumanPerception, sample_drivers)


def test_steer_signs():
    assert pure_pursuit_steer(0, 0, 0, 10, 0, 2.8, 1.2) == 0
    assert pure_pursuit_steer(0, 0, 0, 10, 3, 2.8, 1.2) > 0      # target to the left (+y) -> positive
    assert pure_pursuit_steer(0, 0, 0, 10, -3, 2.8, 1.2) < 0


def test_route_leader_picks_nearest_on_route():
    route = np.c_[np.arange(0, 80, 2.0), np.zeros(40)]
    s = np.arange(0, 80, 2.0)
    others = np.array([[30, 0.5], [12, 4.0], [50, 0.0], [-5, 0.0]])   # on route, adjacent lane, further, behind
    j, d = route_leader(route, s, others)
    assert j == 0 and abs(d - 30) < 2.1


def test_pedals():
    thr, brk, _ = accel_to_pedals(2.0, 0.0, 10, 0.0, 0.05)
    assert thr > 0 and brk == 0
    thr, brk, _ = accel_to_pedals(-4.0, 0.0, 10, 0.0, 0.05)
    assert brk > 0 and thr == 0
    assert accel_to_pedals(-0.5, 0.0, 0.1, 0.0, 0.05)[1] == 1.0       # hold at standstill


def _plant(thr, brk, v, dt):
    a = 3.0 * thr - 8.0 * brk - 0.15
    return max(0.0, v + a * dt), a


def test_closed_loop_hard_stop_no_collision():
    """Follower behind a leader that brakes hard to a stop: no crash, settles at a gap."""
    dt = 0.05
    p = {"T": 1.2, "s0": 2.0, "a": 1.5, "b": 2.0, "tau_r": 0.9, "j_max": 5.0}
    for seed in range(5):
        perc = HumanPerception(p["tau_r"], dt, visibility=0.6, novice=True, seed=seed)
        xl, vl, xf, vf, a_cmd, integ, a_meas = 40.0, 15.0, 0.0, 15.0, 0.0, 0.0, 0.0
        min_gap = 1e9
        for k in range(int(40 / dt)):
            t = k * dt
            vl = max(0.0, vl - 7.0 * dt) if 5 < t < 8 else vl
            xl += vl * dt
            gap = xl - xf - 4.5
            min_gap = min(min_gap, gap)
            a_des = perc.desired_accel(vf, gap, vl, p, v0=16.0, b_max=8.0)
            jm = 40 if a_des < -3 else p["j_max"]
            a_cmd = float(np.clip(a_cmd + np.clip(a_des - a_cmd, -jm * dt, jm * dt), -8, 3.5))
            thr, brk, integ = accel_to_pedals(a_cmd, a_meas, vf, integ, dt)
            vf, a_meas = _plant(thr, brk, vf, dt)
            xf += vf * dt
        assert min_gap > 0.5, f"seed {seed}: collision (min gap {min_gap:.2f})"
        assert vf < 0.3 and 1.0 < gap < 8.0


def test_sample_drivers_mix():
    d = sample_drivers(300, "dense_old_core", seed=1)
    groups = {g: sum(x.group == g for x in d) for g in ["older", "novice", "hurried", "other"]}
    assert groups["novice"] > 20 and groups["older"] > 10
    old = np.mean([x.params["tau_r"] for x in d if x.group == "older"])
    mid = np.mean([x.params["tau_r"] for x in d if x.group == "other"])
    assert old > mid


# ---------------------------------------------------------------- fake CARLA
def _fake_carla(n_lane_points=2000):
    c = types.ModuleType("carla")

    class Location:
        def __init__(self, x=0.0, y=0.0, z=0.0): self.x, self.y, self.z = x, y, z
        def distance(self, o): return math.hypot(self.x - o.x, self.y - o.y)
        def __add__(self, o): return Location(self.x + o.x, self.y + o.y, self.z + o.z)

    class Rotation:
        def __init__(self, pitch=0.0, yaw=0.0, roll=0.0): self.pitch, self.yaw, self.roll = pitch, yaw, roll

    class Transform:
        def __init__(self, location=None, rotation=None):
            self.location, self.rotation = location or Location(), rotation or Rotation()
        def get_forward_vector(self):
            r = math.radians(self.rotation.yaw); return Location(math.cos(r), math.sin(r), 0)

    class Waypoint:
        def __init__(self, x): self.x = x; self.transform = Transform(Location(x, 0))
        def next(self, d): return [Waypoint(self.x + d)] if self.x + d < n_lane_points else []

    class Vec:
        def __init__(self, x=0.0, y=0.0, z=0.0): self.x, self.y, self.z = x, y, z

    class Wheel:
        def __init__(self, x): self.max_steer_angle = 70.0; self.position = Vec(x * 100, 0, 0)
        @property
        def pos(self): return self.position

    Vec.distance = lambda self, o: math.hypot(self.x - o.x, self.y - o.y)

    class Vehicle:
        type_id = "vehicle.test"
        def __init__(self, i, x):
            self.id, self.x, self.v, self.ctrl = i, x, 8.0, None
            self.bounding_box = types.SimpleNamespace(extent=Vec(2.25, 0.9, 0.7))
        def get_location(self): return Location(self.x, 0)
        def get_velocity(self): return Vec(self.v, 0)
        def get_transform(self): return Transform(Location(self.x, 0), Rotation())
        def get_physics_control(self): return types.SimpleNamespace(wheels=[Wheel(1.4), Wheel(1.4), Wheel(-1.4), Wheel(-1.4)])
        def get_traffic_light(self): return None
        def get_speed_limit(self): return 50.0

    class Settings: synchronous_mode = False; fixed_delta_seconds = None

    class Sensor:
        def listen(self, f): pass
        def stop(self): pass
        id = 999999

    class World:
        def __init__(self):
            self.vehicles = {}
            self._map = types.SimpleNamespace(name="FakeStraight",
                                              get_waypoint=lambda loc: Waypoint(loc.x),
                                              get_spawn_points=lambda: [Transform(Location(20.0 * i, 0)) for i in range(40)])
        def get_map(self): return self._map
        def get_settings(self): return Settings()
        def apply_settings(self, s): pass
        def get_blueprint_library(self):
            bp = types.SimpleNamespace(has_attribute=lambda k: False, set_attribute=lambda *a: None)
            return types.SimpleNamespace(filter=lambda p: [bp], find=lambda k: bp)
        def get_actor(self, i): return self.vehicles[i]
        def spawn_actor(self, *a, **k): return Sensor()
        def get_spectator(self): return types.SimpleNamespace(set_transform=lambda t: None)
        def tick(self):
            for v in self.vehicles.values():
                if v.ctrl is not None:
                    a = 3.0 * v.ctrl.throttle - 8.0 * v.ctrl.brake
                    v.v = max(0.0, v.v + a * 0.05)
                v.x += v.v * 0.05

    world = World()

    class Client:
        def __init__(self, h, p): pass
        def set_timeout(self, t): pass
        def get_world(self): return world
        def load_world(self, t): return world
        def get_trafficmanager(self, p):
            return types.SimpleNamespace(set_synchronous_mode=lambda b: None, set_random_device_seed=lambda s: None,
                                         vehicle_percentage_speed_difference=lambda v, x: None)
        def apply_batch_sync(self, batch, tick):
            out = []
            for i, cmd in enumerate(batch):
                vid = 100 + i; world.vehicles[vid] = Vehicle(vid, cmd.tr.location.x)
                out.append(types.SimpleNamespace(error="", actor_id=vid))
            return out
        def apply_batch(self, cmds):
            for cmd in cmds:
                if hasattr(cmd, "ctrl"): world.vehicles[cmd.vid].ctrl = cmd.ctrl

    class SpawnActor:
        def __init__(self, bp, tr): self.tr = tr
        def then(self, x): return self

    class ApplyVehicleControl:
        def __init__(self, vid, ctrl): self.vid, self.ctrl = vid, ctrl

    class VehicleControl:
        def __init__(self, throttle=0.0, steer=0.0, brake=0.0): self.throttle, self.steer, self.brake = throttle, steer, brake

    c.Client, c.Location, c.Rotation, c.Transform, c.VehicleControl = Client, Location, Rotation, Transform, VehicleControl
    c.command = types.SimpleNamespace(SpawnActor=SpawnActor, ApplyVehicleControl=ApplyVehicleControl,
                                      SetAutopilot=lambda *a: None, FutureActor=None,
                                      DestroyActor=lambda i: types.SimpleNamespace())
    return c, world


def test_fake_carla_run(tmp_path, monkeypatch):
    fake, world = _fake_carla()
    monkeypatch.setitem(sys.modules, "carla", fake)
    from ctxsim.carla_bridge import run
    from ctxsim.probe import load_probe_csv
    out = tmp_path / "run.csv"
    _, collisions = run(n_vehicles=12, minutes=1.0, warmup_s=5.0, out_csv=str(out), seed=3)
    trips = load_probe_csv(str(out))
    assert len(trips) == 12
    xs = sorted(world.vehicles.values(), key=lambda v: v.x)
    gaps = [b.x - a.x - 4.5 for a, b in zip(xs, xs[1:])]
    assert min(gaps) > 0, "vehicles overlapped in the fake run"
    speeds = [v.v for v in xs]
    assert 5 < np.mean(speeds) < 17                 # cruising near the 50 km/h limit
