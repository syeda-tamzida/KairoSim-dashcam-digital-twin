"""ctxsim <-> CARLA bridge.

CARLA simulates the vehicles (physics, rendering, sensors). ctxsim drives
them: each background vehicle gets a human driver whose parameters come from
road context and demographic traits, and who perceives the world with a
reaction delay, anticipation, estimation errors and a fast brake-light
response. Lateral control is a pure-pursuit lane follower.

Two modes, same spawn points and seed, so runs can be compared:
  * mode="ctxsim" : vehicles driven by ctxsim human drivers
  * mode="tm"     : vehicles driven by CARLA's Traffic Manager (autopilot)

Every vehicle is logged each tick to a CSV that ctxsim.probe.load_probe_csv
reads directly (trip_id, timestamp, distance_m, speed_mps), plus gap,
leader, acceleration and driver columns for car-following analysis.

The pure functions at the top (steering, leader search, pedal mapping,
HumanPerception) do not import carla, so they are unit-tested without it.
"""
from __future__ import annotations

import csv
import math
import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

STOP_STATES = ("Red", "Yellow")


# ---------------------------------------------------------------------------
# Pure helpers (no carla import)
# ---------------------------------------------------------------------------
def pure_pursuit_steer(x, y, yaw_rad, tx, ty, wheelbase, max_steer_rad):
    """Steer command in [-1, 1] toward target point (tx, ty)."""
    dx, dy = tx - x, ty - y
    ld = max(math.hypot(dx, dy), 1e-3)
    alpha = math.atan2(dy, dx) - yaw_rad
    alpha = math.atan2(math.sin(alpha), math.cos(alpha))
    delta = math.atan2(2.0 * wheelbase * math.sin(alpha), ld)
    return float(np.clip(delta / max_steer_rad, -1.0, 1.0))


def route_leader(route_xy: np.ndarray, route_s: np.ndarray, others_xy: np.ndarray,
                 lane_half_width: float = 1.7):
    """Nearest other vehicle that sits on this vehicle's route ahead.

    route_xy: [K, 2] waypoints ahead, route_s: [K] distance along route to each.
    others_xy: [M, 2] positions of other vehicles.
    Returns (index into others or None, route distance to it).
    """
    if len(others_xy) == 0 or len(route_xy) < 2:
        return None, math.inf
    d = np.linalg.norm(others_xy[:, None, :] - route_xy[None, :, :], axis=2)   # [M, K]
    k = d.argmin(axis=1)
    on_route = d[np.arange(len(others_xy)), k] < lane_half_width
    if not on_route.any():
        return None, math.inf
    s = np.where(on_route, route_s[k], np.inf)
    s = np.where(s > 0.5, s, np.inf)                     # strictly ahead
    j = int(np.argmin(s))
    return (j, float(s[j])) if np.isfinite(s[j]) else (None, math.inf)


def accel_to_pedals(a_des, a_meas, v, prev_int, dt, kp=0.15, ki=0.05,
                    a_throttle_full=3.0, a_brake_full=8.0):
    """Map a desired acceleration to (throttle, brake) with feed-forward + PI.

    Returns throttle, brake, new integrator state. Holds the brake at standstill.
    """
    err = a_des - a_meas
    integ = float(np.clip(prev_int + err * dt, -5.0, 5.0))
    u = a_des + kp * err + ki * integ
    if v < 0.3 and a_des < 0.05:
        return 0.0, 1.0, 0.0
    if u >= 0:
        # rolling resistance and drag eat some throttle: small offset at speed
        thr = u / a_throttle_full + 0.02 * min(v / 10.0, 1.0)
        return float(np.clip(thr, 0.0, 1.0)), 0.0, integ
    return 0.0, float(np.clip(-u / a_brake_full, 0.0, 1.0)), integ


def idm(v, gap, dv, p, v0):
    s_star = p["s0"] + max(0.0, v * p["T"] + v * dv / (2.0 * math.sqrt(p["a"] * p["b"])))
    return p["a"] * (1.0 - (v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)


class HumanPerception:
    """Reaction delay + anticipation + estimation errors + brake-light response.

    Same model as ctxsim.sim / corridor (Treiber's Human Driver Model ideas),
    written for one vehicle at a time.
    """

    def __init__(self, tau_r: float, dt: float, visibility: float = 1.0,
                 novice: bool = False, seed: int = 0, stochastic: bool = True):
        self.tau, self.dt = tau_r, dt
        n = int(math.ceil(2.5 / dt)) + 3
        self.hist = deque(maxlen=n)
        self.rng = np.random.default_rng(seed)
        self.stochastic = stochastic
        scale = 1.6 if novice else 1.0
        self.vs = (0.04 + 0.10 * (1 - visibility)) * scale
        self.rc = (0.008 + 0.02 * (1 - visibility)) * scale
        self.w1, self.w2 = self.rng.standard_normal(2)
        self.decay = math.exp(-dt / 20.0)
        self.kick = math.sqrt(1 - self.decay ** 2)

    def _at(self, delay_s):
        h = list(self.hist)
        pos = max(0.0, (len(h) - 1) - delay_s / self.dt)
        i0 = int(math.floor(pos)); w = pos - i0
        i1 = min(i0 + 1, len(h) - 1)
        g = (1 - w) * h[i0][0] + w * h[i1][0]
        lv = (1 - w) * h[i0][1] + w * h[i1][1]
        return g, lv

    def desired_accel(self, v, gap, lead_v, params, v0, b_max):
        """gap/lead_v = true current values (obstacle = leader or stop line)."""
        self.hist.append((gap, lead_v))
        g, lv = self._at(self.tau)
        if self.stochastic:
            self.w1 = self.decay * self.w1 + self.kick * self.rng.standard_normal()
            self.w2 = self.decay * self.w2 + self.kick * self.rng.standard_normal()
        dv = v - lv - min(g, 200.0) * self.rc * self.w2 * self.stochastic
        g_seen = max(0.1, g * math.exp(self.vs * self.w1 * self.stochastic) - self.tau * max(0.0, v - lv) * 0.5)
        a = idm(v, g_seen, dv, params, v0)
        # brake lights / stop line noticed within ~0.35 s
        gb, lb = self._at(min(0.35, self.tau))
        close = v - lb
        if close > 0:
            room = max(0.3, gb - close * 0.35 - max(1.0, 0.75 * params["s0"]))
            need = close * close / (2 * room)
            if need > 0.7 * params["b"]:
                a = min(a, -min(b_max, need * 1.25))
        return a


@dataclass
class DriverSpec:
    params: dict                 # v0 factor handled separately; T, s0, a, b, tau_r, j_max
    vfac: float                  # desired speed relative to the speed limit
    group: str
    age: float
    novice: bool
    extra: dict = field(default_factory=dict)


def sample_drivers(n: int, archetype: str, seed: int = 0, weights: str | None = None) -> list[DriverSpec]:
    """Draw n drivers: area demographics -> driver mix -> traits -> parameters."""
    import torch
    from types import SimpleNamespace
    from .context import ARCHETYPES, FEATURE_NAMES, RoadContext, contexts_to_arrays
    from .demographics import (AREA_ARCHETYPES, DemographicContextDriver, sample_profiles,
                               profiles_to_tensor)
    from .context import N_FEATURES
    rng = np.random.default_rng(seed)
    ctx = RoadContext(**{k: ARCHETYPES[archetype][k][0] for k in FEATURE_NAMES})
    profiles = sample_profiles(AREA_ARCHETYPES[archetype], n, rng)
    model = DemographicContextDriver(N_FEATURES)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    norm, raw, mu = contexts_to_arrays([ctx] * n)
    with torch.no_grad():
        p = model.params_for(SimpleNamespace(context=norm, traits=profiles_to_tensor(profiles)))
        g = torch.Generator().manual_seed(seed)
        het = torch.exp(0.12 * torch.randn(n, len(p), generator=g))
    out = []
    for i, pr in enumerate(profiles):
        q = {k: float(v[i] * het[i, j]) for j, (k, v) in enumerate(p.items())}
        group = "older" if pr.age >= 65 else "novice" if pr.experience_years < 3 else \
                "hurried" if pr.time_pressure > 0.6 else "other"
        # the untrained prior has v0 = 20 m/s; use it as a ratio to a 50 km/h reference
        vfac = float(np.clip(q["v0"] / 20.0 * rng.normal(1.0, 0.05), 0.8, 1.25))
        out.append(DriverSpec(params=q, vfac=vfac, group=group, age=pr.age,
                              novice=pr.experience_years < 3,
                              extra={"time_pressure": pr.time_pressure, "visibility": ctx.visibility}))
    return out


# ---------------------------------------------------------------------------
# CARLA side
# ---------------------------------------------------------------------------
class _Route:
    """Waypoints ahead of a vehicle; extended at random through junctions."""

    def __init__(self, wp, rng, step=2.0, horizon=80.0):
        self.rng, self.step, self.horizon = rng, step, horizon
        self.wps = [wp]

    def update(self, location):
        # drop waypoints already passed
        while len(self.wps) > 2:
            a, b = self.wps[0].transform.location, self.wps[1].transform.location
            if location.distance(b) < location.distance(a) or location.distance(a) < 1.0:
                self.wps.pop(0)
            else:
                break
        length = sum(self.wps[i].transform.location.distance(self.wps[i + 1].transform.location)
                     for i in range(len(self.wps) - 1))
        while length < self.horizon:
            nxt = self.wps[-1].next(self.step)
            if not nxt:
                break
            w = nxt[self.rng.randrange(len(nxt))]
            length += self.wps[-1].transform.location.distance(w.transform.location)
            self.wps.append(w)

    def arrays(self, location):
        xy = np.array([[w.transform.location.x, w.transform.location.y] for w in self.wps])
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s0 = math.hypot(xy[0, 0] - location.x, xy[0, 1] - location.y)
        s = np.concatenate([[s0], s0 + np.cumsum(seg)])
        return xy, s

    def target(self, location, lookahead):
        for w in self.wps:
            if w.transform.location.distance(location) >= lookahead:
                return w.transform.location
        return self.wps[-1].transform.location


def run(host="localhost", port=2000, town=None, mode="ctxsim", n_vehicles=60, minutes=5.0,
        dt=0.05, seed=7, archetype="dense_old_core", speed_limit_kmh=None, out_csv="carla_run.csv",
        follow=True, weights=None, tm_port=8000, warmup_s=20.0):
    import carla

    rng = random.Random(seed)
    client = carla.Client(host, port)
    client.set_timeout(30.0)
    world = client.load_world(town) if town else client.get_world()
    cmap = world.get_map()
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = dt
    world.apply_settings(settings)
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)

    bps = [b for b in world.get_blueprint_library().filter("vehicle.*")
           if not b.has_attribute("number_of_wheels") or b.get_attribute("number_of_wheels").as_int() == 4]
    spawns = cmap.get_spawn_points()
    rng.shuffle(spawns)
    batch = []
    for i, sp in enumerate(spawns[:n_vehicles]):
        bp = rng.choice(bps)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", "ctxsim" if mode == "ctxsim" else "autopilot")
        cmd = carla.command.SpawnActor(bp, sp)
        if mode == "tm":
            cmd = cmd.then(carla.command.SetAutopilot(carla.command.FutureActor, True, tm_port))
        batch.append(cmd)
    ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    world.tick()
    vehicles = [world.get_actor(i) for i in ids]
    print(f"spawned {len(vehicles)} vehicles in {cmap.name} (mode={mode})")

    # collision sensors (both modes)
    collisions = []
    col_bp = world.get_blueprint_library().find("sensor.other.collision")
    sensors = []
    for v in vehicles:
        s = world.spawn_actor(col_bp, carla.Transform(), attach_to=v)
        s.listen(lambda e, vid=v.id: collisions.append((vid, e.other_actor.type_id)))
        sensors.append(s)

    drivers = sample_drivers(len(vehicles), archetype, seed=seed, weights=weights)
    state = {}
    for v, d in zip(vehicles, drivers):
        phys = v.get_physics_control()
        wheels = phys.wheels
        max_steer = math.radians(wheels[0].max_steer_angle) if wheels else math.radians(70)
        wb = (wheels[0].position.distance(wheels[2].position) / 100.0) if len(wheels) >= 4 else 2.8
        state[v.id] = {
            "drv": d, "route": _Route(cmap.get_waypoint(v.get_location()), rng),
            "perc": HumanPerception(d.params["tau_r"], dt, visibility=d.extra["visibility"],
                                    novice=d.novice, seed=v.id),
            "int": 0.0, "a_cmd": 0.0, "v_prev": 0.0, "odo": 0.0, "prev_loc": v.get_location(),
            "max_steer": max_steer, "wb": wb if 1.5 < wb < 8 else 2.8,
            "len": 2 * v.bounding_box.extent.x,
        }
        if mode == "tm":
            tm.vehicle_percentage_speed_difference(v, 0.0)

    f = open(out_csv, "w", newline="")
    w = csv.writer(f)
    w.writerow(["trip_id", "timestamp", "distance_m", "speed_mps", "accel_mps2", "x", "y",
                "gap_m", "leader_id", "leader_speed_mps", "tl_state", "mode",
                "group", "age", "tau_r", "T", "s0", "a", "b"])
    spectator = world.get_spectator()
    steps = int((minutes * 60 + warmup_s) / dt)
    t = 0.0
    try:
        for k in range(steps):
            snap = {v.id: (v.get_location(), v.get_velocity(), v.get_transform()) for v in vehicles}
            pos = {vid: np.array([s[0].x, s[0].y]) for vid, s in snap.items()}
            controls = []
            for v in vehicles:
                st = state[v.id]
                loc, vel, tr = snap[v.id]
                speed = math.hypot(vel.x, vel.y)
                a_meas = (speed - st["v_prev"]) / dt
                st["v_prev"] = speed
                st["odo"] += loc.distance(st["prev_loc"]); st["prev_loc"] = loc
                st["route"].update(loc)
                rxy, rs = st["route"].arrays(loc)
                others = [o for o in vehicles if o.id != v.id]
                j, s_lead = route_leader(rxy, rs, np.array([pos[o.id] for o in others]) if others else np.zeros((0, 2)))
                gap, lead_v, lead_id = 1e4, speed, -1
                if j is not None:
                    o = others[j]
                    gap = s_lead - st["len"] / 2 - state[o.id]["len"] / 2
                    ov = snap[o.id][1]; lead_v = math.hypot(ov.x, ov.y); lead_id = o.id
                # traffic light ahead (red or yellow you can stop for)
                tl_state = ""
                tl = v.get_traffic_light()
                if tl is not None:
                    tl_state = str(tl.state).split(".")[-1]
                    if tl_state in STOP_STATES:
                        stops = [sw.transform.location for sw in tl.get_stop_waypoints()]
                        if stops:
                            sxy = np.array([[p.x, p.y] for p in stops])
                            dmin = np.linalg.norm(sxy[:, None, :] - rxy[None, :, :], axis=2)
                            kk = np.unravel_index(dmin.argmin(), dmin.shape)
                            if dmin[kk] < 3.0:
                                d_stop = rs[kk[1]] - st["len"] / 2
                                can_stop = speed ** 2 / 6.0 < d_stop - 1 or tl_state == "Red"
                                if can_stop and 0 < d_stop < gap:
                                    gap, lead_v = d_stop, 0.0
                if mode == "ctxsim":
                    d = st["drv"]
                    limit = (speed_limit_kmh or v.get_speed_limit() or 50.0) / 3.6
                    v0 = max(3.0, limit * d.vfac)
                    a_des = st["perc"].desired_accel(speed, gap, lead_v, d.params, v0, b_max=8.0)
                    jm = 40.0 if a_des < -3 else d.params["j_max"]
                    st["a_cmd"] += float(np.clip(a_des - st["a_cmd"], -jm * dt, jm * dt))
                    st["a_cmd"] = float(np.clip(st["a_cmd"], -8.0, 3.5))
                    thr, brk, st["int"] = accel_to_pedals(st["a_cmd"], a_meas, speed, st["int"], dt)
                    look = max(5.0, 0.8 * speed + 3.0)
                    tgt = st["route"].target(loc, look)
                    steer = pure_pursuit_steer(loc.x, loc.y, math.radians(tr.rotation.yaw),
                                               tgt.x, tgt.y, st["wb"], st["max_steer"])
                    controls.append(carla.command.ApplyVehicleControl(
                        v.id, carla.VehicleControl(throttle=thr, steer=steer, brake=brk)))
                if t >= warmup_s:
                    p = st["drv"].params
                    w.writerow([v.id, round(t - warmup_s, 3), round(st["odo"], 2), round(speed, 3),
                                round(a_meas, 3), round(loc.x, 2), round(loc.y, 2),
                                round(gap, 2) if gap < 9e3 else "", lead_id, round(lead_v, 3), tl_state,
                                mode, st["drv"].group, round(st["drv"].age, 1),
                                round(p["tau_r"], 3), round(p["T"], 3), round(p["s0"], 3),
                                round(p["a"], 3), round(p["b"], 3)])
            if controls:
                client.apply_batch(controls)
            if follow and vehicles:
                tr = snap[vehicles[0].id][2]
                fwd = tr.get_forward_vector()
                spectator.set_transform(carla.Transform(
                    tr.location + carla.Location(x=-12 * fwd.x, y=-12 * fwd.y, z=6),
                    carla.Rotation(pitch=-18, yaw=tr.rotation.yaw)))
            world.tick()
            t += dt
            if k % int(10 / dt) == 0:
                print(f"  t={t:6.1f}s  collisions so far: {len(collisions)}")
    finally:
        f.close()
        for s in sensors:
            s.stop()
        client.apply_batch([carla.command.DestroyActor(x.id) for x in sensors + vehicles])
        world.apply_settings(original)
        tm.set_synchronous_mode(False)
    print(f"done: {len(collisions)} collision events; log written to {out_csv}")
    return out_csv, collisions
