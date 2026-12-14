"""The simulator: steps every agent, runs the safety checks, records a rollout."""
from __future__ import annotations

import copy

import numpy as np

from .metrics import EventLog, check_step
from .policies import IDMDriver, IDMParams, LogReplay, VehicleState, bicycle_step
from .scenario import Scenario


class Simulator:
    """Runs one rollout of a scenario.

    Agents in `policies` are controlled; every other agent replays its log.
    A controlled agent starts from its logged state at `start_step`.
    """

    def __init__(self, scenario: Scenario, roadmap=None, policies: dict | None = None,
                 start_step: int = 0, n_steps: int | None = None, check_lanes=True,
                 only_controlled_pairs=False):
        self.sc = scenario
        self.map = roadmap
        self.policies = policies or {}
        self.start = start_step
        self.n = n_steps if n_steps is not None else scenario.n_steps - start_step
        self.check_lanes = check_lanes
        self.only_controlled_pairs = only_controlled_pairs

    def run(self) -> tuple[Scenario, EventLog]:
        """A controlled agent joins at its first logged step at or after start_step
        (some road users appear later in the scene) and is then simulated to the end."""
        sc = self.sc
        dt = sc.dt
        out = copy.deepcopy(sc)
        log = EventLog()
        states, join = {}, {}
        for aid in self.policies:
            a = sc.by_id(aid)
            ks = np.flatnonzero(a.valid[self.start:])
            if not len(ks):
                raise ValueError(f"agent {aid} never valid after step {self.start}")
            join[aid] = self.start + int(ks[0])
            out.by_id(aid).valid[join[aid]:] = True
        prev_speed = {}
        crashed = {}
        self.crashed = crashed
        self.join = join
        controlled = set(self.policies)
        end = min(self.start + self.n, sc.n_steps)
        for k in range(self.start, end):
            for aid, pol in self.policies.items():
                if join[aid] == k:
                    a = sc.by_id(aid)
                    states[aid] = (pol.step() if getattr(pol, "kinematic", False)
                                   else VehicleState(a.x[k], a.y[k], a.yaw[k], float(a.speed[k])))
            # 1) write current controlled states into the output
            for aid, st in states.items():
                oa = out.by_id(aid)
                oa.x[k], oa.y[k], oa.yaw[k] = st.x, st.y, st.yaw
                oa.vx[k], oa.vy[k] = st.v * np.cos(st.yaw), st.v * np.sin(st.yaw)
            snap = [self._snap(a, k) for a in out.agents if a.valid[k]]
            n_before = len(log.collisions)
            prev_speed = check_step(k, snap, prev_speed, self.map, log, dt, self.check_lanes,
                                    controlled=controlled, only_controlled=self.only_controlled_pairs)
            for _, ia, ib in log.collisions[n_before:]:
                for aid in (ia, ib):
                    if aid in states and aid not in crashed:
                        crashed[aid] = k
            # 2) advance controlled agents (a crashed vehicle stays where it hit)
            for aid, pol in self.policies.items():
                if aid not in states:
                    continue
                me = states[aid]
                if aid in crashed:
                    states[aid] = VehicleState(me.x, me.y, me.yaw, 0.0, me.steer)
                    continue
                if getattr(pol, "kinematic", False):
                    states[aid] = pol.step()
                    continue
                others = [s for s in snap if s["id"] != aid]
                acc, steer = pol.act(me, others, dt)
                states[aid] = bicycle_step(me, acc, steer, pol.wheelbase, dt)
        # trim the output to the simulated window
        for a in out.agents:
            for f in ("x", "y", "yaw", "vx", "vy", "valid"):
                setattr(a, f, getattr(a, f)[self.start:end].copy())
        out.t0_ns = sc.t0_ns + int(self.start * dt * 1e9)
        return out, log

    @staticmethod
    def _snap(a, k):
        return {"id": a.id, "kind": a.kind, "parked": a.parked, "x": float(a.x[k]), "y": float(a.y[k]),
                "yaw": float(a.yaw[k]), "vx": float(a.vx[k]), "vy": float(a.vy[k]),
                "length": a.length, "width": a.width}


def make_idm(scenario: Scenario, roadmap, agent_id: str, start_step: int = 0,
             params: IDMParams | None = None, route_length=250.0, rng=None):
    """IDM driver for one agent, routed along the lane it starts in."""
    a = scenario.by_id(agent_id)
    k = start_step
    hit = roadmap.best_lane(a.x[k], a.y[k], a.yaw[k])
    if hit is None:
        raise ValueError(f"agent {agent_id} is not on a lane at step {k}")
    lane_id, s, _, _ = hit
    route = roadmap.route_from(lane_id, s, route_length, rng=rng)
    if params is None:
        params = IDMParams(v0=max(float(np.nanmax(a.speed[a.valid])), 5.0))
    return IDMDriver(a, route, params)
