"""Reactive drivers: a driver that brakes for a stopped car, and reaction time matters."""
import numpy as np
from pghsim.geometry import Polyline
from pghsim.policies import VehicleState, bicycle_step
from pghsim.reactive import CarFollower, DriverParams, _safety_brake


class _A:
    def __init__(self, n=200, dt=0.1, v=11.0):
        self.x = np.arange(n) * v * dt; self.y = np.zeros(n); self.yaw = np.zeros(n); self.valid = np.ones(n, bool)
        self.length, self.width = 4.9, 1.9


def _approach(rt, mu=0.9, stop_at=80.0, distraction=None):
    me = _A(); dt = 0.1
    pol = CarFollower(me, 0, dt, DriverParams(reaction_time=rt, friction=mu, v0=11.0, distraction=distraction))
    st = VehicleState(0.0, 0.0, 0.0, 11.0)
    lead = {'id': 'lead', 'kind': 'vehicle', 'x': stop_at, 'y': 0.0, 'yaw': 0.0, 'vx': 0.0, 'vy': 0.0,
            'length': 4.9, 'width': 1.9}
    gap = np.inf
    for _ in range(200):
        acc, steer = pol.act(st, [lead], dt)
        st = bicycle_step(st, acc, steer, pol.wheelbase, dt)
        gap = min(gap, stop_at - st.x - 4.9)
    return gap


def test_brakes_for_stopped_car():
    assert _approach(0.5) > 0.5


def test_anticipating_driver_stops_for_visible_queue():
    # a stopped car seen from far away: an anticipating driver stops whatever its reaction time
    for rt in (0.3, 1.0, 2.0):
        assert _approach(rt) > 0.5


def test_looking_away_at_the_wrong_moment_leaves_less_room():
    assert _approach(1.0, distraction=(3.0, 6.5)) < _approach(1.0) - 0.5
    assert _approach(1.0, mu=0.2, distraction=(3.0, 6.5)) <= _approach(1.0, distraction=(3.0, 6.5))


def test_safety_brake_only_when_needed():
    assert _safety_brake(2.0, 4.0, 1.0) is None          # slow closing, room enough
    assert _safety_brake(10.0, 6.0, 0.0) < -2.0          # fast closing, little room
    assert _safety_brake(5.0, 0.5, 5.0) == -8.0           # already too close
