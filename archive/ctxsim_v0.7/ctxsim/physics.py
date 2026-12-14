"""Vehicle physics layer.

Batched, differentiable PyTorch. Every vehicle in a batch can be a different
type (car, SUV, bus, truck) with its own mass, power, brakes and drag.

Longitudinal model (force-based):

    a_act'   = (a_cmd - a_act) / tau                      actuator lag
    a_cmd   <= min(a_traction_max, P / (m * v))           engine power limit
    a_resist = 0.5*rho*CdA*v^2 / m                        aerodynamic drag
             + c_rr * g * cos(theta)                      rolling resistance
             + g * sin(theta)                             road grade
    |a_net| <= mu * g * cos(theta)                        tire-road friction

KinematicBicycle (2-D, friction circle) is kept for later lane-change work.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

G = 9.81      # m/s^2
RHO = 1.2     # air density, kg/m^3


def soft_limit(x: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Smoothly saturate x to [-limit, limit] (differentiable everywhere)."""
    return limit * torch.tanh(x / limit)


@dataclass(frozen=True)
class VehicleType:
    name: str
    length: float            # m
    mass: float              # kg
    power_kw: float          # peak engine power
    max_traction: float      # m/s^2, low-speed traction/torque limit
    max_brake: float         # m/s^2, brake-system limit on dry road
    cda: float               # drag coefficient * frontal area, m^2
    c_rr: float              # rolling resistance coefficient
    actuator_tau: float      # s, powertrain/brake response lag
    wheelbase: float = 2.7
    max_steer: float = 0.6


# Typical values; adjust from manufacturer data or fleet logs when available.
VEHICLE_TYPES: dict[str, VehicleType] = {
    "car":   VehicleType("car",   4.5,  1500, 110, 3.5, 9.0, 0.70, 0.011, 0.25),
    "suv":   VehicleType("suv",   4.9,  2100, 150, 3.2, 8.5, 1.00, 0.012, 0.30),
    "bus":   VehicleType("bus",  12.0, 12000, 220, 1.5, 5.5, 6.50, 0.008, 0.50),
    "truck": VehicleType("truck", 16.0, 15000, 300, 1.2, 5.0, 8.00, 0.007, 0.55),
}
TYPE_NAMES = list(VEHICLE_TYPES)


def vehicle_tensors(types: list[str]) -> dict[str, torch.Tensor]:
    """Stack per-vehicle parameters into [B] tensors."""
    vt = [VEHICLE_TYPES[t] for t in types]
    fields = ["length", "mass", "power_kw", "max_traction", "max_brake",
              "cda", "c_rr", "actuator_tau"]
    return {f: torch.tensor([getattr(v, f) for v in vt], dtype=torch.float32) for f in fields}


@dataclass
class LongState:
    x: torch.Tensor      # position along the path [B]
    v: torch.Tensor      # speed [B]
    a: torch.Tensor      # actual (lagged) acceleration [B]


class LongitudinalDynamics:
    def step(self, s: LongState, a_cmd: torch.Tensor, veh: dict[str, torch.Tensor],
             mu: torch.Tensor, grade: torch.Tensor, dt: float) -> LongState:
        """grade: road slope as a fraction (0.05 = 5 % uphill)."""
        cos_t = torch.rsqrt(1 + grade ** 2)
        sin_t = grade * cos_t
        # engine power limit: available accel falls as speed rises
        a_power = veh["power_kw"] * 1000.0 / (veh["mass"] * torch.clamp(s.v, min=1.0))
        a_drive_max = torch.minimum(veh["max_traction"], a_power)
        a_cmd = torch.maximum(torch.minimum(a_cmd, a_drive_max), -veh["max_brake"])
        # actuator lag
        alpha = torch.clamp(dt / veh["actuator_tau"], max=1.0)
        a_act = s.a + alpha * (a_cmd - s.a)
        # resistive forces (rolling resistance only while moving)
        moving = torch.sigmoid((s.v - 0.1) * 20.0)
        drag = 0.5 * RHO * veh["cda"] * s.v ** 2 / veh["mass"]
        roll = veh["c_rr"] * G * cos_t * moving
        a_net = a_act - drag - roll - G * sin_t
        # tire-road friction
        a_net = soft_limit(a_net, mu * G * cos_t)
        v_new = torch.clamp(s.v + a_net * dt, min=0.0)
        a_eff = (v_new - s.v) / dt
        x_new = s.x + s.v * dt + 0.5 * a_eff * dt ** 2
        return LongState(x=x_new, v=v_new, a=a_act)


@dataclass
class BicycleState:
    x: torch.Tensor
    y: torch.Tensor
    psi: torch.Tensor    # heading
    v: torch.Tensor


class KinematicBicycle:
    """Kinematic bicycle model with a friction-circle limit (for 2-D work later)."""

    def __init__(self, vtype: VehicleType = VEHICLE_TYPES["car"]):
        self.vt = vtype

    def step(self, s: BicycleState, accel: torch.Tensor, steer: torch.Tensor,
             mu: torch.Tensor, dt: float) -> BicycleState:
        steer = soft_limit(steer, torch.as_tensor(self.vt.max_steer))
        accel = torch.clamp(accel, -self.vt.max_brake, self.vt.max_traction)
        yaw_rate = s.v / self.vt.wheelbase * torch.tan(steer)
        a_lat = s.v * yaw_rate
        total = torch.sqrt(accel ** 2 + a_lat ** 2 + 1e-9)
        scale = torch.clamp(mu * G / total, max=1.0)
        accel, yaw_rate = accel * scale, yaw_rate * scale
        return BicycleState(
            x=s.x + s.v * torch.cos(s.psi) * dt,
            y=s.y + s.v * torch.sin(s.psi) * dt,
            psi=s.psi + yaw_rate * dt,
            v=torch.clamp(s.v + accel * dt, min=0.0))
