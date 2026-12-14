"""ctxsim - a differentiable, context-aware traffic simulation platform.

Layers:
    context  -> road/urban features (and a synthetic city generator)
    driver   -> behaviour model, theta = f(context)
    physics  -> vehicle dynamics with actuator lag and friction limits
    sim      -> the stepping engine (differentiable rollouts)
    calibrate-> gradient-based calibration and evaluation
"""
from .context import CityGenerator, RoadContext, FEATURE_NAMES, N_FEATURES
from .driver import GlobalIDMDriver, ContextIDMDriver, FixedDriver, idm_accel
from .physics import VEHICLE_TYPES, VehicleType, LongitudinalDynamics, KinematicBicycle
from .scenario import ScenarioBatch, make_batch
from .sim import CarFollowingSim, Rollout
from .calibrate import fit, evaluate, per_segment_error

from .demographics import (DriverProfile, AreaDemographics, DemographicContextDriver,
                           TRAIT_NAMES, N_TRAITS, LITERATURE_EFFECTS, sample_profiles,
                           profiles_to_tensor)

from .corridor import SignalizedCorridor, Signal
from .probe import Trip, from_simulation, load_probe_csv, summarize, compare, plot_time_space

__version__ = "0.6.0"
