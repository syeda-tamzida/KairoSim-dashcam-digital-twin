"""Demographic layer: who is driving, and how that changes behaviour.

Two levels, kept separate on purpose:

1. Driver traits (DriverProfile)  ->  behaviour
   Age, experience, time pressure, route familiarity and sex shift a driver's
   parameters through log-multipliers:

        log theta_i = log theta_road(context) + sum_k beta[param, k] * trait_ik

   beta starts at a literature-informed prior (LITERATURE_EFFECTS) and can be
   updated from data, with a penalty that keeps it near the prior unless the
   data disagree (a simple Bayesian-style update).

2. Area demographics (AreaDemographics)  ->  driver MIX
   Census-style area data (age shares, commute time, visitor share) decide
   which drivers are on the road, never how any single driver behaves.
   This avoids the ecological fallacy of giving every driver the
   neighbourhood average.

Ethnicity and race are intentionally not traits here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .driver import PARAM_NAMES, ContextIDMDriver, to_bounded, PARAM_BOUNDS

# ---------------------------------------------------------------------------
# Driver traits
# ---------------------------------------------------------------------------
TRAIT_NAMES = ["age_young", "age_old", "novice", "male", "time_pressure", "unfamiliar"]
N_TRAITS = len(TRAIT_NAMES)


@dataclass
class DriverProfile:
    age: float                 # years
    experience_years: float
    male: bool
    time_pressure: float       # 0 = relaxed, 1 = very hurried
    unfamiliar: bool           # not familiar with this route

    def traits(self) -> np.ndarray:
        """Encode into the trait vector used by the model.

        age effects are piecewise (U-shaped risk): younger than 25 and older
        than 55 get their own terms; 25-55 is the reference group.
        """
        return np.array([
            max(0.0, (25.0 - self.age) / 9.0),            # 1.0 at age 16
            max(0.0, (self.age - 55.0) / 25.0),           # 1.0 at age 80
            float(np.exp(-self.experience_years / 3.0)),  # 1.0 new licence, ~0 after 8 y
            float(self.male),
            float(np.clip(self.time_pressure, 0, 1)),
            float(self.unfamiliar),
        ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Literature-informed priors (log-multipliers on driver parameters)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Effect:
    param: str
    trait: str
    mean: float      # log-multiplier at trait = 1  (0.1 ~ +10 %)
    sd: float        # prior uncertainty
    source: str      # key into SOURCES
    note: str


# Magnitudes are rough translations of reported findings into IDM terms.
# They are starting points to be updated with data, not established values.
LITERATURE_EFFECTS: list[Effect] = [
    # --- reaction time ------------------------------------------------------
    Effect("tau_r", "age_old", 0.55, 0.20, "fhwa_age",
           "car-following reaction time rises with age (~1.1 s <20 y to ~2.2 s >69 y)"),
    Effect("tau_r", "novice", 0.15, 0.10, "erso_experience",
           "novices detect hazards later, especially distant ones"),
    Effect("tau_r", "male", -0.05, 0.05, "dickerson_brake",
           "mean simple brake reaction 0.50 s (men) vs 0.53 s (women)"),
    # --- desired headway T --------------------------------------------------
    Effect("T", "age_old", 0.25, 0.10, "dastrup_older",
           "older drivers follow further behind (compensation)"),
    Effect("T", "novice", -0.15, 0.10, "mitsopoulos_novice",
           "young novices choose shorter headways than experienced drivers"),
    Effect("T", "male", -0.10, 0.05, "soton_headway",
           "male drivers follow at smaller headways"),
    Effect("T", "time_pressure", -0.15, 0.10, "fitzpatrick_hurry",
           "hurried drivers accept smaller gaps (indirect: gap acceptance)"),
    # --- desired speed v0 ---------------------------------------------------
    Effect("v0", "time_pressure", 0.12, 0.05, "fitzpatrick_hurry",
           "hurried drivers select higher speeds"),
    Effect("v0", "unfamiliar", -0.06, 0.04, "intini_familiarity",
           "speed increases with route familiarity"),
    Effect("v0", "age_old", -0.05, 0.05, "feng_socioeconomic",
           "older-driver share negatively correlated with speeding"),
    # --- acceleration / braking sensitivity ---------------------------------
    Effect("a", "time_pressure", 0.20, 0.10, "fitzpatrick_hurry",
           "hurried drivers accelerate faster after red lights"),
    Effect("a", "age_young", 0.15, 0.10, "fhwa_age",
           "younger drivers over-react to relative speed and gap"),
    Effect("b", "age_young", 0.10, 0.10, "fhwa_age",
           "younger drivers make the largest speed adjustments"),
    Effect("a", "age_old", -0.10, 0.10, "fhwa_age",
           "older drivers adjust similarly but more slowly"),
]

SOURCES = {
    "fhwa_age": "FHWA/USDOT report on driver age and freeway car-following (ROSA P dot/36653): "
                "dynamic mixed-effects model, reaction time 1.1 s (<20) to 2.2 s (>69).",
    "erso_experience": "European Road Safety Observatory, 'Lack of driving experience'.",
    "dickerson_brake": "Dickerson et al. (2016), Typical Brake Reaction Times Across the Life Span, "
                       "Occupational Therapy in Health Care 30(2).",
    "dastrup_older": "Dastrup et al. (2009), Differences in Simulated Car Following Behavior of Younger "
                     "and Older Drivers, Driving Assessment Conference, doi:10.17077/drivingassessment.1305.",
    "mitsopoulos_novice": "Mitsopoulos-Rubens, Triggs & Regan (2007), Examining Young Novice Driver Headway "
                          "Choice in a Simulated Car Following Task, doi:10.17077/drivingassessment.1292.",
    "soton_headway": "University of Southampton thesis on car-following behind heavy vehicles "
                     "(eprints.soton.ac.uk/466259): male drivers smaller headways, older drivers largest.",
    "fitzpatrick_hurry": "Fitzpatrick & Knodler (2017), driving-simulator study of time pressure and "
                         "aggressiveness, UMass Amherst (PubMed 28865928).",
    "intini_familiarity": "Intini et al., The influence of memory on driving behavior: route familiarity "
                          "and speed choice, Safety Science (doi:10.1016/j.ssci.2015.10.012).",
    "feng_socioeconomic": "Feng, Park & Wang (2026), Linking Driver Socioeconomic Profiles to Speeding and "
                          "Hard-Braking Behaviors, J. Transp. Eng. Part A 152(10).",
}


def prior_matrices() -> tuple[torch.Tensor, torch.Tensor]:
    """(mean, sd) matrices of shape [n_params, n_traits]; unlisted pairs get mean 0, sd 0.05."""
    mu = torch.zeros(len(PARAM_NAMES), N_TRAITS)
    sd = torch.full((len(PARAM_NAMES), N_TRAITS), 0.05)
    for e in LITERATURE_EFFECTS:
        i, j = PARAM_NAMES.index(e.param), TRAIT_NAMES.index(e.trait)
        mu[i, j], sd[i, j] = e.mean, e.sd
    return mu, sd


# ---------------------------------------------------------------------------
# Area demographics -> driver mix
# ---------------------------------------------------------------------------
@dataclass
class AreaDemographics:
    share_under25: float       # of drivers on this road
    share_over65: float
    mean_commute_min: float    # longer commutes -> more time pressure at peak
    visitor_share: float       # share of trips by people unfamiliar with the area
    peak_hour: bool = True


AREA_ARCHETYPES = {   # synthetic stand-ins for ACS / LODES-derived values
    "sprawl_grid":    AreaDemographics(0.12, 0.22, 27, 0.10),
    "dense_old_core": AreaDemographics(0.24, 0.12, 22, 0.25),   # students, visitors
    "mixed_midsize":  AreaDemographics(0.16, 0.18, 25, 0.15),
    "freeway":        AreaDemographics(0.10, 0.14, 34, 0.30),   # long commutes, through traffic
}


def sample_profiles(area: AreaDemographics, n: int, rng: np.random.Generator) -> list[DriverProfile]:
    out = []
    for _ in range(n):
        u = rng.random()
        if u < area.share_under25:
            age = rng.uniform(16, 25)
        elif u < area.share_under25 + area.share_over65:
            age = rng.uniform(65, 88)
        else:
            age = rng.uniform(25, 65)
        exp_years = max(0.0, (age - 17) * rng.uniform(0.6, 1.0))
        tp_mean = (0.15 + 0.4 * np.clip((area.mean_commute_min - 15) / 30, 0, 1)) * (1.0 if area.peak_hour else 0.5)
        tp = float(rng.beta(2, 2 * (1 - tp_mean) / max(tp_mean, 1e-3)))
        out.append(DriverProfile(age=float(age), experience_years=float(exp_years),
                                 male=bool(rng.random() < 0.5), time_pressure=tp,
                                 unfamiliar=bool(rng.random() < area.visitor_share)))
    return out


def profiles_to_tensor(profiles: list[DriverProfile]) -> torch.Tensor:
    return torch.from_numpy(np.stack([p.traits() for p in profiles]))


# ---------------------------------------------------------------------------
# Model: road context + driver traits
# ---------------------------------------------------------------------------
class DemographicContextDriver(ContextIDMDriver):
    """theta_i = road-context theta(c) * exp(B @ traits_i).

    B is initialised at the literature prior. If learn_effects is False the
    literature values are used as-is (useful as a 'literature only' baseline).
    """

    def __init__(self, n_features: int, learn_effects: bool = True,
                 prior_weight: float = 0.02, **kw):
        super().__init__(n_features, **kw)
        mu, sd = prior_matrices()
        self.register_buffer("B_mu", mu)
        self.register_buffer("B_sd", sd)
        self.B = nn.Parameter(mu.clone(), requires_grad=learn_effects)
        self.prior_weight = prior_weight

    def params_for(self, batch):
        base = self.params(batch.context)
        if batch.traits is None:
            return base
        shift = batch.traits @ self.B.T                     # [B, n_params]
        out = {}
        for i, k in enumerate(PARAM_NAMES):
            lo, hi = PARAM_BOUNDS[k]
            out[k] = torch.clamp(base[k] * torch.exp(shift[:, i]), lo, hi)
        return out

    def prior_penalty(self) -> torch.Tensor:
        return self.prior_weight * torch.sum(((self.B - self.B_mu) / self.B_sd) ** 2)

    def effects_table(self) -> list[tuple[str, str, float, float]]:
        """(param, trait, learned, prior) for every literature effect."""
        rows = []
        for e in LITERATURE_EFFECTS:
            i, j = PARAM_NAMES.index(e.param), TRAIT_NAMES.index(e.trait)
            rows.append((e.param, e.trait, self.B[i, j].item(), e.mean))
        return rows
