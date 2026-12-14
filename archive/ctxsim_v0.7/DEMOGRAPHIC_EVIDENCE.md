# How demographics change driving behaviour: evidence behind ctxsim's priors

Each row below is coded in `ctxsim/demographics.py` (`LITERATURE_EFFECTS`) as a
log-multiplier on an IDM parameter, with a prior mean and standard deviation.
The magnitudes are **rough translations** of each finding into model terms.
They are starting points that the model updates from data, not established values.

## Driver-level traits (consistent evidence)

| Trait | Behaviour change | Parameter, prior | Source |
|---|---|---|---|
| Older age | Car-following reaction time rises with age, from ~1.1 s (<20 y) to ~2.2 s (>69 y) in a mixed-effects car-following model | `tau_r` +0.55 ± 0.20 | FHWA/USDOT report on driver age and freeway operations (ROSA P dot/36653) |
| Older age | Older drivers follow further behind the lead vehicle (compensation) | `T` +0.25 ± 0.10 | Dastrup et al. 2009, Driving Assessment Conf. (doi:10.17077/drivingassessment.1305); Univ. of Southampton thesis (eprints 466259) |
| Older age | Adjust speed similarly to younger drivers but with more lag | `a` −0.10 ± 0.10 | FHWA report above |
| Young age | Over-sensitive to relative speed and gap; largest speed adjustments | `a` +0.15, `b` +0.10 (± 0.10) | FHWA report above |
| Novice | Shorter headways than experienced drivers | `T` −0.15 ± 0.10 | Mitsopoulos-Rubens, Triggs & Regan 2007 (doi:10.17077/drivingassessment.1292) |
| Novice | Detect hazards later, especially distant ones | `tau_r` +0.15 ± 0.10 | European Road Safety Observatory, "Lack of driving experience" |
| Sex (male) | Mean simple brake reaction 0.50 s (men) vs 0.53 s (women) | `tau_r` −0.05 ± 0.05 | Dickerson et al. 2016, Occup. Ther. Health Care 30(2) |
| Sex (male) | Smaller following headways | `T` −0.10 ± 0.05 | Univ. of Southampton thesis (eprints 466259) |
| Time pressure | Higher speeds, faster acceleration from red lights, smaller accepted gaps | `v0` +0.12, `a` +0.20, `T` −0.15 | Fitzpatrick & Knodler 2017, UMass Amherst simulator study (PubMed 28865928) |
| Route familiarity | Speed rises as drivers repeat the same route | `v0` −0.06 ± 0.04 for unfamiliar | Intini et al., Safety Science (doi:10.1016/j.ssci.2015.10.012) |

Note: the time-pressure headway effect is indirect (it comes from gap
acceptance at turns, not car-following).

## Area-level demographics (contested evidence)

| Finding | Source |
|---|---|
| Speeding rates correlate positively with household median income, education and the share of drivers aged 20–59, and negatively with disability rates and older drivers; hard braking also correlates with the 20–59 share | Feng, Park & Wang 2026, J. Transp. Eng. Part A 152(10): telematics trajectories linked to departure-location demographics |
| Across 10 US cities, time spent speeding is approximately uncorrelated with neighbourhood demographics | Telematics study of speeding enforcement disparities (Harvard Kennedy School / 5harad.com/papers/telematics.pdf) |
| Population density had the largest association with hard braking in insurer telematics | Insurance industry white paper (APCIA), reported in Claims Journal 2021; industry source, treat as weak |

Because these studies disagree, ctxsim does **not** let area demographics
change behaviour directly. Area data (age shares, commute time, visitor
share) only decide **which drivers are on the road** (`sample_profiles`).
Each driver's own traits then shift their behaviour.

Race and ethnicity are deliberately not traits.

## What the synthetic trial showed (examples/03_demographic_trial.py)

- **Young drivers:** demographic traits help a lot. On the held-out city, the
  headway-distribution error fell from 0.34 (road context only) to 0.11,
  close to the true-parameter oracle (0.12).
- **Drivers 65+:** demographic traits made realism worse (0.39–0.46 vs. 0.34),
  even with a weak prior. Reaction time and headway both lengthen gaps for
  older drivers, and the model cannot separate the two from this little data.
- **Shuffled-traits control:** no gain, as expected. The improvement comes
  from the traits themselves, not from the extra model capacity.
- **Trajectory RMSE misleads for noisy drivers:** for young drivers on the
  held-out city, even the true parameters scored a worse RMSE than the
  road-only model, because a few drivers with large perception errors
  dominate it. Use median error and distribution metrics alongside RMSE.
