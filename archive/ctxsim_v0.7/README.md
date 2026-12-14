# ctxsim — context-aware, differentiable traffic simulation (v0.7)

A from-scratch simulation platform for studying **why driver models calibrated
in one city fail in another**, and whether road and urban context can fix
that. Every component is written in PyTorch and is differentiable, so
calibration is gradient descent, including on reaction time.

```
 context ──► driver params (v0, T, s0, a, b, reaction time, jerk limit)
                    │
 perceived state ───┤  delayed by reaction time (continuous)
 (+ estimation      │  + gap / closing-speed errors that grow with distance
  errors)           │    and poor visibility (stochastic mode)
                    ▼
        IDM command ──► comfort jerk limit (overridden in emergencies)
                    ▼
        vehicle physics: car / SUV / bus / truck — mass, engine power,
        brake limits, aerodynamic drag, rolling resistance, road grade,
        actuator lag, tire-road friction (pavement + wetness)
```

## What is modelled

| Layer | Realism features |
|---|---|
| Physics (`physics.py`) | 4 vehicle types; power-limited acceleration (a ≤ P/(m·v)); drag from frontal area; rolling resistance; road grade; actuator lag; friction limit μg·cosθ; 2-D bicycle model with friction circle |
| Driver (`driver.py`, `sim.py`) | IDM + continuous, learnable reaction time; comfort jerk limit with emergency override; perception errors as slowly drifting processes (Treiber's Human Driver Model); driver-to-driver variation (log-normal, context dependent) |
| Context (`context.py`) | lane width, speed limit, pavement, parking scarcity, intersections, congestion, wetness, **grade, visibility, heavy-vehicle share** |
| Demographics (`demographics.py`) | driver traits (age, experience, sex, time pressure, route familiarity) shift behaviour through literature-informed priors that are updated from data; area demographics (age shares, commute time, visitor share) set the **driver mix** only. See `DEMOGRAPHIC_EVIDENCE.md` for every effect and its source. |
| Signalized corridor (`corridor.py`) | single-lane arterial with fixed-time signals (cycle, green, offset, yellow), random arrivals, queues; reuses the physics, driver, demographic and perception models |
| Connected-vehicle probes (`probe.py`) | sample CV-like trips (penetration, interval, GPS noise) or load real probe CSVs (distance or lat/lon); stops per trip in Compass-style classes, arrival on green, travel time, speed profile, queue locations; sim-vs-observed distances; time-space diagrams, optionally folded onto one cycle |
| CARLA bridge (`carla_bridge.py`) | CARLA simulates and renders the vehicles; ctxsim human drivers control them (route following, leader and traffic-light detection, perception model, throttle/brake controller). Same traffic can run under CARLA's Traffic Manager for comparison. Logs in the probe CSV format. Setup: `docs/CARLA_SETUP_WINDOWS.md` |
| CAV environment (`cav.py`) | 2-lane ring with ctxsim humans (perception model with two-ahead anticipation, MOBIL lane changes) and CAVs: ACC, CACC over V2X with delay and packet loss, FollowerStopper-style smoother, or external control (MPC/RL) through a reset/step API. Humans learn to cut in ahead of CAVs, and the same people return day after day |
| Scenarios (`scenario.py`) | leader speed oscillation **plus context-driven events**: signal stops (intersections), curbside / double-parking stops (parking scarcity), pothole slowdowns (pavement); follower vehicle type drawn from heavy-vehicle share |

## Install and run

```bash
pip install torch numpy matplotlib pytest scipy opencv-python   # + pandas pyarrow for Argoverse 2
python -m pytest tests -q                      # 31 tests
cd examples
python 01_quickstart.py                        # one city, deterministic vs. human-like
python 02_cross_city_trial.py                  # road-context trial (~3 min on a laptop CPU)
python 03_demographic_trial.py                 # demographic trial (~3 min)
python 04_connected_vehicle_validation.py      # CV-data validation + signal retiming (~12 min)
# with CARLA running (see docs/CARLA_SETUP_WINDOWS.md):
python 05_carla_traffic.py --mode ctxsim --town Town03
python 05_carla_traffic.py --mode tm --town Town03
python 06_compare_carla_runs.py carla_ctxsim.csv carla_tm.csv
python 07_cav_adaptation_experiment.py         # do CAV benefits survive human adaptation? (~6 min)
python -m ctxsim.agent demo                    # ScenarioAgent: video -> drunk-driver crash analysis (~10 s)
python -m ctxsim.agent analyze my_clip.mp4 --m-per-px 0.1 --describe "night, wet road, 45 mph"
```

See **docs/SCENARIO_AGENT.md** for the video agent.

## Trial result (synthetic cities only)

The hidden "real world" is richer than every model: each driver differs
(12 % spread) and misperceives gaps, so no model can reach zero error.

Spacing RMSE in metres; `mixed_midsize` was never seen in training.

| city | A: IDM, source city | B: IDM, all cities | C: context IDM |
|---|---|---|---|
| sprawl_grid | 6.08 | 6.24 | 5.27 |
| dense_old_core | 4.93 | 3.80 | 2.22 |
| freeway | 6.74 | 5.52 | 4.68 |
| **mixed_midsize (held out)** | 4.84 | 4.49 | **3.86** |

The context model still transfers best, but the margin shrank compared
with v0.1, and it is not better on every single scenario.

**What it recovered and what it missed** (held-out city):
- Recovered: desired speed much better than the global model (20.4 vs. 27.5; hidden 13.9);
  shorter headway with scarce parking and congestion; longer headway in poor visibility.
- Missed: the wet-road effect on headway; reaction time (0.46 s learned vs. 0.69 s hidden);
  and it credited headway effects to correlated features (speed limit, heavy-vehicle share).

This is the main lesson of the more realistic version: once drivers vary
and perceive imperfectly, **which context feature causes which behaviour
becomes hard to identify from trajectories**. That identifiability problem
is a research question in its own right.

These numbers only test the pipeline; the hidden rule lives in `synthetic.py`.

## Demographic trial (synthetic cities only)

Held-out city, Wasserstein-1 distance between simulated and observed headway
distributions (lower = more realistic):

| driver group | true params (oracle) | road only | + literature effects | + learned effects | shuffled control |
|---|---|---|---|---|---|
| under 25 | 0.116 | 0.340 | 0.126 | **0.114** | 0.351 |
| 25–64 | 0.058 | 0.181 | 0.146 | 0.178 | 0.173 |
| 65+ | 0.123 | **0.338** | 0.574 | 0.437 | 0.377 |

Demographics help young drivers a lot and hurt older drivers. Details in
`DEMOGRAPHIC_EVIDENCE.md`.

## Connected-vehicle validation (synthetic corridor)

Five signals over 1.25 km, 40 km/h, 350 veh/h. "Observed" data is the hidden
true world sampled like connected-vehicle data (1 s, 2 m GPS noise).

| simulator | stops/trip | median travel time |
|---|---|---|
| A: default IDM | 0.93 | 129 s |
| B: IDM + speed limit | 0.79 | 146 s |
| C: right road rule + literature demographics, no driver spread | 1.07 | 180 s |
| O: true world, another day | 1.75 | 221 s |
| observed | 1.98 | 228 s |

- With errors this large, about **15 probe trips** (one peak hour at 4 %
  penetration) already separate every candidate from the noise floor.
- Model C shows that the **spread between drivers matters**: with the right
  average behaviour but no variation, platoons move too smoothly and
  vehicles stop half as often as observed.
- **Signal retiming** is visible through 4 % probe data: arrival on green
  10 % → 62 %, trips with 3+ stops 100 % → 22 %, median travel time
  253 s → 229 s (66 and 76 probe trips over 5 hours).

Real probe data goes in through `load_probe_csv` with columns
`trip_id, timestamp, speed_mps (or speed_kmh)` and either `distance_m` or
`lat, lon` plus the corridor centreline.

## CAV experiment 1: do smoothing benefits survive human adaptation?

10% smoothing CAVs on a 2-lane ring at 30 veh/km/lane, the same drivers for
10 simulated days, 3 driver populations.

| Setting | Energy saving vs human only, day 1 → day 10 | Wave reduction, day 1 → day 10 | Humans' gap factor toward CAVs on day 10 |
|---|---|---|---|
| no learning | 38.4% → 38.4% | 86.4% → 87.5% | 1.00 |
| learning | 38.4% → 38.0% | 86.2% → 87.2% | 0.82 |
| fast learning | 38.4% → 38.1% | 86.3% → 86.5% | 0.53 |

In this model the benefits survive: humans learned to accept gaps half as
long in front of CAVs, cut-ins rose by about 10–20%, yet energy and wave
reduction barely moved. The smoother's large gaps absorb cut-ins without
hard braking. Untested channels: merges and lane drops, higher CAV shares,
CACC platoons, and the slow travel-behaviour loop (departure time, hurry).

## ScenarioAgent (v0.7): learn from a video of a near-miss or crash

`ctxsim.agent` takes a traffic video and returns: the critical event, how likely the
follower was sober / drunk / on the phone / texting / drowsy, what happens across
thousands of re-runs of the same event, what a CAV behind (or instead of) that driver
should do, and a memory entry that makes the next similar event faster to judge.
Synthetic check (12 impaired + 12 sober scenes not used for tuning): P(impaired)
averages 0.52 vs 0.19, AUC 0.97; crash time within 0.2 s, impact speed 48 vs 44 km/h.
Details and limits: docs/SCENARIO_AGENT.md.

## Next steps

0. Calibrate the driver-spread head against probe distributions (stops, travel time), not just mean trajectories.
0. Fix older-driver identifiability: reaction time and headway trade off; needs more older-driver data or a stronger structural assumption.
1. Run `io/argoverse2.py` on a few Argoverse 2 scenarios and inspect the pairs.
2. Per-segment context from OpenStreetMap (lane width, grade from elevation) and weather.
3. Train the driver-spread head by distribution matching, so simulated populations match observed variability.
4. Fix identifiability: more varied training cities, or a causal design (vary one feature, hold others).
5. 2-D interactions (yielding, merging) with `KinematicBicycle`.
