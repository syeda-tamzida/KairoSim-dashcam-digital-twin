# Stage 5: Four road users that react to each other

Stage 4 changed one car (the white SUV) and replayed everyone else. Here, **four road users from
the real Pittsburgh scene react to each other**, and seven hidden settings are varied to see which
ones decide whether the scene ends in a crash.

![Which setting matters most](results/figures/factor_ranking.png)

> **Correction (14 Dec 2026).** The first version of this stage had a bug: each driver's path ended where
> the real road user stopped, so a car stopped beyond that point was measured as up to 9.5 m closer than
> it was. Drivers also did not anticipate. Both are fixed, the camera car was refitted and every result
> below was recomputed. The earlier claim that reaction time was the main cause of the rear-end crash
> does not hold: looking away from the road is.

## The four road users

| Road user | How it is simulated | Settings varied (real value → range) |
|---|---|---|
| **Camera car** (the vehicle that recorded the scene) | car-following driver (Intelligent Driver Model) that sees the road through a reaction delay and **anticipates** (extrapolates what it last saw, as in the Human Driver Model); can look away from the road | reaction time 1.4 s → 0.2 s (CAV) … 2.5 s; eyes off the road from t = 7 s for 0 … 3 s |
| **Maroon car** (stopped ahead of the camera car) | follows its recorded motion; emergency braking | stops up to 10 m earlier |
| **White SUV** (turning past the camera car) | follows its recorded motion, faster or slower; emergency braking; **yields** to a pedestrian predicted to cross its path | speed × 0.7 … 1.6 |
| **Pedestrian** `dfaf0eb4` (closest walker to the SUV's path) | walks its recorded path, shifted in time and speed; does not react | starts 4 s earlier … 4 s later; speed × 0.6 … 1.6 |
| **Road** (all cars) | tyre-road friction limits braking and turning | friction 0.9 (dry) → 0.15 (ice) |

Every other road user replays its recording.

## Checks before trusting the results

| Check | Result |
|---|---|
| Camera car's driver model fitted to the real approach and stop (288 settings tried) | best: 1.4 s reaction, 0.5 s headway, 4 m standstill gap; position error 0.29 m (root mean square). Reaction times 1.0–1.8 s fit almost as well: one recording cannot pin it down |
| All four road users, real settings | stay within 0.2–0.3 m of the recording on average (max 1.1 m); no collisions |
| Room left behind the maroon car | 5.0 m real, 4.4 m simulated |
| SUV yielding switched on, real settings | SUV still follows its recording (0.19 m average error) |
| Stage 4 results with the updated engine | identical |
| Engine tests | 15 pass |

## Results

**One setting at a time** (all others at their real values, `results/data/oat.json`):

| Setting | Crash when | Who | Impact speed |
|---|---|---|---|
| Camera car eyes off road | ≥ 2.25 s | camera car hits maroon car | 5–9 m/s |
| Road friction | ≤ 0.15 (ice) | camera car hits maroon car | 2.7 m/s |
| Camera car reaction time | never (0.2–2.5 s); room left grows from 3.1 m to 7.5 m, because an anticipating driver allows for its own delay | — | — |
| Maroon car stops earlier | never (up to 10 m) | — | — |
| White SUV speed | never; closest to pedestrian 0.95 m | — | — |
| Pedestrian timing | starts 4 s later (1–3 s later: the SUV yields, closest 0.5 m) | SUV hits pedestrian | 2.7 m/s |
| Pedestrian speed | walks 0.6 × as fast (0.72 ×: near miss, 0.08 m) | SUV hits pedestrian | 1.9 m/s |

The 2.25 s threshold for looking away is close to the 2 s beyond which naturalistic driving studies
(100-Car study, SHRP 2) find a clearly higher crash risk.

**All settings at once** (519 random combinations, `results/data/random.json`, `ranking.json`):

- **Rear-end crash:** decided by **looking away from the road** (explains 59 % of the variation alone), then
  **friction** (11 %). On a dry road a crash needs a glance of 1.8 s or more; on ice even short glances can be
  enough (heatmap).
- **SUV hits pedestrian:** decided by the pedestrian's **speed** (11 %) and **timing** (5 %), mostly together.
- Crash rates here (43 % rear-end, 7 % pedestrian) come from settings drawn **evenly across wide ranges**: a
  stress test, **not real-world odds**. Real-world odds are estimated in [Stage 6](../06_probability/).
- 81 of 600 runs were left out of the ranking: the pedestrian, moved earlier, was hit by a car that only
  replays its recording and therefore could not brake.

## Limits

- Anticipation makes a slower driver keep *more* room, a known property of the Human Driver Model; real drivers
  vary in how well they compensate.
- The SUV and the maroon car brake only in emergencies (needed deceleration above 2 m/s²); the SUV's yielding uses
  constant-velocity predictions of pedestrians.
- The pedestrian does not react to cars.
- One scene of 15.6 s.

## Files

| File | What it does |
|---|---|
| `../03_pghsim/pghsim/reactive.py` | the reacting road users: `CarFollower`, `TrackDriver`, `Walker` |
| `scripts/multi_baseline.py` | builds the four road users; checks the real settings reproduce the recording |
| `scripts/multi_study.py` | runs one-at-a-time sweeps (63 runs) and random combinations (600 runs), about 3 min on 2 CPU cores |
| `scripts/multi_rank.py` | ranks the settings (first-order sensitivity index) and the glance × friction table |
| `scripts/multi_figure.py` | draws the figure |

Reproduce from `05_interactions/scripts`:

```bash
export PYTHONPATH=../../03_pghsim PGH_LOG=/path/to/av2/val/02678d04-cc9f-3148-9f95-1ba66347dff9
python multi_baseline.py && python multi_study.py && python multi_rank.py && python multi_figure.py
```
