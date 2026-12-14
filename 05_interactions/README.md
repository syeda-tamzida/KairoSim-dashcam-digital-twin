# Stage 5: Four road users that react to each other

Stage 4 changed one car (the white SUV) and replayed everyone else. Here, **four road users from
the real Pittsburgh scene react to each other**, and seven hidden settings are varied to see which
ones decide whether the scene ends in a crash.

![Which setting matters most](results/figures/factor_ranking.png)

## The four road users

| Road user | How it is simulated | Settings varied (real value → range) |
|---|---|---|
| **Camera car** (the vehicle that recorded the scene) | car-following driver (Intelligent Driver Model) that sees the road through a reaction delay; can look away from the road | reaction time 1.4 s → 0.2 s (CAV) … 2.5 s (drowsy); eyes off the road from t = 7 s for 0 … 3 s |
| **Maroon car** (stopped ahead of the camera car) | follows its recorded motion; emergency braking | stops up to 10 m earlier |
| **White SUV** (turning past the camera car) | follows its recorded motion, faster or slower; emergency braking | speed × 0.7 … 1.6 |
| **Pedestrian** `dfaf0eb4` (closest walker to the SUV's path) | walks its recorded path, shifted in time and speed; does not react | starts 4 s earlier … 4 s later; speed × 0.6 … 1.6 |
| **Road** (all cars) | tyre-road friction limits braking and turning | friction 0.9 (dry) → 0.15 (ice) |

Every other road user replays its recording.

## Checks before trusting the results

| Check | Result |
|---|---|
| Camera car's driver model fitted to the real approach (162 settings tried) | best: 1.4 s reaction, 0.8 s headway; position error 0.5 m (root mean square) |
| All four road users, real settings | stay within 0.2–0.3 m of the recording on average (max 1.5 m); no collisions |
| Real vs. simulated room left behind the maroon car | 5.0 m real, 5.8 m simulated |
| Stage 4 results with the updated engine | identical |
| Engine tests | 14 pass (3 new for the reacting drivers) |

## Results

**One setting at a time** (all others at their real values, `results/data/oat.json`):

| Setting | Crash when | Who | Impact speed |
|---|---|---|---|
| Camera car reaction time | ≥ 1.6 s (real: 1.4 s) | camera car hits maroon car | 1–6 m/s |
| Camera car eyes off road | ≥ 1.5 s | camera car hits maroon car | 2–9 m/s |
| Road friction | ≤ 0.15 (ice) | camera car hits maroon car | 3 m/s |
| Maroon car stops earlier | by ≥ 8.75 m | camera car hits maroon car | 2–3 m/s |
| White SUV speed | never (alone) | closest to pedestrian: 0.7 m | — |
| Pedestrian timing | starts ≥ 2 s later | SUV hits pedestrian | 2.4–2.7 m/s |
| Pedestrian speed | walks ≤ 0.72 × as fast | SUV hits pedestrian | 2.4–2.6 m/s |

**A CAV on the same road:** on ice (friction 0.15) the human driver (1.4 s) hits the maroon car at 3.2 m/s;
with a 0.2 s reaction time the camera car stops 8.7 m short.

**All settings at once** (519 random combinations, `results/data/random.json`, `ranking.json`):

- **Rear-end crash:** decided mostly by the camera car's **reaction time** (explains 41 % of the variation alone),
  then **eyes off the road** (16 %) and **friction** (5 %). The rest (about a third) comes from settings acting
  together. In the heatmap, ice barely matters for a slow driver, who crashes anyway, but it matters a lot
  for a fast one: crash rate 5 % on a dry road vs. 64 % on ice at 0.2–0.7 s.
- **SUV hits pedestrian:** decided by the pedestrian's **timing and speed together** (12 % each alone, far
  more together): what counts is *when* the pedestrian reaches the SUV's path. The SUV's speed matters little.
- Crash rates here (71 % rear-end, 26 % pedestrian) are for settings drawn **evenly across wide ranges**: a
  stress test, **not real-world odds**. Weighting each setting by how likely it really is comes next.
- 81 of 600 runs were left out of the ranking: the pedestrian, moved earlier, was hit by a car that only
  replays its recording and therefore could not brake.

## Limits

- Drivers do not adapt to themselves: a slow-reacting driver keeps the same following distance as the
  real driver, so the 1.6 s threshold is a lower bound on how much margin the real driver had.
- The SUV and the maroon car brake only in emergencies (needed deceleration above 2 m/s²) and do not
  anticipate a pedestrian about to step into their path.
- The pedestrian does not react to cars.
- One scene of 15.6 s; settings are drawn evenly, not by how often they occur.

## Files

| File | What it does |
|---|---|
| `../03_pghsim/pghsim/reactive.py` | the reacting road users: `CarFollower`, `TrackDriver`, `Walker` |
| `scripts/multi_baseline.py` | builds the four road users; checks the real settings reproduce the recording |
| `scripts/multi_study.py` | runs one-at-a-time sweeps (63 runs) and random combinations (600 runs), about 2 min on 2 CPU cores |
| `scripts/multi_rank.py` | ranks the settings (first-order sensitivity index) and the reaction × friction table |
| `scripts/multi_figure.py` | draws the figure |

Reproduce from `05_interactions/scripts`:

```bash
export PYTHONPATH=../../03_pghsim PGH_LOG=/path/to/av2/val/02678d04-cc9f-3148-9f95-1ba66347dff9
python multi_baseline.py && python multi_study.py && python multi_rank.py && python multi_figure.py
```
