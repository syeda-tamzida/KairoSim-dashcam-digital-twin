# Stage 9: Do LLMs know how road users behave? (in progress: more models to come)

Stage 6 used a language model to propose behaviour distributions for one encounter. This stage tests whether
such proposals can be trusted, at scale: LLMs predict seven behaviour distributions for six US cities, and
the predictions are scored against what road users actually did in the Argoverse 2 motion-forecasting data.

## Pre-registration

The question sheet (`prompt.md`) and each model's answers (`predictions/`) are committed **before any
Argoverse 2 motion-forecasting data is downloaded or measured**. The commit history is the timestamp.

| File | SHA-256 |
|---|---|
| `prompt.md` | `b06c5ad9766d60e5bc1cc6abff1ffaf0825766e752a58ede17b557d46e3fca93` |
| `predictions/claude-opus-5-5.json` | `1d5bdc351b2a58c2b196327cd2765bb6ac7e8bec50b0ef510d980a2065199c9e` |

Claude's answers are not fully blind for pedestrian speed and start-up delay (see `conditions` in its file).

## Quantities

Pedestrian walking speed, cyclist speed, car-following time headway, queue jam spacing, queue start-up delay,
left-turn speed and stopping deceleration; 5th/25th/50th/75th/95th percentiles over individual road users,
for Austin, Detroit, Miami, Pittsburgh, Palo Alto and Washington DC.

## Data and measurement

4,000 scenarios drawn at random (seed 0) from the 24,988 Argoverse 2 motion-forecasting validation scenarios
(`fetch.py`), 11 s each at 10 Hz. `measure.py` measures each quantity once per road user or event, as defined in
`prompt.md`. A quality filter, fixed before any prediction was scored, keeps the longest continuous stretch of each
track (at least 3 s) and drops tracks whose 0.5 s-smoothed speed changes faster than the road user can
(pedestrian 3, cyclist 4, car 8 m/s²); it removes jumps in short track fragments (a first look at 60 scenarios
showed pedestrians "walking" at 4-7 m/s and stops at 19 m/s²). Results without the filter are in
`results/results_unfiltered.json`. The same-lane rule (1.2 m, 20 deg) was checked at 0.8 m / 15 deg and
1.8 m / 30 deg: median headway 2.99-3.01 s, median jam spacing 8.17-8.25 m.

Individuals measured (cities with at least 30 are scored): pedestrians 5,983; cyclists 454; car-following
headways 10,735; jam spacings 3,248; start-up delays 1,167; left turns 651; stops 886.

## First result: Claude Opus 5.5

![Predicted vs measured](results/figures/predicted_vs_measured.png)
![Calibration](results/figures/calibration.png)

| Quantity | Share inside 50 % range | Share inside 90 % range | Skill vs. other-cities data |
|---|---|---|---|
| Pedestrian speed | 0.45 | 0.85 | -0.04 |
| Cyclist speed | 0.21 | 0.47 | -0.49 |
| Time headway | 0.40 | 0.79 | -0.31 |
| Jam spacing | 0.32 | 0.71 | -0.11 |
| Start-up delay | 0.38 | 0.65 | -0.13 |
| Left-turn speed | 0.50 | 0.88 | -0.01 |
| Stopping deceleration | 0.56 | 0.89 | -0.10 |

- **Too confident.** Real road users fall outside the predicted ranges more often than stated for five of
  seven quantities (ideal: 0.50 and 0.90).
- **Systematic biases.** Headway predicted about 1 s too short in every city (1.8-2.0 s vs. 2.8-3.2 s measured);
  cyclists predicted about twice as fast as measured; stops predicted too gentle.
- **Good where the literature is rich.** Pedestrian speed and left-turn speed centres are close.
- **No knowledge of city differences.** Rank correlations between predicted and measured city medians are
  weak or negative; the measured differences between cities are themselves small.
- **Data from elsewhere beats the LLM.** Percentiles measured in the other five cities score better than the
  LLM's for every quantity (negative skill).

These conclusions hold without the quality filter.
