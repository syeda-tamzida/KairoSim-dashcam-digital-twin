# Stage 9: Do LLMs know how road users behave?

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

## Models

| Model (as requested from the API) | Runs | Conditions |
|---|---|---|
| Claude Opus 5.5 | 1 | in this project's chat, no web search for the answers; not blind for pedestrian speed and start-up delay |
| Gemini 3.8 Flash | 3 | Gemini API, no tools, temperature 1.0, fresh request each run (`run_gemini.py`) |
| Gemini 3.5 Flash | 3 | same |
| Gemini 3.1 Flash-Lite | 3 | same |

Gemini 2.5 Pro was no longer available to new API users. One Gemini 3.8 Flash answer was malformed JSON and
was asked again. The models' own `model` field is not used: Gemini answers named themselves "Claude 3.5
Sonnet", "gpt-4o" and others, so each answer is identified by the model requested.

## Results

![Shared bias](results/figures/shared_bias.png)
![Predicted vs measured](results/figures/predicted_vs_measured.png)
![Calibration](results/figures/calibration.png)

Median of the model's city medians vs. the measured median (pooled over cities):

| Quantity | Measured | Claude Opus 5.5 | Gemini 3.1 Flash-Lite | Gemini 3.5 Flash | Gemini 3.8 Flash | Spread between models | Error of the models' mean |
|---|---|---|---|---|---|---|---|
| Pedestrian speed (m/s) | 1.25 | 1.32 | 1.30 | 1.32 | 1.30 | 0.01 | 0.06 |
| Cyclist speed (m/s) | 2.56 | 4.60 | 5.42 | 4.68 | 4.52 | 0.41 | 2.25 |
| Time headway (s) | 2.97 | 1.90 | 1.63 | 1.87 | 1.87 | 0.12 | 1.15 |
| Jam spacing (m) | 8.05 | 7.40 | 7.33 | 7.05 | 7.12 | 0.17 | 0.83 |
| Start-up delay (s) | 1.10 | 1.40 | 1.65 | 1.59 | 1.83 | 0.18 | 0.52 |
| Left-turn speed (m/s) | 5.63 | 5.70 | 4.88 | 6.50 | 6.33 | 0.73 | 0.23 |
| Stopping decel. (m/s²) | 2.81 | 2.40 | 2.43 | 2.46 | 2.66 | 0.12 | 0.32 |

(Gemini values are means over three runs. Spread = standard deviation of the four model medians.)

- **The models agree with each other far more than with the data.** On six of seven quantities all four
  models err in the same direction, and for headway, cyclist speed, jam spacing and start-up delay the
  spread between models is a fraction of their shared error. Agreement between LLMs is therefore not evidence
  that a value is right.
- **All are too confident.** For five of seven quantities, real road users fall outside every model's ranges
  more often than stated (ideal shares 0.50 and 0.90).
- **Data from elsewhere beats every model on every quantity:** skill against the other-cities baseline is
  negative in all 28 model-quantity pairs.
- **Newer is not better.** Gemini 3.8 Flash is not better calibrated than 3.5 Flash; the smaller 3.1
  Flash-Lite is worst on cyclist speed and headway.
- **Right where the literature is rich:** pedestrian speed (all within 6 %) and, for some models,
  left-turn speed and stopping deceleration.
- **City differences are not known**, and the measured ones are small; rank correlations with measured city
  medians are inconsistent between models and runs (headway: negative for all four).

These conclusions hold without the quality filter (`results/results_unfiltered.json`).

## Caveats

The data are one fleet's view of six cities in 2020-2021; cyclists include slow riders on mixed streets and
headways include cars closing on a slower leader, exactly as the question sheet defines them. A measurement rule
can bias a quantity; the same-lane rule was checked (above). Claude's answers were not fully blind.

## Reproduce

```bash
python fetch.py data 4000 0                      # about 1 GB, 3 min
python measure.py data m.jsonl                    # about 15 min on one core
python evaluate.py m.jsonl predictions results.json && python figure.py results.json figures
```
