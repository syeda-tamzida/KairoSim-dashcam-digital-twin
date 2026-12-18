# Stage 6: How likely is each future?

Stage 5 asked *which* settings cause a crash. This stage asks *how likely* a crash is in this encounter,
given realistic beliefs about each setting, and how much the answer depends on those beliefs.

![Crash probability](results/figures/crash_probability.png)

## Method

1. **Beliefs** (`scripts/prob_priors.json`): one distribution per setting, each with its source. Some come from the
   literature (pedestrian crossing speed, tyre-road friction by surface, the 2 s glance finding); others are
   marked **ASSUMPTION** and are placeholders to be learned from many scenes.
2. **Sampling**: 2,400 simulations drawn from a *defensive mixture* (Hesterberg 1995): 70 % from the beliefs,
   30 % from the stage 5 stress test, so rare crash conditions are still visited.
3. **Importance weights** w = belief(x) / sampling(x) turn those runs into probabilities. Any other belief can be
   applied afterwards **without new simulations**, which is how the right-hand panel is made.
4. **Uncertainty**: effective sample size and bootstrap 95 % intervals.
5. **Automated camera car**: 770 direct simulations with the same beliefs for everything else, but a 0.2–0.3 s
   reaction time, no glances away, and braking planned within the road's grip.

| Check | Result |
|---|---|
| Weights average 1 (sampling and belief densities consistent) | 0.999 |
| Sampler vs. exact expected glance length | 0.217 s vs. 0.2195 s |
| Effective sample size | 1,646 of 2,400 runs |

## Results

| | Rear-end (camera car hits maroon car) | SUV hits pedestrian |
|---|---|---|
| Human camera car (calibrated) | **2.6 %** [1.9, 3.4] | **2.5 %** [1.8, 3.3] |
| Automated camera car | **0 of 770 runs** (below 0.4 %) | 2.5 % [1.6, 3.8] |

- Of the crash probability (either type), **48 %** comes from runs where the driver looked away, **36 %** from snowy or icy roads
  and 17 % from reaction times over 1.6 s (shares overlap).
- The most likely single crash is a rear-end on an icy road with an ordinary driver (1.35 s reaction, no glance away),
  at 2.5 m/s.
- **Which belief matters**: how often drivers glance away moves the rear-end risk from 1.3 % to 4.5 %; snow and ice
  from 1.6 % (summer) to 3.7 % (twice as much); how variable pedestrian timing is moves the pedestrian risk from 2.5 %
  to 4.6 %. The spread of reaction times barely matters.
- The automated camera car removes its own crash type but **not** the pedestrian risk next to it: the next question
  is what the CAV can do for others (warn, yield, signal).

## Beliefs proposed by an LLM, checked by data

The beliefs above were written by the author. Here a language model proposes them instead, and the numerical model
decides how far to trust each proposal. **The LLM proposes, the numerical model decides.**

![Beliefs from an LLM, checked by data](results/figures/belief_probability.png)

1. **Propose** (`belief/llm_beliefs.json`): for each of the seven settings, the LLM (Claude, with web search) gives a
   distribution in the same form as `prob_priors.json`, a low and a high alternative, its sources, a confidence and its
   reasoning. It also lists three **structural hypotheses** the current model cannot express (drivers slow down on
   icy roads; fewer long glances while turning; the pedestrian waits for the turning SUV). Those need new factors
   and new simulations, so they are recorded, not used.
2. **Check against data** where the recording has evidence:
   - *Reaction time.* Refitting the camera car inside the four-user simulator at each reaction time (0.4–2.4 s) gives a
     clear best fit at **1.6 s** (position error 0.26 m; 0.31 m at 1.5 and 1.7 s; 0.59 m at 1.0 s). The LLM's
     literature value (1.25 s for an unexpected lead-car stop) is the prior; the fit pulls it to **1.49 s** (the
     fit is counted as 2 independent pieces of evidence, an assumption; with 5 it gives 1.57 s).
   - *Pedestrian speed.* The seven walking pedestrians in this log cross at 1.19–1.72 m/s, a spread of 13 % of their
     mean; the LLM's 16 % (from a signalised-crosswalk study) is pulled to **15 %**.
   - The other five settings have no evidence in one recording (no in-cabin view, one day of weather), so the LLM's
     proposal stands, and its low/high alternatives become a robustness range.
3. **Reweight** the same 2,400 runs under each set of beliefs. No new simulations.

| Beliefs | Rear-end | SUV hits pedestrian | Either | Effective runs |
|---|---|---|---|---|
| Author | 2.6 % [1.9, 3.4] | 2.5 % [1.8, 3.3] | 5.1 % [4.1, 6.2] | 1,646 |
| LLM proposal | 2.9 % [2.0, 4.2] | 3.7 % [2.5, 5.1] | 6.4 % [4.8, 8.3] | 414 |
| **LLM + data check** | **4.3 %** [3.0, 5.8] | **3.5 %** [2.3, 4.7] | **7.5 %** [5.9, 9.3] | 1,074 |
| Range over the LLM's low/high guesses (31 of 32 corners with ≥ 100 effective runs) | 0.7–14.7 % | 1.0–6.2 % | 2.2–18.7 % | ≥ 100 |

What this shows:
- The data corrected the LLM where it could: the LLM's textbook reaction time was faster than this driver's, and
  correcting it raised the rear-end risk from 2.9 % to 4.3 %.
- **The chance of a glance away is the guess that matters**: moving it between the LLM's low and high values
  moves the answer from 5.2 % to 14.3 %. Road-surface shares move it from 6.0 % to 9.5 %; the lead car's stop
  point does not move it. This is where data from many scenes (or in-cabin video) would help most.
- **What holds under every set of beliefs**: a crash in this encounter is a few in a hundred, not one in a thousand,
  and the pedestrian risk stays between 1 % and 6 %. **What does not hold**: which crash type is more likely; the
  pedestrian crash is the more likely one in only 36 % of the corners.
- Every source in `llm_beliefs.json` must be checked by a person before it is cited; entries marked VERIFY were not
  confirmed from the full text.
- The single-car fit of stage 5 favoured 1.4 s; inside the four-user simulator (with anticipation) the best fit is 1.6 s.

Reproduce from `06_probability/belief` (a few minutes on 2 CPU cores):

```bash
export PYTHONPATH=../../03_pghsim PGH_LOG=/path/to/av2/val/02678d04-...
python ped_speeds.py && python reaction_profile.py && python combine.py && python belief_figure.py
```

## How to read these numbers

They are the chance of a crash **given this exact encounter** (this queue, this turning SUV, this pedestrian)
and the stated beliefs, not a crash rate per mile. Several beliefs are assumptions; the point of the engine is
that each can be replaced by data from many scenes, and the answer updates without new simulations.

## Files

| File | What it does |
|---|---|
| `scripts/prob_priors.json` | the beliefs, one per setting, with sources |
| `scripts/prob_engine.py` | sampling, simulation, importance weights, intervals, belief changes |
| `scripts/prob_cav.py` | the automated camera car, simulated directly |
| `scripts/prob_figure.py` | the figure |
| `belief/llm_beliefs.json` | beliefs proposed by the LLM, with sources, confidence, low/high alternatives and structural hypotheses |
| `belief/ped_speeds.py`, `belief/reaction_profile.py`, `belief/combine.py`, `belief/belief_figure.py` | data check, reweighting, robustness range, figure; results in `belief/results/` |
| `results/data/` | `probability_report.json`, every simulated run (`proposal_runs.json`, `cav_runs.json`) |

Reproduce from `06_probability/scripts` (about 15 min on 2 CPU cores):

```bash
export PYTHONPATH=../../03_pghsim:../../05_interactions/scripts PGH_LOG=/path/to/av2/val/02678d04-...
RERUN=1 N=2400 python prob_engine.py && N=800 python prob_cav.py && python prob_figure.py
```
