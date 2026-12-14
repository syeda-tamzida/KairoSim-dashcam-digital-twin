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
| `results/data/` | `probability_report.json`, every simulated run (`proposal_runs.json`, `cav_runs.json`) |

Reproduce from `06_probability/scripts` (about 15 min on 2 CPU cores):

```bash
export PYTHONPATH=../../03_pghsim:../../05_interactions/scripts PGH_LOG=/path/to/av2/val/02678d04-...
RERUN=1 N=2400 python prob_engine.py && N=800 python prob_cav.py && python prob_figure.py
```
