# ScenarioAgent — video in, futures and CAV advice out

```
video ─► detector + tracker ─► trajectories in metres ─► critical events
            (motion or YOLO)     (calibration)            (crash, near miss, hard brake, cut-in)
                                                                  │
   memory (SQLite) ◄── store event, outcomes, lesson ◄──┐         ▼
   "seen something like this?"  ──────────────────────► recall   driver-state inference
                                                         │       sober / alcohol / phone / texting / drowsy
                                                         │                │
                                                         │                ▼
                                                         │       futures: 1000 per state
                                                         │       (driver traits, lapses, friction,
                                                         │        harder braking) × CAV actions
                                                         │                │
                                                         └── choose action, explain (rules or LLM)
```

## Run it

```bash
pip install numpy scipy opencv-python matplotlib
python -m ctxsim.agent demo                      # synthetic drunk-driver crash, end to end
python -m ctxsim.agent analyze clip.mp4 --m-per-px 0.1 --describe "night, wet road, 45 mph"
python -m ctxsim.agent analyze clip.mp4 --detector yolo        # pip install ultralytics (uses your GPU)
python -m ctxsim.agent recall                    # what is in memory
python -m ctxsim.agent feedback --event 3 --action defensive --crashed 0   # add a real outcome
python -m ctxsim.agent demo --reasoner ollama    # local LLM wording (ollama pull qwen2.5:7b)
python -m ctxsim.agent demo --reasoner anthropic # Claude wording (ANTHROPIC_API_KEY)
```

In Python:

```python
from ctxsim.agent import ScenarioAgent, Calibration
agent = ScenarioAgent("memory.db")
rep = agent.analyze_video("clip.mp4", Calibration(m_per_px=0.1), description="night, wet")
print(rep.text); rep.save("out")
agent.what_if(rep.events[0].scenario, "alcohol_0.08")   # force one driver state
```

**Calibration.** For overhead footage give metres per pixel and the road's angle in the
image. For an oblique camera, give four image points with known road coordinates:
`Calibration.from_points([[x,y]...], [[along, across]...])` (lane-marking corners work).

## How impairment is simulated

A drunk or distracted driver is not just "a slower driver". Each state changes four things:

| state | reaction time | following gap | noise / weaving | lapses (driver stops updating) | source |
|---|---|---|---|---|---|
| alcohol (BAC 0.08) | +0.15 s | ×0.8 | speed SD +0.69 km/h, SDLP +4 cm | 0.3/min, 0.5–2 s | PMC9671988; Van Dyke & Fillmore 2017; lapses assumed |
| phone talk | +0.25 s | ×1.05 | small | none | Caird et al. 2008 meta-analysis |
| texting | ×1.3 | ×1.0 | more | 4/min, 0.8–4 s glances | Drews et al. 2009; Caird et al. 2014; glances assumed |
| drowsy | +0.2 s | ×1.0 | more | 0.25/min, 4–14 s microsleeps | Moller et al. (Driving Assessment); PMC2808128; ERSO |

During a lapse the driver keeps the last pedal input. That is how rear-end crashes with
impaired drivers usually happen: the leader brakes during the lapse. Every value marked
"assumed" in `impairment.py` should be calibrated (driving-simulator data, SHRP2 event
data). The prior shares of each state (`default_prior`) are also assumed placeholders,
higher at night; replace them with local survey or crash-report shares.

## How the agent decides "was this driver impaired?"

For each state it re-simulates the follower 1000 times behind the observed leader and
measures how well the simulations reproduce the observed speed and position (Gaussian,
tempered for autocorrelation), whether they crash when the video shows a crash, and the
lane-position spread against this video's own baseline. Bayes' rule with the prior gives
the posterior. Alcohol, texting and drowsiness leave similar traces in a short clip, so
expect "impaired, type uncertain" rather than a confident label.

## CAV actions compared on the same futures

`acc` (1.4 s), `cacc_v2x` (0.8 s + V2X feed-forward and crash broadcast, 10% packet loss),
`defensive` (2.2 s, 3.0 s if the car ahead looks impaired, plans with 70% of the assumed
friction), `lane_change` (escape when TTC < 3 s if the next lane is free, p = 0.6).
References: `human_behind` (an ordinary driver in the same spot) and `cav_in_seat`
(the follower replaced by a CAV). The CAV plans with the friction it believes; futures
sample the real friction lower ("wetter than it looked"), which is where actions differ.

## Memory

`scenario_memory.db` (SQLite) stores events, per-action outcomes, real feedback and
one-line lessons. A new event is compared with the stored ones by a standardised
signature (speeds, gap, headway, leader braking, weaving, friction, night). Each
action's success is a Beta posterior summed over similar events: simulated outcomes
count as at most 20 pseudo-trials, real feedback counts fully. The report says whether
memory and the new simulation agree.

## Limits (read before using results)

* Tested on synthetic overhead video only. Real footage needs YOLO, a good calibration,
  and a camera that sees the whole approach. Contact makes blobs merge, so the last
  0.5 s before a crash is dropped and impact speed is extrapolated.
* Bumps under ~11 km/h closing speed are not separated from tracking error.
* One lane, longitudinal physics; lateral crashes, intersections and pedestrians are not modelled.
* The detection numbers (AUC 0.97) come from synthetic scenes generated by a model of the
  same family, so they are an upper bound.
* The LLM only extracts context from your description and rewrites explanations; every
  probability comes from the simulator.

## Related work to cite and differ from

Dashcam video → Scenic → CARLA with vision-language models (arXiv 2411.16027);
CounterScene, counterfactual causal scene generation (arXiv 2603.21104); EvoDrive,
self-improving LLM driving agents (arXiv 2606.03678); CLOSURE, self-evolving risk scenario
library (TRID 2721181); ChatSUMO. Most generate adversarial or plausible scenarios. This
agent instead weights futures by how well each driver state explains the observed video,
models impairment through lapses with literature effect sizes, and keeps a memory of
which CAV action worked.
