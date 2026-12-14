# Stage 4: "What if" futures, simulated and rendered in the 3D twin

One real moment, four futures. A white SUV turns right out of a cross street and passes the stopped camera car on
the real Pittsburgh drive. The [Stage 3 engine](../03_pghsim/) replays it with a simulated driver, changes two
hidden factors (speed and road friction), checks every future for conflicts, and the moved SUV is rendered inside
the [Stage 2 OmniRe twin](../02_omnire/) from the real camera.

![Real drive and three what-if futures rendered in the 3D twin](results/figures/four_futures.webp)

High-quality video: [results/videos/four_futures_3d.mp4](results/videos/four_futures_3d.mp4)

## The real event

- The white SUV (Argoverse track `d73dc255`, OmniRe object 13) enters from the cross street at about 3 m/s,
  turns right and accelerates to 6 m/s in the oncoming lane.
- It passes the camera car, which is stopped behind the maroon car at the light, with 1.5 m clearance and a
  minimum time-to-collision of 2.2 s.

## Checks before changing anything

| Check | Result |
|---|---|
| Real log on the HD map: moving vehicles inside a lane and aligned with it | 95.3 % of 1,095 checks, 0 off-road |
| Simulated driver reproducing the real turn | within 0.3 m sideways and 0.3 m along the path |
| SUV found inside the OmniRe model by matching trajectories | mean distance 0.21 m |
| Moved poses vs. simulated poses (pose maths) | under 1 mm, 0.01 degrees |
| Frame alignment | drivestudio frame f = engine step f + 1 (first LiDAR sweep dropped) |

## Results

| Future | Hidden factors | Clearance to camera car | Min. time-to-collision | Outcome |
|---|---|---|---|---|
| Real drive | none | 1.5 m | 2.2 s | safe |
| Simulated, same turn | none | 1.5 m | 2.0 s | safe (close to the real drive) |
| 30 % faster, dry road | speed | 1.5 m | 1.4 s | near miss |
| 45 % faster, icy road | speed + friction | 0 m | - | **slides into the camera car** |
| 60 % faster, icy road | speed + friction | 8.1 m | - | **slides into the maroon car** |

### Speed x road friction

Outcome for every combination (speed relative to the real turn; friction 0.9 = dry asphalt, about 0.5 = wet,
0.15-0.2 = ice). TTC = minimum time-to-collision involving the SUV.

| Road friction \ speed | x1 | x1.15 | x1.3 | x1.45 | x1.6 | x1.8 | x2 |
|---|---|---|---|---|---|---|---|
| 0.9 dry | TTC 2.0 s | TTC 1.7 s | TTC 1.4 s | TTC 1.3 s | TTC 1.2 s | TTC 1.0 s | TTC 1.0 s |
| 0.7 | TTC 2.0 s | TTC 1.7 s | TTC 1.4 s | TTC 1.3 s | TTC 1.2 s | TTC 1.0 s | TTC 1.0 s |
| 0.5 wet | TTC 2.0 s | TTC 1.7 s | TTC 1.4 s | TTC 1.3 s | TTC 1.2 s | TTC 1.0 s | TTC 1.0 s |
| 0.3 | TTC 2.0 s | TTC 1.7 s | TTC 1.4 s | TTC 1.2 s | TTC 0.6 s | **hits camera car** | **hits maroon car** |
| 0.2 icy | TTC 2.0 s | TTC 1.7 s | TTC 0.7 s | **hits camera car** | **hits maroon car** | **hits maroon car** | **hits maroon car** |
| 0.15 icy | TTC 1.9 s | TTC 0.2 s | **hits maroon car** | **hits maroon car** | **hits maroon car** | **hits pedestrian** | **hits pedestrian** |

**Speed alone produces near misses; crashes need speed and low friction together.** The probability of a crash
in this moment therefore depends on how likely each combination is, which is what the probability engine will
weight next.

## Limits

- The camera car and all other road users are replayed from the recording, so they do not react to the sliding
  SUV. A reacting camera car (the CAV response) is the next step.
- OmniRe saw the SUV only from 20-40 m away. When it comes very close (the icy crash), its roof and side are
  smeared: there is no real detail to show.
- The tyre model is a simple friction limit on lateral acceleration (no skidding dynamics or yaw spin).
- Only speed and friction are varied here; driver reaction and distraction are built into the engine but did not
  bring this SUV toward the camera car.

## Files

| Path | Content |
|---|---|
| `scripts/suv_whatif.py` | runs the variations and the speed x friction scan; writes per-frame paths and pose corrections |
| `scripts/render_whatif_omnire.py` | moves the SUV inside a trained OmniRe model and renders real vs. what-if videos |
| `scripts/setup_pod.sh`, `scripts/run_render.sh` | one-shot setup and rendering on a rented RTX 4090 (about 20 min, under $1) |
| `results/data/` | results, the speed x friction scan, and per-frame SUV paths for every variation |
| `results/videos/` | four futures in 3D and in bird's-eye view, the 45 % faster icy case alone, the real log replay |
| `results/figures/` | stills |

Reproduce: `cd 03_pghsim && PYTHONPATH=. python ../04_whatif/scripts/suv_whatif.py <log_dir> out/ --grid --video`,
then render on a GPU with `scripts/setup_pod.sh` and `scripts/run_render.sh`.

## Credits and licenses

Data: Argoverse 2 Sensor Dataset, CC BY-NC-SA 4.0; all videos, figures and paths here are derived from it and
shared under the same license, for non-commercial use. Rendering uses OmniRe / drivestudio (MIT, not included).
Scripts: MIT License (see the `LICENSE` file at the repository root).
