# Stage 7: Photoreal futures, checked against the simulation

**Status: all ten futures of the what-if page made photoreal and checked (run 2, 16 Dec 2026, one A100 80 GB,
about 3.5 hours, with masks where the camera leaves the recorded path).** Run 1 (14 Dec, two clips, no masks) is kept below.

## Run 2: all ten futures

![All ten futures, photoreal](results/figures/run2_all_futures.webp)

| Future (93 frames, 5.2-14.4 s, 1280×720) | Agreement with the simulation (detector F1) | Matched boxes overlap | Missing / invented road users |
|---|---|---|---|
| `real` (the real drive) | 0.80 | 0.89 | 112 / 84 |
| `distracted` (crash, 30 km/h) | 0.77 | 0.81 | 69 / 157 |
| `ice` (crash, 10 km/h) | 0.81 | 0.84 | 51 / 131 |
| `ice_cav` | 0.79 | 0.85 | 79 / 130 |
| `rain` | 0.76 | 0.82 | 60 / 182 |
| `ped_late` | 0.82 | 0.83 | 66 / 131 |
| `ped_late_noyield` (crash, 9 km/h) | 0.79 | 0.82 | 81 / 156 |
| `ped_very_late` (crash, 10 km/h) | 0.80 | 0.84 | 76 / 128 |
| `speeding` | 0.84 | 0.85 | 52 / 143 |
| `suv_fast` | 0.83 | 0.82 | 60 / 126 |

Real drive against the real camera: 3D twin F1 0.91 (overlap 0.93, PSNR 32.2 dB); photoreal F1 0.80 (overlap 0.88,
PSNR 25.8 dB).

- **The masks worked where it mattered:** after a crash the camera is where the real car never was, and the 3D twin
  shows broken noise there. Cosmos now paints a car and road in that area instead of copying the noise
  (below: distracted crash). The car it paints is plausible but not exact: shape and colour drift.
- **Invented content:** the photoreal clips hold more road users than the simulation (about 130-180 invented boxes over
  93 frames, mostly parked or distant cars). Weather prompts add their own detail: the `ice` clip gets snow piles and a
  dark blob in the sky, and the bottom edge sometimes shows a strip of the camera car's bonnet.
- **Agreement went down slightly** from run 1 (0.84 → 0.77-0.84) because these clips cover the second half of the
  drive, where the camera leaves the recorded path, and because the masked areas are painted freely. That is the
  trade-off: no noise, but more room for the video model to invent.

![Distracted crash: 3D twin vs photoreal, run 2](results/figures/run2_distracted_crash.webp)

Files: `results/run2/videos/` (`photoreal_*.mp4`, `compare_*.mp4` side by side, `twin_3d/*.mp4` full 3D renders,
`real_camera.mp4`), `results/run2/checks/*.json`.

## Top-down check: where the generated road users are, in metres

The image check above asks whether road users appear in the same place *in the picture*. This check asks where they
are *on the ground*, in the spirit of the bird's-eye view used by driving world models such as BirdDreams
(arXiv:2611.14815). For every frame a detector (YOLOv8s) finds road users; the foot of each box is lifted onto the
ground with the camera calibration of the log, the simulated camera pose and the HD-map ground height; the point is then
compared with the footprints of the simulated road users at the same moment (`scripts/bev_check.py`).

Baseline, real drive seen by the **real camera**: 79 % of detections within 2 m of an annotated road user; maroon car
placed 0.38 m and white SUV 1.04 m from their true footprints. That is the error of the lifting method itself.

| Future | Grounded within 2 m: generated | twin render | Maroon car error, m: generated / twin | White SUV error, m: generated / twin |
|---|---|---|---|---|
| `real` | 81 % | 82 % | 0.32 / 0.39 | 1.75 / 1.02 |
| `distracted` | 70 % | 84 % | 1.26 / 0.99 | 3.83 / 0.58 |
| `ice` | 74 % | 80 % | 0.86 / 1.36 | 2.33 / 1.55 |
| `ice_cav` | 74 % | 76 % | 0.76 / 0.80 | 1.30 / 1.46 |
| `rain` | 79 % | 80 % | 0.67 / 1.23 | 1.35 / 0.35 |
| `ped_late` | 66 % | 73 % | 0.41 / 0.41 | 3.35 / 2.63 |
| `ped_late_noyield` | 79 % | 66 % | 0.41 / 0.41 | 2.58 / 2.04 |
| `ped_very_late` | 77 % | 78 % | 0.42 / 0.39 | 2.57 / 2.76 |
| `speeding` | 59 % | 58 % | 1.56 / 1.83 | 0.51 / 0.20 |
| `suv_fast` | 80 % | 81 % | 0.41 / 0.85 | 1.49 / 1.26 |

- **The video model keeps the ground layout.** Averaged over the ten futures, 74 % of detections in the generated
  video lie within 2 m of a simulated road user, against 76 % for the twin render it was made from. The largest drop is
  in the distracted crash (70 % vs 84 %), where the masked area is painted freely.
- **Few phantom road users.** 16.5 % of detections are more than 4 m from every simulated road user, the same share for
  the generated video and the twin render. Most of the "invented" boxes in the image check are real parked cars that
  the blurry twin render hid from the detector.
- **The crash partner stays put; the turning SUV drifts.** The maroon car is placed 0.71 m from its footprint on
  average (twin 0.87 m); the white SUV 2.11 m (twin 1.38 m).
- **Limits.** The pedestrian is not scored: even on the real camera, the nearest person detection is often another,
  far pedestrian (about 7 m off). Lifting assumes the box foot touches the ground and is cut off beyond 40 m.

Paired videos (camera view | top-down map, in sync): `results/run2/videos/paired/`. Numbers:
`results/bev/bev_summary.json`.

## Run 1: real drive and distracted crash

![Real camera, 3D twin, photoreal](results/figures/real_vs_twin_vs_photoreal.webp)

## Results

| Check (121 frames, 1280×720) | Agreement (detector F1) | Matched boxes overlap | PSNR vs. real camera |
|---|---|---|---|
| 3D twin vs. real camera | 0.90 | 0.93 | 32.1 dB |
| Photoreal vs. real camera | 0.84 | 0.86 | 25.3 dB |
| Photoreal vs. 3D twin, real drive | 0.84 | 0.87 | |
| Photoreal vs. 3D twin, distracted crash | 0.84 | 0.87 | |

- **Real drive:** the photoreal clip is sharp and keeps the street, signs, cars and people where the simulation
  has them; about 1 in 6 detections disagree, mostly small or distant road users. A lower PSNR than the twin is
  expected: the video model repaints the frame rather than copying it.
- **Distracted crash (first attempt):** near the crash the camera is closer to the maroon car than the real drive
  ever was, so the 3D twin has no picture of it and renders a smear; Cosmos, told to follow the render closely
  (blurred-render and edge controls), softened the smear but did not repaint it as a car.

![Distracted crash: twin vs photoreal](results/figures/distracted_twin_vs_photoreal.webp)

**This led to run 2:** where the camera has left its recorded path, pixels closer than 8 m get no render-following
control (mask from the twin's depth), so the video model paints them from depth and the prompt; one command
(`scripts/run_all.sh`) runs everything in the background. Run 1 videos: `results/videos/`.

## Problems met on the GPU run, and fixes (all in the scripts)

| Problem | Fix |
|---|---|
| pod had only 50 GB of disk | set the container disk to 200 GB before starting |
| `flash-attn` has no build for Python 3.13 | Cosmos environment on Python 3.10 (`--python 3.10`) |
| safety-checker download failed silently: the template sets `HF_HUB_ENABLE_HF_TRANSFER=1` | install `hf_transfer` in the Cosmos environment |
| `nvidia/Cosmos-Predict2.5-2B` download refused | accept its licence on Hugging Face (also `Cosmos-Transfer2.5-2B`, `Cosmos-Guardrail1`) |
| video encoder refused 775-pixel-wide frames | crop frames to even sizes |
| sky had no depth and showed as nearest | treat missing depth as far |
| browser terminal disconnect stopped the job | run Cosmos with `setsid nohup … &` and follow the log |

The idea comes from generative driving world models such as Seoul Drive Model (KAIST / NAVER AI Lab, 2026):
a simulation decides what happens, and a video model paints it. Here the painting is guided by the measured
3D twin, and every generated clip is **checked** against the simulation, because a video model can invent things.

```
simulated future (stage 5/6) ──► 3D twin render (OmniRe) + its depth ──► Cosmos-Transfer2.5 ──► photoreal clip
        │                                     │                                                    │
        └── numbers (probability, causes) ────┴────────── checker: same road users, same places? ◄─┘
```

## Futures

| Future | What changes | Outcome in the simulation |
|---|---|---|
| `real` | nothing (the real drive) | no collision; scored against the real camera |
| `distracted` | camera car driver looks away for 2.6 s | camera car hits maroon car at 8.3 m/s |
| `ice_human` | friction 0.15, human driver | camera car hits maroon car at 2.7 m/s |
| `ice_cav` | friction 0.15, automated camera car that knows the road is icy | stops 3.4 m short |
| `ped_late` | pedestrian starts 2 s later | the SUV yields; no collision |

## What each part does

| Part | File | What it does |
|---|---|---|
| Futures | `scripts/export_futures.py` | runs each future and writes, for every frame, the planar correction of each moved road user (camera car, maroon car, SUV, pedestrian) |
| 3D render | `scripts/render_futures_omnire.py` | moves those road users in the trained OmniRe model (vehicles and pedestrians) and **moves the camera with the camera car**: c2w' = E·D·E⁻¹·c2w; writes 1280×720 clips and depth maps |
| Photoreal | `scripts/run_cosmos.sh`, `specs/` | NVIDIA Cosmos-Transfer2.5 (2B), guided by the render (blurred), its edges, and OmniRe's own depth |
| Comparison | `scripts/compose.py` | side-by-side videos; for the real drive, PSNR of twin and Cosmos against the real camera |
| Checker | `scripts/check_video.py` | detects vehicles, people and bicycles (YOLOv8) in the generated clip and in the twin render it came from; reports matched, **missing** and **invented** road users |
| Pod | `scripts/POD_STEPS.txt`, `setup_pod.sh`, `setup_cosmos.sh`, `run_render.sh`, `make_bundle.sh` | one-command steps on a rented 80 GB GPU |

## Offline tests

| Test | Result |
|---|---|
| Camera move, synthetic poses | exact (error 2e-15) |
| Checker: 3D twin vs. real camera, real drive (156 frames) | agreement 0.88, matched boxes overlap 0.94; disagreements mostly pedestrians the twin blurs ([example](results/checker_test/twin_vs_real_frame115.jpg)) |
| Checker: twin vs. a mirrored copy (should fail) | agreement 0.005 |

So a generated clip that agrees with the twin near 0.88 shows the same road users in the same places.

## Running it

Needs an 80 GB GPU (Cosmos-Transfer2.5 uses about 65 GB; about 9 min per clip on an H100), a Hugging Face
token and acceptance of the NVIDIA Open Model License. Follow `scripts/POD_STEPS.txt`; build the bundle with
`scripts/make_bundle.sh <processed log folder>`. The checker uses Ultralytics YOLOv8 (AGPL-3.0).
