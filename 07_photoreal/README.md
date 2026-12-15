# Stage 7: Photoreal futures, checked against the simulation

**Status: first GPU run done (14 Dec 2026, one A100 80 GB, about 2 hours): the real drive and the
distracted-driver crash made photoreal and checked.**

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

**Next run (prepared):** all ten futures of the what-if page, 93 frames each (5.2-14.4 s, one Cosmos pass). Where the
camera has left its recorded path, pixels closer than 8 m get no render-following control (mask from the twin's
depth), so the video model paints them from depth and the prompt; one command (`scripts/run_all.sh`) runs
everything in the background. Videos: `results/videos/` (`compare_*.mp4` are side by side).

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
