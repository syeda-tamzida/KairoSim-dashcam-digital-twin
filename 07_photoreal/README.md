# Stage 7: Photoreal futures, checked against the simulation

**Status: pipeline built and tested offline; the GPU run is pending.**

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
| `recorded` | nothing (the real drive) | no collision; scored against the real camera |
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
