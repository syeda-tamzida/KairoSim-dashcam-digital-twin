# Dashcam video to a 3D digital twin for traffic "what if" simulation

Rebuilding a real Pittsburgh street in 3D from driving video, separating every car and pedestrian into movable
objects, and simulating alternative futures on it: what happens if a driver reacts later, brakes harder or
changes lanes, and how a connected and automated vehicle (CAV) should respond.

![Real camera, OmniRe 3D world, street only, cars only](02_omnire/results/figures/preview.gif)

*Top: real Argoverse 2 camera and the 3D reconstruction from the same view. Bottom: the street with cars removed,
and the cars as separate objects.*

## How realistic is the simulation?

The real camera (left) next to the OmniRe 3D simulation rendered from the same camera pose (right), at full
resolution. Every frame on the right is generated from the 3D model, not copied from the video.

![Real camera vs. OmniRe 3D simulation, side by side](02_omnire/results/figures/real_vs_omnire.webp)

High-quality video (784 x 784 per side, 15.6 s):
[02_omnire/results/videos/real_vs_omnire_side_by_side.mp4](02_omnire/results/videos/real_vs_omnire_side_by_side.mp4)

## Stages

| Stage | What it does | Status | Key result |
|---|---|---|---|
| [1. Vid2Sim](01_vid2sim/) | static 3D world from one dashcam drive (Gaussian Splatting) | done | 319/319 frames registered, 31.0 dB on training views, laptop GPU |
| [2. OmniRe](02_omnire/) | 3D world where every car and pedestrian is a separate, movable object | done | vehicles 28.9 dB, pedestrians 29.6 dB; 46 min on a rented RTX 4090 |
| [3. pghsim](03_pghsim/) | simulation engine on the real road map: physics, simulated drivers, collision and time-to-collision checks | engine built and tested | synthetic test: a 2 s reaction delay turns a safe stop into a crash |
| Next | move reconstructed cars along simulated paths and render them; weight futures by probability | planned | |

Each stage folder has its own README (method and results), setup guide and scripts.

## Data

One drive from the [Argoverse 2](https://argoverse.org/av2) Sensor Dataset, validation log
`02678d04-cc9f-3148-9f95-1ba66347dff9`, Pittsburgh: about 16 s, front camera plus LiDAR and 3D boxes for every
road user. No account is needed to download it.

## Repository layout

```
01_vid2sim/   README, SETUP (RTX 50-series + WSL2), scripts, media
02_omnire/    README, SETUP (laptop + rented GPU), scripts, configs, results/{videos,figures,logs}
03_pghsim/    simulation engine (Python package), tests, README, media
archive/      earlier exploration (ctxsim v0.7 with ScenarioAgent)
```

Not included: raw data, trained models (`*.pth`, `*.ply`) and other large files.

## Hardware

- RTX 5070 Laptop GPU (8 GB), Windows 11 + WSL2: Vid2Sim training, OmniRe preprocessing and a short test.
- Rented RTX 4090 (RunPod): OmniRe full training, under $2.

## Credits and licenses

- Methods: Vid2Sim (Xie et al., CVPR 2025), OmniRe and drivestudio (Chen et al., ICLR 2025). Their code is not
  included; see their repositories and licenses.
- Data: Argoverse 2 (Wilson et al., NeurIPS Datasets and Benchmarks 2021), CC BY-NC-SA 4.0. All images, videos
  and logs derived from it are shared under the same license, for non-commercial use.
- Code in this repository: MIT License, see [LICENSE](LICENSE).

Author: Syeda Tamzida Akter
