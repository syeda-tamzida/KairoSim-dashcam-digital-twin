# Stage 2: OmniRe, a 3D twin with movable cars

The same Pittsburgh drive as [Stage 1](../01_vid2sim/), rebuilt with **OmniRe** (Chen et al., ICLR 2025) in
NVIDIA's [drivestudio](https://github.com/ziyc/drivestudio). Unlike Vid2Sim, OmniRe models the street, the sky,
every vehicle and every pedestrian as **separate objects**, so cars can later be moved along new paths and rendered
from the real camera.

![Real camera, OmniRe render, street only, cars only](results/figures/preview.gif)

Full video: [results/videos/Pittsburgh_OmniRe_3D_world.mp4](results/videos/Pittsburgh_OmniRe_3D_world.mp4)

### Real camera vs. 3D simulation (full resolution)

![Real camera vs. OmniRe 3D simulation](results/figures/real_vs_omnire.webp)

High-quality video: [results/videos/real_vs_omnire_side_by_side.mp4](results/videos/real_vs_omnire_side_by_side.mp4)

## Data

- Argoverse 2 Sensor Dataset, **validation** log `02678d04-cc9f-3148-9f95-1ba66347dff9` (Pittsburgh): 156 frames,
  7 cameras, LiDAR and 3D boxes for every road user. Training used the front-centre camera at 775 x 1024.
- Preprocessed with drivestudio's Argoverse pipeline; sky masks from SegFormer-B5 (Cityscapes).
- Settings: drivestudio's OmniRe config without SMPL body models, so pedestrians are deformable objects
  ([configs/omnire_pgh.yaml](configs/omnire_pgh.yaml)).

## Results

| | Value |
|---|---|
| Training | 30,000 steps: 2,500 on an RTX 5070 Laptop, 27,500 on a rented RTX 4090 (46 min) |
| Peak GPU memory | about 3 GB (laptop, images on CPU), 9.5 GB (RTX 4090, images on GPU) |
| Model size | about 1.1 million background Gaussians, 54,000 for vehicles |
| Full image PSNR / SSIM | 21.4 dB / 0.898 (all 156 training frames) |
| Vehicles only PSNR / SSIM | 28.9 dB / 0.886 |
| Pedestrians only PSNR / SSIM | 29.6 dB / 0.899 |
| Cost of the rented GPU | under $2 |

Scores are on the training views (no held-out frames) and come from
[results/logs/train_runpod_rtx4090.log](results/logs/train_runpod_rtx4090.log).

![Real camera (left) and OmniRe render (right), t = 12 s](results/figures/real_vs_render_t12s_30k.jpg)

![Real, render, street only, cars only at t = 5 s](results/figures/layers_t05s_30k.jpg)

## What the results show

- **Cars and pedestrians separate cleanly.** The white SUV, the distant traffic and the pedestrians appear only in
  the object layers, and those regions score about 29 dB.
- **The car directly ahead is partly baked into the street.** The maroon car drove in front of the camera at the
  same speed for most of the clip, so its pixels barely move and part of it stays in the background layer. The
  white SUV is the better candidate for moving.
- **The full-image score stays at about 21 dB**, the same as after the 2,000-step test, while the object regions
  improved from 23 to 29 dB. Two likely reasons: drivestudio's resume reloads only the model, so the background
  learning-rate schedule restarted after step 2,500; and small misalignments lower PSNR even where the image looks
  right. A single uninterrupted run is the next check.

## Files

| Path | Content |
|---|---|
| [SETUP.md](SETUP.md) | environment for RTX 50-series laptops and for a rented GPU, with every fix needed |
| `scripts/patch_drivestudio.sh` | resume keeps saving, checkpoints load on PyTorch 2.6+, adds the Pittsburgh log, copies the config |
| `scripts/prepare_pittsburgh.sh` | downloads only this log (1.1 GB), preprocesses it, makes sky masks |
| `scripts/make_sky_masks.py` | SegFormer-B5 sky masks without drivestudio's 2021 environment |
| `scripts/train_pittsburgh.sh` | test run, full run or resume, in the background |
| `scripts/make_results_video.sh` | the labelled 2 x 2 video and the full-resolution side-by-side |
| `configs/omnire_pgh.yaml` | training config used here |
| `results/videos/` | drivestudio's renders at step 30,000: real (`gt`), full render, background, vehicles (`RigidNodes`), pedestrians (`DeformableNodes`), all moving objects (`Dynamic`) |
| `results/figures/` | stills from the 2,000-step test and the final model |
| `results/logs/` | training logs and per-500-step metrics (JSON lines) |

The trained checkpoint (`checkpoint_final.pth`, about 380 MB) is not in the repository because of GitHub's file
size limit.

## Next

Move one reconstructed car (the white SUV) along a changed path, for example braking later or drifting toward the
next lane, and render the new video from the real camera. This is the first visual "what if" for the probability
engine in [Stage 3](../03_pghsim/).

## Credits and licenses

- OmniRe: Chen et al., *OmniRe: Omni Urban Scene Reconstruction*, ICLR 2025. drivestudio (MIT) is not included
  here; see its repository.
- Data: Argoverse 2 Sensor Dataset, CC BY-NC-SA 4.0. Videos, figures and logs in `results/` are derived from it
  and shared under the same license, for non-commercial use.
- SegFormer (NVIDIA), gsplat, nvdiffrast, pytorch3d, smplx: see their repositories.
- Scripts and config changes: MIT License (see the `LICENSE` file at the repository root).
