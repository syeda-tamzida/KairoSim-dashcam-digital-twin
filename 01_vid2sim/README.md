# Stage 1: Vid2Sim, a static 3D twin from dashcam video

A real Pittsburgh street, rebuilt in 3D from 16 seconds of dashcam video on a laptop GPU, as an empty and realistic
stage for simulating human drivers and connected and automated vehicles (CAVs).

![Real dashcam (left) vs. 3D reconstruction from the same camera pose (right)](media/real_vs_3d_preview.gif)

*Left: real camera. Right: the 3D model rendered from the same pose. Moving traffic is removed on purpose.*
Full clip: [media/real_vs_3d.mp4](media/real_vs_3d.mp4)

This project adapts [Vid2Sim](https://github.com/Vid2Sim/Vid2Sim) (Xie et al., CVPR 2025), which turns monocular
video into interactive Gaussian Splatting environments, from sidewalk video to **driving video**, using one drive
from the open [Argoverse 2](https://argoverse.org/av2) Sensor Dataset.

## How it works

![Pipeline](media/pipeline_explainer.jpg)

1. **Frames**: the front camera of one Argoverse 2 drive (319 frames, 112 m), halved to 775 x 1024.
2. **Masks**: GroundingDINO + HQ-SAM + DEVA find vehicles and people so they do not smear into the static world.
3. **Depth**: a monocular depth model gives a depth prior for every frame.
4. **Camera path**: COLMAP features + GLOMAP global mapping, using the vehicle's real lens calibration.
5. **3D model**: Vid2Sim's Gaussian Splatting training with depth supervision.

## Results (one drive, Pittsburgh)

| Step | Result |
|---|---|
| Frames registered | 319 / 319 (3 / 319 before using the real intrinsics) |
| Sparse points | 32,670, mean track length 16.3 |
| Reprojection error | 0.46 px |
| Training | 30,000 iterations, 46 min on an RTX 5070 Laptop GPU (8 GB) |
| Gaussians | 776,459 |
| PSNR | 31.0 dB on the training views (not a held-out test) |

![One 3D world, many views](media/one_world_many_views.jpg)

*Columns: real frame; twin with a placeholder vehicle inserted as new Gaussians; a viewpoint 0.7 m right and
0.9 m higher than the dashcam; rendered depth.*

## What I learned

- **Dashcam video breaks default structure-from-motion.** Forward motion plus an unknown focal length gave
  "no good initial image pair". Writing the true Argoverse intrinsics into the COLMAP database and mapping with
  GLOMAP registered every frame (`scripts/fix_sfm.sh`).
- **Vid2Sim's masks target sidewalk scenes** (people, bags). Driving video needs a vehicle prompt.
- **The masks are used for camera estimation, not for training.** The test car's own hood and a car that drove at
  the same speed ahead are still baked into the model; they appear as streaks when the camera leaves the driven
  path. Views stay sharp within about 1 m of the original path.
- **New GPU, old code.** Most of the work was engineering: PyTorch pins, compiler versions, CUDA API changes.
  All fixes are in [SETUP.md](SETUP.md) and `scripts/apply_vid2sim_patches.sh`.

## Reproduce

Set up the environment with [SETUP.md](SETUP.md), then:

```bash
# one Pittsburgh drive (no AWS account needed)
LOG=02678d04-cc9f-3148-9f95-1ba66347dff9; B=s3://argoverse/datasets/av2/sensor/val/$LOG
mkdir -p ~/av2/$LOG && cd ~/av2/$LOG
s5cmd --no-sign-request cp "$B/sensors/cameras/ring_front_center/*" sensors/cameras/ring_front_center/
s5cmd --no-sign-request cp "$B/calibration/*" calibration/
s5cmd --no-sign-request cp "$B/map/*" map/
s5cmd --no-sign-request cp "$B/annotations.feather" .
s5cmd --no-sign-request cp "$B/city_SE3_egovehicle.feather" .

python scripts/av2_to_vid2sim.py ~/av2/$LOG ~/scenes/pit01
cd ~/Vid2Sim/src/vid2sim_recon
bash generate_mask.sh $HOME/scenes/pit01                                  # about 1 h on an 8 GB GPU
bash run_sfm.sh $HOME/scenes/pit01                                        # features + matching
LOG=~/av2/$LOG SEQ=~/scenes/pit01 bash <this repo>/01_vid2sim/scripts/fix_sfm.sh    # camera poses with real intrinsics
bash generate_depth.sh $HOME/scenes/pit01
python train.py -s $HOME/scenes/pit01 -m $HOME/results/pit01

# figures and videos
cd <this repo>/01_vid2sim/scripts
OUT=../out python render_videos.py
OUT=../out python make_explainer.py
OUT=../out python make_paper_figure.py
```

## Scripts

| File | Purpose |
|---|---|
| `scripts/apply_vid2sim_patches.sh` | all source patches for RTX 50-series GPUs and driving video |
| `scripts/av2_to_vid2sim.py` | Argoverse 2 front camera to Vid2Sim scene layout |
| `scripts/fix_sfm.sh` | camera poses for dashcam video using real intrinsics + GLOMAP |
| `scripts/twin_common.py` | read COLMAP models, load the trained model, render any camera, render depth |
| `scripts/render_videos.py` | fly-through and real-vs-3D videos |
| `scripts/make_explainer.py` | five-step pipeline figure |
| `scripts/make_paper_figure.py` | multi-view figure with an inserted placeholder vehicle |

## Next steps

- Use the masks during training (and mask the hood) to remove remaining ghosts.
- Reconstruct each vehicle as its own movable object from the Argoverse 3D boxes. **Done in
  [Stage 2: OmniRe](../02_omnire/).**
- Replay recorded trajectories and simulated drivers, including impaired ones, in the twin and test CAV responses.

## Credits and licenses

- Vid2Sim: Xie, Liu, Peng, Wu, Zhou. *Vid2Sim: Realistic and Interactive Simulation from Video for Urban
  Navigation*, CVPR 2025. Vid2Sim code is not included here; see its repository and license.
- Data: Argoverse 2 Sensor Dataset (Wilson et al., NeurIPS Datasets and Benchmarks 2021), CC BY-NC-SA 4.0.
  Images and video in `media/` are derived from it and are shared under the same license, for non-commercial use.
- COLMAP, GLOMAP, GroundingDINO, HQ-SAM, DEVA, fused-ssim: see their repositories.
- Scripts in `scripts/`: MIT License (see the `LICENSE` file at the repository root).
