# KairoSim: videos

Every video of the project, grouped by what it shows. Click a picture to open the video on GitHub (it plays there; if not, use **Download raw file**). To watch them all in one page, open [`videos.html`](videos.html) from a downloaded copy of the repository, or on the project site if it is switched on.

## Start here

1. [Real drive: real camera | 3D model | photoreal](07_photoreal/results/videos/compare_recorded.mp4)
2. [Four futures for the white SUV, in 3D](04_whatif/results/videos/four_futures_3d.mp4)
3. [Distracted-driver crash: 3D model | photoreal (first attempt)](07_photoreal/results/videos/compare_distracted.mp4)

## 1. The real street, rebuilt in 3D

One Argoverse 2 drive in Pittsburgh (15.6 s) turned into a 3D model you can render from new viewpoints.

| | Video | |
|---|---|---|
| [![Real camera vs. the OmniRe 3D model, full resolution](docs/thumbs/02_omnire__results__videos__real_vs_omnire_side_by_side.webp)](02_omnire/results/videos/real_vs_omnire_side_by_side.mp4) | **[Real camera vs. the OmniRe 3D model, full resolution](02_omnire/results/videos/real_vs_omnire_side_by_side.mp4)**<br>Left: the real dashcam. Right: the same drive rendered from the 3D model (stage 2). | 16 s · 1568×840 · 14.2 MB<br>`02_omnire/results/videos/real_vs_omnire_side_by_side.mp4` |
| [![What the 3D model is made of](docs/thumbs/02_omnire__results__videos__Pittsburgh_OmniRe_3D_world.webp)](02_omnire/results/videos/Pittsburgh_OmniRe_3D_world.mp4) | **[What the 3D model is made of](02_omnire/results/videos/Pittsburgh_OmniRe_3D_world.mp4)**<br>Four panels: real camera, full 3D model, the street with every car removed, and the movable objects only. | 16 s · 1080×1180 · 6.3 MB<br>`02_omnire/results/videos/Pittsburgh_OmniRe_3D_world.mp4` |
| [![First attempt: Vid2Sim](docs/thumbs/01_vid2sim__media__real_vs_3d.webp)](01_vid2sim/media/real_vs_3d.mp4) | **[First attempt: Vid2Sim](01_vid2sim/media/real_vs_3d.mp4)**<br>Real dashcam vs. the earlier Vid2Sim reconstruction (stage 1), before switching to OmniRe. | 8 s · 2440×1350 · 15.5 MB<br>`01_vid2sim/media/real_vs_3d.mp4` |
| [![3D model: full render](docs/thumbs/02_omnire__results__videos__full_set_30000_rgbs.webp)](02_omnire/results/videos/full_set_30000_rgbs.mp4) | **[3D model: full render](02_omnire/results/videos/full_set_30000_rgbs.mp4)**<br>Everything the model renders, from the real camera's path. | 16 s · 784×784 · 2.5 MB<br>`02_omnire/results/videos/full_set_30000_rgbs.mp4` |
| [![Real camera (reference)](docs/thumbs/02_omnire__results__videos__full_set_30000_gt_rgbs.webp)](02_omnire/results/videos/full_set_30000_gt_rgbs.mp4) | **[Real camera (reference)](02_omnire/results/videos/full_set_30000_gt_rgbs.mp4)**<br>The recorded front camera the model was trained on. | 16 s · 784×784 · 3.0 MB<br>`02_omnire/results/videos/full_set_30000_gt_rgbs.mp4` |
| [![3D model: street only](docs/thumbs/02_omnire__results__videos__full_set_30000_Background_rgbs.webp)](02_omnire/results/videos/full_set_30000_Background_rgbs.mp4) | **[3D model: street only](02_omnire/results/videos/full_set_30000_Background_rgbs.mp4)**<br>The static street; green = not part of this layer. | 16 s · 784×784 · 2.4 MB<br>`02_omnire/results/videos/full_set_30000_Background_rgbs.mp4` |
| [![3D model: vehicles only](docs/thumbs/02_omnire__results__videos__full_set_30000_RigidNodes_rgbs.webp)](02_omnire/results/videos/full_set_30000_RigidNodes_rgbs.mp4) | **[3D model: vehicles only](02_omnire/results/videos/full_set_30000_RigidNodes_rgbs.mp4)**<br>Each car is its own object, so it can be moved. | 16 s · 784×784 · 0.2 MB<br>`02_omnire/results/videos/full_set_30000_RigidNodes_rgbs.mp4` |
| [![3D model: people only](docs/thumbs/02_omnire__results__videos__full_set_30000_DeformableNodes_rgbs.webp)](02_omnire/results/videos/full_set_30000_DeformableNodes_rgbs.mp4) | **[3D model: people only](02_omnire/results/videos/full_set_30000_DeformableNodes_rgbs.mp4)**<br>Pedestrians and cyclists, modelled as deformable objects. | 16 s · 784×784 · 0.1 MB<br>`02_omnire/results/videos/full_set_30000_DeformableNodes_rgbs.mp4` |
| [![3D model: all movable objects](docs/thumbs/02_omnire__results__videos__full_set_30000_Dynamic_rgbs.webp)](02_omnire/results/videos/full_set_30000_Dynamic_rgbs.mp4) | **[3D model: all movable objects](02_omnire/results/videos/full_set_30000_Dynamic_rgbs.mp4)**<br>Vehicles and people together. | 16 s · 784×784 · 0.3 MB<br>`02_omnire/results/videos/full_set_30000_Dynamic_rgbs.mp4` |
| [![Real vs. 3D model (earlier cut)](docs/thumbs/02_omnire__results__videos__real_vs_omnire.webp)](02_omnire/results/videos/real_vs_omnire.mp4) | **[Real vs. 3D model (earlier cut)](02_omnire/results/videos/real_vs_omnire.mp4)**<br>Same comparison as the first video, earlier export. | 16 s · 1568×840 · 9.7 MB<br>`02_omnire/results/videos/real_vs_omnire.mp4` |

## 2. The simulator, from above

The traffic simulator (pghsim) on the HD map: every road user as a box, from above.

| | Video | |
|---|---|---|
| [![Real drive replayed in the simulator](docs/thumbs/04_whatif__results__videos__real_log_replay_birdseye.webp)](04_whatif/results/videos/real_log_replay_birdseye.mp4) | **[Real drive replayed in the simulator](04_whatif/results/videos/real_log_replay_birdseye.mp4)**<br>All 60 recorded road users on the HD map; the check that the simulator reproduces reality. | 16 s · 1280×720 · 0.3 MB<br>`04_whatif/results/videos/real_log_replay_birdseye.mp4` |
| [![Four what-if futures for the white SUV](docs/thumbs/04_whatif__results__videos__four_futures_birdseye.webp)](04_whatif/results/videos/four_futures_birdseye.mp4) | **[Four what-if futures for the white SUV](04_whatif/results/videos/four_futures_birdseye.mp4)**<br>Real speed, 30 % faster on a dry road, 45 % and 60 % faster on an icy road. | 6 s · 1600×900 · 0.3 MB<br>`04_whatif/results/videos/four_futures_birdseye.mp4` |
| [![Early engine test: synthetic road](docs/thumbs/03_pghsim__media__synthetic_replay.webp)](03_pghsim/media/synthetic_replay.mp4) | **[Early engine test: synthetic road](03_pghsim/media/synthetic_replay.mp4)**<br>A made-up straight road used to test the engine before the real map. | 15 s · 1280×720 · 0.1 MB<br>`03_pghsim/media/synthetic_replay.mp4` |
| [![Early engine test: slow driver](docs/thumbs/03_pghsim__media__synthetic_whatif_reaction_2s.webp)](03_pghsim/media/synthetic_whatif_reaction_2s.mp4) | **[Early engine test: slow driver](03_pghsim/media/synthetic_whatif_reaction_2s.mp4)**<br>The same synthetic road with a driver reacting 2 s late. | 15 s · 1280×720 · 0.2 MB<br>`03_pghsim/media/synthetic_whatif_reaction_2s.mp4` |

## 3. What-if futures in the 3D model

Simulated futures rendered back into the real street: the moved cars are the scanned cars.

| | Video | |
|---|---|---|
| [![Four futures for the white SUV, in 3D](docs/thumbs/04_whatif__results__videos__four_futures_3d.webp)](04_whatif/results/videos/four_futures_3d.mp4) | **[Four futures for the white SUV, in 3D](04_whatif/results/videos/four_futures_3d.mp4)**<br>Real drive, 30 % faster on dry road, 45 % faster on ice (hits the camera car), 60 % faster on ice (hits the maroon car). | 16 s · 2000×740 · 15.8 MB<br>`04_whatif/results/videos/four_futures_3d.mp4` |
| [![SUV 45 % faster on ice](docs/thumbs/04_whatif__results__videos__whatif_45pct_faster_icy_3d.webp)](04_whatif/results/videos/whatif_45pct_faster_icy_3d.mp4) | **[SUV 45 % faster on ice](04_whatif/results/videos/whatif_45pct_faster_icy_3d.mp4)**<br>Real drive vs. the future where the SUV slides into the camera car at 13.6 s. | 16 s · 1552×1104 · 5.9 MB<br>`04_whatif/results/videos/whatif_45pct_faster_icy_3d.mp4` |
| [![Camera car's view: the real drive](docs/thumbs/07_photoreal__results__videos__twin_3d__real.webp)](07_photoreal/results/videos/twin_3d/real.mp4) | **[Camera car's view: the real drive](07_photoreal/results/videos/twin_3d/real.mp4)**<br>The 3D model along the recorded path (input for the photoreal step). | 16 s · 774×1024 · 1.9 MB<br>`07_photoreal/results/videos/twin_3d/real.mp4` |
| [![Camera car's view: driver looks away 2.6 s](docs/thumbs/07_photoreal__results__videos__twin_3d__distracted.webp)](07_photoreal/results/videos/twin_3d/distracted.mp4) | **[Camera car's view: driver looks away 2.6 s](07_photoreal/results/videos/twin_3d/distracted.mp4)**<br>The camera itself moves with the simulated car; crash into the maroon car at 11.0 s, 30 km/h. The smear near the end is where the scan never saw the car that close. | 16 s · 774×1024 · 2.2 MB<br>`07_photoreal/results/videos/twin_3d/distracted.mp4` |
| [![Camera car's view: icy road](docs/thumbs/07_photoreal__results__videos__twin_3d__ice.webp)](07_photoreal/results/videos/twin_3d/ice.mp4) | **[Camera car's view: icy road](07_photoreal/results/videos/twin_3d/ice.mp4)**<br>Human driver on ice: slides into the maroon car at 12.8 s, 10 km/h. | 16 s · 774×1024 · 2.3 MB<br>`07_photoreal/results/videos/twin_3d/ice.mp4` |
| [![Camera car's view: icy road, automated car](docs/thumbs/07_photoreal__results__videos__twin_3d__ice_cav.webp)](07_photoreal/results/videos/twin_3d/ice_cav.mp4) | **[Camera car's view: icy road, automated car](07_photoreal/results/videos/twin_3d/ice_cav.mp4)**<br>An automated car that knows the road is icy stops 3.4 m short. | 16 s · 774×1024 · 2.1 MB<br>`07_photoreal/results/videos/twin_3d/ice_cav.mp4` |
| [![Camera car's view: pedestrian 2 s late](docs/thumbs/07_photoreal__results__videos__twin_3d__ped_late.webp)](07_photoreal/results/videos/twin_3d/ped_late.mp4) | **[Camera car's view: pedestrian 2 s late](07_photoreal/results/videos/twin_3d/ped_late.mp4)**<br>The white SUV yields to the late pedestrian; no collision. | 16 s · 774×1024 · 2.0 MB<br>`07_photoreal/results/videos/twin_3d/ped_late.mp4` |

## 4. Photoreal

The 3D renders repainted by NVIDIA Cosmos-Transfer2.5 (stage 7), then checked by a detector against the simulation.

| | Video | |
|---|---|---|
| [![Real drive: real camera | 3D model | photoreal](docs/thumbs/07_photoreal__results__videos__compare_recorded.webp)](07_photoreal/results/videos/compare_recorded.mp4) | **[Real drive: real camera | 3D model | photoreal](07_photoreal/results/videos/compare_recorded.mp4)**<br>84 % of road users agree with both the simulation and the real camera. | 12 s · 1920×390 · 2.4 MB<br>`07_photoreal/results/videos/compare_recorded.mp4` |
| [![Distracted-driver crash: 3D model | photoreal (first attempt)](docs/thumbs/07_photoreal__results__videos__compare_distracted.webp)](07_photoreal/results/videos/compare_distracted.mp4) | **[Distracted-driver crash: 3D model | photoreal (first attempt)](07_photoreal/results/videos/compare_distracted.mp4)**<br>Photoreal away from the crash; the close-up of the maroon car stays smeared. A masked rerun is prepared. | 12 s · 1280×390 · 1.7 MB<br>`07_photoreal/results/videos/compare_distracted.mp4` |
| [![Photoreal real drive (alone)](docs/thumbs/07_photoreal__results__videos__photoreal_recorded.webp)](07_photoreal/results/videos/photoreal_recorded.mp4) | **[Photoreal real drive (alone)](07_photoreal/results/videos/photoreal_recorded.mp4)**<br>1280×720, 12 s. | 12 s · 1280×720 · 3.5 MB<br>`07_photoreal/results/videos/photoreal_recorded.mp4` |
| [![Photoreal distracted-driver crash (alone, first attempt)](docs/thumbs/07_photoreal__results__videos__photoreal_distracted.webp)](07_photoreal/results/videos/photoreal_distracted.mp4) | **[Photoreal distracted-driver crash (alone, first attempt)](07_photoreal/results/videos/photoreal_distracted.mp4)**<br>1280×720, 12 s. | 12 s · 1280×720 · 3.0 MB<br>`07_photoreal/results/videos/photoreal_distracted.mp4` |

## 5. Archive

Earlier work kept for reference.

| | Video | |
|---|---|---|
| [![ScenarioAgent (v0.7): synthetic crash](docs/thumbs/archive__ctxsim_v0.7__media__ScenarioAgent_synthetic_drunk_crash.webp)](archive/ctxsim_v0.7/media/ScenarioAgent_synthetic_drunk_crash.mp4) | **[ScenarioAgent (v0.7): synthetic crash](archive/ctxsim_v0.7/media/ScenarioAgent_synthetic_drunk_crash.mp4)**<br>Top-down strip from the earlier ScenarioAgent package, on a synthetic road. | 13 s · 2200×150 · 0.5 MB<br>`archive/ctxsim_v0.7/media/ScenarioAgent_synthetic_drunk_crash.mp4` |

To add a video: put it in its stage's results folder, add a line to `docs/make_gallery.py`, run `python docs/make_gallery.py`.
