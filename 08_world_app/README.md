# Stage 8: Pittsburgh what-if world (type to change the street)

An interactive page: a 3D street rebuilt from the real drive, where **anyone types a what-if** in plain
words. Claude turns it into simulation settings, the stage 5 simulator runs **in the visitor's browser**
(Python via Pyodide), and the 3D street replays what happens. Inspired by Seoul Drive Model's
"programmable world": here every outcome comes from the calibrated simulator, never from guessing.

![Driver looks away for 2.6 s: crash at 11.0 s, 30 km/h](screenshot_crash.webp)

*Local render (software graphics, fallback fonts). The white box is where the real camera car was at
that moment; the red ring marks the impact.*

## What a visitor can do

- **Ask the world**: "What if the driver checks their phone for 2.5 seconds?", "On a wet road, how long can
  the driver look away before a crash?". The agent runs the simulator (up to 4 times, e.g. to find a
  threshold) through a `run_scenario` tool, then explains: who crashed, when, how fast, how close.
  It says so when a request is outside what the scene can change.
- **The real street in 3D**: the OmniRe reconstruction of the street as Gaussian splats (road, buildings, poles), in two versions you can switch between: trained on all seven ring cameras (601,852 splats, the default: the sides of the street are filled in) or on the front camera only (826,902 splats, the first twin: a little sharper straight ahead, smeared off the driving line). Both are cleaned with `scripts/clean_splat.py` (oversized and fog-like blobs, splinters above the rooftops, splats under the road or far off the street, floating specks). The scan was filmed from the road, so "Above" shows the map version, and "Orbit" stays low, keeps the aerial road under the scan and does not draw splats within 3 m of the camera
  with the simulated cars driving through it; a toggle switches to the plain HD-map view.
- **3D views**: behind the camera car (default; closest to how the street was filmed), orbit, from above, the
  camera car's dashcam, following the white SUV; timeline and playback speed; the real drive shown as a ghost;
  live speed and gap to the maroon car.
- **Photoreal view**: for all ten futures, the Cosmos video (stage 7, run 2, 5.2-14.4 s), synced to the timeline.
- **Settings and ten ready-made futures** (precomputed, so the page works before the simulator has loaded).

## How it is built

| Part | Source |
|---|---|
| Street | Argoverse 2 HD map: 92 lanes with their markings, 9 crosswalks, drivable area; ground height from the log's ground-height raster (only where measured) |
| Road users | all 60 recorded road users; camera car, maroon car, white SUV and pedestrian `dfaf0eb4` are simulated, the rest replay |
| Simulator | `03_pghsim` (`reactive.py`, `web_api.py`) running in Pyodide 0.26.4 with numpy and shapely, about 0.4 s per run natively |
| Agent | Claude through the page's `sample` capability, with one tool (`run_scenario`); the visitor is asked for consent on first use |
| 3D | three.js 0.160 with its GLTFLoader, and GaussianSplats3D 0.4.7 (all MIT, in `lib/`) |
| Real street | `scripts/export_splat.py`: OmniRe background Gaussians (stage 2), moved into the page's coordinates on the CPU, top 848,639 by visibility, `.splat` format; stored as gzip + base64 in `street_part1.txt`, `street_part2.txt` because the page host serves text, not `.splat` |

Checks: the scanned street lines up with the HD map (97 % of the camera car's path has scanned road within 0.5 m; scanned ground within about 0.15 m of the map's ground height); the browser engine gives the same results as the stage 5 code (e.g. the distracted-driver crash at
8.34 m/s, the icy-road CAV stopping 3.35 m short); the precomputed futures are identical when rebuilt; the
page keeps working without WebGL (no 3D, everything else).

## Files

| File | What it is |
|---|---|
| `index.html` | the page (3D view, agent, settings) |
| `scene.json`, `scene_states.json`, `py_src.json`, `presets.json` | data the page loads; rebuild with `scripts/make_web_data.py <av2 log folder> .` |
| `scripts/build_scene.py` | street, terrain and road users for the 3D view |
| `lib/` | three.js, OrbitControls, GaussianSplats3D |
| `road_aerial.webp` | the road photographed from the real camera frames (5 cm per pixel), with the off-road edge faded out; draped on the measured ground in the map version of the 3D view |
| `models/` | car models: `sedan_*.glb` from “2005 Sedan PSX Style” by Han66st (https://sketchfab.com/3d-models/2005-sedan-psx-style-han66st-5d370d67172041dbae7d6f112255fdd9), `suv.glb` from “SUV White” by zairiqzairiq (https://sketchfab.com/3d-models/suv-white-d902b23cfc9d42ca8a75fd3619e1a28d), both CC BY 4.0; changed for this page: SUV ground-shadow card removed, sedan body repainted blue, maroon and silver, textures converted to WebP; `pedestrian.glb` from “Man walking” by Ace-of_spades (https://sketchfab.com/3d-models/man-walking-2b677d0b5d714a54af3726c9388fa69d), CC BY 4.0: made to walk on the spot (forward drift removed from the hips so the simulator sets the position), simplified to about 20k triangles, 1K textures, normal map dropped, recoloured shirts; its walk speed follows the simulated walking speed; `cyclist.glb` from “Urban Cyclist With Backpack” by restore50 (https://sketchfab.com/3d-models/urban-cyclist-with-backpack-9bbcb7c17ffc412c9f07c975adb2c440), CC BY 4.0: a 3D scan simplified from about 760k to 73k triangles, 1K WebP textures, normal and glow maps dropped; static pose (no pedalling) |
| `street7_part1.txt`, `street7_part2.txt` | the seven-camera street scan (gzip + base64), from `../02_omnire/scripts/retrain_7cams.sh` (40,000 steps on an RTX A6000) |
| `street_part1.txt`, `street_part2.txt` | the front-camera street scan (gzip + base64), from `scripts/export_splat.py` |
| `scripts/clean_splat.py` | removes artefact splats from a scan and writes its two text parts (used for both scans) |

Limits: the street was filmed from one drive, so it looks right from road level and scattered from high
above; cars and people are simple shapes, not the scanned ones; about 35 MB to download.

## Crash risk on the real pavement (`risk/`)

A second view of the same street, embedded at the end of the page and also at `risk/` on its own:
the pavement layer (real grade from the ground-height raster, paint and crosswalks from the HD map,
cracks, bridge deck and shade from the camera frames; rain on every 20 cm of road with Gallaway's
water-depth equation; ice where the bridge deck freezes first) and the crash probability under any
beliefs, recomputed in the browser by reweighting 2,400 stored runs (same estimates as the Python
engine, to the second decimal). Files: `index.html`, `risk.js` (reweighting), `friction.js`
(friction field), `data.json` (runs, scenarios, rasters), `road.jpg` (top-down photo of the road),
`camera.mp4` (real front camera). Imagery derived from Argoverse 2, CC BY-NC-SA 4.0.
