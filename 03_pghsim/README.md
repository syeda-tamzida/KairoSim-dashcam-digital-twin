# Stage 3: pghsim, the simulation engine

The part of the project that moves road users and measures risk. It loads the real Argoverse 2 Pittsburgh map
and the recorded tracks of every road user, moves vehicles with physics, hands any vehicle to a simulated driver,
and checks every step for collisions, time-to-collision, hard braking and lane keeping. It works in a bird's-eye
view, which is fast enough for thousands of "what if" futures; the 3D world from [Stage 2](../02_omnire/) is the
realistic view on top.

Status: 15 tests pass on a synthetic street saved in the exact Argoverse 2 format. On the real Pittsburgh drive,
moving vehicles sit inside a lane and point its way 95.3 % of the time, with no vehicle off the road. Learned
drivers (SMART) will replace the placeholder drivers.

Two rules came from the real log: a rider and their bicycle, wheelchair or stroller are one road user (Argoverse
boxes them separately), and an overlap between two *recorded* road users is a recorded contact (box tolerance:
mirrors, turning trucks), not a collision. Only overlaps involving a simulated driver count as collisions.
`pghsim/whatif.py` adds a driver that follows a recorded path with hidden-factor knobs (speed, road friction,
distraction, lateral offset); see [Stage 4](../04_whatif/). `pghsim/reactive.py` adds road users that react to each
other through a reaction delay (car-following, recorded-motion tracking with emergency braking, pedestrians shifted in
time and speed); see [Stage 5](../05_interactions/).

![A driver with a 2 s reaction delay hits the braking car ahead; dashed box = where the real driver stopped](media/synthetic_whatif_crash.jpg)

Videos: [synthetic what-if, 2 s reaction](media/synthetic_whatif_reaction_2s.mp4),
[synthetic log replay](media/synthetic_replay.mp4).

## What it does

| Part | File | What it does |
|---|---|---|
| Road map | `pghsim/roadmap.py` | Loads the Argoverse 2 HD map: lanes with centre lines, neighbours and successors, drivable area, crosswalks |
| Scenario | `pghsim/scenario.py` | Turns a sensor log (boxes in the car's frame) into every road user's path in city coordinates at 10 Hz; marks parked cars |
| Physics | `pghsim/policies.py` | Kinematic bicycle model with limits on braking (-8 m/s^2), acceleration and steering |
| Drivers | `pghsim/policies.py` | `LogReplay` (exactly what happened) and `IDMDriver` (placeholder human driver with adjustable reaction time) |
| Checks | `pghsim/metrics.py` | Collisions, time-to-collision, hard braking, off-road, lane conformity |
| Reacting road users | `pghsim/reactive.py` | `CarFollower`, `TrackDriver`, `Walker`: reaction delay with anticipation, eyes-off-road window, yielding to pedestrians, friction-limited braking and steering |
| Simulator | `pghsim/sim.py` | Runs a rollout; any agent can be handed to a simulated driver, also one that appears mid-scene; a crashed car stops |
| View | `pghsim/render.py` | Bird's-eye video; in what-if runs the real path is drawn dashed |

## Install (Ubuntu / WSL)

```bash
conda create -n pghsim python=3.10 -y && conda activate pghsim
pip install numpy pandas pyarrow shapely cairocffi pytest
sudo apt install -y ffmpeg libcairo2
```

## Run

```bash
cd 03_pghsim
python -m pytest -q tests                      # 9 tests on a synthetic Argoverse-format log

LOG=~/av2/02678d04-cc9f-3148-9f95-1ba66347dff9
python -m pghsim replay $LOG --out results/    # real replay + gate check + video
python -m pghsim whatif $LOG --out results/ --agent AV --reaction 1.5
```

The log folder needs `map/log_map_archive_*.json`, `annotations.feather` and
`city_SE3_egovehicle.feather`.

## Gate for this step

Replaying the real log, moving vehicles must sit inside a lane polygon and point the
lane's way at least 90% of the time (`replay_report.json` -> `gate`). This shows the
tracks and the map line up.

## Known limits

- Yaw is combined in the plane (roll and pitch ignored); fine on city streets.
- The ego box size is approximate (4.9 m x 1.9 m).
- `IDMDriver` is only a placeholder. It follows one lane, does not change lanes or obey signals.
- Time-to-collision assumes constant velocity over 5 s.
