# Running ctxsim drivers in CARLA on Windows

CARLA does the vehicle physics and rendering; ctxsim decides how each
background vehicle is driven (reaction time, perception errors, context and
demographic traits). The same traffic can also be run under CARLA's own
Traffic Manager for comparison.

## 1. Check versions

- Find your CARLA version: the folder name (e.g. `CARLA_0.9.15`) or
  `PythonAPI/carla/dist/` lists a wheel such as `carla-0.9.15-cp37-cp37m-win_amd64.whl`.
- The Python `carla` package **must match the simulator version exactly**.

## 2. Python environment

Use a Python version that your CARLA wheel supports (the `cp37`, `cp38`, … part
of the wheel name; 0.9.15/0.9.16 also publish wheels on PyPI).

```bat
conda create -n ctxsim python=3.10 -y
conda activate ctxsim
pip install carla==0.9.15          REM use YOUR version, or: pip install <path-to-wheel-in-PythonAPI\carla\dist>
pip install torch numpy matplotlib pandas
```

Unzip `ctxsim.zip` somewhere, e.g. `C:\research\ctxsim`.

## 3. Start CARLA

- Close other apps first (CARLA plus Windows can use most of 32 GB of RAM).
- Plug the laptop in and use the best-performance power mode.
- Make Windows use the NVIDIA GPU: Settings → System → Display → Graphics →
  add `CarlaUE4.exe` (0.9.x) or `CarlaUnreal.exe` (0.10) → High performance.

```bat
cd C:\CARLA_0.9.15
CarlaUE4.exe -quality-level=Low       REM Low is smoother on an 8 GB laptop GPU; try Epic later
```

## 4. Run the two traffic modes

In a second terminal:

```bat
conda activate ctxsim
cd C:\research\ctxsim
python examples\05_carla_traffic.py --mode ctxsim --town Town03 --vehicles 50 --minutes 5
python examples\05_carla_traffic.py --mode tm     --town Town03 --vehicles 50 --minutes 5
python examples\06_compare_carla_runs.py carla_ctxsim.csv carla_tm.csv
```

- `--context dense_old_core | sprawl_grid | mixed_midsize | freeway` sets the
  driver mix (age, novice share, time pressure) and behaviour.
- `--seed` keeps spawn points and junction choices identical between runs.
- The camera follows the first vehicle; `--no-follow` turns that off.
- Start with 30–50 vehicles; raise it once it runs smoothly.

## 5. What you get

- `carla_ctxsim.csv`, `carla_tm.csv`: one row per vehicle per 0.05 s, with
  position, odometer distance, speed, acceleration, gap and leader, traffic
  light state and the driver's parameters. `ctxsim.probe.load_probe_csv`
  reads them directly, so all the probe metrics work.
- `carla_comparison.png` and a printed table: mean speed, hard brakes per
  vehicle-hour, share of following time at time-to-collision under 1.5 s,
  median headway, stops per vehicle, and distribution distances.

## 6. Things to know

- **First run = tuning run.** The throttle/brake controller (`accel_to_pedals`)
  uses generic gains. If vehicles oscillate or creep, adjust `kp`, `ki`,
  `a_throttle_full` in `ctxsim/carla_bridge.py`. Check that a parked queue at a
  red light settles without bumping.
- **Lane changes:** ctxsim vehicles follow their lane and pick random turns at
  junctions; they do not change lanes yet.
- **Leader detection** looks along each vehicle's own planned route. In
  Traffic Manager mode that route can differ from where TM actually turns,
  so logged gaps near junctions are approximate in that mode.
- **Collisions** are counted with CARLA collision sensors in both modes.
- **CARLA 0.10:** the same scripts should work; it needs about 16 GB of GPU
  memory for the default town, so expect trouble on an 8 GB laptop GPU.
- If the script stops with an error, CARLA may stay in synchronous mode
  (frozen). Restart CARLA, or rerun the script, which resets the settings on
  exit.
