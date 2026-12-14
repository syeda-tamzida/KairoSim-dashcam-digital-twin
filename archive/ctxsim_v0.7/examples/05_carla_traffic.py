"""Run CARLA traffic driven by ctxsim human drivers, or by CARLA's Traffic Manager.

Start CARLA first (CarlaUE4.exe for 0.9.x, CarlaUnreal.exe for 0.10), then:

  python examples/05_carla_traffic.py --mode ctxsim --town Town03 --vehicles 60 --minutes 5
  python examples/05_carla_traffic.py --mode tm     --town Town03 --vehicles 60 --minutes 5
  python examples/06_compare_carla_runs.py carla_ctxsim.csv carla_tm.csv

Same --seed => same spawn points and the same random choices at junctions.
"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ctxsim.carla_bridge import run

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["ctxsim", "tm"], default="ctxsim")
ap.add_argument("--town", default=None, help="e.g. Town03, Town05, Town10HD; default = keep current map")
ap.add_argument("--vehicles", type=int, default=60)
ap.add_argument("--minutes", type=float, default=5.0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--context", default="dense_old_core",
                choices=["dense_old_core", "sprawl_grid", "mixed_midsize", "freeway"],
                help="road/area context that sets the driver mix and behaviour")
ap.add_argument("--speed-limit", type=float, default=None, help="km/h; default = CARLA's per-road limit")
ap.add_argument("--weights", default=None, help="trained DemographicContextDriver state_dict (.pt)")
ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2000)
ap.add_argument("--no-follow", action="store_true", help="do not move the spectator camera")
ap.add_argument("--out", default=None)
a = ap.parse_args()
run(host=a.host, port=a.port, town=a.town, mode=a.mode, n_vehicles=a.vehicles, minutes=a.minutes,
    seed=a.seed, archetype=a.context, speed_limit_kmh=a.speed_limit, weights=a.weights,
    out_csv=a.out or f"carla_{a.mode}.csv", follow=not a.no_follow)
