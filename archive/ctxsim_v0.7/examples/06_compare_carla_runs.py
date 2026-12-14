"""Compare two CARLA runs (e.g. ctxsim drivers vs Traffic Manager).

  python examples/06_compare_carla_runs.py carla_ctxsim.csv carla_tm.csv

Reports, per run: mean speed, hard-braking rate, time spent at short
time-to-collision, headway distribution, stops per trip, and the
Wasserstein distance between the two runs' headway and acceleration
distributions. Saves a histogram figure.
"""
import sys, csv, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ctxsim.probe import load_probe_csv, stops_of


def load(path):
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
    return {"v": f("speed_mps"), "a": f("accel_mps2"), "gap": f("gap_m"), "lv": f("leader_speed_mps"),
            "t": f("timestamp"), "id": np.array([r["trip_id"] for r in rows]), "mode": rows[0]["mode"] if rows else "?"}


def w1(x, y):
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    q = np.linspace(0.01, 0.99, 99)
    return float(np.mean(np.abs(np.quantile(x, q) - np.quantile(y, q))))


def metrics(d, dt_guess=0.05):
    v, a, gap, lv = d["v"], d["a"], d["gap"], d["lv"]
    a = np.clip(a, -15, 15)                       # one-step speed noise can spike
    moving = v > 3
    following = moving & np.isfinite(gap) & (gap < 80)
    headway = np.where(following, gap / np.maximum(v, 0.1), np.nan)
    closing = v - lv
    ttc = np.where(following & (closing > 0.1), gap / np.maximum(closing, 0.1), np.inf)
    hours = len(v) * dt_guess / 3600
    hard = np.sum((a[1:] < -4) & (a[:-1] >= -4))
    trips = load_probe_csv(d["path"])
    return {"vehicle-hours": hours, "mean speed (km/h)": np.nanmean(v) * 3.6,
            "hard brakes per vehicle-hour": hard / max(hours, 1e-9),
            "% following time with TTC < 1.5 s": 100 * np.mean(ttc[following] < 1.5) if following.any() else np.nan,
            "median headway (s)": np.nanmedian(headway),
            "stops per vehicle": np.mean([len(stops_of(t)) for t in trips]) if trips else np.nan,
            "_headway": headway, "_accel": a[moving]}


runs = []
for p in sys.argv[1:3]:
    d = load(p); d["path"] = p
    runs.append((d["mode"], metrics(d)))
print(f"{'':<38}" + "".join(f"{m:>14}" for m, _ in runs))
for k in [k for k in runs[0][1] if not k.startswith("_")]:
    print(f"{k:<38}" + "".join(f"{r[k]:>14.2f}" for _, r in runs))
if len(runs) == 2:
    print(f"\nDistribution distance between runs (Wasserstein-1):")
    print(f"  headway      {w1(runs[0][1]['_headway'], runs[1][1]['_headway']):.3f} s")
    print(f"  acceleration {w1(runs[0][1]['_accel'], runs[1][1]['_accel']):.3f} m/s^2")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for m, r in runs:
    h = r["_headway"]; h = h[np.isfinite(h) & (h < 6)]
    ax[0].hist(h, bins=60, density=True, histtype="step", lw=2, label=m)
    ax[1].hist(r["_accel"], bins=80, range=(-6, 4), density=True, histtype="step", lw=2, label=m)
ax[0].set_xlabel("time headway while following (s)"); ax[1].set_xlabel("acceleration (m/s²)")
for x in ax:
    x.legend(frameon=False); x.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("carla_comparison.png", dpi=130)
print("\nsaved carla_comparison.png")
