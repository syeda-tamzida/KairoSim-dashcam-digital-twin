"""Connected-vehicle (probe) trajectory tools.

Connected-vehicle data providers (e.g. Compass IoT) deliver trajectories from
a few percent of all vehicles, sampled anywhere from several times a second to
once a minute. Signal engineers plot them on time-space diagrams to judge
progression (arrival on green, stops, queues, travel time).

This module lets ctxsim be validated the same way:

  * from_simulation  - turn a corridor simulation into CV-like probe data
                       (penetration rate, sampling interval, GPS noise)
  * load_probe_csv   - read real probe data (distance or lat/lon columns)
  * summarize        - stops per trip (Compass-style colour classes), arrival
                       on green, travel time, speed profile, queue locations
  * compare          - distance between simulated and observed summaries
  * plot_time_space  - time-space diagram coloured by number of stops

Real-data metrics here are signal-agnostic: arrival on green is inferred
from whether a vehicle stopped just upstream of a stop line, so no signal
controller logs are needed.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np

STOP_V = 1.5        # m/s, below this a vehicle counts as stopped
GO_V = 4.0          # m/s, must exceed this before a new stop is counted
MIN_STOP_S = 2.0    # seconds below STOP_V to count as a stop
AOG_WINDOW = 150.0  # m upstream of a stop line checked for a stop
CLASSES = ["0 stops", "1 stop", "2 stops", "3+ stops"]


@dataclass
class Trip:
    trip_id: str
    t: np.ndarray       # s
    s: np.ndarray       # distance along the corridor, m
    v: np.ndarray       # m/s


# ---------------------------------------------------------------------------
def from_simulation(res, penetration: float = 0.04, interval_s: float = 1.0,
                    gps_noise_m: float = 2.0, seed: int = 0, completed_only: bool = True) -> list[Trip]:
    """Sample CV-like probe trips from a CorridorResult."""
    rng = np.random.default_rng(seed)
    step = max(1, int(round(interval_s / (res.t[1] - res.t[0]))))
    trips = []
    for j in range(res.x.shape[1]):
        if completed_only and not res.completed[j]:
            continue
        if rng.random() > penetration:
            continue
        m = np.isfinite(res.x[:, j])
        idx = np.nonzero(m)[0][::step]
        if len(idx) < 3:
            continue
        s = res.x[idx, j] + rng.normal(0, gps_noise_m, len(idx))
        trips.append(Trip(f"sim{j}", res.t[idx], np.maximum.accumulate(s), res.v[idx, j]))
    return trips


def _project(lat, lon, poly):
    """Project lat/lon points onto a polyline [(lat, lon), ...] -> distance along it (m)."""
    lat0 = math.radians(poly[0][0])
    to_xy = lambda la, lo: (np.radians(lo) * 6371000 * math.cos(lat0), np.radians(la) * 6371000)
    P = np.array([to_xy(a, b) for a, b in poly])
    seg = np.diff(P, axis=0); seg_len = np.hypot(*seg.T); cum = np.concatenate([[0], np.cumsum(seg_len)])
    X, Y = to_xy(np.asarray(lat, float), np.asarray(lon, float))
    best = np.full(len(X), np.inf); dist = np.zeros(len(X))
    for i in range(len(seg)):
        dx, dy = X - P[i, 0], Y - P[i, 1]
        u = np.clip((dx * seg[i, 0] + dy * seg[i, 1]) / max(seg_len[i] ** 2, 1e-9), 0, 1)
        d2 = (dx - u * seg[i, 0]) ** 2 + (dy - u * seg[i, 1]) ** 2
        better = d2 < best
        best[better] = d2[better]; dist[better] = cum[i] + u[better] * seg_len[i]
    return dist, np.sqrt(best)


def load_probe_csv(path: str, corridor_latlon: list[tuple[float, float]] | None = None,
                   max_offset_m: float = 25.0) -> list[Trip]:
    """Read probe trajectories.

    Columns: trip_id, timestamp (seconds, or ISO time), speed_mps (or speed_kmh),
    and either distance_m, or lat + lon together with corridor_latlon
    (the corridor centreline in driving direction). Points further than
    max_offset_m from the centreline are dropped.
    """
    from datetime import datetime
    rows: dict[str, list] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ts = r["timestamp"]
            try:
                t = float(ts)
            except ValueError:
                t = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
            spd = float(r["speed_mps"]) if "speed_mps" in r else float(r["speed_kmh"]) / 3.6
            rows.setdefault(r["trip_id"], []).append((t, r, spd))
    trips = []
    for tid, pts in rows.items():
        pts.sort(key=lambda z: z[0])
        t = np.array([p[0] for p in pts]); v = np.array([p[2] for p in pts])
        if "distance_m" in pts[0][1]:
            s = np.array([float(p[1]["distance_m"]) for p in pts]); keep = np.ones(len(s), bool)
        else:
            if corridor_latlon is None:
                raise ValueError("lat/lon data needs corridor_latlon")
            s, off = _project([float(p[1]["lat"]) for p in pts], [float(p[1]["lon"]) for p in pts], corridor_latlon)
            keep = off < max_offset_m
        if keep.sum() >= 3:
            trips.append(Trip(tid, t[keep] - t[keep][0], s[keep], v[keep]))
    return trips


# ---------------------------------------------------------------------------
def stops_of(trip: Trip) -> list[float]:
    """Positions where the vehicle came to a stop (Compass-style stop counting)."""
    out, armed, below_since = [], True, None
    for t, s, v in zip(trip.t, trip.s, trip.v):
        if v < STOP_V:
            below_since = t if below_since is None else below_since
            if armed and t - below_since >= MIN_STOP_S - 1e-6:
                out.append(s); armed = False
        else:
            below_since = None
            if v > GO_V:
                armed = True
    return out


def travel_time(trip: Trip, s0: float, s1: float) -> float:
    if trip.s[0] > s0 or trip.s[-1] < s1:
        return float("nan")
    return float(np.interp(s1, trip.s, trip.t) - np.interp(s0, trip.s, trip.t))


def summarize(trips: list[Trip], stop_lines: list[float], s0: float, s1: float,
              bin_m: float = 50.0) -> dict:
    n_stops = np.array([len([q for q in stops_of(tr) if s0 <= q <= s1]) for tr in trips])
    classes = np.bincount(np.minimum(n_stops, 3), minlength=4) / max(len(trips), 1)
    tt = np.array([travel_time(tr, s0, s1) for tr in trips]); tt = tt[np.isfinite(tt)]
    aog = []
    for p in stop_lines:
        passed = [tr for tr in trips if tr.s[0] < p - AOG_WINDOW and tr.s[-1] > p]
        stopped = [any(p - AOG_WINDOW <= q <= p + 5 for q in stops_of(tr)) for tr in passed]
        aog.append(1 - np.mean(stopped) if passed else float("nan"))
    bins = np.arange(s0, s1 + bin_m, bin_m)
    sp_sum = np.zeros(len(bins) - 1); sp_n = np.zeros(len(bins) - 1)
    for tr in trips:
        k = np.digitize(tr.s, bins) - 1; ok = (k >= 0) & (k < len(sp_sum))
        np.add.at(sp_sum, k[ok], tr.v[ok]); np.add.at(sp_n, k[ok], 1)
    stop_pos = np.array([q for tr in trips for q in stops_of(tr) if s0 <= q <= s1])
    return {"n_trips": len(trips), "stop_classes": classes, "stops_per_trip": n_stops,
            "travel_time_s": tt, "arrival_on_green": np.array(aog),
            "speed_profile": np.where(sp_n > 0, sp_sum / np.maximum(sp_n, 1), np.nan),
            "stop_positions": stop_pos, "bins": bins}


def _w1(a, b):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    q = np.linspace(0.01, 0.99, 99)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def compare(sim: dict, obs: dict) -> dict[str, float]:
    """Distances between a simulated and an observed summary (lower = closer)."""
    ok = np.isfinite(sim["speed_profile"]) & np.isfinite(obs["speed_profile"])
    return {
        "stop_class_TV": float(0.5 * np.abs(sim["stop_classes"] - obs["stop_classes"]).sum()),
        "travel_time_W1_s": _w1(sim["travel_time_s"], obs["travel_time_s"]),
        "AOG_abs_diff": float(np.nanmean(np.abs(sim["arrival_on_green"] - obs["arrival_on_green"]))),
        "speed_profile_RMSE_kmh": float(np.sqrt(np.mean((sim["speed_profile"][ok] - obs["speed_profile"][ok]) ** 2)) * 3.6),
        "queue_location_W1_m": _w1(sim["stop_positions"], obs["stop_positions"]),
    }


# ---------------------------------------------------------------------------
def plot_time_space(trips: list[Trip], signals=None, t_window=None, path=None, title="",
                    fold_cycle: float | None = None):
    """Time-space diagram coloured by stops, like CV-data signal dashboards.

    fold_cycle: shift every trip by whole signal cycles so all trips start in
    the first cycle. With fixed-time signals this overlays sparse probe trips
    from hours or days on one diagram, which is how sparse CV data is read.
    """
    if fold_cycle:
        trips = [Trip(tr.trip_id, tr.t - fold_cycle * np.floor(tr.t[0] / fold_cycle), tr.s, tr.v) for tr in trips]
        t_window = t_window or (0.0, max(tr.t[-1] for tr in trips))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = ["#2e9d4a", "#f39c12", "#d63031", "#7d3c98"]
    fig, ax = plt.subplots(figsize=(10, 5))
    t0, t1 = t_window or (min(tr.t[0] for tr in trips), max(tr.t[-1] for tr in trips))
    if signals:
        for sg in signals:
            t = t0
            while t < t1:
                ph = sg.phase(t); t2 = t + 0.5
                if ph != "G":
                    ax.plot([t, t2], [sg.pos, sg.pos], color="#d63031" if ph == "R" else "#f1c40f", lw=4, solid_capstyle="butt")
                t = t2
    counts = np.zeros(4, int)
    for tr in trips:
        m = (tr.t >= t0) & (tr.t <= t1)
        if m.sum() < 2:
            continue
        k = min(len(stops_of(tr)), 3); counts[k] += 1
        ax.plot(tr.t[m], tr.s[m], color=col[k], lw=1.2, alpha=0.9)
    for k in range(4):
        ax.plot([], [], color=col[k], lw=3, label=f"{CLASSES[k]} ({counts[k]})")
    ax.set_xlabel("time (s)"); ax.set_ylabel("distance along corridor (m)")
    ax.set_xlim(t0, t1); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    ax.set_title(title); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
