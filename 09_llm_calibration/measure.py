"""Measure seven behaviour quantities in Argoverse 2 motion-forecasting scenarios.

Each quantity is measured once per road user (or per event), exactly as defined in prompt.md, so the
LLMs' percentiles can be scored against the spread of real individuals.

  ped_speed      median speed of a pedestrian while moving (> 0.3 m/s for >= 2 s)
  cyclist_speed  median speed of a cyclist while moving (> 1 m/s for >= 2 s)
  time_headway   median gap/speed of a car following another car in its lane (speed > 5 m/s, gap < 60 m)
  jam_spacing    median centre-to-centre gap of two consecutive stopped cars (< 0.2 m/s) in a lane
  startup_delay  time from the leader passing 0.5 m/s to the follower passing 0.5 m/s in a stopped queue
  turn_speed     median speed inside the intersection of a car turning left 60-120 deg without stopping
  stop_decel     peak deceleration (0.5 s smoothing) of a car slowing from > 8 m/s to a stop

"Same lane, directly ahead" is decided in the follower's frame: the other car is 0-60 m ahead, within
1.2 m of the follower's heading line and within 20 deg of its heading, and no other car is between them.
Only tracks of type 'vehicle' count as cars. A follower that never exceeds 2 m/s in the scenario is taken as parked
and gives no jam spacing or start-up delay. Positions and velocities are the dataset's own (10 Hz).

Usage: python measure.py <folder with scenario folders> <out.jsonl>
"""
import sys, os, json, glob
import numpy as np, pandas as pd

DT = 0.1
LAT = float(os.environ.get('LAT', 1.2)); DH = float(os.environ.get('DH', 20))   # same-lane rule (sensitivity)
CITY = {'atx': 'Austin', 'dtw': 'Detroit', 'mia': 'Miami', 'pit': 'Pittsburgh', 'pao': 'Palo Alto', 'wdc': 'Washington DC', 'austin': 'Austin', 'dearborn': 'Detroit', 'detroit': 'Detroit', 'miami': 'Miami', 'pittsburgh': 'Pittsburgh',
        'palo-alto': 'Palo Alto', 'paloalto': 'Palo Alto', 'washington-dc': 'Washington DC', 'washington': 'Washington DC'}


def city_of(name):
    n = str(name).lower()
    for k, v in CITY.items():
        if n.startswith(k):
            return v
    return n


def runs(mask):
    """Lengths of the longest run of True."""
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


AMAX = {'pedestrian': 3.0, 'cyclist': 4.0, 'vehicle': 8.0}   # physical limits, m/s^2
FILTER = os.environ.get('NO_FILTER') is None


def clean(a, amax):
    """Quality filter: keep the longest contiguous observed stretch (>= 3 s); drop the track if its
    0.5 s-smoothed speed changes faster than the road user's physical limit."""
    ok = ~np.isnan(a[:, 0])
    best, cur, end = 0, 0, -1
    for i, m in enumerate(ok):
        cur = cur + 1 if m else 0
        if cur > best:
            best, end = cur, i
    if best < 30:
        return None
    b = np.full_like(a, np.nan)
    b[end - best + 1:end + 1] = a[end - best + 1:end + 1]
    v = np.hypot(b[end - best + 1:end + 1, 3], b[end - best + 1:end + 1, 4])
    vs = np.convolve(v, np.ones(5) / 5, mode='valid')
    if len(vs) > 2 and np.abs(np.diff(vs) / DT).max() > amax:
        return None
    return b


def tracks_array(df, types):
    """dict id -> arrays on the full 110-step grid (NaN where unobserved), after the quality filter."""
    T = int(df.timestep.max()) + 1
    out = {}
    for (tid, typ), g in df[df.object_type.isin(types)].groupby(['track_id', 'object_type']):
        a = np.full((T, 5), np.nan)
        t = g.timestep.values.astype(int)
        a[t] = g[['position_x', 'position_y', 'heading', 'velocity_x', 'velocity_y']].values
        if FILTER:
            a = clean(a, AMAX.get(typ, 8.0))
            if a is None:
                continue
        out[tid] = a
    return out, T


def speed(a):
    return np.hypot(a[:, 3], a[:, 4])


def moving_median(a, thr, min_steps):
    v = speed(a)
    m = v > thr
    if runs(np.nan_to_num(m, nan=0).astype(bool)) < min_steps:
        return None
    return float(np.nanmedian(v[m]))


def leaders(cars, T):
    """For each car and step, the id of the car directly ahead in its lane and the centre gap."""
    ids = list(cars)
    P = np.stack([cars[i][:, :2] for i in ids])          # N,T,2
    H = np.stack([cars[i][:, 2] for i in ids])           # N,T
    N = len(ids)
    lead = np.full((N, T), -1, int)
    gap = np.full((N, T), np.nan)
    for t in range(T):
        ok = ~np.isnan(P[:, t, 0])
        idx = np.where(ok)[0]
        if len(idx) < 2:
            continue
        p, h = P[idx, t], H[idx, t]
        d = p[None, :, :] - p[:, None, :]                  # from i to j
        c, s = np.cos(h)[:, None], np.sin(h)[:, None]
        lon = d[..., 0] * c + d[..., 1] * s
        lat = -d[..., 0] * s + d[..., 1] * c
        dh = np.abs(wrap(h[None, :] - h[:, None]))
        cand = (lon > 0.5) & (lon < 60) & (np.abs(lat) < LAT) & (dh < np.radians(DH))
        np.fill_diagonal(cand, False)
        lon_c = np.where(cand, lon, np.inf)
        j = lon_c.argmin(1)
        has = np.isfinite(lon_c.min(1))
        lead[idx[has], t] = idx[j[has]]
        gap[idx[has], t] = lon_c.min(1)[has]
    return ids, lead, gap


def in_intersection(smap, xy):
    if smap is None or np.isnan(xy[0]):
        return False
    try:
        segs = smap.get_nearby_lane_segments(xy, 1.5)
    except Exception:
        return False
    return any(s.is_intersection for s in segs)


def scenario_values(pq, map_json=None):
    df = pd.read_parquet(pq)
    city = city_of(df.city.iloc[0])
    sid = str(df.scenario_id.iloc[0])
    rec = {k: [] for k in ('ped_speed', 'cyclist_speed', 'time_headway', 'jam_spacing', 'startup_delay', 'turn_speed', 'stop_decel')}

    peds, _ = tracks_array(df, ['pedestrian'])
    for a in peds.values():
        v = moving_median(a, 0.3, 20)
        if v is not None:
            rec['ped_speed'].append(v)
    cyc, _ = tracks_array(df, ['cyclist'])
    for a in cyc.values():
        v = moving_median(a, 1.0, 20)
        if v is not None:
            rec['cyclist_speed'].append(v)

    cars, T = tracks_array(df, ['vehicle'])
    if len(cars) >= 2:
        ids, lead, gap = leaders(cars, T)
        V = np.stack([speed(cars[i]) for i in ids])
        for f in range(len(ids)):
            # time headway: median over steps while following faster than 5 m/s
            m = (lead[f] >= 0) & (V[f] > 5) & (gap[f] < 60)
            if m.sum() >= 10:
                rec['time_headway'].append(float(np.median(gap[f][m] / V[f][m])))
            # jam spacing and start-up delay, per (follower, leader) pair
            if np.nanmax(V[f]) < 2.0:      # never moves in the 11 s: parked, not queued
                continue
            for l in np.unique(lead[f][lead[f] >= 0]):
                both = (lead[f] == l) & (V[f] < 0.2) & (V[l] < 0.2) & (gap[f] < 15)
                if both.sum() >= 5:
                    rec['jam_spacing'].append(float(np.median(gap[f][both])))
                    t0 = np.where(both)[0][0]
                    tl = next((t for t in range(t0, T) if V[l, t] > 0.5), None)
                    if tl is not None and tl > t0 + 5 and lead[f, tl - 1] == l:
                        tf = next((t for t in range(tl, T) if V[f, t] > 0.5), None)
                        if tf is not None:      # censored pairs (follower never starts) are dropped
                            rec['startup_delay'].append(round((tf - tl) * DT, 2))
                    break                       # one pair per follower

    smap = None
    if map_json and rec is not None:
        try:
            from av2.map.map_api import ArgoverseStaticMap
            from pathlib import Path
            smap = ArgoverseStaticMap.from_json(Path(map_json))
        except Exception:
            smap = None
    for a in cars.values():
        v = speed(a); ok = ~np.isnan(a[:, 0])
        if ok.sum() < 20:
            continue
        h = np.unwrap(a[ok, 2]); vv = v[ok]
        # stopping deceleration
        if vv.max() > 8 and vv[np.argmax(vv):].min() < 0.2:
            k = 5
            vs = np.convolve(vv, np.ones(k) / k, mode='same')
            acc = np.gradient(vs, DT)[k:-k] if len(vs) > 2 * k else np.array([])
            i0 = np.argmax(vv); i1 = i0 + np.argmax(vv[i0:] < 0.2)
            seg = acc[max(i0 - k, 0):max(i1 - k, 0)]
            if len(seg):
                rec['stop_decel'].append(float(-seg.min()))
        # left turn through an intersection
        dyaw = np.degrees(h[-1] - h[0])
        if smap is not None and 60 <= dyaw <= 120:
            xy = a[ok, :2]
            inside = np.array([in_intersection(smap, p) for p in xy[::2]]).repeat(2)[:len(xy)]
            if inside.sum() >= 10 and vv[inside].min() > 1.0:
                rec['turn_speed'].append(float(np.median(vv[inside])))
    return sid, city, rec


def main(root, out, shard=0, nshard=1):
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)['scenario'] for l in open(out)}
    with open(out, 'a') as fo:
        for d in sorted(glob.glob(os.path.join(root, '*')))[shard::nshard]:
            pq = glob.glob(os.path.join(d, 'scenario_*.parquet'))
            if not pq:
                continue
            mj = glob.glob(os.path.join(d, 'log_map_archive_*.json'))
            sid, city, rec = scenario_values(pq[0], mj[0] if mj else None)
            if sid in done:
                continue
            fo.write(json.dumps({'scenario': sid, 'city': city, **rec}) + '\n')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:5]))
