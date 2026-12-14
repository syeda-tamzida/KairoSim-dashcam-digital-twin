"""Four-road-user sensitivity study on the Pittsburgh scene.

Factors (baseline -> range):
  cam_reaction   camera car reaction time, s        1.4 -> 0.2 (CAV) .. 2.5 (drowsy)
  cam_distract   camera car eyes-off time from t=7 s 0  -> 0 .. 3 s
  friction       road friction for every car        0.9 -> 0.15 (ice) .. 0.9 (dry)
  mar_stop       where the maroon car stops, m      0  -> -10 (stops 10 m earlier) .. 0
  suv_speed      white SUV speed factor             1.0 -> 0.7 .. 1.6
  ped_delay      pedestrian start shift, s          0  -> -4 .. +4
  ped_speed      pedestrian walking speed factor    1.0 -> 0.6 .. 1.6
Outputs: oat.json (one factor at a time), random.json (random combinations), ranking.json
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool

from multi_baseline import run, sc, SUV, MAR, PED
from pghsim.whatif import min_gap

NAMES = {'AV': 'camera car', MAR: 'maroon car', SUV: 'white SUV', PED: 'pedestrian'}
FACTORS = {  # name: (baseline, low, high, label)
    'cam_reaction': (1.4, 0.2, 2.5, 'Camera car reaction time (s)'),
    'cam_distract': (0.0, 0.0, 3.0, 'Camera car eyes off road (s)'),
    'friction':     (0.9, 0.15, 0.9, 'Road friction'),
    'mar_stop':     (0.0, -10.0, 0.0, 'Maroon car stops earlier by (m)'),
    'suv_speed':    (1.0, 0.7, 1.6, 'White SUV speed factor'),
    'ped_delay':    (0.0, -4.0, 4.0, 'Pedestrian start shift (s)'),
    'ped_speed':    (1.0, 0.6, 1.6, 'Pedestrian speed factor'),
}
BASE = {k: v[0] for k, v in FACTORS.items()}
OUT = os.environ.get('OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'data'))


def simulate(f):
    cam = {'reaction_time': f['cam_reaction'], 'friction_aware': bool(f.get('cam_friction_aware', False))}
    if f['cam_distract'] > 0:
        cam['distraction'] = (7.0, 7.0 + f['cam_distract'])
    out, log, sim = run(cam=cam, suv={'speed_factor': f['suv_speed']}, mar={'stop_shift': f['mar_stop']},
                        ped={'start_delay': f['ped_delay'], 'speed_factor': f['ped_speed']}, mu=f['friction'])
    def gap(i, j):
        A, B = out.by_id(i), out.by_id(j)
        return min_gap(A, B)
    hits, impact, replayed = [], 0.0, False
    seen = set()
    for k, a, b in log.collisions:
        if (a, b) in seen:
            continue
        seen.add((a, b))
        hits.append(' + '.join(sorted((NAMES.get(a, 'recorded ' + a), NAMES.get(b, 'recorded ' + b)))))
        A, B = out.by_id(a), out.by_id(b)
        j = k - sim.start
        impact = max(impact, float(np.hypot(A.vx[j] - B.vx[j], A.vy[j] - B.vy[j])))
        replayed |= a not in NAMES or b not in NAMES   # the other party only replays its recording
    first = min((k for k, *_ in log.collisions), default=None)
    ttc = [t for _, a, b, t in log.ttc if 'AV' in (a, b) or SUV in (a, b)]
    return {**f,
            'collision': bool(hits), 'hits': hits, 'impact_speed': round(impact, 2), 'with_replayed_agent': replayed,
            't_collision': None if first is None else round(first * sc.dt, 1),
            'gap_cam_maroon': round(float(gap('AV', MAR)), 2),
            'gap_suv_ped': round(float(gap(SUV, PED)), 2),
            'gap_suv_cam': round(float(gap(SUV, 'AV')), 2),
            'min_ttc': round(min(ttc), 2) if ttc else None}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    base = simulate(BASE)
    print('baseline', base)
    jobs = []
    for k, (b, lo, hi, _) in FACTORS.items():
        for v in np.linspace(lo, hi, 9):
            jobs.append({**BASE, k: round(float(v), 3), '_factor': k})
    rng = np.random.default_rng(7)
    rand = [{k: round(float(rng.uniform(lo, hi)), 3) for k, (b, lo, hi, _) in FACTORS.items()} for _ in range(int(os.environ.get('N', 600)))]
    with Pool(2) as p:
        oat = p.map(simulate, [{k: v for k, v in j.items() if k != '_factor'} for j in jobs], chunksize=4)
        for r, j in zip(oat, jobs):
            r['factor'] = j['_factor']
        rnd = p.map(simulate, rand, chunksize=8)
    json.dump({'baseline': base, 'runs': oat}, open(f'{OUT}/oat.json', 'w'), indent=1)
    json.dump({'baseline': base, 'runs': rnd}, open(f'{OUT}/random.json', 'w'), indent=1)
    print(f'{len(oat)} + {len(rnd)} runs in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
