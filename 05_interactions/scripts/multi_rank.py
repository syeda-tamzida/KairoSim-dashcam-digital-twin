"""Ranks the factors from the random-combination runs.

Importance = first-order sensitivity index S1 = Var(E[Y|X]) / Var(Y), estimated by
splitting each factor's range into 6 equal bins. Y is 1 for a crash (computed
separately for each danger), crashes involving a road user that only replays its
recording are left out (that road user could not react).
"""
import json, numpy as np
from multi_study import FACTORS, OUT
R = json.load(open(f'{OUT}/random.json'))['runs']
R = [r for r in R if not r['with_replayed_agent']]
n = len(R)
X = {k: np.array([r[k] for r in R]) for k in FACTORS}
Y = {
    'rear_end': np.array([any('maroon' in h for h in r['hits']) for r in R], float),
    'pedestrian': np.array([any('pedestrian' in h and 'SUV' in h for h in r['hits']) for r in R], float),
    'any_crash': np.array([r['collision'] for r in R], float),
}
def s1(x, y, lo, hi, nb=6):
    if y.var() == 0: return 0.0
    b = np.clip(((x - lo) / (hi - lo) * nb).astype(int), 0, nb - 1)
    m = np.array([y[b == i].mean() for i in range(nb)]); w = np.array([(b == i).mean() for i in range(nb)])
    return float((w * (m - y.mean()) ** 2).sum() / y.var())
rank = {'n_runs': n, 'excluded_replayed': 600 - n, 'crash_rate': {k: round(float(v.mean()), 3) for k, v in Y.items()},
        'importance': {}}
for yk, y in Y.items():
    rank['importance'][yk] = dict(sorted({k: round(s1(X[k], y, lo, hi), 3) for k, (b, lo, hi, _) in FACTORS.items()}.items(),
                                         key=lambda kv: -kv[1]))
# interaction: eyes-off-road time x friction (rear-end crash rate on a 5x5 grid)
rx, fx = np.linspace(0.0, 3.0, 6), np.linspace(0.15, 0.9, 6)
grid = [[None] * 5 for _ in range(5)]
for i in range(5):
    for j in range(5):
        m = (X['cam_distract'] >= rx[i]) & (X['cam_distract'] <= rx[i + 1] + (1e-9 if i == 4 else -1e-12)) & (X['friction'] >= fx[j]) & (X['friction'] < fx[j + 1])
        grid[i][j] = [round(float(Y['rear_end'][m].mean()), 2) if m.any() else None, int(m.sum())]
rank['rear_end_by_glance_x_friction'] = {'glance_edges': rx.round(2).tolist(), 'friction_edges': fx.round(2).tolist(), 'rate_and_n': grid}
imp = [r['impact_speed'] for r in R if r['collision']]
rank['impact_speed_m_s'] = {'median': round(float(np.median(imp)), 2), 'p90': round(float(np.percentile(imp, 90)), 2), 'max': round(float(max(imp)), 2)}
json.dump(rank, open(f'{OUT}/ranking.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in rank.items() if k != 'rear_end_by_glance_x_friction'}, indent=1))
for i, row in enumerate(grid): print(f'glance {rx[i]:.1f}-{rx[i+1]:.1f}', row)
