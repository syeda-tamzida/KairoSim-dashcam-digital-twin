"""Score LLM-predicted behaviour distributions against measured Argoverse 2 road users.

For each model, quantity and city (with at least MIN_N measured individuals):
  cov50, cov90   share of measured individuals inside the model's 25-75 % and 5-95 % ranges
                 (perfect calibration: 0.50 and 0.90)
  qs             quantile (pinball) score of the five percentiles, averaged over individuals (lower is better)
  skill_loco     1 - qs / qs of the 'other five cities' baseline: the empirical percentiles of the same
                 quantity measured in the other cities. Positive = the model beats data from elsewhere.
  med_err        model median minus measured median
Per model and quantity: Spearman rank correlation between predicted and measured city medians
(does the model know which cities differ?). Intervals: bootstrap over scenarios (B resamples).

Usage: python evaluate.py measurements.jsonl predictions/ out.json
"""
import sys, os, json, glob
import numpy as np
from scipy import stats

Q = [0.05, 0.25, 0.5, 0.75, 0.95]
QUANT = ['ped_speed', 'cyclist_speed', 'time_headway', 'jam_spacing', 'startup_delay', 'turn_speed', 'stop_decel']
CITIES = ['Austin', 'Detroit', 'Miami', 'Pittsburgh', 'Palo Alto', 'Washington DC']
MIN_N, B = 30, 300


def pinball(qv, y):
    """mean over individuals and over the five levels."""
    y = np.asarray(y)[:, None]; qv = np.asarray(qv)[None, :]; tau = np.array(Q)[None, :]
    d = y - qv
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def metrics(qv, y):
    y = np.asarray(y)
    return {'cov50': float(np.mean((y >= qv[1]) & (y <= qv[3]))),
            'cov90': float(np.mean((y >= qv[0]) & (y <= qv[4]))),
            'qs': pinball(qv, y), 'med_err': float(qv[2] - np.median(y))}


def load(meas):
    rows = [json.loads(l) for l in open(meas)]
    data = {q: {c: [] for c in CITIES} for q in QUANT}      # list of per-scenario lists, for bootstrap
    for r in rows:
        if r['city'] not in CITIES:
            continue
        for q in QUANT:
            if r[q]:
                data[q][r['city']].append(r[q])
    return data


def flat(lists):
    return [x for l in lists for x in l]


def evaluate(data, models, rng):
    res = {'n': {q: {c: len(flat(data[q][c])) for c in CITIES} for q in QUANT},
           'measured': {q: {c: [float(v) for v in np.percentile(flat(data[q][c]), [5, 25, 50, 75, 95])] if flat(data[q][c]) else None
                            for c in CITIES} for q in QUANT},
           'models': {}}
    for name, pred in models.items():
        out = {}
        for q in QUANT:
            if q not in pred['quantities']:
                continue
            P = pred['quantities'][q]['cities']
            per = {}
            for c in CITIES:
                y = flat(data[q][c])
                if len(y) < MIN_N or c not in P:
                    continue
                others = flat([flat(data[q][o]) for o in CITIES if o != c])
                base = np.percentile(others, [5, 25, 50, 75, 95]) if len(others) >= MIN_N else None
                m = metrics(P[c], y)
                if base is not None:
                    m['qs_loco'] = pinball(base, y); m['skill_loco'] = 1 - m['qs'] / m['qs_loco']
                # bootstrap over scenarios
                sc = data[q][c]; bs = []
                for _ in range(B):
                    yy = flat([sc[i] for i in rng.integers(0, len(sc), len(sc))])
                    bs.append([np.mean((np.array(yy) >= P[c][1]) & (np.array(yy) <= P[c][3])),
                               np.mean((np.array(yy) >= P[c][0]) & (np.array(yy) <= P[c][4]))])
                bs = np.array(bs)
                m['cov50_ci'] = [float(x) for x in np.percentile(bs[:, 0], [2.5, 97.5])]
                m['cov90_ci'] = [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])]
                per[c] = m
            if not per:
                continue
            cs = [c for c in per]
            rho = stats.spearmanr([P[c][2] for c in cs], [np.median(flat(data[q][c])) for c in cs]).correlation if len(cs) >= 4 else None
            ally = flat([flat(data[q][c]) for c in cs])
            out[q] = {'cities': per, 'spearman_city_medians': None if rho is None or np.isnan(rho) else float(rho),
                      'confidence': pred['quantities'][q].get('confidence'),
                      'cov50_all': float(np.mean([per[c]['cov50'] for c in cs])),
                      'cov90_all': float(np.mean([per[c]['cov90'] for c in cs])),
                      'skill_loco_mean': float(np.mean([per[c].get('skill_loco', np.nan) for c in cs]))}
        res['models'][name] = out
    return res


if __name__ == '__main__':
    meas, pdir, out = sys.argv[1:4]
    models = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(pdir, '*.json')))}
    res = evaluate(load(meas), models, np.random.default_rng(0))
    json.dump(res, open(out, 'w'), indent=1)
    for m, r in res['models'].items():
        print(m)
        for q, v in r.items():
            print(f"  {q:14s} cov50 {v['cov50_all']:.2f} cov90 {v['cov90_all']:.2f} skill {v['skill_loco_mean']:+.2f} rho {v['spearman_city_medians']}")
