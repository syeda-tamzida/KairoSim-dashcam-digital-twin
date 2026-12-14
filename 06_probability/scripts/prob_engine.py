"""Probability engine for the four-road-user scene.

The simulator is run on settings drawn from a DEFENSIVE MIXTURE proposal
q = (1 - EPS) * p + EPS * u  (Hesterberg 1995): mostly from the realistic PRIOR beliefs p, plus a
share EPS from a broad stress-test spread u, so rare crash conditions are still visited and the
weights p/q never exceed 1/(1 - EPS). Any other set of beliefs p' is applied afterwards by
importance weights w = p'(x) / q(x):

    P(crash) = sum_i w_i 1[crash_i] / sum_i w_i          (self-normalised estimator)

so changing a belief (e.g. how often the road is icy) needs no new simulation. Reports the
effective sample size (how many equally-weighted runs the estimate is worth), a bootstrap
95% interval, and the most likely crash (the crash run with the highest prior density).
"""
import json, os, sys, time
import numpy as np
from scipy import stats
from multiprocessing import Pool
from multi_study import FACTORS, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('OUT', os.path.join(HERE, '..', 'results', 'data'))
P_ZERO_DISTRACT = 0.5          # stress part: half the runs have no glance away
EPS = float(os.environ.get('EPS', 0.3))   # share of stress-test runs


def sample_broad(n, rng):
    X = {k: rng.uniform(lo, hi, n) for k, (b, lo, hi, _) in FACTORS.items()}
    X['cam_distract'] = np.where(rng.random(n) < P_ZERO_DISTRACT, 0.0, rng.uniform(0, 3.0, n))
    return X


def _draw(dist, n, lo, hi, rng):
    out = np.empty(0)
    while len(out) < n:
        x = dist.rvs(size=2 * n + 10, random_state=rng)
        out = np.concatenate([out, x[(x >= lo) & (x <= hi)]])
    return out[:n]


def sample_prior(pri, n, rng):
    X = {}
    for k, (b, lo, hi, _) in FACTORS.items():
        s = pri[k]; d = s['dist']
        if d == 'lognormal':
            X[k] = _draw(stats.lognorm(s['sigma'], scale=s['median']), n, lo, hi, rng)
        elif d == 'normal':
            X[k] = _draw(stats.norm(s['mean'], s['sigma']), n, lo, hi, rng)
        elif d == 'halfnormal_neg':
            X[k] = -_draw(stats.halfnorm(scale=s['sigma']), n, -hi, -lo, rng)
        elif d == 'glance':
            g = _draw(stats.lognorm(s['sigma'], scale=s['median']), n, 1e-9, hi, rng)
            X[k] = np.where(rng.random(n) < s['p_glance'], g, 0.0)
        elif d == 'classes':
            sh = np.array([c[0] for c in s['classes']]); sh = sh / sh.sum()
            c = rng.choice(len(sh), n, p=sh)
            x = np.empty(n)
            for j, (_, a, b2) in enumerate(s['classes']):
                m = c == j
                x[m] = rng.uniform(a, b2, m.sum()) if b2 > a else rng.uniform(lo, lo + 0.02, m.sum())
            X[k] = x
    return X


def sample_proposal(n, rng, pri):
    Xp, Xb = sample_prior(pri, n, rng), sample_broad(n, rng)
    pick = rng.random(n) < EPS
    return {k: np.where(pick, Xb[k], Xp[k]) for k in FACTORS}


def log_u(X):
    lq = np.zeros(len(X['friction']))
    for k, (b, lo, hi, _) in FACTORS.items():
        if k == 'cam_distract':
            lq += np.where(X[k] == 0, np.log(P_ZERO_DISTRACT), np.log((1 - P_ZERO_DISTRACT) / 3.0))
        else:
            lq += -np.log(hi - lo)
    return lq


def log_q(X, pri):
    return np.logaddexp(np.log(1 - EPS) + log_p(X, pri), np.log(EPS) + log_u(X))


def _trunc(dist, x, lo, hi):
    """log density of `dist` truncated to [lo, hi]."""
    mass = dist.cdf(hi) - dist.cdf(lo)
    return dist.logpdf(x) - np.log(mass)


def log_p(X, pri):
    lp = np.zeros(len(X['friction']))
    for k, (b, lo, hi, _) in FACTORS.items():
        s, x = pri[k], X[k]
        d = s['dist']
        if d == 'lognormal':
            lp += _trunc(stats.lognorm(s['sigma'], scale=s['median']), x, lo, hi)
        elif d == 'normal':
            lp += _trunc(stats.norm(s['mean'], s['sigma']), x, lo, hi)
        elif d == 'halfnormal_neg':
            lp += _trunc(stats.halfnorm(scale=s['sigma']), -x, -hi + 1e-12, -lo)
        elif d == 'glance':
            g = stats.lognorm(s['sigma'], scale=s['median'])
            dens = s['p_glance'] * g.pdf(x) / g.cdf(hi)
            lp += np.where(x == 0, np.log(1 - s['p_glance']), np.log(np.maximum(dens, 1e-300)))
        elif d == 'classes':
            dens = np.zeros_like(x)
            for share, a, c in s['classes']:
                dens += share * ((x >= a) & (x <= c)) / max(c - a, 1e-9) if c > a else 0
            # point classes (ice at the range floor) are spread over the lowest 0.02
            for share, a, c in s['classes']:
                if c == a:
                    dens += share * ((x >= lo) & (x <= lo + 0.02)) / 0.02
            lp += np.log(np.maximum(dens, 1e-300))
    return lp


def estimate(lw, y, rng, B=2000):
    w = np.exp(lw - lw.max())
    p = float((w * y).sum() / w.sum())
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    n = len(w)
    bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        bs.append((w[i] * y[i]).sum() / w[i].sum())
    return p, ess, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def run_sims(n, pri, seed=11):
    rng = np.random.default_rng(seed)
    X = sample_proposal(n, rng, pri)
    jobs = [{k: float(X[k][i]) for k in FACTORS} for i in range(n)]
    t = time.time()
    with Pool(2) as p:
        R = p.map(simulate, jobs, chunksize=10)
    print(f'{n} runs in {time.time() - t:.0f}s')
    json.dump(R, open(os.path.join(OUT, 'proposal_runs.json'), 'w'))
    return R


def outcomes(R):
    rear = np.array([any('maroon' in h for h in r['hits']) for r in R], float)
    ped = np.array([any('pedestrian' in h and 'SUV' in h for h in r['hits']) for r in R], float)
    valid = np.array([not r['with_replayed_agent'] for r in R])
    return rear, ped, valid


def analyse(R, pri, rng, pri_q):
    X = {k: np.array([r[k] for r in R]) for k in FACTORS}
    rear, ped, valid = outcomes(R)
    lw = log_p(X, pri) - log_q(X, pri_q)
    lw = np.where(valid, lw, -np.inf)          # a replay-only road user could not react: left out
    res = {}
    for name, y in (('rear_end', rear), ('pedestrian', ped), ('any', np.maximum(rear, ped))):
        p, ess, ci = estimate(lw[valid], y[valid], rng)
        res[name] = {'p': p, 'ci95': ci, 'ess': round(ess, 1)}
    crash = valid & (rear + ped > 0)
    if crash.any():
        i = int(np.argmax(np.where(crash, log_p(X, pri), -np.inf)))
        res['most_likely_crash'] = {**{k: round(float(X[k][i]), 2) for k in FACTORS},
                                    'hits': R[i]['hits'], 'impact_speed': R[i]['impact_speed']}
    # share of crash probability by friction class and by glance / no glance
    w = np.exp(lw - lw[np.isfinite(lw)].max())
    y = np.maximum(rear, ped)
    tot = (w * y).sum()
    fr = X['friction']
    res['crash_share'] = {
        'icy_or_snowy_road (friction<0.35)': float((w * y * (fr < 0.35)).sum() / tot),
        'driver_glanced_away': float((w * y * (X['cam_distract'] > 0)).sum() / tot),
        'reaction_over_1.6s': float((w * y * (X['cam_reaction'] > 1.6)).sum() / tot),
    } if tot > 0 else {}
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    n = int(os.environ.get('N', 2400))
    path = os.path.join(OUT, 'proposal_runs.json')
    pri = json.load(open(os.path.join(HERE, 'prob_priors.json')))
    R = json.load(open(path)) if os.path.exists(path) and not os.environ.get('RERUN') else run_sims(n, pri)
    rng = np.random.default_rng(3)
    report = {'n_runs': len(R), 'stress_share': EPS, 'base': analyse(R, pri, rng, pri)}
    # how much each assumption matters: change one belief, keep the rest
    variants = {
        'reaction sigma 0.10': ('cam_reaction', 'sigma', 0.10),
        'reaction sigma 0.30 (population-like)': ('cam_reaction', 'sigma', 0.30),
        'glance chance 0.05': ('cam_distract', 'p_glance', 0.05),
        'glance chance 0.40': ('cam_distract', 'p_glance', 0.40),
        'no snow/ice (summer)': ('friction', 'classes', [[0.85, 0.7, 0.9], [0.15, 0.4, 0.6]]),
        'twice as much snow/ice': ('friction', 'classes', [[0.75, 0.7, 0.9], [0.15, 0.4, 0.6], [0.08, 0.2, 0.3], [0.02, 0.15, 0.15]]),
        'pedestrian timing sd 3 s': ('ped_delay', 'sigma', 3.0),
    }
    report['what_if_beliefs'] = {}
    for lab, (k, field, v) in variants.items():
        p2 = json.loads(json.dumps(pri)); p2[k][field] = v
        r = analyse(R, p2, rng, pri)
        report['what_if_beliefs'][lab] = {kk: r[kk] for kk in ('rear_end', 'pedestrian')}
    # CAV: same beliefs, camera car reaction fixed near 0.2 s and no glances
    cav = json.loads(json.dumps(pri))
    cav['cam_reaction'] = {'dist': 'lognormal', 'median': 0.25, 'sigma': 0.15}
    cav['cam_distract']['p_glance'] = 0.0
    report['cav_camera_car'] = {kk: v for kk, v in analyse(R, cav, rng, pri).items() if kk in ('rear_end', 'pedestrian')}
    json.dump(report, open(os.path.join(OUT, 'probability_report.json'), 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
