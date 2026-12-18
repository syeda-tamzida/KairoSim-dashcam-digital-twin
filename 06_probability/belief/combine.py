"""LLM proposes, the numerical model decides.

1. Load the author's beliefs (prob_priors.json) and the LLM's proposals (llm_beliefs.json).
2. Data check where the recording has evidence:
   - camera-car reaction time: profile fit to the recorded approach (reaction_profile.json),
     turned into a pseudo-likelihood  L(tau) ~ exp(-(n_eff/2) (rms(tau)^2 / rms_min^2 - 1));
   - pedestrian speed spread: speeds of the walking pedestrians in this log.
   The LLM proposal is the prior; prior x data gives the COMBINED belief.
3. Reweight the 2,400 stored runs under each belief set (no new simulations) and report
   P(rear-end), P(pedestrian), P(any), effective sample size and bootstrap intervals.
4. Robustness: every corner of the LLM's low/high alternatives for the five factors the data cannot check (2^5 = 32 sets) on top of the
   combined belief; the range of the answer says how much it rests on the LLM's guesses.
"""
import json, os, sys, itertools
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); STAGE = os.path.dirname(HERE)                                   # 06_probability
sys.path[:0] = [os.path.join(STAGE, 'scripts'), os.path.join(os.path.dirname(STAGE), '05_interactions', 'scripts')]
from prob_engine import log_p, estimate, outcomes
from multi_study import FACTORS

N_EFF = float(os.environ.get('N_EFF', 2))     # independent pieces of evidence in the fit (assumption)
author = json.load(open(os.path.join(STAGE, 'scripts', 'prob_priors.json')))
llm = json.load(open(os.path.join(HERE, 'llm_beliefs.json')))
R = json.load(open(os.path.join(STAGE, 'results', 'data', 'proposal_runs.json')))
X = {k: np.array([r[k] for r in R]) for k in FACTORS}
rear, ped, valid = outcomes(R)
anyc = np.maximum(rear, ped)
lq = log_p.__globals__['log_q'](X, author)          # runs were drawn from the author's mixture
strip = lambda d: {k: v for k, v in d.items() if k in ('dist', 'median', 'sigma', 'mean', 'p_glance', 'classes')}
LLM = {k: strip(llm[k]['proposal']) for k in FACTORS}

# ---- data check 1: reaction time ----
prof = json.load(open(os.path.join(HERE, 'results', 'reaction_profile.json')))
taus = np.array([float(t) for t in prof]); rms = np.array([prof[t]['rms'] for t in prof])
def reaction_posterior(prior, n_eff):
    g = np.linspace(taus.min(), taus.max(), 2001)
    logL = -(n_eff / 2) * (np.interp(g, taus, rms) ** 2 / rms.min() ** 2 - 1)
    lpri = stats.lognorm(prior['sigma'], scale=prior['median']).logpdf(g)
    w = np.exp(logL + lpri - (logL + lpri).max()); w /= w.sum()
    m = (w * np.log(g)).sum(); s = np.sqrt((w * (np.log(g) - m) ** 2).sum())
    return {'dist': 'lognormal', 'median': round(float(np.exp(m)), 3), 'sigma': round(float(s), 3)}

# ---- data check 2: pedestrian speed spread ----
peds = json.load(open(os.path.join(HERE, 'results', 'ped_speeds.json')))
v = np.array([p[2] for p in peds if p[2] is not None]); r = v / v.mean()
def ped_posterior(prior_sd, n):
    s = np.linspace(0.03, 0.5, 2000)
    # prior on the spread: lognormal around the LLM value, 25% log-sd; data: normal with known mean 1
    lpri = stats.lognorm(0.25, scale=prior_sd).logpdf(s)
    ll = stats.norm(1.0, s[:, None]).logpdf(r[None, :]).sum(1)
    w = np.exp(lpri + ll - (lpri + ll).max()); w /= w.sum()
    return round(float((w * s).sum()), 3)

COMB = dict(LLM)
COMB['cam_reaction'] = reaction_posterior(LLM['cam_reaction'], N_EFF)
COMB['ped_speed'] = {'dist': 'normal', 'mean': 1.0, 'sigma': ped_posterior(LLM['ped_speed']['sigma'], len(r))}

rng = np.random.default_rng(3)
def score(pri, B=2000):
    lw = log_p(X, pri) - lq
    lw = np.where(valid, lw, -np.inf)
    out = {}
    for name, y in (('rear_end', rear), ('pedestrian', ped), ('any', anyc)):
        p, ess, ci = estimate(lw[valid], y[valid], rng, B)
        out[name] = {'p': round(p, 5), 'ci95': [round(c, 5) for c in ci]}
    out['ess'] = round(ess, 1)
    return out

res = {'n_runs': int(valid.sum()), 'n_eff_assumed': N_EFF,
       'data': {'reaction_profile_best_tau': float(taus[rms.argmin()]), 'reaction_profile_rms_min_m': float(rms.min()),
                'ped_speeds_mps': [round(float(x), 3) for x in v], 'ped_relative_sd': round(float(r.std(ddof=1)), 3)},
       'beliefs': {'author': {k: strip(author[k]) for k in FACTORS}, 'llm': LLM, 'combined': COMB},
       'results': {}}
for name, pri in (('author', author), ('llm', LLM), ('combined', COMB)):
    res['results'][name] = score(pri); print(name, res['results'][name])

# sensitivity of the combined result to the assumed strength of the fit evidence
res['n_eff_sensitivity'] = {}
for ne in (1, 2, 5, 10):
    c = dict(COMB); c['cam_reaction'] = reaction_posterior(LLM['cam_reaction'], ne)
    res['n_eff_sensitivity'][str(ne)] = {'cam_reaction': c['cam_reaction'], **{k: v['p'] for k, v in score(c, 300).items() if k != 'ess'}, 'ess': score(c, 1)['ess']}

# one factor at a time: which LLM guess moves the answer most
res['one_at_a_time'] = {}
for k in FACTORS:
    if k in ('cam_reaction', 'ped_speed'): continue          # these are data-checked
    row = {}
    for side in ('low', 'high'):
        c = dict(COMB); c[k] = strip(llm[k][side]); s = score(c, 300)
        row[side] = {'any': s['any']['p'], 'rear_end': s['rear_end']['p'], 'pedestrian': s['pedestrian']['p'], 'ess': s['ess']}
    res['one_at_a_time'][k] = row

# all corners of the five un-checked factors (2^5 = 32 sets)
free = [k for k in FACTORS if k not in ('cam_reaction', 'ped_speed')]
corners = []
for sides in itertools.product(('low', 'high'), repeat=len(free)):
    c = dict(COMB)
    for k, s in zip(free, sides): c[k] = strip(llm[k][s])
    lw = log_p(X, c) - lq; w = np.exp(lw[valid] - lw[valid].max())
    ess = w.sum() ** 2 / (w ** 2).sum()
    corners.append({'sides': dict(zip(free, sides)), 'ess': float(ess),
                    **{n: float((w * y[valid]).sum() / w.sum()) for n, y in (('rear_end', rear), ('pedestrian', ped), ('any', anyc))}})
ok = [c for c in corners if c['ess'] >= 100]
res['robust_range'] = {'n_corners': len(corners), 'n_corners_ess_ge_100': len(ok),
    **{n: [round(min(c[n] for c in ok), 5), round(max(c[n] for c in ok), 5)] for n in ('rear_end', 'pedestrian', 'any')},
    'min_ess_all_corners': round(min(c['ess'] for c in corners), 1),
    'ped_exceeds_rear_share': round(float(np.mean([c['pedestrian'] > c['rear_end'] for c in ok])), 3)}
print(json.dumps(res['robust_range'], indent=1))
json.dump(res, open(os.path.join(HERE, 'results', 'belief_results.json'), 'w'), indent=1)
