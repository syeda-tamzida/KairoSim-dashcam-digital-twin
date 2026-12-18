"""Profile fit of the camera car's reaction time: for each reaction time, the best fit of the other
driver settings to the recorded approach (RMS position error). Data evidence for the reaction-time belief."""
import json, itertools, sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '05_interactions', 'scripts'))
import multi_baseline as mb
from multiprocessing import Pool
TAUS = np.round(np.arange(0.4, 2.45, 0.1), 2)
GRID = list(itertools.product([0.5, 1.0], [2.0, 3.0, 4.0], [1.5, 2.0]))     # T, s0, b

def rms(job):
    tau, (T, s0, b) = job
    out, log, sim = mb.run(cam={'reaction_time': float(tau), 'T': T, 's0': s0, 'b': b})
    r, o = mb.sc.ego, out.by_id('AV'); m = r.valid & o.valid
    return float(tau), (T, s0, b), float(np.sqrt(np.mean((r.x[m] - o.x[m]) ** 2 + (r.y[m] - o.y[m]) ** 2)))

if __name__ == '__main__':
    with Pool(2) as p:
        R = p.map(rms, [(t, g) for t in TAUS for g in GRID])
    prof = {}
    for tau, g, e in R:
        if tau not in prof or e < prof[tau]['rms']:
            prof[tau] = {'rms': round(e, 4), 'T': g[0], 's0': g[1], 'b': g[2]}
    json.dump({str(k): v for k, v in sorted(prof.items())}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'reaction_profile.json'), 'w'), indent=1)
    for k, v in sorted(prof.items()): print(k, v)
