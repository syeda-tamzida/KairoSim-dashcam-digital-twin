"""Same beliefs about the road, the maroon car, the SUV and the pedestrian, but the camera car is
an automated car: 0.2-0.3 s reaction, never looks away, plans braking for the road's grip.
Plain Monte Carlo (draws straight from the beliefs). With zero crashes in n runs the 95% upper
bound is 3/n (rule of three)."""
import json, os, time, numpy as np
from multiprocessing import Pool
from prob_engine import sample_prior, OUT, HERE
from multi_study import FACTORS, simulate


def main():
    pri = json.load(open(os.path.join(HERE, 'prob_priors.json')))
    pri['cam_reaction'] = {'dist': 'lognormal', 'median': 0.25, 'sigma': 0.15}
    pri['cam_distract']['p_glance'] = 0.0
    n = int(os.environ.get('N', 800))
    X = sample_prior(pri, n, np.random.default_rng(21))
    jobs = [{**{k: float(X[k][i]) for k in FACTORS}, 'cam_friction_aware': True} for i in range(n)]
    t = time.time()
    with Pool(2) as p:
        R = p.map(simulate, jobs, chunksize=10)
    R = [r for r in R if not r['with_replayed_agent']]
    rear = sum(any('maroon' in h for h in r['hits']) for r in R)
    ped = sum(any('pedestrian' in h and 'SUV' in h for h in r['hits']) for r in R)
    def est(k):
        m = len(R)
        return {'crashes': k, 'runs': m, 'p': k / m, 'upper95': 3 / m if k == 0 else None}
    rep = {'rear_end': est(rear), 'pedestrian': est(ped), 'seconds': round(time.time() - t)}
    json.dump({'report': rep, 'runs': R}, open(os.path.join(OUT, 'cav_runs.json'), 'w'))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
