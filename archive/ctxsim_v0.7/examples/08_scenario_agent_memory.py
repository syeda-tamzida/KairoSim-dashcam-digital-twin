import sys; sys.path.insert(0, '..')
from ctxsim.agent import ScenarioAgent
from ctxsim.agent.synth import make_video
agent = ScenarioAgent('scenario_memory.db')
cases = {'similar_crash': dict(seed=3, follower_T=0.8, lapse=(3.8, 5.2)),
         'sober_driver':  dict(seed=5, follower_tau=0.8, follower_T=1.5, lapse=None, drunk_weave=0.2)}
for name, kw in cases.items():
    cal, truth = make_video(f'{name}.mp4', **kw)
    rep = agent.analyze_video(f'{name}.mp4', cal, description='night, dry road', warmup_frames=5)
    rep.save(f'out_{name}')
    print('=====', name, 'truth crash:', truth['crash_t'] is not None)
    for e in rep.events:
        print(e.scenario.event_type, 'recall best:', e.recall['best'], 'neighbours:', [(a, round(b,2)) for a,b,_ in e.recall['neighbours']], 'lessons:', e.recall['lessons'][:1])
        print(' posterior:', {k: round(v,2) for k,v in e.inference['posterior'].items()}, '-> best', e.best)
        print(' primary', round(e.futures['mixture']['primary']['p_crash'],3), 'human_behind', round(e.futures['mixture']['human_behind']['p_crash'],3))
print('memory events', agent.memory.count())
