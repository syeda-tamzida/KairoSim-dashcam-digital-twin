"""Builds the page's data files from the engine and one Argoverse 2 log.

  python make_web_data.py <av2 log folder> <output folder>

Writes scene.json (3D street + recorded road users), scene_states.json (the scenario the
in-browser simulator runs), py_src.json (the engine's Python source for Pyodide) and
presets.json (ten futures, precomputed, so the page works before the engine has loaded)."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, '..', '..', '03_pghsim')
sys.path.insert(0, ENGINE)
from pghsim import load_av2_log
from pghsim import web_api as w

LOG, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, os.path.join(HERE, 'build_scene.py'), LOG, os.path.join(OUT, 'scene.json')], check=True)
sc = load_av2_log(LOG)
d = {'name': sc.name, 'dt': sc.dt, 't0_ns': int(sc.t0_ns), 'city': sc.city, 'agents': [
    {'id': a.id, 'kind': a.kind, 'category': a.category, 'length': a.length, 'width': a.width, 'is_ego': a.is_ego, 'parked': a.parked,
     **{k: [round(float(v), 4) for v in getattr(a, k)] for k in ('x', 'y', 'yaw', 'vx', 'vy')}, 'valid': [int(v) for v in a.valid]}
    for a in sc.agents]}
states = os.path.join(OUT, 'scene_states.json')
json.dump(d, open(states, 'w'), separators=(',', ':'))
files = ['geometry.py', 'scenario.py', 'sim.py', 'policies.py', 'metrics.py', 'reactive.py', 'whatif.py', 'web_api.py']
src = {f: open(os.path.join(ENGINE, 'pghsim', f)).read() for f in files}
src['__init__.py'] = '"""pghsim browser build: the simulation engine without the Argoverse loader or the renderer."""\n'
json.dump(src, open(os.path.join(OUT, 'py_src.json'), 'w'))
w.load(states)
PRESETS = [
    ('real', 'The real drive', {}),
    ('distracted', 'Driver looks away for 2.6 s', {'cam_distract': 2.6}),
    ('ice', 'Icy road', {'friction': 0.15}),
    ('ice_cav', 'Icy road, automated camera car', {'friction': 0.15, 'cam_reaction': 0.2, 'cam_friction_aware': True}),
    ('rain', 'Wet road, driver looks away 1.8 s', {'friction': 0.5, 'cam_distract': 1.8}),
    ('ped_late', 'Pedestrian 2 s late (SUV yields)', {'ped_delay': 2.0}),
    ('ped_late_noyield', 'Pedestrian 2 s late, SUV does not yield', {'ped_delay': 2.0, 'suv_yields': False}),
    ('ped_very_late', 'Pedestrian 4 s late', {'ped_delay': 4.0}),
    ('speeding', 'Camera car wants 15 m/s', {'cam_speed': 15.0}),
    ('suv_fast', 'White SUV 50 % faster', {'suv_speed': 1.5}),
]
out = []
for key, label, s in PRESETS:
    r = json.loads(w.run(json.dumps(s)))
    r.update(key=key, label=label, request=s)
    out.append(r)
    print(f"{key:18s} {[(h['who'], h['impact_speed']) for h in r['collisions']] or 'no collision'}")
json.dump(out, open(os.path.join(OUT, 'presets.json'), 'w'), separators=(',', ':'))
