"""Writes the page's ten futures as per-frame pose corrections for the 3D renderer.

Uses the same entry point as the what-if page (pghsim.web_api), so the 3D videos show exactly
the simulation the page shows. For each moved road user (camera car, maroon car, white SUV,
pedestrian) every step gets (dx, dy, dyaw), the planar correction in its own recorded frame;
the renderer applies T_recorded @ D, and moves every camera with the camera car.

  python export_futures.py <scene .npz or scene_states.json> <out folder>
"""
import json, os, sys
from pghsim import web_api as w
from pghsim.whatif import to_pose_deltas

FUTURES = [   # the same keys, labels and settings as the page's ready-made futures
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


def main(scene, out_dir):
    w.load(scene)
    sc = w._SC
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for name, label, change in FUTURES:
        out, res = w.simulate(change)
        agents = {}
        if name != 'real':
            for aid, nm in w.NAMES.items():
                d = to_pose_deltas(sc.by_id(aid), out.by_id(aid))
                agents['ego' if aid == 'AV' else aid] = {
                    'name': nm, 'delta': [None if x is None else [round(v, 4) for v in x] for x in d]}
        res = {k: v for k, v in res.items() if k not in ('tracks', 'camera_car_speed')}
        json.dump({'name': name, 'label': label, 'settings': res['settings'], 'outcome': res, 'dt': sc.dt,
                   'step_offset': 1, 'note': 'drivestudio frame f = simulation step f + step_offset',
                   'agents': agents}, open(os.path.join(out_dir, f'future_{name}.json'), 'w'))
        hits = ', '.join(f"{h['who']} {h['impact_speed'] * 3.6:.0f} km/h at {h['t']} s" for h in res['collisions']) or 'no collision'
        index.append({'name': name, 'label': label, 'outcome': hits})
        print(f'{name:17s} {hits}')
    json.dump(index, open(os.path.join(out_dir, 'futures_index.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
