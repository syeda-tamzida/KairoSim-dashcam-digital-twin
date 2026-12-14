"""Writes the chosen futures as per-frame pose corrections for the 3D renderer.

For every road user that the simulation moved (camera car, maroon car, white SUV,
pedestrian), each step gets (dx, dy, dyaw): the planar correction in the road user's
own recorded frame. The renderer applies  T_recorded @ D  to the object, and for the
camera car moves every camera by the same correction.
"""
import json, os, sys
from multi_study import simulate, BASE, NAMES
from multi_baseline import run, sc, SUV, MAR, PED
from pghsim.whatif import to_pose_deltas

FUTURES = [
    ('recorded', 'The real drive', {}),
    ('distracted', 'Camera car driver looks away for 2.6 s', {'cam_distract': 2.6}),
    ('ice_human', 'Icy road, human driver (1.4 s reaction)', {'friction': 0.15}),
    ('ice_cav', 'Icy road, automated camera car that knows the road is icy (0.2 s reaction)',
     {'friction': 0.15, 'cam_reaction': 0.2, 'cam_friction_aware': True}),
    ('ped_late', 'Pedestrian starts walking 2 s later (the SUV yields)', {'ped_delay': 2.0}),
]


def kwargs(f):
    cam = {'reaction_time': f['cam_reaction'], 'friction_aware': bool(f.get('cam_friction_aware', False))}
    if f['cam_distract'] > 0:
        cam['distraction'] = (7.0, 7.0 + f['cam_distract'])
    return dict(cam=cam, suv={'speed_factor': f['suv_speed']}, mar={'stop_shift': f['mar_stop']},
                ped={'start_delay': f['ped_delay'], 'speed_factor': f['ped_speed']}, mu=f['friction'])


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for name, label, change in FUTURES:
        f = {**BASE, **change}
        res = simulate(f)
        agents = {}
        if name != 'recorded':
            out, log, sim = run(**kwargs(f))
            for aid in NAMES:
                d = to_pose_deltas(sc.by_id(aid), out.by_id(aid))
                agents['ego' if aid == 'AV' else aid] = {
                    'name': NAMES[aid],
                    'delta': [None if x is None else [round(v, 4) for v in x] for x in d]}
        doc = {'name': name, 'label': label, 'settings': f, 'outcome': res, 'dt': sc.dt,
               'step_offset': 1, 'note': 'drivestudio frame f = simulation step f + step_offset',
               'agents': agents}
        json.dump(doc, open(os.path.join(out_dir, f'future_{name}.json'), 'w'))
        hits = ', '.join(res['hits']) or 'no collision'
        index.append({'name': name, 'label': label, 'outcome': hits,
                      'impact_speed': res['impact_speed'] if res['collision'] else None,
                      'gap_cam_maroon': res['gap_cam_maroon']})
        print(f'{name:11s} {hits:28s} impact {res["impact_speed"]:.1f} m/s  cam-maroon gap {res["gap_cam_maroon"]} m')
    json.dump(index, open(os.path.join(out_dir, 'futures_index.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'futures')
