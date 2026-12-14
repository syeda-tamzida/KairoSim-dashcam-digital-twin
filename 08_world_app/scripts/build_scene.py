"""Builds scene.json for the 3D page: HD-map lanes, markings, crosswalks, drivable area,
a terrain height grid (Argoverse ground-height raster), and every recorded road user.
Coordinates are metres relative to the camera car's start position (city frame)."""
import glob, json, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '03_pghsim'))
from pghsim import load_av2_log

L = sys.argv[1]; OUT = sys.argv[2]
sc = load_av2_log(L)
d = json.load(open(glob.glob(f'{L}/map/log_map_archive_*.json')[0]))
sim2 = json.load(open(glob.glob(f'{L}/map/*Sim2_city.json')[0]))
H = np.load(glob.glob(f'{L}/map/*ground_height*.npy')[0]).astype(np.float32)
VALID = ~np.isnan(H)
# fill holes with the nearest known height
idx = ndimage.distance_transform_edt(np.isnan(H), return_distances=False, return_indices=True)
H = H[tuple(idx)]
s, t = sim2['s'], np.array(sim2['t'])
def rc(x, y):
    c = np.clip(np.round(s * (np.asarray(x) + t[0])).astype(int), 0, H.shape[1] - 1)
    r = np.clip(np.round(s * (np.asarray(y) + t[1])).astype(int), 0, H.shape[0] - 1)
    return r, c
def z_at(x, y):
    r, c = rc(x, y)
    return H[r, c]
e = sc.ego
x0, y0 = float(e.x[0]), float(e.y[0]); z0 = float(z_at(x0, y0))
P = lambda pts: [[round(p['x'] - x0, 2), round(p['y'] - y0, 2), round(float(z_at(p['x'], p['y'])) - z0, 2)] for p in pts]
lanes = [{'id': int(v['id']), 'left': P(v['left_lane_boundary']), 'right': P(v['right_lane_boundary']),
          'lm': v['left_lane_mark_type'], 'rm': v['right_lane_mark_type'], 'type': v['lane_type'],
          'inter': bool(v['is_intersection'])} for v in d['lane_segments'].values()]
cross = [P(v['edge1']) + P(v['edge2'])[::-1] for v in d['pedestrian_crossings'].values()]
drivable = [P(v['area_boundary']) for v in d['drivable_areas'].values()]
# terrain grid, 2 m cells, covering the map with a margin
allpts = np.array([p[:2] for a in drivable for p in a])
lo = allpts.min(0) - 40; hi = allpts.max(0) + 40
step = 2.0
gx = np.arange(lo[0], hi[0] + step, step); gy = np.arange(lo[1], hi[1] + step, step)
XX, YY = np.meshgrid(gx + x0, gy + y0)
Z = z_at(XX, YY) - z0
r_, c_ = rc(XX, YY); M = VALID[r_, c_]
HEIGHT = {'vehicle': 1.6, 'pedestrian': 1.75, 'cyclist': 1.8, 'device': 1.1, 'static': 1.0}
agents = []
for a in sc.agents:
    tr = []
    for k in range(sc.n_steps):
        if a.valid[k]:
            tr.append([round(a.x[k] - x0, 2), round(a.y[k] - y0, 2), round(float(a.yaw[k]), 3)])
        else:
            tr.append(0)
    h = HEIGHT.get(a.kind, 1.0)
    if a.category in ('BUS', 'BOX_TRUCK', 'TRUCK', 'LARGE_VEHICLE', 'SCHOOL_BUS', 'ARTICULATED_BUS'):
        h = 3.0
    agents.append({'id': 'AV' if a.is_ego else a.id, 'kind': a.kind, 'cat': a.category, 'L': round(a.length, 2),
                   'W': round(a.width, 2), 'H': h, 'parked': bool(a.parked), 'tr': tr})
scene = {'origin': [x0, y0, z0], 'dt': sc.dt, 'steps': sc.n_steps, 'lanes': lanes, 'crosswalks': cross,
         'drivable': drivable, 'terrain': {'x0': float(gx[0]), 'y0': float(gy[0]), 'step': step, 'nx': len(gx), 'ny': len(gy),
                                           'z': [round(float(v), 2) for v in Z.ravel()], 'm': [int(v) for v in M.ravel()]}, 'agents': agents}
json.dump(scene, open(OUT, 'w'), separators=(',', ':'))
print('measured ground share', round(float(M.mean()), 2), 'lanes', len(lanes), 'crosswalks', len(cross), 'agents', len(agents), 'terrain', Z.shape, 'z range', round(float(Z.min()), 1), round(float(Z.max()), 1))
