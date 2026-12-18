"""Walking speeds of the pedestrians in the recorded log (data check for the pedestrian-speed belief).
Boxes in annotations.feather are in the moving car's frame; they are moved to city coordinates with the
car's pose, and speed is taken over 1 s windows. Tracks with fewer than 10 moving windows (> 0.3 m/s) are
standing still and get None."""
import os, json, numpy as np, pandas as pd
from scipy.spatial.transform import Rotation
L = os.environ.get('PGH_LOG', 'av2/02678d04-cc9f-3148-9f95-1ba66347dff9')
a = pd.read_feather(os.path.join(L, 'annotations.feather'))
pose = pd.read_feather(os.path.join(L, 'city_SE3_egovehicle.feather')).set_index('timestamp_ns')
out = []
for tid, g in a[a.category == 'PEDESTRIAN'].sort_values(['track_uuid', 'timestamp_ns']).groupby('track_uuid'):
    pts = []
    for _, r in g.iterrows():
        q = pose.loc[r.timestamp_ns]
        c = Rotation.from_quat([q.qx, q.qy, q.qz, q.qw]).as_matrix() @ [r.tx_m, r.ty_m, r.tz_m] + [q.tx_m, q.ty_m, q.tz_m]
        pts.append((r.timestamp_ns / 1e9, c[0], c[1]))
    p = np.array(pts); k = 10
    if len(p) <= k: continue
    v = np.hypot(p[k:, 1] - p[:-k, 1], p[k:, 2] - p[:-k, 2]) / (p[k:, 0] - p[:-k, 0]); m = v[v > 0.3]
    out.append((tid[:8], len(p), round(float(np.median(m)), 3) if len(m) >= 10 else None, round(float(np.mean(v > 0.3)), 2)))
for o in out: print(o)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ped_speeds.json'), 'w'))
