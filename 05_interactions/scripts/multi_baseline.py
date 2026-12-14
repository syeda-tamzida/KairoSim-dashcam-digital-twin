"""Baseline check: four road users react to each other; with default settings the scene
must play back like the recording."""
import os, sys, numpy as np, time
from pghsim import load_av2_log, RoadMap, Simulator
from pghsim.reactive import CarFollower, TrackDriver, Walker, DriverParams
from pghsim.whatif import min_gap
L = os.environ.get('PGH_LOG', 'av2/02678d04-cc9f-3148-9f95-1ba66347dff9')   # Argoverse 2 log folder (map/, annotations.feather, ...)
sc=load_av2_log(L); rm=RoadMap.from_av2_json(L+'/map')
def find(p): return next(a.id for a in sc.agents if a.id.startswith(p))
SUV,MAR,PED=find('d73dc255'),find('94dede14'),find('dfaf0eb4')

CAM_FIT = dict(T=0.5, b=1.5, s0=4.0, reaction_time=1.4, a=1.5, v0=11.0)

def build(cam=None, suv=None, mar=None, ped=None, mu=0.9):
    """Policies for the four road users. Each dict overrides that user's defaults."""
    cam, suv, mar, ped = cam or {}, suv or {}, mar or {}, ped or {}
    pc = DriverParams(**{**CAM_FIT, 'friction': mu, **{k: v for k, v in cam.items() if k in DriverParams.__dataclass_fields__}})
    ps = DriverParams(**{'reaction_time': 1.0, 'friction': mu, 'anticipation': False, **{k: v for k, v in suv.items() if k in DriverParams.__dataclass_fields__}})
    pm = DriverParams(**{'reaction_time': 1.0, 'friction': mu, 'anticipation': False, **{k: v for k, v in mar.items() if k in DriverParams.__dataclass_fields__}})
    return {
        'AV': CarFollower(sc.ego, 0, sc.dt, pc),
        MAR: TrackDriver(sc.by_id(MAR), 0, sc.dt, pm, stop_shift=mar.get('stop_shift', 0.0)),
        SUV: TrackDriver(sc.by_id(SUV), 0, sc.dt, ps, speed_factor=suv.get('speed_factor', 1.0)),
        PED: Walker(sc.by_id(PED), 0, sc.dt, start_delay=ped.get('start_delay', 0.0),
                    speed_factor=ped.get('speed_factor', 1.0)),
    }

def run(**kw):
    pols = build(**kw)
    sim = Simulator(sc, rm, pols, check_lanes=False, only_controlled_pairs=True)
    out, log = sim.run()
    return out, log, sim

if __name__ == '__main__':
    t = time.time()
    out, log, sim = run()
    print('run %.2fs' % (time.time() - t))
    for aid, name in (('AV', 'camera car'), (MAR, 'maroon car'), (SUV, 'white SUV'), (PED, 'pedestrian')):
        r, o = sc.by_id(aid), out.by_id(aid)
        m = r.valid & o.valid
        e = np.hypot(r.x[m] - o.x[m], r.y[m] - o.y[m])
        print(f'{name:11s} steps {m.sum():3d}  mean err {e.mean():.2f} m  max {e.max():.2f} m  final {e[-1]:.2f} m')
    print('collisions', log.collisions[:5])
    print('summary', {k: v for k, v in log.summary(sc.dt).items() if k != 'recorded_contact_pairs'})
