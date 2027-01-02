"""Clean a street scan (.splat) for the world app and write it as the two text parts the page loads.

Removes splats that only show as artefacts away from the driving line: oversized blobs (longest axis > 2.5 m),
fog-like blobs (thinnest axis > 0.35 m), splinters more than 25 m above the road, splats more than 3 m under it,
more than 45 m to the side or beyond the ends of the street, and isolated specks floating above road level
(fewer than 4 neighbours within 1 m). Coordinates are the page's (see export_splat.py).

    python clean_splat.py pittsburgh_street_7cams.splat street7 .   # -> street7_part1.txt, street7_part2.txt
    python clean_splat.py pittsburgh_street.splat street .          # -> street_part1.txt, street_part2.txt
Prints the byte count to put in SCANS in index.html.
"""
import numpy as np, sys, gzip, base64, os
from scipy.spatial import cKDTree
EX=np.array([-0.4282,0.9037]); EY=np.array([-0.9037,-0.4282])
def clean(src, dst):
    b=np.fromfile(src,np.uint8); n=len(b)//32; r=b[:n*32].reshape(n,32)
    P=r[:,:12].copy().view(np.float32).reshape(n,3); S=r[:,12:24].copy().view(np.float32).reshape(n,3); a=r[:,27]
    s=P[:,:2]@EX; lat=P[:,:2]@EY; h=P[:,2]-0.0255*np.clip(s,0,130); mx=S.max(1); mn=S.min(1)
    rules={'oversized (longest axis > 2.5 m)':mx>2.5, 'fog blobs (thinnest axis > 0.35 m)':mn>0.35,
           'above the rooftops (> 25 m up)':h>25, 'under the road (> 3 m down)':h<-3,
           'far to the side (> 45 m)':abs(lat)>45, 'beyond the ends of the street':(s<-40)|(s>190), 'faintest haze (alpha < 12/255)':a<12}
    bad=np.zeros(n,bool)
    for k,m in rules.items(): print(f'   {k:38s} {m.sum():8,d}'); bad|=m
    idx=np.flatnonzero(~bad); tree=cKDTree(P[idx])
    cnt=tree.query_ball_point(P[idx],r=1.0,return_length=True)
    iso=(cnt<4)&(h[idx]>2.0)                      # lonely specks floating above road level
    print(f'   {"isolated floating specks":38s} {iso.sum():8,d}')
    keep=idx[~iso]; r[keep].tofile(dst)
    print(f'   kept {len(keep):,} of {n:,} ({len(keep)/n:.1%})')
    return dst
def pack(splat, prefix, outdir):
    z=gzip.compress(open(splat,'rb').read(),9,mtime=0); h=len(z)//2; tot=0   # no timestamp: the same scan gives the same files
    for i,part in enumerate((z[:h],z[h:]),1):
        t=base64.b64encode(part); open(os.path.join(outdir,f'{prefix}_part{i}.txt'),'wb').write(t); tot+=len(t)
    return tot
if __name__ == '__main__':
    src, prefix, outdir = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '.'
    dst = os.path.join(outdir, prefix + '_clean.splat')
    clean(src, dst)
    print('text bytes for SCANS in index.html:', pack(dst, prefix, outdir))
