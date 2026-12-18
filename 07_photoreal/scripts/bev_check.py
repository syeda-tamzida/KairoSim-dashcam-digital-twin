"""Top-down (bird's-eye) check of generated driving video.

For every frame of a clip, a detector finds road users; the foot of each box is lifted onto the
ground with the camera's calibration and the HD-map ground height, giving a position in metres.
That position is compared with where the simulation put the road users at the same moment.
Run on the generated (Cosmos) clip and on the 3D-twin render of the same future, so the twin
measures the lifting method's own error and the difference is the video model's drift.

  python bev_check.py --videos DIR --renders DIR --log LOGDIR --scene scene.json --presets presets.json --out OUT
"""
import argparse, json, os, sys
import numpy as np, cv2

CROP_Y, RENDER_W, OUT_W, OUT_H = 310, 774, 1280, 720
S_CROP = OUT_W / RENDER_W            # render pixel -> clip pixel
FIRST_FRAME, N_FRAMES = 51, 93       # clip frame i = drivestudio frame 51 + i = simulation step 52 + i
STEP_OFFSET = 1
MAX_RANGE = 40.0                     # m: lifting further away is not trusted
GROUNDED = 2.0                       # m: detection counts as grounded within this distance of a road user's footprint
PHANTOM = 4.0                        # m: farther than this from every road user of its class = invented
KEY = {"AV": "camera car", "94dede14": "maroon car", "d73dc255": "white SUV", "dfaf0eb4": "pedestrian"}
COCO = {2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle", 0: "person", 1: "bicycle"}
KIND = {"vehicle": "vehicle", "pedestrian": "person", "cyclist": "bicycle"}


def load_log(log):
    K = np.loadtxt(os.path.join(log, "intrinsics", "0.txt"))
    fx, fy, cx, cy = K[0] / 2, K[1] / 2, K[2] / 2, K[3] / 2          # model renders at half resolution
    cam2ego = np.loadtxt(os.path.join(log, "extrinsics", "0.txt"))
    ego = {f: np.loadtxt(os.path.join(log, "ego_pose", f"{f:03d}.txt")) for f in range(FIRST_FRAME, FIRST_FRAME + N_FRAMES)}
    mdir = os.path.join(log, "map")
    gh = np.load(os.path.join(mdir, [f for f in os.listdir(mdir) if f.endswith(".npy")][0]))
    sim2 = json.load(open(os.path.join(mdir, [f for f in os.listdir(mdir) if f.endswith("Sim2_city.json")][0])))
    return (fx, fy, cx, cy), cam2ego, ego, gh, sim2


def ground_z(gh, sim2, x, y, fallback):
    s, t = sim2["s"], sim2["t"]
    c, r = int(round(s * (x + t[0]))), int(round(s * (y + t[1])))
    if 0 <= r < gh.shape[0] and 0 <= c < gh.shape[1] and np.isfinite(gh[r, c]):
        return float(gh[r, c])
    return fallback


def sim_ego_pose(E, xy_yaw):
    """Recorded ego pose E (4x4, city), moved to the simulated x, y, yaw (keeps recorded height, pitch, roll)."""
    yaw_rec = np.arctan2(E[1, 0], E[0, 0]); d = xy_yaw[2] - yaw_rec
    Rz = np.array([[np.cos(d), -np.sin(d), 0], [np.sin(d), np.cos(d), 0], [0, 0, 1]])
    P = E.copy(); P[:3, :3] = Rz @ E[:3, :3]; P[0, 3], P[1, 3] = xy_yaw[0], xy_yaw[1]
    return P


def lift(u, v, cam, intr, gh, sim2):
    """Clip pixel (foot of a box) -> ground point (x, y) in city metres, or None."""
    fx, fy, cx, cy = intr
    ur, vr = u / S_CROP, v / S_CROP + CROP_Y
    d = cam[:3, :3] @ np.array([(ur - cx) / fx, (vr - cy) / fy, 1.0]); o = cam[:3, 3]
    if d[2] >= -1e-3:
        return None
    z = ground_z(gh, sim2, o[0], o[1], o[2] - 1.4)
    for _ in range(4):
        t = (z - o[2]) / d[2]
        if t <= 0:
            return None
        p = o + t * d; z = ground_z(gh, sim2, p[0], p[1], z)
    t = (z - o[2]) / d[2]; p = o + t * d
    return p[:2], float(np.hypot(*(p[:2] - o[:2])))


def in_view(a, cam, intr, gh, sim2):
    """True if the road user's ground point projects inside the clip."""
    fx, fy, cx, cy = intr
    z = ground_z(gh, sim2, a[0], a[1], cam[2, 3] - 1.4)
    pc = np.linalg.inv(cam) @ np.array([a[0], a[1], z + 0.5, 1.0])
    if pc[2] < 1.0:
        return False
    u = (fx * pc[0] / pc[2] + cx) * S_CROP; v = (fy * pc[1] / pc[2] + cy - CROP_Y) * S_CROP
    return 0 <= u < OUT_W and 0 <= v < OUT_H


def footprint_dist(p, a):
    """Distance from point p to the box footprint of agent a = (x, y, yaw, L, W); 0 inside."""
    c, s = np.cos(a[2]), np.sin(a[2]); dx, dy = p[0] - a[0], p[1] - a[1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ex, ey = max(abs(lx) - a[3] / 2, 0), max(abs(ly) - a[4] / 2, 0)
    return float(np.hypot(ex, ey))


def agents_at(step, scene, tracks):
    o = scene["origin"]; out = []
    for a in scene["agents"]:
        kind = KIND.get(a["kind"])
        if not kind or a["id"] == "AV":
            continue
        if a["id"] in tracks:
            q = tracks[a["id"]][step]
            if not q[3]:
                continue
            x, y, h = q[0], q[1], q[2]
        else:
            q = a["tr"][step] if step < len(a["tr"]) else 0
            if not q:
                continue
            x, y, h = q[0] + o[0], q[1] + o[1], q[2]
        out.append((a["id"], kind, (x, y, h, max(a["L"], 0.5), max(a["W"], 0.5))))
    return out


def read_frames(path, n=N_FRAMES, crop_full=False):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    if crop_full:   # full 3D-twin render -> the same 16:9 crop the video model was given
        h = int(round(RENDER_W * OUT_H / OUT_W))
        fr = [cv2.resize(f[CROP_Y:CROP_Y + h, :RENDER_W], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC) for f in fr[FIRST_FRAME:FIRST_FRAME + n]]
    return fr[:n]


def detect(model, frames):
    dets = []
    for i in range(0, len(frames), 8):
        for r in model.predict(frames[i:i + 8], conf=0.35, verbose=False, imgsz=1280):
            b = r.boxes; dets.append([(COCO[int(c)], float(x0), float(y0), float(x1), float(y1)) for (x0, y0, x1, y1), c in zip(b.xyxy.tolist(), b.cls.tolist()) if int(c) in COCO])
    return dets


def evaluate(dets, tracks, scene, intr, cam2ego, ego, gh, sim2):
    rows, key_err = [], {k: [] for k in KEY if k != "AV"}
    for i, fd in enumerate(dets):
        f = FIRST_FRAME + i; step = f + STEP_OFFSET
        av = tracks["AV"][step]; cam = sim_ego_pose(ego[f], av) @ cam2ego
        ag = agents_at(step, scene, tracks); lifted = []
        for cls, x0, y0, x1, y1 in fd:
            if y1 >= OUT_H - 4:            # box cut by the bottom edge: its foot is not visible
                continue
            L = lift((x0 + x1) / 2, y1, cam, intr, gh, sim2)
            if L is None or L[1] > MAX_RANGE:
                continue
            p, rng = L; cands = [(footprint_dist(p, a), aid) for aid, k, a in ag if k == cls]
            d, aid = min(cands) if cands else (99.0, None)
            rows.append({"frame": i, "class": cls, "range_m": round(rng, 2), "dist_m": round(d, 3), "agent": aid})
            lifted.append((cls, p))
        for aid in key_err:   # the reacting road users: how far the nearest detection of their class is from them
            a = next((a for k, kd, a in ag if k == aid), None)
            if a is None:
                continue
            rng = float(np.hypot(a[0] - cam[0, 3], a[1] - cam[1, 3]))
            if rng > MAX_RANGE or not in_view(a, cam, intr, gh, sim2):
                continue
            want = "person" if aid == "dfaf0eb4" else "vehicle"
            ds = [footprint_dist(p, a) for c, p in lifted if c == want]
            key_err[aid].append(min(ds) if ds else None)
    return rows, key_err


def summarise(rows, key_err):
    d = np.array([r["dist_m"] for r in rows]) if rows else np.zeros(0)
    out = {"detections": int(len(d)),
           "median_dist_m": round(float(np.median(d)), 2) if len(d) else None,
           "grounded_share": round(float(np.mean(d <= GROUNDED)), 3) if len(d) else None,
           "phantom": int(np.sum(d > PHANTOM))}
    for aid, e in key_err.items():
        seen = [x for x in e if x is not None]
        out[KEY[aid]] = {"frames_in_range": len(e), "found_share": round(len(seen) / len(e), 3) if e else None,
                         "mean_dist_m": round(float(np.mean(seen)), 2) if seen else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--renders", required=True)
    ap.add_argument("--log", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--presets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO("yolov8s.pt")
    intr, cam2ego, ego, gh, sim2 = load_log(a.log)
    scene = json.load(open(a.scene)); presets = {p["key"]: p for p in json.load(open(a.presets))}
    keys = a.keys.split(",") if a.keys else list(presets)
    summary = {}
    for k in keys:
        tracks = presets[k]["tracks"]; res = {}
        srcs = {"generated": (os.path.join(a.videos, f"{k}.mp4"), False), "twin": (os.path.join(a.renders, f"omnire_{k}.mp4"), True)}
        if k == "real":
            srcs["real_camera"] = (os.path.join(a.renders, "cosmos", "real_crop.mp4"), False)
        for name, (path, full) in srcs.items():
            cache = os.path.join(a.out, f"det_{k}_{name}.json")
            if os.path.exists(cache):
                dets = json.load(open(cache))
            else:
                dets = detect(model, read_frames(path, crop_full=full)); json.dump(dets, open(cache, "w"))
            rows, ke = evaluate(dets, tracks, scene, intr, cam2ego, ego, gh, sim2)
            res[name] = summarise(rows, ke)
            json.dump(rows, open(os.path.join(a.out, f"rows_{k}_{name}.json"), "w"))
        summary[k] = res; print(k, json.dumps(res), flush=True)
        json.dump(summary, open(os.path.join(a.out, "bev_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
