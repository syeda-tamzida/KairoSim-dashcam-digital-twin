"""Video -> vehicle trajectories.

Works best on fixed, overhead-ish footage (drone, traffic camera, roadside pole)
where the road runs roughly straight through the frame. Two detectors:

  * "motion" (default): OpenCV background subtraction. No model download,
    runs anywhere, needs a still camera.
  * "yolo": Ultralytics YOLO (pip install ultralytics). Needed for moving
    cameras or crowded scenes; downloads weights on first use.

Calibration turns pixels into metres along and across the road:
  * Calibration(m_per_px, road_angle_deg)  for a top-down view, or
  * Calibration.from_points(pixel_pts, metre_pts)  with four points whose road
    coordinates you know (e.g. lane-marking corners), for oblique views.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Calibration:
    m_per_px: float = 0.1
    road_angle_deg: float = 0.0          # direction of travel in the image (0 = left to right)
    origin_px: tuple = (0.0, 0.0)
    H: np.ndarray | None = None          # optional homography image -> road metres

    @staticmethod
    def from_points(pixel_pts, metre_pts) -> "Calibration":
        import cv2
        H, _ = cv2.findHomography(np.float32(pixel_pts), np.float32(metre_pts))
        return Calibration(H=H)

    def to_road(self, px: np.ndarray) -> np.ndarray:
        """[n, 2] pixel points -> [n, 2] (along, across) metres."""
        px = np.asarray(px, float).reshape(-1, 2)
        if self.H is not None:
            p = np.c_[px, np.ones(len(px))] @ self.H.T
            return p[:, :2] / p[:, 2:3]
        a = math.radians(self.road_angle_deg)
        d = (px - np.asarray(self.origin_px)) * self.m_per_px
        along = d[:, 0] * math.cos(a) + d[:, 1] * math.sin(a)
        across = -d[:, 0] * math.sin(a) + d[:, 1] * math.cos(a)
        return np.c_[along, across]


@dataclass
class Track:
    tid: int
    t: list = field(default_factory=list)
    px: list = field(default_factory=list)       # pixel centroids
    size: list = field(default_factory=list)     # (w, h) in pixels

    def arrays(self, cal: Calibration, smooth_s: float = 0.7):
        from scipy.signal import savgol_filter
        t = np.asarray(self.t)
        xy = cal.to_road(np.asarray(self.px))
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
        # resample to a regular grid (fills short detection gaps)
        tg = np.arange(t[0], t[-1] + 1e-9, dt)
        xr, yr = np.interp(tg, t, xy[:, 0]), np.interp(tg, t, xy[:, 1])
        k = max(5, int(round(smooth_s / dt)) | 1)
        if len(tg) > k:
            xs = savgol_filter(xr, k, 2); ys = savgol_filter(yr, k, 2)
            v = savgol_filter(xr, k, 2, deriv=1, delta=dt)
            a = savgol_filter(xr, max(k, int(round(1.0 / dt)) | 1) if len(tg) > int(1.0 / dt) + 1 else k,
                              2, deriv=2, delta=dt)
        else:
            xs, ys = xr, yr
            v = np.gradient(xr, tg) if len(tg) > 1 else np.zeros(len(tg)); a = np.zeros(len(tg))
        t = tg
        length = float(np.median([max(w, h) for w, h in self.size])) * (cal.m_per_px if cal.H is None else 1.0)
        # detections are blob centres; downstream code uses the front bumper
        xs = xs + np.sign(np.median(v) if len(v) else 1.0) * length / 2
        return {"id": self.tid, "t": t, "x": xs, "y": ys, "v": v, "a": a, "length_m": length}


class _Tracker:
    """Hungarian assignment in road coordinates with a tight lateral gate.

    Vehicles keep their lane far more often than they jump across it, so the gate
    across the road is small and does not grow while a track is missing; along the
    road it grows with the number of missed frames. This stops identities jumping to a
    car in the next lane when two vehicles merge into one blob (e.g. in a crash).
    """

    def __init__(self, cal, gate_along_m=4.0, gate_across_m=1.2, max_missed=8):
        self.cal = cal
        self.ga, self.gc, self.max_missed = gate_along_m, gate_across_m, max_missed
        self.active, self.done, self.next_id = {}, [], 0

    def _pred(self, tr, t):
        p = np.asarray(tr.road[-1], float)
        if len(tr.road) >= 2:
            dtp = max(tr.t[-1] - tr.t[-2], 1e-6)
            p = p + (np.asarray(tr.road[-1]) - np.asarray(tr.road[-2])) / dtp * (t - tr.t[-1])
        return p

    def update(self, t, dets):
        from scipy.optimize import linear_sum_assignment
        road = self.cal.to_road(np.array([d[0] for d in dets])) if dets else np.zeros((0, 2))
        tids = list(self.active)
        matched_det = set()
        if tids and len(dets):
            C = np.full((len(tids), len(dets)), 1e6)
            for r, tid in enumerate(tids):
                tr, missed = self.active[tid]
                pr = self._pred(tr, t)
                d = road - pr
                ok = (np.abs(d[:, 0]) < self.ga * (1 + 0.5 * missed)) & (np.abs(d[:, 1]) < self.gc)
                C[r, ok] = d[ok, 0] ** 2 + (4 * d[ok, 1]) ** 2
            rows, cols = linear_sum_assignment(C)
            for r, c in zip(rows, cols):
                if C[r, c] < 1e6:
                    tr, _ = self.active[tids[r]]
                    tr.t.append(t); tr.px.append(dets[c][0]); tr.size.append(dets[c][1]); tr.road.append(road[c])
                    self.active[tids[r]] = (tr, 0); matched_det.add(c)
        for tid, (tr, missed) in list(self.active.items()):
            if tr.t[-1] != t:
                if missed + 1 > self.max_missed:
                    self.done.append(tr); del self.active[tid]
                else:
                    self.active[tid] = (tr, missed + 1)
        for j in range(len(dets)):
            if j not in matched_det:
                c, sz = dets[j]
                tr = Track(self.next_id, [t], [c], [sz]); tr.road = [road[j]]; self.next_id += 1
                self.active[tr.tid] = (tr, 0)

    def finish(self):
        return self.done + [tr for tr, _ in self.active.values()]


def _detect_motion(frame, sub, min_area, border=3):
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    m = sub.apply(g)
    m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
    W = m.shape[1]
    # blobs cut by the frame edge give biased centres: skip them
    return [((float(cents[i][0]), float(cents[i][1])), (int(stats[i][2]), int(stats[i][3])))
            for i in range(1, n) if stats[i][4] >= min_area
            and stats[i][0] > border and stats[i][0] + stats[i][2] < W - border]


def extract_tracks(video_path: str, cal: Calibration, detector: str = "motion",
                   min_area_px: int = 40, min_track_s: float = 1.5,
                   warmup_frames: int = 30, yolo_model: str = "yolov8n.pt") -> list[dict]:
    """Read a video and return smoothed trajectories in road metres.

    Each trajectory: {"id", "t" [s], "x" along road [m], "y" across [m], "v" [m/s], "length_m"}.
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker = _Tracker(cal)
    if detector == "yolo":
        from ultralytics import YOLO
        model = YOLO(yolo_model)
        vehicle_classes = {2, 3, 5, 7}          # COCO: car, motorcycle, bus, truck
    else:
        sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = k / fps
        if detector == "yolo":
            r = model(frame, verbose=False)[0]
            W = frame.shape[1]
            dets = [(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), (b[2] - b[0], b[3] - b[1]))
                    for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())
                    if int(c) in vehicle_classes and b[0] > 3 and b[2] < W - 3]
        else:
            dets = _detect_motion(frame, sub, min_area_px)
        if k >= warmup_frames or detector == "yolo":
            tracker.update(t, dets)
        k += 1
    cap.release()
    out = [tr.arrays(cal) for tr in tracker.finish()]
    return [o for o in out if o["t"][-1] - o["t"][0] >= min_track_s]


# ---------------------------------------------------------------------------
def render_topdown_video(path, xs, ys, lengths, fps=20, m_per_px=0.25, road_len=220.0,
                         lane_w=3.6, lanes=2, crash_mask=None):
    """Write a simple overhead video from known trajectories (for testing the pipeline).

    xs, ys: [T, n] positions in metres (nan = not in view); lengths: [n] metres.
    """
    import cv2
    W = int(road_len / m_per_px); Hh = int((lanes * lane_w + 8) / m_per_px)
    y0 = 4 / m_per_px
    bg = np.full((Hh, W, 3), (70, 110, 60), np.uint8)
    cv2.rectangle(bg, (0, int(y0)), (W, int(y0 + lanes * lane_w / m_per_px)), (60, 60, 60), -1)
    for l in range(1, lanes):
        yy = int(y0 + l * lane_w / m_per_px)
        for x in range(0, W, 24):
            cv2.line(bg, (x, yy), (x + 12, yy), (230, 230, 230), 1)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Hh))
    for k in range(len(xs)):
        f = bg.copy()
        for j in range(xs.shape[1]):
            if not np.isfinite(xs[k, j]):
                continue
            cx, cy = xs[k, j] / m_per_px, y0 + ys[k, j] / m_per_px
            L, Wd = lengths[j] / m_per_px, 1.8 / m_per_px
            col = (60, 60, 230) if crash_mask is not None and crash_mask[k, j] else (235, 235, 235)
            cv2.rectangle(f, (int(cx - L), int(cy - Wd / 2)), (int(cx), int(cy + Wd / 2)), col, -1)
        vw.write(f)
    vw.release()
    return Calibration(m_per_px=m_per_px, origin_px=(0.0, y0))
