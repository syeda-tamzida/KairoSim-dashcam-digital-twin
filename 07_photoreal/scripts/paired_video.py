"""Paired video: the generated camera view beside a top-down (bird's-eye) map of the simulation, in sync.

  python paired_video.py --videos DIR --scene scene.json --presets presets.json --out DIR [--keys a,b]
Frame i of each 93-frame clip = simulation step 52 + i; the map is drawn from the same simulated tracks.
"""
import argparse, json, math, os, subprocess
import numpy as np, cv2, cairocffi as cairo

W_V, H = 1280, 720          # generated video
W_M = 720                   # map panel
SC = 7.5                    # px per metre
STEP0 = 52
FEAT = {"AV": ("our car", (0.23, 0.51, 0.96)), "94dede14": ("maroon car", (0.75, 0.20, 0.31)),
        "d73dc255": ("white SUV", (0.95, 0.95, 0.93)), "dfaf0eb4": ("pedestrian", (1.0, 0.77, 0.24))}
TITLE = {"real": "Real drive", "distracted": "Driver looks away 2.6 s", "ice": "Icy road, human driver",
         "ice_cav": "Icy road, automated car", "rain": "Wet road, looks away 1.8 s", "ped_late": "Pedestrian 2 s late",
         "ped_late_noyield": "Pedestrian late, SUV does not yield", "ped_very_late": "Pedestrian 4 s late",
         "speeding": "Camera car speeding", "suv_fast": "White SUV 50 % faster"}


def offset(pts, d):
    out = []
    for i, p in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]; n = math.hypot(dx, dy) or 1
        out.append((p[0] - dy / n * d, p[1] + dx / n * d))
    return out


class Map:
    def __init__(self, scene, preset):
        self.s, self.p = scene, preset; o = scene["origin"]
        self.tr = {k: [(q[0] - o[0], q[1] - o[1], q[2]) if q[3] else None for q in v] for k, v in preset["tracks"].items()}
        self.ag = {a["id"]: a for a in scene["agents"]}
        av = [q for q in self.tr["AV"] if q]; a, b = av[0], av[-1]
        self.rot = math.pi / 2 - math.atan2(b[1] - a[1], b[0] - a[0])
        self.yel, self.dash, self.sol, seen = [], [], [], set()
        for ln in scene["lanes"]:
            for pts, t in ((ln["left"], ln["lm"]), (ln["right"], ln["rm"])):
                key = tuple((round(p[0], 1), round(p[1], 1)) for p in pts)
                if key in seen:
                    continue
                seen.add(key)
                if "DOUBLE" in t and "YELLOW" in t: self.yel += [offset(pts, 0.15), offset(pts, -0.15)]
                elif "YELLOW" in t: self.yel.append(pts)
                elif "DASH" in t and "WHITE" in t: self.dash.append(pts)
                elif "SOLID_WHITE" in t: self.sol.append(pts)
        self.coll = preset["collisions"]

    def S(self, x, y):
        dx, dy = x - self.c[0], y - self.c[1]; c, s = math.cos(self.rot), math.sin(self.rot)
        return W_M / 2 + (dx * c - dy * s) * SC, H * 0.62 - (dx * s + dy * c) * SC

    def path(self, ctx, pts, close=False):
        for i, p in enumerate(pts):
            x, y = self.S(p[0], p[1]); (ctx.line_to if i else ctx.move_to)(x, y)
        if close: ctx.close_path()

    def box(self, ctx, q, L, Wd, rgb, outline=None, alpha=1.0):
        x, y = self.S(q[0], q[1]); ctx.save(); ctx.translate(x, y); ctx.rotate(-(q[2] + self.rot))
        ctx.rectangle(-L * SC / 2, -Wd * SC / 2, L * SC, Wd * SC); ctx.set_source_rgba(*rgb, alpha); ctx.fill_preserve()
        if outline: ctx.set_source_rgb(*outline); ctx.set_line_width(1.5); ctx.stroke()
        else: ctx.new_path()
        ctx.restore(); return x, y

    def label(self, ctx, x, y, text, rgb, left=False):
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(13)
        w = ctx.text_extents(text)[4] + 14; x0 = x - 12 - w if left else x + 12
        ctx.set_source_rgba(0.04, 0.05, 0.06, 0.85); ctx.rectangle(x0, y - 11, w, 22); ctx.fill()
        ctx.set_source_rgb(*rgb); ctx.move_to(x0 + 7, y + 5); ctx.show_text(text)

    def draw(self, step, key):
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W_M, H); ctx = cairo.Context(surf)
        av = self.tr["AV"][step] or next(q for q in self.tr["AV"] if q); self.c = av
        ctx.set_source_rgb(0.07, 0.08, 0.09); ctx.paint()
        for d in self.s["drivable"]:
            self.path(ctx, d, True); ctx.set_source_rgb(0.165, 0.18, 0.21); ctx.fill_preserve(); ctx.set_source_rgb(0.23, 0.25, 0.28); ctx.set_line_width(1); ctx.stroke()
        for c in self.s["crosswalks"]:
            self.path(ctx, c, True); ctx.set_source_rgba(0.9, 0.9, 0.88, 0.22); ctx.fill()
        ctx.set_line_width(max(1, 0.15 * SC)); ctx.set_source_rgba(0.94, 0.94, 0.92, 0.75)
        for p in self.sol: self.path(ctx, p); ctx.stroke()
        ctx.set_dash([3 * SC, 6 * SC])
        for p in self.dash: self.path(ctx, p); ctx.stroke()
        ctx.set_dash([]); ctx.set_source_rgb(0.91, 0.73, 0.14)
        for p in self.yel: self.path(ctx, p); ctx.stroke()
        # route trail of the camera car
        trail = [q for q in self.tr["AV"][:step + 1] if q]
        ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        for w, a in ((14, 0.12), (8, 0.25), (4, 1.0)):
            self.path(ctx, trail); ctx.set_source_rgba(0.70, 0.42, 1.0, a); ctx.set_line_width(w); ctx.stroke()
        # everyone else, as recorded
        o = self.s["origin"]
        for aid, a in self.ag.items():
            if aid in FEAT or a["kind"] == "device": continue
            q = a["tr"][step] if step < len(a["tr"]) else 0
            if not q: continue
            if a["kind"] in ("pedestrian", "cyclist"):
                x, y = self.S(q[0], q[1]); ctx.arc(x, y, max(2.5, 0.4 * SC), 0, 7); ctx.set_source_rgb(0.55, 0.57, 0.61); ctx.fill()
            else: self.box(ctx, q, a["L"], a["W"], (0.35, 0.38, 0.42))
        # the real drive as a ghost
        for aid in FEAT:
            a, real = self.ag[aid], self.ag[aid]["tr"][step] if step < len(self.ag[aid]["tr"]) else 0
            q = self.tr[aid][step]
            if real and q and math.hypot(real[0] - q[0], real[1] - q[1]) > 0.4:
                ctx.set_dash([3, 3]); self.box(ctx, real, max(a["L"], 0.8), max(a["W"], 0.8), (1, 1, 1), (0.7, 0.7, 0.7), 0.04); ctx.set_dash([])
        for aid, (name, rgb) in FEAT.items():
            q = self.tr[aid][step]; a = self.ag[aid]
            if not q: continue
            if a["kind"] == "pedestrian":
                x, y = self.S(q[0], q[1]); ctx.arc(x, y, max(4, 0.55 * SC), 0, 7); ctx.set_source_rgb(*rgb); ctx.fill_preserve(); ctx.set_source_rgb(0.07, 0.08, 0.09); ctx.set_line_width(2); ctx.stroke()
            else: x, y = self.box(ctx, q, a["L"], a["W"], rgb, (1, 1, 1) if aid == "AV" else None)
            self.label(ctx, x, y, name, (0.5, 0.69, 1.0) if aid == "AV" else (1.0, 0.56, 0.64) if aid == "94dede14" else rgb, left=(aid == "dfaf0eb4"))
        sec = step * self.s["dt"]
        for h in self.coll:
            if sec >= h["t"]:
                x, y = self.S(h["x"] - o[0], h["y"] - o[1]); ctx.set_source_rgb(1.0, 0.30, 0.31); ctx.set_line_width(3); ctx.arc(x, y, 18, 0, 7); ctx.stroke()
        # header and caption
        ctx.set_source_rgb(0.04, 0.05, 0.06); ctx.rectangle(0, 0, W_M, 40); ctx.fill(); ctx.rectangle(0, H - 64, W_M, 64); ctx.fill()
        ctx.select_font_face("JetBrains Mono", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(17)
        ctx.set_source_rgb(1, 1, 1); ctx.move_to(16, 27); ctx.show_text(f"00:{sec:04.1f}")
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(12)
        ctx.set_source_rgb(0.54, 0.57, 0.61); ctx.move_to(100, 26); ctx.show_text("SIMULATION · TOP-DOWN · PITTSBURGH")
        hit = [h for h in self.coll if sec >= h["t"]]
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(16)
        if hit: ctx.set_source_rgb(1.0, 0.30, 0.31); head = f"CRASH AT {hit[0]['t']:.1f} S"; sub = f"{hit[0]['who']}, {hit[0]['impact_speed'] * 3.6:.0f} km/h"
        else: ctx.set_source_rgb(1.0, 0.77, 0.24); head = TITLE[key].upper(); sub = "no collision yet" if self.coll else "no collision"
        ctx.move_to(16, H - 36); ctx.show_text(head)
        ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(13); ctx.set_source_rgb(0.79, 0.81, 0.84); ctx.move_to(16, H - 15); ctx.show_text(sub)
        buf = np.ndarray((H, W_M, 4), np.uint8, surf.get_data()); return buf[:, :, :3].copy()   # BGRx -> BGR


def badge(img, text, x, y, bg, fg):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.rectangle(img, (x, y), (x + w + 16, y + h + 14), bg, -1); cv2.putText(img, text, (x + 8, y + h + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, fg, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--presets", required=True); ap.add_argument("--out", required=True); ap.add_argument("--keys", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    scene = json.load(open(a.scene)); presets = {p["key"]: p for p in json.load(open(a.presets))}
    for k in (a.keys.split(",") if a.keys else TITLE):
        m = Map(scene, presets[k]); cap = cv2.VideoCapture(os.path.join(a.videos, f"{k}.mp4"))
        out = os.path.join(a.out, f"paired_{k}.mp4")
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_V + W_M}x{H}", "-r", "10", "-i", "-",
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        i = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            f = cv2.resize(f, (W_V, H)); badge(f, "Generated video", 12, 12, (26, 22, 20), (255, 255, 255))
            ff.stdin.write(np.hstack([f, m.draw(STEP0 + i, k)]).tobytes()); i += 1
        ff.stdin.close(); ff.wait(); print(k, i, "frames ->", out, flush=True)


if __name__ == "__main__":
    main()
