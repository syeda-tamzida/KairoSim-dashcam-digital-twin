"""Bird's-eye-view renderer (cairo) -> MP4 via ffmpeg."""
from __future__ import annotations

import subprocess

import cairocffi as cairo
import numpy as np

from .geometry import box_corners

BG = (0.106, 0.118, 0.137)
ROAD = (0.227, 0.247, 0.278)
LANE_LINE = (0.42, 0.45, 0.50)
CROSS = (0.90, 0.91, 0.92)
TEXT = (0.93, 0.94, 0.95)
TEXT_DIM = (0.62, 0.65, 0.70)
COL = {
    "ego": (0.22, 0.74, 0.97),
    "sim": (0.96, 0.62, 0.04),
    "vehicle": (0.85, 0.87, 0.90),
    "parked": (0.42, 0.45, 0.50),
    "pedestrian": (0.20, 0.83, 0.60),
    "cyclist": (0.65, 0.55, 0.98),
    "device": (0.50, 0.44, 0.78),
    "static": (0.61, 0.64, 0.69),
    "alert": (0.94, 0.27, 0.27),
}


class BEVRenderer:
    def __init__(self, roadmap, width=1280, height=720, px_per_m=9.0, margin=20.0):
        self.map = roadmap
        self.W, self.H = width, height
        self.s = px_per_m
        x0, y0, x1, y1 = roadmap.bounds
        self.ox, self.oy = x0 - margin, y0 - margin
        sw = int((x1 - x0 + 2 * margin) * px_per_m)
        sh = int((y1 - y0 + 2 * margin) * px_per_m)
        if max(sw, sh) > 9000:
            raise ValueError("map too large for one static layer; lower px_per_m")
        self.static = cairo.ImageSurface(cairo.FORMAT_ARGB32, sw, sh)
        self._draw_static(sh)
        self.sh = sh

    # world -> static-layer pixel (y flipped so north is up)
    def _wp(self, x, y, sh=None):
        sh = sh if sh is not None else self.sh
        return (x - self.ox) * self.s, sh - (y - self.oy) * self.s

    def _poly(self, ctx, pts, sh):
        px = [self._wp(x, y, sh) for x, y in pts]
        ctx.move_to(*px[0])
        for p in px[1:]:
            ctx.line_to(*p)
        ctx.close_path()

    def _draw_static(self, sh):
        ctx = cairo.Context(self.static)
        ctx.set_source_rgb(*BG)
        ctx.paint()
        ctx.set_source_rgb(*ROAD)
        for poly in self.map.drivable_polys:
            for g in getattr(poly, "geoms", [poly]):
                self._poly(ctx, np.array(g.exterior.coords), sh)
                ctx.fill()
        for lane in self.map.lanes.values():   # lane fill covers gaps in drivable area
            g = lane.polygon
            for gg in getattr(g, "geoms", [g]):
                self._poly(ctx, np.array(gg.exterior.coords), sh)
                ctx.fill()
        ctx.set_source_rgba(*CROSS, 0.28)
        for c in self.map.crossings:
            for gg in getattr(c, "geoms", [c]):
                self._poly(ctx, np.array(gg.exterior.coords), sh)
                ctx.fill()
        ctx.set_source_rgb(*LANE_LINE)
        ctx.set_line_width(1.0)
        for lane in self.map.lanes.values():
            for b in (lane.left, lane.right):
                ctx.move_to(*self._wp(*b[0], sh))
                for p in b[1:]:
                    ctx.line_to(*self._wp(*p, sh))
                ctx.stroke()

    # ---------- frames ----------
    def frame(self, sc, k, center, title="", info=(), controlled=(), ghost=None, alerts=(), trail=20):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
        ctx = cairo.Context(surf)
        cx, cy = self._wp(*center)
        ctx.set_source_rgb(*BG)
        ctx.paint()
        ctx.set_source_surface(self.static, self.W / 2 - cx, self.H / 2 - cy)
        ctx.paint()
        off = (self.W / 2 - cx, self.H / 2 - cy)

        def P(x, y):
            px, py = self._wp(x, y)
            return px + off[0], py + off[1]

        # ghost: logged positions of controlled agents (what really happened)
        if ghost is not None:
            ctx.set_dash([5, 4])
            ctx.set_line_width(1.5)
            ctx.set_source_rgba(*COL["sim"], 0.9)
            for aid in controlled:
                g = ghost.by_id(aid)
                if k < len(g.x) and g.valid[k]:
                    c = box_corners(g.x[k], g.y[k], g.yaw[k], g.length, g.width)
                    ctx.move_to(*P(*c[0]))
                    for q in c[1:]:
                        ctx.line_to(*P(*q))
                    ctx.close_path()
                    ctx.stroke()
            ctx.set_dash([])

        for a in sc.agents:
            if not a.valid[k]:
                continue
            if a.id in controlled:
                col = COL["sim"]
            elif a.is_ego:
                col = COL["ego"]
            elif a.kind == "vehicle":
                col = COL["parked"] if a.parked else COL["vehicle"]
            else:
                col = COL[a.kind]
            # trail
            if a.kind != "static" and not a.parked:
                k0 = max(0, k - trail)
                idx = [j for j in range(k0, k + 1) if a.valid[j]]
                if len(idx) > 1:
                    ctx.set_source_rgba(*col, 0.35)
                    ctx.set_line_width(2.0)
                    ctx.move_to(*P(a.x[idx[0]], a.y[idx[0]]))
                    for j in idx[1:]:
                        ctx.line_to(*P(a.x[j], a.y[j]))
                    ctx.stroke()
            if a.kind == "pedestrian":
                ctx.set_source_rgb(*col)
                ctx.arc(*P(a.x[k], a.y[k]), max(3.0, 0.4 * self.s), 0, 2 * np.pi)
                ctx.fill()
                continue
            c = box_corners(a.x[k], a.y[k], a.yaw[k], a.length, a.width)
            ctx.move_to(*P(*c[0]))
            for q in c[1:]:
                ctx.line_to(*P(*q))
            ctx.close_path()
            ctx.set_source_rgb(*col)
            ctx.fill()
            if a.kind != "static":   # heading mark at the front
                f = 0.5 * (c[0] + c[3])
                ctx.set_source_rgb(*BG)
                ctx.set_line_width(2.0)
                ctx.move_to(*P(a.x[k], a.y[k]))
                ctx.line_to(*P(*f))
                ctx.stroke()
            if a.id in alerts:
                ctx.set_source_rgb(*COL["alert"])
                ctx.set_line_width(3.0)
                ctx.move_to(*P(*c[0]))
                for q in c[1:]:
                    ctx.line_to(*P(*q))
                ctx.close_path()
                ctx.stroke()

        # HUD
        ctx.set_source_rgba(*BG, 0.82)
        ctx.rectangle(0, 0, self.W, 44)
        ctx.fill()
        ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(18)
        ctx.set_source_rgb(*TEXT)
        ctx.move_to(16, 28)
        ctx.show_text(title)
        ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(15)
        x = self.W - 16
        for line in reversed(list(info)):
            w = ctx.text_extents(line)[4]
            x -= w
            ctx.set_source_rgb(*TEXT_DIM)
            ctx.move_to(x, 28)
            ctx.show_text(line)
            x -= 24
        # legend
        items = [("ego (camera car)", COL["ego"]), ("logged vehicle", COL["vehicle"]),
                 ("parked", COL["parked"]), ("pedestrian", COL["pedestrian"]),
                 ("cyclist", COL["cyclist"])]
        if controlled:
            items.insert(1, ("simulated driver (dashed = real path)", COL["sim"]))
            if "AV" in controlled:
                items.pop(0)
        ctx.set_font_size(13)
        lx, ly = 16, self.H - 16
        for name, col in items:
            ctx.set_source_rgb(*col)
            ctx.rectangle(lx, ly - 10, 12, 10)
            ctx.fill()
            ctx.set_source_rgb(*TEXT_DIM)
            ctx.move_to(lx + 18, ly)
            ctx.show_text(name)
            lx += 18 + ctx.text_extents(name)[4] + 22
        # scale bar 10 m
        bar = 10 * self.s
        ctx.set_source_rgb(*TEXT_DIM)
        ctx.set_line_width(2)
        ctx.move_to(self.W - 16 - bar, self.H - 18)
        ctx.line_to(self.W - 16, self.H - 18)
        ctx.stroke()
        ctx.move_to(self.W - 16 - bar, self.H - 26)
        ctx.show_text("10 m")
        surf.flush()
        return surf

    def video(self, sc, path, title="", controlled=(), ghost=None, events=None, follow="AV", fps=None,
              step_offset=0):
        fps = fps or round(1.0 / sc.dt)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
               "-s", f"{self.W}x{self.H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        fa = sc.by_id(follow)
        coll_by_step = {}
        if events is not None:
            for st, a, b in events.collisions:
                coll_by_step.setdefault(st - step_offset, set()).update((a, b))
        for k in range(sc.n_steps):
            j = k if fa.valid[k] else int(np.flatnonzero(fa.valid)[0])
            center = (fa.x[j], fa.y[j])
            v = float(np.hypot(fa.vx[j], fa.vy[j]))
            info = [f"t = {k * sc.dt:4.1f} s", f"ego {v * 2.237:4.1f} mph"]
            alerts = coll_by_step.get(k, set())
            surf = self.frame(sc, k, center, title, info, controlled, ghost, alerts)
            proc.stdin.write(bytes(surf.get_data()))
        proc.stdin.close()
        proc.wait()
        return path
