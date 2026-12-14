"""Road map: loads an Argoverse 2 vector map (log_map_archive_*.json).

Gives lanes (with centre lines, neighbours and successors), the drivable area
and pedestrian crossings, all in the city frame in metres.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .geometry import Polyline, resample_by_fraction, wrap


def _xy(points):
    return np.array([[p["x"], p["y"]] for p in points], float)


@dataclass
class Lane:
    id: int
    left: np.ndarray
    right: np.ndarray
    center: Polyline
    successors: list = field(default_factory=list)
    predecessors: list = field(default_factory=list)
    left_neighbor: int | None = None
    right_neighbor: int | None = None
    is_intersection: bool = False
    lane_type: str = "VEHICLE"
    polygon: Polygon | None = None

    @property
    def width(self) -> float:
        n = min(len(self.left), len(self.right), 10)
        l = resample_by_fraction(self.left, n)
        r = resample_by_fraction(self.right, n)
        return float(np.mean(np.linalg.norm(l - r, axis=1)))


class RoadMap:
    def __init__(self, lanes: dict, drivable: list, crossings: list, source: str = ""):
        self.lanes: dict[int, Lane] = lanes
        self.drivable_polys = drivable
        self.drivable = unary_union(drivable) if drivable else None
        self.crossings = crossings  # list of shapely Polygons
        self.source = source
        self._ids = list(lanes.keys())
        self._tree = STRtree([lanes[i].polygon for i in self._ids])

    # ---------- loading ----------
    @classmethod
    def from_av2_json(cls, path: str) -> "RoadMap":
        if os.path.isdir(path):
            hits = glob.glob(os.path.join(path, "log_map_archive_*.json"))
            if not hits:
                raise FileNotFoundError(f"no log_map_archive_*.json in {path}")
            path = hits[0]
        with open(path) as f:
            data = json.load(f)
        lanes = {}
        for key, ls in data["lane_segments"].items():
            left = _xy(ls["left_lane_boundary"])
            right = _xy(ls["right_lane_boundary"])
            n = max(len(left), len(right), 10)
            ctr = 0.5 * (resample_by_fraction(left, n) + resample_by_fraction(right, n))
            poly = Polygon(np.vstack([left, right[::-1]]))
            if not poly.is_valid:
                poly = poly.buffer(0)
            lanes[int(ls["id"])] = Lane(
                id=int(ls["id"]), left=left, right=right, center=Polyline(ctr),
                successors=[int(s) for s in ls.get("successors", [])],
                predecessors=[int(s) for s in ls.get("predecessors", [])],
                left_neighbor=ls.get("left_neighbor_id"),
                right_neighbor=ls.get("right_neighbor_id"),
                is_intersection=bool(ls.get("is_intersection", False)),
                lane_type=ls.get("lane_type", "VEHICLE"),
                polygon=poly,
            )
        drivable = []
        for da in data.get("drivable_areas", {}).values():
            p = Polygon(_xy(da["area_boundary"]))
            drivable.append(p if p.is_valid else p.buffer(0))
        crossings = []
        for pc in data.get("pedestrian_crossings", {}).values():
            e1, e2 = _xy(pc["edge1"]), _xy(pc["edge2"])
            p = Polygon(np.vstack([e1, e2[::-1]]))
            crossings.append(p if p.is_valid else p.buffer(0))
        return cls(lanes, drivable, crossings, source=path)

    # ---------- queries ----------
    @property
    def bounds(self):
        geoms = [l.polygon for l in self.lanes.values()] + list(self.drivable_polys)
        b = np.array([g.bounds for g in geoms])
        return float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())

    def on_road(self, x: float, y: float) -> bool:
        return self.drivable is not None and self.drivable.covers(Point(x, y))

    def lanes_containing(self, x: float, y: float) -> list[int]:
        pt = Point(x, y)
        idx = self._tree.query(pt)
        return [self._ids[i] for i in idx if self.lanes[self._ids[i]].polygon.covers(pt)]

    def best_lane(self, x: float, y: float, yaw: float | None = None, max_dist: float = 5.0,
                  vehicle_only: bool = True):
        """Lane that best matches a pose. Returns (lane_id, s, lateral, heading_error) or None."""
        pt = Point(x, y)
        idx = self._tree.query(pt.buffer(max_dist))
        best, best_cost = None, np.inf
        for i in idx:
            lane = self.lanes[self._ids[i]]
            if vehicle_only and lane.lane_type not in ("VEHICLE", "BUS"):
                continue
            s, lat, hd = lane.center.project(x, y)
            herr = 0.0 if yaw is None else abs(float(wrap(yaw - hd)))
            if herr > np.pi / 2:
                continue  # wrong direction of travel
            cost = abs(lat) + 3.0 * herr
            if cost < best_cost:
                best, best_cost = (lane.id, s, lat, herr), cost
        return best

    def lane_conforming(self, x: float, y: float, yaw: float, max_heading_err=np.radians(45)) -> bool:
        """True if the pose is inside a lane polygon and roughly aligned with it."""
        for lid in self.lanes_containing(x, y):
            _, _, hd = self.lanes[lid].center.project(x, y)
            if abs(float(wrap(yaw - hd))) <= max_heading_err:
                return True
        return False

    def route_from(self, lane_id: int, s0: float, length: float = 200.0, rng=None,
                   choose="straight") -> Polyline:
        """Centre-line path starting at (lane_id, s0), following successors."""
        pieces = []
        lane = self.lanes[lane_id]
        c = lane.center
        i0 = int(np.searchsorted(c.cum, s0))
        start = np.array(c.point_at(s0)[:2])
        pieces.append(np.vstack([start, c.pts[i0:]]))
        total = c.length - s0
        visited = {lane_id}
        while total < length:
            succ = [s for s in lane.successors if s in self.lanes and s not in visited]
            if not succ:
                break
            if choose == "random" and rng is not None:
                nxt = int(rng.choice(succ))
            else:  # the successor that turns least
                _, _, h_end = lane.center.point_at(lane.center.length)
                nxt = min(succ, key=lambda k: abs(float(wrap(
                    self.lanes[k].center.point_at(self.lanes[k].center.length)[2] - h_end))))
            lane = self.lanes[nxt]
            visited.add(nxt)
            pieces.append(lane.center.pts[1:])
            total += lane.center.length
        return Polyline(np.vstack(pieces))
