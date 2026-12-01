#!/usr/bin/env python
"""Shortlist candidate real sites: mapped gantries near major roads inside a 3DEP EPT (Stage 1, FR-PL-1).

Queries Overpass for `man_made=gantry` and `highway=toll_gantry` (nodes and
ways) and motorway/trunk ways in a lon/lat bbox, keeps candidates inside the
EPT bounds (EPSG:3857 box), and prints a ranked shortlist with a suggested
square AOI per candidate. Ranking: inside the EPT, then within `--near` m of
a motorway/trunk, then two or more gantry/toll features in the AOI, then
more features, then closer to the road, then id. A candidate whose position
falls in a higher-ranked candidate's AOI is folded into it.

    python scripts/find_sites.py --bbox -71.6 42.2 -70.9 42.6 --top 10 --json shortlist.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import requests
from pyproj import Transformer

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "signer-find-sites/0.1 (research; Overpass etiquette)"}
EPT_URL = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/MA_CentralEastern_1_2021/ept.json"
DEFAULT_BBOX = (-71.6, 42.2, -70.9, 42.6)  # eastern Massachusetts: I-90, I-93, I-95 corridors
MAJOR = ("motorway", "motorway_link", "trunk", "trunk_link")
GANTRY_TAGS = (("man_made", "gantry", "gantry"), ("highway", "toll_gantry", "toll_gantry"))
AOI_SIZE = 300.0
NEAR_ROAD = 60.0


@dataclass
class Candidate:
    id: str
    kind: str
    lon: float
    lat: float
    road_ref: str = ""
    road_name: str = ""
    road_dist: float = math.inf
    in_ept: bool = False
    features: int = 1
    aoi_lonlat: list[float] = field(default_factory=list)
    merged: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- pure parts


def overpass_query(bbox, timeout: int = 180) -> str:
    w, s, e, n = (float(v) for v in bbox)
    b = f"({s:.7f},{w:.7f},{n:.7f},{e:.7f})"
    lines = [f"[out:json][timeout:{timeout}];", "("]
    for key, value, _ in GANTRY_TAGS:
        lines.append(f'  node["{key}"="{value}"]{b};')
        lines.append(f'  way["{key}"="{value}"]{b};')
    lines.append(f'  way["highway"~"^({"|".join(MAJOR)})$"]{b};')
    lines += [");", "out body;", ">;", "out skel qt;"]
    return "\n".join(lines)


def _local(lon0: float, lat0: float):
    proj = f"+proj=tmerc +lat_0={lat0!r} +lon_0={lon0!r} +k=1 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs"
    return (Transformer.from_crs("EPSG:4326", proj, always_xy=True),
            Transformer.from_crs(proj, "EPSG:4326", always_xy=True))


def suggest_aoi(lon: float, lat: float, size: float = AOI_SIZE) -> list[float]:
    """A size x size m square centred on (lon, lat), as [W, S, E, N] rounded to 1e-6 deg."""
    _, inv = _local(lon, lat)
    h = size / 2.0
    xs = np.array([-h, h, h, -h])
    ys = np.array([-h, -h, h, h])
    lo, la = inv.transform(xs, ys)
    return [round(float(np.min(lo)), 6), round(float(np.min(la)), 6),
            round(float(np.max(lo)), 6), round(float(np.max(la)), 6)]


def in_bbox(lon: float, lat: float, aoi) -> bool:
    return aoi[0] <= lon <= aoi[2] and aoi[1] <= lat <= aoi[3]


def ept_bounds_lonlat(ept: dict) -> tuple[float, float, float, float]:
    """EPT bounds (EPSG:3857) as a lon/lat box; boundsConforming when present."""
    b = ept.get("boundsConforming") or ept["bounds"]
    inv = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    lon, lat = inv.transform([b[0], b[3], b[3], b[0]], [b[1], b[1], b[4], b[4]])
    return float(min(lon)), float(min(lat)), float(max(lon)), float(max(lat))


def candidates_from_osm(osm: dict) -> tuple[list[Candidate], list[dict]]:
    """Gantry/toll candidates (ways as node centroids) and major-road polylines."""
    els = osm.get("elements", [])
    nodes = {e["id"]: (float(e["lon"]), float(e["lat"])) for e in els if e.get("type") == "node" and "lon" in e}
    cands: list[Candidate] = []
    roads: list[dict] = []
    for e in sorted(els, key=lambda e: (e.get("type", ""), e.get("id", 0))):
        tags = e.get("tags") or {}
        kind = next((k for key, value, k in GANTRY_TAGS if tags.get(key) == value), None)
        if e.get("type") == "node" and kind and e["id"] in nodes:
            lon, lat = nodes[e["id"]]
            cands.append(Candidate(f"osm:node/{e['id']}", kind, lon, lat))
        elif e.get("type") == "way":
            pts = [nodes[n] for n in e.get("nodes", []) if n in nodes]
            if kind and pts:
                uniq = list(dict.fromkeys(pts))
                cands.append(Candidate(f"osm:way/{e['id']}", kind, float(np.mean([p[0] for p in uniq])),
                                       float(np.mean([p[1] for p in uniq]))))
            if tags.get("highway") in MAJOR and len(pts) >= 2:
                roads.append({"id": e["id"], "ref": tags.get("ref", ""), "name": tags.get("name", ""), "coords": pts})
    return cands, roads


def _seg_dist(px: float, py: float, xy: np.ndarray) -> float:
    a, b = xy[:-1], xy[1:]
    d = b - a
    L2 = (d * d).sum(1)
    t = np.clip(((px - a[:, 0]) * d[:, 0] + (py - a[:, 1]) * d[:, 1]) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
    qx, qy = a[:, 0] + t * d[:, 0], a[:, 1] + t * d[:, 1]
    return float(np.min(np.hypot(px - qx, py - qy)))


def nearest_road(c: Candidate, roads: list[dict]) -> tuple[dict | None, float]:
    fwd, _ = _local(c.lon, c.lat)
    best, best_d = None, math.inf
    for r in roads:
        lon, lat = np.array(r["coords"]).T
        if not (lon.min() - 0.01 <= c.lon <= lon.max() + 0.01 and lat.min() - 0.01 <= c.lat <= lat.max() + 0.01):
            continue
        x, y = fwd.transform(lon, lat)
        d = _seg_dist(0.0, 0.0, np.column_stack([x, y]))
        if d < best_d or (d == best_d and best is not None and r["id"] < best["id"]):
            best, best_d = r, d
    return best, best_d


def rank(cands: list[Candidate], near: float = NEAR_ROAD, size: float = AOI_SIZE, fold: bool = True) -> list[Candidate]:
    """Fill each candidate's AOI and feature count, sort by the ranking above, fold neighbours."""
    for c in cands:
        c.aoi_lonlat = suggest_aoi(c.lon, c.lat, size)
        c.features = sum(1 for o in cands if in_bbox(o.lon, o.lat, c.aoi_lonlat))
    order = sorted(cands, key=lambda c: (not c.in_ept, not c.road_dist <= near, c.features < 2, -c.features,
                                         round(c.road_dist, 3), c.id))
    if not fold:
        return order
    out: list[Candidate] = []
    for c in order:
        host = next((o for o in out if in_bbox(c.lon, c.lat, o.aoi_lonlat)), None)
        if host is None:
            out.append(c)
        else:
            host.merged.append(c.id)
    return out


def shortlist(osm: dict, ept_lonlat, near: float = NEAR_ROAD, size: float = AOI_SIZE) -> list[Candidate]:
    cands, roads = candidates_from_osm(osm)
    for c in cands:
        r, d = nearest_road(c, roads)
        c.road_dist = d
        if r is not None:
            c.road_ref, c.road_name = r["ref"], r["name"]
        c.in_ept = in_bbox(c.lon, c.lat, ept_lonlat)
    return rank(cands, near, size)


def table(cands: list[Candidate]) -> str:
    head = f"{'#':>3} {'id':22} {'kind':12} {'lon':>11} {'lat':>10} {'road':28} {'dist_m':>7} {'feat':>4} ept  aoi"
    rows = [head]
    for i, c in enumerate(cands, 1):
        road = (c.road_ref or c.road_name or "-")[:28]
        dist = f"{c.road_dist:7.1f}" if math.isfinite(c.road_dist) else "    inf"
        rows.append(f"{i:>3} {c.id:22} {c.kind:12} {c.lon:11.6f} {c.lat:10.6f} {road:28} {dist} {c.features:>4} "
                    f"{'yes' if c.in_ept else 'no ':3}  {c.aoi_lonlat}")
    return "\n".join(rows)


# ----------------------------------------------------------------- network


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bbox", nargs=4, type=float, default=list(DEFAULT_BBOX), metavar=("W", "S", "E", "N"))
    ap.add_argument("--ept", default=EPT_URL)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--near", type=float, default=NEAR_ROAD, help="max distance to a motorway/trunk, m")
    ap.add_argument("--size", type=float, default=AOI_SIZE, help="AOI side, m")
    ap.add_argument("--json", dest="json_path", help="also write the shortlist JSON here")
    args = ap.parse_args(argv)

    ept = requests.get(args.ept, headers=HEADERS, timeout=60).json()
    r = requests.post(OVERPASS_URL, data={"data": overpass_query(args.bbox)}, headers=HEADERS, timeout=300)
    r.raise_for_status()
    ranked = shortlist(r.json(), ept_bounds_lonlat(ept), args.near, args.size)
    top = [c for c in ranked if c.in_ept][: args.top]
    payload = json.dumps([{**asdict(c), "road_dist": round(c.road_dist, 1) if math.isfinite(c.road_dist) else None}
                          for c in top], indent=1)
    print(payload)
    print(table(top), file=sys.stderr)
    if args.json_path:
        with open(args.json_path, "w") as f:
            f.write(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
