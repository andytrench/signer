"""Synthetic reference scene and the airborne lidar it would produce.

One straight four-lane road with a 1% grade and a 2% crown, and over and
beside it:

- a truss sign bridge (`OH-TRUSS`) with two panels and a catwalk, mapped in OSM
  as `man_made=gantry` (with 3 m of position noise);
- a monotube sign bridge (`OH-TUBE`) with one panel and an unmapped bracket
  hanging under the tube (waterfall truth, not part of the template);
- an unknown box over the lanes (`UNK-OH`) and an unknown pole with a box on
  top beside the road (`UNK-RS`);
- a truck and a car under the sign bridges in strip 1 only, and another truck
  in strip 2 only (FR-EV-1, FR-EV-1a);
- a tree beside the road (multiple returns) and a wire crossing the road;
- an OSM gantry node with nothing built (FR-CF-2).

Two flight strips fly parallel to the road at +-200 m offset and 1000 m
above it, at different times, so scan angles reach about 13 degrees and
vertical faces get some returns. Pulses are ray-cast against the template
parts from `signer.model.parts`, so the truth and the sampler agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from signer.model import parts as P
from signer.model.frame import Frame
from signer.model.points import PointSet
from signer.model.provenance import Provenance, Source
from signer.model.schema import (
    Attachment,
    Footing,
    Hint,
    Panel,
    Placement,
    Road,
    SignerModel,
    Span,
    Structure,
    Support,
    UnitRecord,
)

ANCHOR = (-71.5, 42.4)
ROAD_HEADING = math.radians(10.0)
ROAD_START = np.array([-225.0 * math.cos(ROAD_HEADING), -225.0 * math.sin(ROAD_HEADING)])
ROAD_LENGTH = 450.0
LANES = 4
LANE_W = 3.66
SHOULDER = 3.0
HALF_WIDTH = (LANES * LANE_W + 2 * SHOULDER) / 2  # 10.32 m
Z0 = 50.0
GRADE = 0.01
CROWN = 0.02
ALTITUDE = 1000.0
STRIP_OFFSETS = (-200.0, 200.0)
STRIP_TIMES = (1000.0, 9000.0)
HALF_SWATH = 60.0

MEASURED = Provenance(Source.MEASURED, 0.9)


@dataclass
class SyntheticScene:
    frame: Frame
    aoi_lonlat: list[float]
    points: PointSet
    osm: dict
    truth: SignerModel
    vehicles: list[dict]
    unknown_ids: list[str] = field(default_factory=list)
    bracket_id: str = ""

    # surfaces as functions of unit (x, y)
    @staticmethod
    def road_z(x, y) -> np.ndarray:
        s, o = to_road(x, y)
        return road_z_so(s, o)

    @staticmethod
    def ground_z(x, y) -> np.ndarray:
        s, o = to_road(x, y)
        return ground_z_so(s, o)


# ----------------------------------------------------------------- road geometry


def road_point(s, o=0.0) -> np.ndarray:
    t = np.array([math.cos(ROAD_HEADING), math.sin(ROAD_HEADING)])
    n = np.array([-t[1], t[0]])
    s = np.asarray(s, float)
    o = np.asarray(o, float)
    return ROAD_START + s[..., None] * t + o[..., None] * n


def to_road(x, y) -> tuple[np.ndarray, np.ndarray]:
    t = np.array([math.cos(ROAD_HEADING), math.sin(ROAD_HEADING)])
    dx = np.asarray(x, float) - ROAD_START[0]
    dy = np.asarray(y, float) - ROAD_START[1]
    return dx * t[0] + dy * t[1], -dx * t[1] + dy * t[0]


def road_z_so(s, o) -> np.ndarray:
    return Z0 + GRADE * np.asarray(s, float) - CROWN * np.minimum(np.abs(o), HALF_WIDTH)


def ground_z_so(s, o) -> np.ndarray:
    s = np.asarray(s, float)
    o = np.asarray(o, float)
    edge = road_z_so(s, HALF_WIDTH)
    off = np.maximum(np.abs(o) - HALF_WIDTH, 0.0)
    drop = np.minimum(0.5, 0.1 * off)
    wave = 0.15 * np.sin(s / 23.0) * np.sin(off / 9.0)
    return np.where(np.abs(o) <= HALF_WIDTH, road_z_so(s, o), edge - drop + wave)


# ----------------------------------------------------------------- truth structures


def _placement(station: float) -> Placement:
    xy = road_point(station)
    return Placement(float(xy[0]), float(xy[1]), ROAD_HEADING - math.pi / 2, road_ids=["road"],
                     road_heading=ROAD_HEADING, skew=0.0, station=station, offset=0.0, prov=MEASURED)


def _ground_at(pl: Placement, u: float, v: float) -> float:
    x, y = pl.to_unit(u, v)
    return float(SyntheticScene.ground_z(x, y))


def _footings(st: Structure, footing_h: float = 0.5, margin: float = 0.25) -> None:
    for su in st.supports:
        vs = [0.0] if su.legs == 1 else [-su.leg_spacing / 2, su.leg_spacing / 2]
        g = min(_ground_at(st.placement, su.u, v) for v in vs)
        su.base_z = g + footing_h
        for k, v in enumerate(vs):
            st.footings.append(Footing(f"{su.id}_ft{k}", su.id, su.u, v, su.size + 2 * margin, su.size + 2 * margin,
                                       su.base_z, _ground_at(st.placement, su.u, v), MEASURED))


def truss_structure(station: float = 120.0) -> Structure:
    pl = _placement(station)
    road = float(road_z_so(station, 0.0))
    n, L, depth, width, chord, web = 14, 30.0, 1.8, 1.8, 0.15, 0.08
    node = P.truss_node_size(depth, L / n, chord, web)
    top = road + 9.2
    sp = Span("syn_truss_span", "truss", -15.0, 15.0, top, depth, width, n, chord, web, node, MEASURED)
    st = Structure("syn_truss", "OH-TRUSS", pl, spans=[sp], family_confidence=1.0, prov=MEASURED)
    st.supports = [Support(f"syn_truss_su{k}", u, 0.0, 0.0, 0.3, 2, 0.0, MEASURED) for k, u in enumerate((-15.0, 15.0))]
    P.consistent_supports(st)
    _footings(st)
    vb = P.front_face(sp)
    st.panels = [
        Panel("syn_truss_pn0", "sign", -5.0, 7.0, top, 3.4, 0.1, -1, vb, MEASURED),
        Panel("syn_truss_pn1", "sign", 5.5, 6.0, top, 3.4, 0.1, -1, vb, MEASURED),
    ]
    cw_top = top - 3.4
    st.attachments = [Attachment("syn_truss_cw", "catwalk", 0.0, -(vb + 0.9 / 2), cw_top - 0.075, 18.0, 0.9, 0.15,
                                 MEASURED)]
    return st


def tube_structure(station: float = 240.0) -> Structure:
    pl = _placement(station)
    road = float(road_z_so(station, 0.0))
    d = 0.6
    top = road + 7.0
    sp = Span("syn_tube_span", "tube", -12.0, 12.0, top, d, d, 1, 0.0, 0.0, d + 0.1, MEASURED)
    st = Structure("syn_tube", "OH-TUBE", pl, spans=[sp], family_confidence=1.0, prov=MEASURED)
    st.supports = [Support(f"syn_tube_su{k}", u, 0.0, 0.0, 0.5, 1, 0.0, MEASURED) for k, u in enumerate((-12.0, 12.0))]
    P.consistent_supports(st)
    _footings(st)
    st.panels = [Panel("syn_tube_pn0", "sign", 3.0, 5.0, top + 1.0, 2.6, 0.1, -1, P.front_face(sp), MEASURED)]
    return st


def bracket_attachment(tube: Structure) -> Attachment:
    """Unmapped equipment hanging under the tube: waterfall truth, not template."""
    sp = tube.spans[0]
    under = sp.top_z - sp.depth
    return Attachment("syn_bracket", "unknown", -6.0, 0.0, under - 0.45, 0.5, 1.4, 0.9, MEASURED)


def unknown_overhead(station: float = 320.0) -> Structure:
    pl = _placement(station)
    road = float(road_z_so(station, 3.0))
    st = Structure("syn_unk_oh", "UNK-OH", pl, prov=MEASURED)
    # u runs across the road to the right, so offset +3 (left) is u = -3
    st.attachments = [Attachment("syn_unk_oh_box", "unknown", -3.0, 0.0, road + 7.0, 1.0, 2.0, 0.6, MEASURED)]
    return st


def unknown_roadside(station: float = 360.0) -> Structure:
    pl = _placement(station)
    g = _ground_at(pl, 16.0, 0.0)
    st = Structure("syn_unk_rs", "UNK-RS", pl, prov=MEASURED)
    st.attachments = [
        Attachment("syn_unk_rs_pole", "unknown", 16.0, 0.0, g + 2.5, 0.25, 0.25, 5.0, MEASURED),
        Attachment("syn_unk_rs_box", "unknown", 16.0, 0.0, g + 5.6, 1.0, 1.0, 1.2, MEASURED),
    ]
    return st


def vehicles() -> list[dict]:
    out = []
    for vid, strip, s, o, w, length, h in (
        ("truck_s1", 0, 121.0, -5.5, 2.5, 16.0, 4.1),
        ("car_s2", 0, 239.0, 2.0, 1.8, 4.5, 1.5),
        ("truck_b", 1, 60.0, 5.0, 2.6, 18.0, 4.2),
    ):
        xy = road_point(s, o)
        base = float(road_z_so(s, o))
        out.append({"id": vid, "strip": strip, "x": float(xy[0]), "y": float(xy[1]), "z0": base, "z1": base + h,
                    "width": w, "length": length, "heading": ROAD_HEADING, "station": s, "offset": o})
    return out


# ----------------------------------------------------------------- ray casting


def _vehicle_prism(v: dict) -> P.Prism:
    c, s = math.cos(v["heading"]), math.sin(v["heading"])
    ctr = np.array([v["x"], v["y"], (v["z0"] + v["z1"]) / 2])
    return P.box_prism(v["id"], v["id"], "attachment", "S5", "vehicle", -1, ctr, [c, s, 0], [-s, c, 0], [0, 0, 1],
                       v["length"] / 2, v["width"] / 2, (v["z1"] - v["z0"]) / 2)


def _cast(prisms: list[tuple[P.Prism, float, int]], O: np.ndarray, D: np.ndarray, t_ground: np.ndarray):
    """Nearest hit per ray: (t, intensity, prism index or -1 for ground)."""
    best_t = t_ground.copy()
    best_k = np.full(len(O), -1)
    for k, (pr, _, _) in enumerate(prisms):
        lo, hi = pr.bounds()
        zmid = (lo[2] + hi[2]) / 2
        tm = (O[:, 2] - zmid) / -D[:, 2]
        xm = O[:, 0] + D[:, 0] * tm
        ym = O[:, 1] + D[:, 1] * tm
        m = 0.25 * (hi[2] - lo[2]) + 0.1
        cand = np.flatnonzero((xm >= lo[0] - m) & (xm <= hi[0] + m) & (ym >= lo[1] - m) & (ym <= hi[1] + m))
        if len(cand) == 0:
            continue
        n, d = pr.planes()
        o, dd = O[cand], D[cand]
        denom = dd @ n.T
        num = d[None, :] - o @ n.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / denom
        enter = np.where(denom < 0, t, -np.inf).max(axis=1)
        exit_ = np.where(denom > 0, t, np.inf).min(axis=1)
        parallel_out = ((np.abs(denom) < 1e-12) & (num < 0)).any(axis=1)
        hit = (enter <= exit_) & (enter > 0) & ~parallel_out & (enter < best_t[cand])
        idx = cand[hit]
        best_t[idx] = enter[hit]
        best_k[idx] = k
    return best_t, best_k


def _sample_strip(k: int, rng: np.random.Generator, prisms, density: float, tree: dict):
    area = ROAD_LENGTH * 2 * HALF_SWATH
    n = int(area * density)
    s = rng.uniform(0.0, ROAD_LENGTH, n)
    o = rng.uniform(-HALF_SWATH, HALF_SWATH, n)
    order = np.argsort(s, kind="stable")
    s, o = s[order], o[order]
    gz = ground_z_so(s, o)
    tgt = np.column_stack([road_point(s, o), gz])
    src = np.column_stack([road_point(s, STRIP_OFFSETS[k]), np.full(n, Z0 + ALTITUDE)])
    D = tgt - src
    t_ground = np.linalg.norm(D, axis=1)
    D /= t_ground[:, None]
    t, kk = _cast(prisms, src, D, t_ground)

    recs = []  # (ray, t, intensity, class, return_number, number_of_returns)
    hit = kk >= 0
    inten = np.where(np.abs(o) <= HALF_WIDTH, rng.normal(25, 4, n), rng.normal(40, 6, n))
    ground_only = ~hit
    thin = np.zeros(n, dtype=bool)
    if hit.any():
        thin_k = np.array([p[2] for p in prisms])
        thin[hit] = thin_k[kk[hit]] == 1
    partial = hit & thin & (rng.random(n) < 0.4)

    # tree crown: a sphere giving up to three returns before the ground
    c = tree["center"]
    r = tree["radius"]
    oc = src - c[None, :]
    b = (oc * D).sum(1)
    cc = (oc * oc).sum(1) - r * r
    disc = b * b - cc
    in_tree = (disc > 0) & ~hit
    t0 = -b - np.sqrt(np.maximum(disc, 0))
    t1 = -b + np.sqrt(np.maximum(disc, 0))

    out = {"t": [], "ray": [], "int": [], "cls": [], "rn": [], "nr": []}

    def emit(rays, ts, ints, cls, rn, nr):
        out["ray"].append(rays)
        out["t"].append(ts)
        out["int"].append(ints)
        out["cls"].append(np.full(len(rays), cls))
        out["rn"].append(rn)
        out["nr"].append(nr)

    # solid hits
    hk = np.flatnonzero(hit)
    if len(hk):
        hint = np.array([prisms[j][1] for j in kk[hk]]) + rng.normal(0, 5, len(hk))
        nr = np.where(partial[hk], 2, 1)
        emit(hk, t[hk], hint, 1, np.ones(len(hk), int), nr)
        pk = np.flatnonzero(partial)
        emit(pk, t_ground[pk], inten[pk], 2, np.full(len(pk), 2), np.full(len(pk), 2))
    # tree
    tk = np.flatnonzero(in_tree)
    if len(tk):
        nret = rng.integers(1, 4, len(tk))
        reach = rng.random(len(tk)) < 0.5
        total = nret + reach
        for j in range(3):
            m = nret > j
            rays = tk[m]
            ts = t0[rays] + (t1[rays] - t0[rays]) * rng.uniform(0.05, 0.9, len(rays))
            emit(rays, ts, rng.normal(30, 6, len(rays)), 1, np.full(len(rays), j + 1), total[m])
        g = tk[reach]
        emit(g, t_ground[g], inten[g], 2, total[reach], total[reach])
        ground_only[tk] = False
    gk = np.flatnonzero(ground_only)
    emit(gk, t_ground[gk], inten[gk], 2, np.ones(len(gk), int), np.ones(len(gk), int))

    ray = np.concatenate(out["ray"])
    ts = np.concatenate(out["t"])
    # sort returns per ray by range so return numbers stay ordered within a ray
    order = np.lexsort((ts, ray))
    ray, ts = ray[order], ts[order]
    xyz = src[ray] + D[ray] * ts[:, None]
    xyz += rng.normal(0, 0.02, xyz.shape)
    scan = np.degrees(np.arctan2(o[ray] - STRIP_OFFSETS[k], ALTITUDE))
    return PointSet(
        xyz[:, 0], xyz[:, 1], xyz[:, 2],
        np.clip(np.concatenate(out["int"])[order], 1, 65535).astype(np.uint16),
        np.concatenate(out["rn"])[order].astype(np.uint8),
        np.concatenate(out["nr"])[order].astype(np.uint8),
        np.concatenate(out["cls"])[order].astype(np.uint8),
        scan,
        STRIP_TIMES[k] + s[ray] * 0.01,
        np.full(len(ray), k + 1, dtype=np.uint16),
    )


def _wire_points(k: int, rng: np.random.Generator, station: float = 400.0) -> PointSet:
    o = np.arange(-HALF_SWATH, HALF_SWATH, 0.7) + rng.uniform(0, 0.7)
    keep = rng.random(len(o)) < 0.5
    o = o[keep]
    sag = 11.0 - 2.0 * (1 - (o / HALF_SWATH) ** 2)
    xy = road_point(np.full(len(o), station), o)
    z = road_z_so(station, 0.0) + sag + rng.normal(0, 0.02, len(o))
    n = len(o)
    return PointSet(xy[:, 0], xy[:, 1], z, np.full(n, 50, np.uint16), np.ones(n, np.uint8), np.ones(n, np.uint8),
                    np.ones(n, np.uint8), np.degrees(np.arctan2(o - STRIP_OFFSETS[k], ALTITUDE)),
                    STRIP_TIMES[k] + station * 0.01 + np.zeros(n), np.full(n, k + 1, np.uint16))


def _intensity(pr: P.Prism) -> float:
    if pr.part == "panel":
        return 180.0
    if pr.material == "vehicle":
        return 60.0
    if pr.material == "concrete":
        return 45.0
    return 90.0


THIN_PARTS = {"chord", "web", "strut", "node", "support_leg"}


def _osm(frame: Frame, truss: Structure) -> dict:
    rng = np.random.default_rng(7)
    elements = []
    nodes = []
    for i, s in enumerate(np.linspace(-20.0, ROAD_LENGTH + 20.0, 12)):
        xy = road_point(s) + rng.normal(0, 1.0, 2)
        lon, lat = frame.to_lonlat(xy[0], xy[1])
        nodes.append(1000 + i)
        elements.append({"type": "node", "id": 1000 + i, "lon": round(float(lon), 7), "lat": round(float(lat), 7)})
    elements.append({"type": "way", "id": 500, "nodes": nodes,
                     "tags": {"highway": "motorway", "lanes": str(LANES), "oneway": "no", "ref": "I-999"}})
    g = np.array([truss.placement.x, truss.placement.y]) + np.array([2.1, -2.1])
    lon, lat = frame.to_lonlat(g[0], g[1])
    elements.append({"type": "node", "id": 2001, "lon": round(float(lon), 7), "lat": round(float(lat), 7),
                     "tags": {"man_made": "gantry"}})
    gone = road_point(420.0)
    lon, lat = frame.to_lonlat(gone[0], gone[1])
    elements.append({"type": "node", "id": 2002, "lon": round(float(lon), 7), "lat": round(float(lat), 7),
                     "tags": {"man_made": "gantry"}})
    return {"version": 0.6, "elements": sorted(elements, key=lambda e: (e["type"], e["id"]))}


@lru_cache(maxsize=4)
def make_scene(seed: int = 0, density: float = 6.0) -> SyntheticScene:
    """The reference scene. Cached: treat the result as read-only."""
    frame = Frame(*ANCHOR)
    rng = np.random.default_rng(seed)
    truss, tube = truss_structure(), tube_structure()
    bracket = bracket_attachment(tube)
    unk_oh, unk_rs = unknown_overhead(), unknown_roadside()
    vs = vehicles()

    fixed: list[tuple[P.Prism, float, int]] = []
    for st in (truss, tube, unk_oh, unk_rs):
        for pr in P.structure_prisms(st):
            fixed.append((pr, _intensity(pr), 1 if pr.part in THIN_PARTS else 0))
    tmp = Structure("syn_tube", "OH-TUBE", tube.placement, attachments=[bracket])
    for pr in P.structure_prisms(tmp):
        fixed.append((pr, 90.0, 0))
    tree_xy = road_point(180.0, 22.0)
    tree = {"center": np.array([tree_xy[0], tree_xy[1], float(ground_z_so(180.0, 22.0)) + 8.0]), "radius": 4.0}

    sets = []
    for k in (0, 1):
        prisms = list(fixed)
        for v in vs:
            if v["strip"] == k:
                pr = _vehicle_prism(v)
                prisms.append((pr, 60.0, 0))
        sets.append(_sample_strip(k, rng, prisms, density, tree))
        sets.append(_wire_points(k, rng))
    points = PointSet.concat(sets)

    corners = [road_point(0, -HALF_SWATH), road_point(0, HALF_SWATH), road_point(ROAD_LENGTH, -HALF_SWATH),
               road_point(ROAD_LENGTH, HALF_SWATH)]
    cs = np.array(corners)
    lon, lat = frame.to_lonlat(cs[:, 0], cs[:, 1])
    aoi = [round(float(lon.min()), 6), round(float(lat.min()), 6), round(float(lon.max()), 6), round(float(lat.max()), 6)]

    road_line = [tuple(map(float, road_point(s))) for s in np.linspace(0.0, ROAD_LENGTH, 10)]
    road = Road("road", [500], "motorway", road_line, 2 * HALF_WIDTH, False, LANES, MEASURED)
    truth_tube = Structure(tube.id, tube.family, tube.placement, tube.supports, tube.spans, tube.panels,
                           list(tube.attachments), tube.footings, family_confidence=1.0, prov=MEASURED)
    truth = SignerModel(
        UnitRecord("synthetic", aoi, "synthetic", 2021, "QL1", "unit", len(points)),
        frame,
        roads=[road],
        structures=[truss, truth_tube, unk_oh, unk_rs],
        hints=[Hint("osm:node/2001", "gantry", 0.0, 0.0, {"man_made": "gantry"}, truss.id),
               Hint("osm:node/2002", "gantry", 0.0, 0.0, {"man_made": "gantry"}, None, "removed")],
    )
    return SyntheticScene(frame, aoi, points, _osm(frame, truss), truth, vs,
                          unknown_ids=[unk_oh.id, unk_rs.id], bracket_id=bracket.id)


def bracket_truth(scene: SyntheticScene) -> tuple[Structure, Attachment]:
    tube = scene.truth.structure("syn_tube")
    return tube, bracket_attachment(tube)
