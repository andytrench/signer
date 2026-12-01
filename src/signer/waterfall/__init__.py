"""Stage 8: waterfall detail (FR-WF-1 to FR-WF-8, FR-SG-8, FR-SG-9, D-008, D-010, D-011, D-014).

Contract:

    run(points, evidence, structures, book, *, roads=None) -> WaterfallResult
        Residual points of every structure (FR-WF-1) become WaterfallObjects:
        children of their structure, or the objects of new UNK-OH / UNK-RS
        structures. WaterfallResult has .structures (all of them, sorted by id,
        input structures copied, never mutated) and .coverage (FR-WF-8).

Structures are processed in id order. Each structure's cells live on its own
lattice (origin and heading of its placement, `parts.waterfall_columns`
convention); finished columns become obstacles for the structures after it,
so no column overlaps a template part or another structure's column (FR-WF-7).
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from signer.evidence.types import Cluster, Evidence, Label
from signer.model import parts as P
from signer.model.points import PointSet
from signer.model.provenance import measured
from signer.model.schema import Exclusion, Placement, Road, Structure, WaterfallObject
from signer.model.serialize import stable_id
from signer.rules.book import RuleBook, default_book
from signer.waterfall import params
from signer.waterfall.build import StructureStats, build_objects, cell_size, is_sparse, lattice
from signer.waterfall.geometry import Obstacles, in_columns, near_distance, separation

__all__ = ["LOGGED_CLUSTER", "LOGGED_POINT", "NEIGHBOUR", "NO_CELLS", "PART_BAND", "SEAM", "SPARSE_POINT", "TRIMMED", "WaterfallResult",
           "explained", "run", "tile_owner"]

ORPHAN = "FR-WF-6:orphan"


SPARSE_POINT = "FR-WF-2:sparse_point"
PART_BAND = "FR-WF-7:part_band"
TRIMMED = "FR-WF-3:trimmed"
SEAM = "FR-PL-2:seam"
NEIGHBOUR = "FR-PL-2:neighbour"
NO_CELLS = "FR-WF-2:no_cells"
DETACHED = "FR-WF-5:detached"
LOGGED_POINT = (SPARSE_POINT, PART_BAND, TRIMMED)  # one-return exclusions of stage 8
LOGGED_CLUSTER = (SEAM, NEIGHBOUR, NO_CELLS)  # whole static clusters left out by stage 8


@dataclass
class WaterfallResult:
    structures: list[Structure]
    coverage: dict
    exclusions: list[Exclusion] = field(default_factory=list)  # left-out sparse returns, logged as noise (AC-H8)


def run(points: PointSet, evidence: Evidence, structures: list[Structure], book: RuleBook | None = None, *,
        roads: list[Road] | None = None, aoi=None, owns=None) -> WaterfallResult:
    """`aoi`: the unit AOI as a shapely polygon in the unit frame. Unknown structures whose lattice
    would leave it lie on a unit seam (FR-PL-2) and are left to the neighbouring unit.
    `owns(x, y)`: whether a placement lies in this unit's tile (`tile_owner`); structures placed
    outside it belong to the overlapping neighbour (FR-PL-2) and are logged, not built."""
    book = book or default_book()
    xyz = points.xyz
    static = evidence.label == Label.STATIC
    holdout = evidence.holdout if evidence.holdout is not None else np.zeros(len(points), dtype=bool)
    clusters = {c.id: c for c in evidence.static}

    out = [copy.deepcopy(s) for s in structures]
    for st in out:
        st.waterfall = []
    claimed = {cid for st in out for cid in st.cluster_ids}
    for cl in sorted(evidence.static, key=lambda c: c.id):
        if cl.id not in claimed:  # FR-WF-6
            out.append(orphan_structure(cl, xyz, out, roads))
    out.sort(key=lambda s: s.id)

    cell = cell_size(book, evidence.density_overhead)
    left: list[Exclusion] = []
    if owns is not None:  # FR-PL-2
        theirs = [st for st in out if not bool(owns(st.placement.x, st.placement.y))]
        left += cluster_exclusions(theirs, clusters, "out_of_scope", NEIGHBOUR)
        out = [st for st in out if st not in theirs]
    if aoi is not None:  # FR-PL-2, FR-SV-8
        seam = [st for st in out if on_seam(st, structure_points(st, clusters, static), xyz, cell, aoi)]
        left += cluster_exclusions(seam, clusters, "out_of_scope", SEAM)
        out = [st for st in out if st not in seam]

    templates = {st.id: P.structure_prisms(st) for st in out}
    obstacles = Obstacles([pr for st in out for pr in templates[st.id]])
    sparse = is_sparse(book, evidence.density_overhead, cell)
    explain = params.value(book, params.EXPLAIN)

    stats: dict[str, StructureStats] = {}
    detached: list[Structure] = []
    for st in out:
        idx = structure_points(st, clusters, static)
        if templates[st.id] and len(idx):  # FR-WF-1
            idx = idx[near_distance(xyz[idx], templates[st.id], explain) > explain]
        objs, stt = build_objects(st, idx, xyz, holdout, obstacles, evidence.context, cell, sparse, book)
        st.waterfall = objs
        stats[st.id] = stt
        if templates[st.id]:
            st.waterfall = [o for o in objs if touches(o, templates[st.id], cell)]
            detached += [detached_structure(st, o, evidence) for o in objs if o not in st.waterfall]
        for obj in objs:
            for pr in P.waterfall_columns(obj, st.id):
                obstacles.add(pr)
    out = sorted(out + detached, key=lambda s: s.id)
    templates.update({st.id: [] for st in detached})
    empty = [st for st in out if not templates[st.id] and not any(o.cells for o in st.waterfall)]
    left += cluster_exclusions(empty, clusters, "noise", NO_CELLS)  # AC-H1: nothing to mesh
    out = [st for st in out if st not in empty]
    left += left_out_exclusions(xyz, evidence, out, stats, book)
    cov = coverage(xyz, evidence, out, stats, book, left)
    return WaterfallResult(out, cov, sorted(left, key=lambda e: e.id))


def tile_owner(frame, tile_lonlat):
    """FR-PL-2: `owns(x, y)` for a unit tile [W, S, E, N], half-open in lon/lat (W <= lon < E,
    S <= lat < N), so abutting tiles of a grid own every placement exactly once."""
    w, s, e, n = (float(v) for v in tile_lonlat)

    def owns(x, y):
        lon, lat = frame.to_lonlat(x, y)
        return (lon >= w) & (lon < e) & (lat >= s) & (lat < n)

    return owns


def touches(obj: WaterfallObject, prisms: list[P.Prism], cell: float) -> bool:
    """FR-WF-5, D-022: a child touches its parent when a column comes within one cell of a template part."""
    cols = P.waterfall_columns(obj, "")
    bounds = [pr.bounds() for pr in prisms]
    for col in cols:
        clo, chi = col.bounds()
        for pr, (lo, hi) in zip(prisms, bounds):
            if np.any(clo > hi + cell) or np.any(chi < lo - cell):
                continue
            if separation(col, pr) <= cell:
                return True
    return False


def detached_structure(parent: Structure, obj: WaterfallObject, evidence: Evidence) -> Structure:
    """FR-WF-5: a residual object of a templated structure that touches none of its parts has no
    known support, so it is its own UNK-OH (mostly over the travel envelope) or UNK-RS structure,
    flagged with the structure it was found beside. It keeps its cells on the parent's lattice."""
    cols = P.waterfall_columns(obj, "")
    ctr = np.array([np.mean(pr.vertices(), axis=0) for pr in cols])
    env = np.nan_to_num(evidence.context.envelope.sample(ctr[:, 0], ctr[:, 1]), nan=0.0) > 0.5
    family = "UNK-OH" if env.mean() >= 0.5 else "UNK-RS"
    pl = parent.placement
    cx, cy = round(float(ctr[:, 0].mean()), 3), round(float(ctr[:, 1].mean()), 3)
    placement = Placement(cx, cy, pl.heading, list(pl.road_ids), pl.road_heading, pl.skew, None, None, obj.prov)
    moved = copy.deepcopy(obj)
    moved.parent_id, moved.kind = None, "unknown"
    return Structure(stable_id("st", family, obj.id), family, placement, waterfall=[moved],
                     flags=[DETACHED, f"{DETACHED}:{parent.id}"], prov=obj.prov)


def on_seam(st: Structure, idx: np.ndarray, xyz: np.ndarray, cell: float, aoi) -> bool:
    """FR-PL-2: an untemplated structure whose waterfall lattice (the bounding rectangle of the cells
    its returns fall in, which holds every column and manifold fill) leaves the unit AOI."""
    if st.spans or not len(idx):
        return False
    import shapely

    pl = lattice(st, cell)
    a, b = pl.to_local(xyz[idx, 0], xyz[idx, 1])
    i0, i1 = np.floor(a.min() / cell), np.floor(a.max() / cell) + 1
    j0, j1 = np.floor(b.min() / cell), np.floor(b.max() / cell) + 1
    x, y = pl.to_unit(np.array([i0, i1, i1, i0]) * cell, np.array([j0, j0, j1, j1]) * cell)
    inside = shapely.contains_xy(aoi, x, y) | shapely.intersects_xy(aoi.boundary, x, y)
    return not bool(inside.all())


def cluster_exclusions(structures: list[Structure], clusters: dict[str, Cluster], reason: str,
                       flag: str) -> list[Exclusion]:
    """One exclusion per static cluster of structures left out whole, with its reason (AC-H8)."""
    out = []
    for st in structures:
        for cid in sorted(st.cluster_ids):
            cl = clusters.get(cid)
            if cl is not None:
                out.append(Exclusion(cl.id, reason, len(cl.index), cl.centroid, cl.bbox, [flag]))
    return out


def left_out_exclusions(xyz: np.ndarray, evidence: Evidence, structures: list[Structure],
                        stats: dict[str, StructureStats], book: RuleBook) -> list[Exclusion]:
    """One noise exclusion per static return that stage 8 left out and nothing else explains (AC-H8):
    returns of cells FR-WF-2 rejects (`FR-WF-2:sparse_point`), and returns inside the height range of a
    template part reaching into their cell, where no column may stand (`FR-WF-7:part_band`), and returns
    above or below their cell's column, beyond the FR-WF-3 percentiles (`FR-WF-3:trimmed`)."""
    out = []
    for flag, attr in ((SPARSE_POINT, "sparse_idx"), (PART_BAND, "dropped_idx"), (TRIMMED, "trimmed_idx")):
        idx = np.array(sorted({int(k) for s in stats.values() for k in getattr(s, attr)}), dtype=np.int64)
        if not len(idx):
            continue
        templ, wf = explained(xyz[idx], structures, book)
        for k in idx[~(templ | wf)]:
            p = tuple(round(float(v), 3) for v in xyz[k])
            out.append(Exclusion(stable_id("ex", "noise", *p), "noise", 1, p, p + p, [flag]))
    return sorted(out, key=lambda e: e.id)


def structure_points(st: Structure, clusters: dict[str, Cluster], static: np.ndarray) -> np.ndarray:
    """Sorted indices of the structure's static returns."""
    parts = [clusters[c].index for c in st.cluster_ids if c in clusters]
    if not parts:
        return np.zeros(0, dtype=np.int64)
    idx = np.unique(np.concatenate(parts)).astype(np.int64)
    return idx[static[idx]]


# ----------------------------------------------------------------- orphans (FR-WF-6)


def orphan_structure(cl: Cluster, xyz: np.ndarray, structures: list[Structure], roads: list[Road] | None) -> Structure:
    """A new UNK-OH (overhead band) or UNK-RS structure for a static cluster no structure claims; origin at the
    cluster centroid, heading = road heading - pi/2 like the fitted unknowns."""
    pts = xyz[cl.index]
    cx, cy = round(float(pts[:, 0].mean()), 3), round(float(pts[:, 1].mean()), 3)
    family = "UNK-OH" if cl.band == "overhead" else "UNK-RS"
    road_ids, rh, station, offset = _road_frame(cx, cy, roads, structures)
    prov = measured(len(cl.index))
    pl = Placement(cx, cy, rh - math.pi / 2, road_ids, rh, 0.0, station, offset, prov)
    return Structure(stable_id("st", family, cl.id), family, pl, cluster_ids=[cl.id], flags=[ORPHAN], prov=prov)


def _road_frame(x: float, y: float, roads: list[Road] | None, structures: list[Structure]):
    """(road ids, road heading, station, offset) of the nearest road segment; without roads, the road heading
    of the nearest structure that has one, else 0."""
    best = None
    for rd in sorted(roads or [], key=lambda r: r.id):
        c = np.asarray(rd.coords, float)
        run_len = 0.0
        for a, b in itertools.pairwise(c):
            d = b - a
            L = float(np.hypot(*d))
            if L <= 0:
                continue
            t = d / L
            s = float(np.clip((np.array([x, y]) - a) @ t, 0.0, L))
            off = float(-(x - a[0]) * t[1] + (y - a[1]) * t[0])
            dist = float(np.hypot(*(np.array([x, y]) - a - s * t)))
            if best is None or dist < best[0] - 1e-9:
                best = (dist, [rd.id], math.atan2(t[1], t[0]), round(run_len + s, 3), round(off, 3))
            run_len += L
    if best is not None:
        return best[1:]
    near = [s for s in structures if s.placement.road_heading is not None]
    if near:
        s = min(near, key=lambda s: (math.hypot(s.placement.x - x, s.placement.y - y), s.id))
        return list(s.placement.road_ids), s.placement.road_heading, None, None
    return [], 0.0, None, None


# ----------------------------------------------------------------- coverage (FR-WF-8, AC-H8, AC-A11)


def explained(xyz: np.ndarray, structures: list[Structure], book: RuleBook | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    """AC-H8: (within explain_dist of a template prism, inside a waterfall column) per point."""
    explain = params.value(book, params.EXPLAIN)
    tol = params.value(book, params.COLUMN_TOL)
    prisms = [pr for st in structures for pr in P.structure_prisms(st)]
    templ = near_distance(xyz, prisms, explain) <= explain
    wf = np.zeros(len(xyz), dtype=bool)
    for st in structures:
        for obj in st.waterfall:
            wf |= in_columns(xyz, obj, tol)
    return templ, wf


def coverage(xyz: np.ndarray, evidence: Evidence, structures: list[Structure], stats: dict[str, StructureStats],
             book: RuleBook, left_out: list[Exclusion] | None = None) -> dict:
    """FR-WF-8: static returns explained by templates, rendered as waterfall, and left out by reason:
    `sparse_cell`, `part_band` and `trimmed` (one-return exclusions), `seam`, `neighbour` and `no_cells` (whole clusters), and
    `unlogged` for anything else."""
    idx = np.flatnonzero(evidence.label == Label.STATIC)
    templ, wf = explained(xyz[idx], structures, book)
    ok = templ | wf
    lo, hi = book.value("band.overhead_low"), book.value("band.overhead_high")
    has = evidence.has[idx]
    over = np.isfinite(has) & (has >= lo) & (has <= hi)
    n = len(idx)

    left_out = left_out or []
    points = {flag: {tuple(e.centroid) for e in left_out if flag in e.flags} for flag in LOGGED_POINT}
    whole = {flag: {e.id for e in left_out if flag in e.flags} for flag in LOGGED_CLUSTER}
    cluster_of = {}
    for c in evidence.static:
        for k in c.index:
            cluster_of[int(k)] = c.id
    names = {SPARSE_POINT: "sparse_cell", PART_BAND: "part_band", TRIMMED: "trimmed", SEAM: "seam", NEIGHBOUR: "neighbour",
             NO_CELLS: "no_cells"}
    reasons = {name: 0 for name in names.values()} | {"unlogged": 0}
    for k in idx[~ok].tolist():
        p = tuple(round(float(v), 3) for v in xyz[k])
        why = next((f for f in LOGGED_CLUSTER if cluster_of.get(k) in whole[f]), None)
        why = why or next((f for f in LOGGED_POINT if p in points[f]), None)
        reasons[names[why] if why else "unlogged"] += 1

    def share(a: int, b: int) -> float:
        return round(a / b, 6) if b else 1.0

    return {
        "structures": {sid: stats[sid].as_dict() for sid in sorted(stats)},
        "totals": {
            "static_points": n,
            "explained_template": int(templ.sum()),
            "explained_waterfall": int((wf & ~templ).sum()),
            "unexplained": int((~ok).sum()),
            "share_explained": share(int(ok.sum()), n),
            "overhead_share_explained": share(int((ok & over).sum()), int(over.sum())),
        },
        "unexplained_reasons": reasons,
    }
