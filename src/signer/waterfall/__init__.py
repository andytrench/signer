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
from signer.model.schema import Exclusion, Placement, Road, Structure
from signer.model.serialize import stable_id
from signer.rules.book import RuleBook, default_book
from signer.waterfall import params
from signer.waterfall.build import StructureStats, build_objects, cell_size, is_sparse
from signer.waterfall.geometry import Obstacles, in_columns, near_distance

__all__ = ["SPARSE_POINT", "WaterfallResult", "explained", "run"]

ORPHAN = "FR-WF-6:orphan"


SPARSE_POINT = "FR-WF-2:sparse_point"


@dataclass
class WaterfallResult:
    structures: list[Structure]
    coverage: dict
    exclusions: list[Exclusion] = field(default_factory=list)  # left-out sparse returns, logged as noise (AC-H8)


def run(points: PointSet, evidence: Evidence, structures: list[Structure], book: RuleBook | None = None, *,
        roads: list[Road] | None = None) -> WaterfallResult:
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

    templates = {st.id: P.structure_prisms(st) for st in out}
    obstacles = Obstacles([pr for st in out for pr in templates[st.id]])
    cell = cell_size(book, evidence.density_overhead)
    sparse = is_sparse(book, evidence.density_overhead, cell)
    explain = params.value(book, params.EXPLAIN)

    stats: dict[str, StructureStats] = {}
    for st in out:
        idx = structure_points(st, clusters, static)
        if templates[st.id] and len(idx):  # FR-WF-1
            idx = idx[near_distance(xyz[idx], templates[st.id], explain) > explain]
        objs, stt = build_objects(st, idx, xyz, holdout, obstacles, evidence.context, cell, sparse, book)
        st.waterfall = objs
        stats[st.id] = stt
        for obj in objs:
            for pr in P.waterfall_columns(obj, st.id):
                obstacles.add(pr)
    cov = coverage(xyz, evidence, out, stats, book)
    return WaterfallResult(out, cov, sparse_exclusions(xyz, evidence, out, stats, book))


def sparse_exclusions(xyz: np.ndarray, evidence: Evidence, structures: list[Structure],
                      stats: dict[str, StructureStats], book: RuleBook) -> list[Exclusion]:
    """One noise exclusion per static return that FR-WF-2 left out and nothing else explains (AC-H8)."""
    idx = np.array(sorted({int(k) for s in stats.values() for k in s.sparse_idx}), dtype=np.int64)
    if not len(idx):
        return []
    templ, wf = explained(xyz[idx], structures, book)
    out = []
    for k in idx[~(templ | wf)]:
        p = tuple(round(float(v), 3) for v in xyz[k])
        out.append(Exclusion(stable_id("ex", "noise", *p), "noise", 1, p, p + p, [SPARSE_POINT]))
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
             book: RuleBook) -> dict:
    idx = np.flatnonzero(evidence.label == Label.STATIC)
    templ, wf = explained(xyz[idx], structures, book)
    ok = templ | wf
    lo, hi = book.value("band.overhead_low"), book.value("band.overhead_high")
    has = evidence.has[idx]
    over = np.isfinite(has) & (has >= lo) & (has <= hi)
    n = len(idx)

    reasons = {"sparse_cell": 0, "dropped_cell": 0, "cut": 0}
    left = set(idx[~ok].tolist())
    sparse = {int(k) for s in stats.values() for k in s.sparse_idx}
    dropped = {int(k) for s in stats.values() for k in s.dropped_idx}
    for k in left:
        if k in sparse:
            reasons["sparse_cell"] += 1
        elif k in dropped:
            reasons["dropped_cell"] += 1
        else:
            reasons["cut"] += 1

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
