"""Stage 4: conflation (FR-CF-1 to FR-CF-4).

Static evidence clusters are grouped into structure candidates: one physical
structure often arrives as several clusters (top chords, catwalk, the legs at
either end, D-015). Clusters join when they come within `conflate.link_plan`
of each other in plan, or when one lies on the crossing axis of a long
overhead cluster (a leg at the end of a span). A candidate whose clusters
leave a gap longer than `conflate.split_gap` along the road is split.

Hints are supporting evidence only, never geometry: they raise a family's
confidence and are matched to the structure built from the candidate, or
come back with a reason (FR-CF-2).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from signer.fit.params import value
from signer.model.schema import Hint, Road


@dataclass
class RoadRef:
    """Where a plan position sits on its nearest road (FR-CF-4)."""

    road_id: str
    heading: float  # radians CCW from east, along the road's digitised direction
    station: float  # m along the road from its first vertex
    offset: float  # m, left of the road positive
    distance: float  # m, |offset| or the distance past an end


@dataclass
class Candidate:
    cluster_ids: list[str]  # sorted
    index: np.ndarray  # kept (non-holdout) static point indices, sorted
    road: RoadRef | None
    hints: list[Hint] = field(default_factory=list)  # hints within conflate.hint_support


# ----------------------------------------------------------------- roads


def project(road: Road, x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Station, signed offset (left positive), segment heading and distance of points to a road."""
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    c = np.asarray(road.coords, float)
    best = np.full(len(x), np.inf)
    st = np.zeros(len(x))
    off = np.zeros(len(x))
    hd = np.zeros(len(x))
    s0 = 0.0
    for k in range(len(c) - 1):
        a, b = c[k], c[k + 1]
        d = b - a
        L = float(np.hypot(*d))
        if L <= 1e-9:
            continue
        t = d / L
        dx, dy = x - a[0], y - a[1]
        along = dx * t[0] + dy * t[1]
        lat = -dx * t[1] + dy * t[0]
        cl = np.clip(along, 0.0, L)
        dist = np.hypot(along - cl, lat)
        better = dist < best - 1e-12
        best[better] = dist[better]
        st[better] = s0 + along[better]
        off[better] = lat[better]
        hd[better] = math.atan2(t[1], t[0])
        s0 += L
    return st, off, hd, best


def road_ref(roads: list[Road], x: float, y: float) -> RoadRef | None:
    """The nearest road to a plan point, ties broken by road id."""
    out = None
    for rd in sorted(roads, key=lambda r: r.id):
        if len(rd.coords) < 2:
            continue
        s, o, h, d = project(rd, x, y)
        if out is None or d[0] < out.distance - 1e-9:
            out = RoadRef(rd.id, float(h[0]), float(s[0]), float(o[0]), float(d[0]))
    return out


# ----------------------------------------------------------------- grouping


class _Union:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def kept_index(cluster, holdout: np.ndarray | None) -> np.ndarray:
    idx = np.asarray(cluster.index)
    if holdout is None:
        return idx
    return idx[~holdout[idx]]


def group(points, evidence, roads: list[Road], hints: list[Hint], book) -> list[Candidate]:
    """Static clusters into structure candidates (FR-CF-1, FR-CF-3). Every static
    cluster lands in exactly one candidate; candidates are sorted by first cluster id."""
    clusters = sorted(evidence.static, key=lambda c: c.id)
    if not clusters:
        return []
    link = value(book, "conflate.link_plan")
    lateral = value(book, "conflate.axis_lateral")
    reach = value(book, "conflate.axis_reach")
    axis_len = value(book, "conflate.axis_length")
    idx = [kept_index(c, evidence.holdout) for c in clusters]
    xy = [np.column_stack([points.x[i], points.y[i]]) for i in idx]
    trees = [cKDTree(p) if len(p) else None for p in xy]
    lo = [p.min(0) if len(p) else np.full(2, np.inf) for p in xy]
    hi = [p.max(0) if len(p) else np.full(2, -np.inf) for p in xy]
    n = len(clusters)
    uf = _Union(n)

    for i in range(n):
        for j in range(i + 1, n):
            if trees[i] is None or trees[j] is None:
                continue
            gap = np.maximum(np.maximum(lo[i] - hi[j], lo[j] - hi[i]), 0.0)
            if float(np.hypot(*gap)) > link:
                continue
            d, _ = trees[i].query(xy[j], distance_upper_bound=link + 1e-9)
            if np.isfinite(d).any():
                uf.join(i, j)

    for i, c in enumerate(clusters):  # crossing axes of long overhead clusters
        if c.band != "overhead" or len(xy[i]) < 3:
            continue
        ctr = xy[i].mean(0)
        _, _, vt = np.linalg.svd(xy[i] - ctr, full_matrices=False)
        ax = vt[0]
        t = (xy[i] - ctr) @ ax
        if t.max() - t.min() < axis_len:
            continue
        for j in range(n):
            if j == i or len(xy[j]) == 0 or uf.find(i) == uf.find(j):
                continue
            d = xy[j] - ctr
            tj = d @ ax
            lat = np.abs(d @ np.array([-ax[1], ax[0]]))
            ok = (lat <= lateral) & (tj >= t.min() - reach) & (tj <= t.max() + reach)
            if ok.any():
                uf.join(i, j)

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(uf.find(i), []).append(i)
    groups: list[list[int]] = []
    for members in comps.values():
        groups += _split_along_road(members, xy, roads, book)

    out = []
    for g in groups:
        ids = sorted(clusters[i].id for i in g)
        index = np.sort(np.concatenate([idx[i] for i in g]))
        pts = np.column_stack([points.x[index], points.y[index]])
        ctr = pts.mean(0) if len(pts) else np.zeros(2)
        out.append(Candidate(ids, index, road_ref(roads, float(ctr[0]), float(ctr[1])),
                             _near_hints(hints, pts, value(book, "conflate.hint_support"))))
    out.sort(key=lambda c: c.cluster_ids[0])
    return out


def _split_along_road(members: list[int], xy: list[np.ndarray], roads: list[Road], book) -> list[list[int]]:
    """Split a candidate where its clusters leave a gap longer than conflate.split_gap along the road."""
    if len(members) < 2 or not roads:
        return [sorted(members)]
    allp = np.vstack([xy[i] for i in members])
    ref = road_ref(roads, *allp.mean(0))
    if ref is None:
        return [sorted(members)]
    rd = next(r for r in roads if r.id == ref.road_id)
    spans = []
    for i in members:
        s, _, _, _ = project(rd, xy[i][:, 0], xy[i][:, 1])
        spans.append((float(s.min()), float(s.max()), i))
    spans.sort()
    gap = value(book, "conflate.split_gap")
    out: list[list[int]] = [[spans[0][2]]]
    end = spans[0][1]
    for s0, s1, i in spans[1:]:
        if s0 - end > gap:
            out.append([i])
        else:
            out[-1].append(i)
        end = max(end, s1)
    return [sorted(g) for g in out]


def _near_hints(hints: list[Hint], pts: np.ndarray, radius: float) -> list[Hint]:
    if len(pts) == 0:
        return []
    tree = cKDTree(pts)
    out = []
    for h in sorted(hints, key=lambda h: h.id):
        d, _ = tree.query([h.x, h.y])
        if d <= radius:
            out.append(h)
    return out


# ----------------------------------------------------------------- hints


def resolve_hints(hints: list[Hint], structures, points, evidence, book) -> list[Hint]:
    """Each hint gets the nearest structure within conflate.hint_match, else a reason
    (FR-CF-2): `removed` where the lidar saw the place and found nothing static,
    `unobserved` where it did not. Structures get the matched hint ids."""
    match = value(book, "conflate.hint_match")
    cover = value(book, "conflate.hint_cover")
    trees = []
    for st in structures:
        idx = st_index(st, evidence)
        trees.append(cKDTree(np.column_stack([points.x[idx], points.y[idx]])) if len(idx) else None)
    keep = np.ones(len(points), dtype=bool) if evidence.holdout is None else ~evidence.holdout
    all_tree = cKDTree(np.column_stack([points.x[keep], points.y[keep]])) if keep.any() else None
    static_idx = np.concatenate([kept_index(c, evidence.holdout) for c in evidence.static]) \
        if evidence.static else np.zeros(0, int)
    static_tree = cKDTree(np.column_stack([points.x[static_idx], points.y[static_idx]])) if len(static_idx) else None

    out = []
    for h in sorted(hints, key=lambda h: h.id):
        best, best_d = None, math.inf
        for st, tree in zip(structures, trees):
            if tree is None:
                continue
            d, _ = tree.query([h.x, h.y])
            if d < best_d - 1e-9 or (abs(d - best_d) <= 1e-9 and best is not None and st.id < best.id):
                best, best_d = st, float(d)
        if best is not None and best_d <= match:
            out.append(dataclasses.replace(h, structure_id=best.id, reason=None))
            if h.id not in best.hint_ids:
                best.hint_ids = sorted(best.hint_ids + [h.id])
            continue
        seen = all_tree is not None and all_tree.query([h.x, h.y])[0] <= cover
        near_static = static_tree is not None and static_tree.query([h.x, h.y])[0] <= match
        reason = "removed" if seen and not near_static else "unobserved"
        out.append(dataclasses.replace(h, structure_id=None, reason=reason))
    return out


def st_index(st, evidence) -> np.ndarray:
    """Kept static point indices of a structure's clusters."""
    ids = set(st.cluster_ids)
    parts = [kept_index(c, evidence.holdout) for c in evidence.static if c.id in ids]
    return np.sort(np.concatenate(parts)) if parts else np.zeros(0, dtype=int)
