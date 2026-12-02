"""Cells, levels, hang, cut-back and objects of one structure (FR-WF-2 to FR-WF-5, FR-WF-7).

Per cell, in order: levels from the points (FR-WF-3, D-011), cut the measured
span clear of every obstacle (FR-WF-7), attach a child's top to the parent part
just above it (FR-WF-5, D-010), hang (FR-SG-8) over the floor (FR-SG-9), and
raise the hung bottom clear of any obstacle below. Cells that touch edge to
edge with overlapping levels form one object.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from signer.model.provenance import measured
from signer.model.schema import UNKNOWN, Context, Placement, Structure, WaterfallCell, WaterfallObject
from signer.model.serialize import stable_id
from signer.rules.book import RuleBook
from signer.solids.floor import (
    BELOW_FLOOR,
    HANG_FADE,
    HANG_MAX,
    MIN_THICKNESS,
    RAISED,
    THIN,
    THIN_AT_FLOOR,
    cell_floor,
    hang,
    quantize_down,
    quantize_up,
)
from signer.waterfall import params
from signer.waterfall.geometry import Obstacles

EPS = 1e-6
ATTACHED = "FR-WF-5:attached"
CUT = "FR-WF-7:cut"
LAYER = "FR-WF-3:layer"
NO_TRAINING = "AC-A10:no_training"
NO_FLOOR = "FR-SG-9:no_floor"
PLACEHOLDER = "FR-RL-2:placeholder"


@dataclass
class StructureStats:
    residual_points: int = 0
    cells: int = 0
    objects: int = 0
    attached: int = 0
    cut: int = 0
    dropped: int = 0
    below_floor: int = 0
    thin: int = 0
    no_training: int = 0
    sparse_idx: list[int] = field(default_factory=list)  # points in cells FR-WF-2 rejects
    dropped_idx: list[int] = field(default_factory=list)  # points in cells FR-WF-7 removed
    trimmed_idx: list[int] = field(default_factory=list)  # points beyond their cell's FR-WF-3 percentiles

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("residual_points", "cells", "objects", "attached", "cut", "dropped",
                                              "below_floor", "thin", "no_training")}


def cell_size(book: RuleBook, density: float | None) -> float:
    """FR-WF-2: `waterfall.cell`, or one point spacing (rounded up to 0.05 m) if larger."""
    cell = float(book.value(params.CELL))
    if density and density > 0:
        spacing = math.ceil(20.0 / math.sqrt(density) - 1e-9) / 20.0
        cell = max(cell, spacing)
    return cell


def is_sparse(book: RuleBook, density: float | None, cell: float) -> bool:
    """FR-WF-2, FR-PN-3: fewer than `waterfall.sparse_points` returns expected per cell (or density unknown)."""
    if not density:
        return True
    return density * cell * cell < params.value(book, params.SPARSE_POINTS)


def lattice(st: Structure, cell: float) -> Placement:
    """FR-WF-2: the structure's cell lattice, on its frame. A templated structure's lattice is
    centred on the span axis (cell edges at v = cell/2 + k cell), so the centre row of cells
    lies between the chord lines of a symmetric span rather than reaching into them."""
    pl = st.placement
    if not st.spans:
        return Placement(pl.x, pl.y, pl.heading)
    x, y = pl.to_unit(0.0, -cell / 2)
    return Placement(float(x), float(y), pl.heading)


def build_objects(st: Structure, idx: np.ndarray, xyz: np.ndarray, holdout: np.ndarray, obstacles: Obstacles,
                  context: Context, cell: float, sparse: bool, book: RuleBook
                  ) -> tuple[list[WaterfallObject], StructureStats]:
    stats = StructureStats(residual_points=len(idx))
    if not len(idx):
        return [], stats
    pl = lattice(st, cell)
    a, b = pl.to_local(xyz[idx, 0], xyz[idx, 1])
    ij = np.column_stack([np.floor(a / cell), np.floor(b / cell)]).astype(np.int64)
    keys, inv, counts = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()

    # FR-WF-2: at least min_points, or one point touching a qualifying cell where density is sparse
    min_pts = params.value(book, params.MIN_POINTS)
    full = {(int(i), int(j)) for (i, j), n in zip(keys, counts, strict=True) if n >= min_pts}
    keep = []
    for k, ((i, j), n) in enumerate(zip(keys, counts, strict=True)):
        ok = n >= min_pts or (sparse and any((int(i) + di, int(j) + dj) in full
                                             for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj))
        if ok:
            keep.append(k)
        else:
            stats.sparse_idx += idx[inv == k].tolist()

    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(keys)))
    ends = np.r_[starts[1:], len(order)]
    centres = pl.to_unit((keys[:, 0] + 0.5) * cell, (keys[:, 1] + 0.5) * cell)
    floors, overs = cell_floor(context, centres[0], centres[1], cell, pl.heading)
    floors, overs = np.atleast_1d(floors), np.atleast_1d(overs)

    small = params.value(book, params.SMALL_CELL)
    gap = params.value(book, params.ATTACH_GAP, family=st.family)
    layer_gap = params.value(book, params.LAYER_GAP)
    child = st.family not in UNKNOWN
    hang_ids = _rule_flags(book, [HANG_MAX, HANG_FADE, *context.floor_rule_ids])
    thin_ids = _rule_flags(book, [MIN_THICKNESS])

    cells: list[WaterfallCell] = []
    for k in keep:
        i, j = int(keys[k, 0]), int(keys[k, 1])
        mine = idx[order[starts[k]:ends[k]]]
        z_all = xyz[mine, 2]
        parts = obstacles.over_cell(pl.x, pl.y, pl.heading, cell, i, j)
        free, blocked = free_layers(z_all, parts)  # FR-WF-7
        layers = [(sub, len(split) > 1) for layer in free
                  for split in [split_gaps(z_all, layer, layer_gap)] for sub in split]  # FR-WF-3
        if blocked.any():
            stats.dropped_idx += mine[blocked].tolist()
        if not layers:
            stats.dropped += 1
            continue
        for (lo, hi, m), gapped in layers:
            flags: list[str] = [LAYER] if gapped else []
            z = z_all[m]
            if holdout[mine[m]].all():
                flags.append(NO_TRAINING)
            # FR-WF-3: conservative levels on the 0.05 m quantum, from every return of the layer
            if len(z) < small:
                top, bm = float(z.max()), float(z.min())
            else:
                top, bm = float(np.percentile(z, 95)), float(np.percentile(z, 5))
            top, bm = float(quantize_up(top)), float(quantize_down(bm))
            cut = len(free) > 1 or bool(blocked.any()) or (top > hi and not gapped) or (bm < lo and not gapped)
            top, bm = min(top, hi), max(bm, lo)

            if child:  # FR-WF-5, D-010
                above = [(zl, kk) for zl, zh, kk in parts if zl >= top - EPS]
                if above:
                    zl, kk = min(above)
                    pr = obstacles.prisms[kk]
                    if pr.structure_id == st.id and pr.part != "waterfall" and zl - top <= gap + EPS:
                        top = zl
                        flags.append(ATTACHED)

            floor, over = float(floors[k]), bool(overs[k])
            if not math.isfinite(floor):
                floor = bm - book.value(HANG_MAX) - book.value(HANG_FADE)
                flags.append(NO_FLOOR)
            ext, bottom, top, hflags = hang(bm, top, floor, book)
            flags += hflags
            if top > hi:  # FR-WF-7: a top raised for thickness never enters a part above
                top, cut = hi, True
            if bottom < lo:  # FR-WF-7: the hang never enters a part below
                bottom, cut = lo, True
                ext = min(ext, max(0.0, bm - bottom))
            if top - bottom <= EPS:
                stats.dropped += 1
                stats.dropped_idx += mine[m].tolist()
                continue
            out = (z > top + EPS) | (z < bottom - EPS)
            if out.any():
                stats.trimmed_idx += mine[m][out].tolist()
            if cut:
                flags.append(CUT)
            if ext > 0:
                flags += hang_ids
            if THIN in flags or THIN_AT_FLOOR in flags or RAISED in flags:
                flags += thin_ids
            cells.append(WaterfallCell(i, j, round(top, 6), round(bm, 6), round(ext, 6), round(bottom, 6),
                                       round(floor, 6), over, int(m.sum()), _unique(flags)))

    objs = _objects(st, pl, cells, cell)
    stats.cells = len(cells)
    stats.objects = len(objs)
    stats.attached = sum(ATTACHED in c.flags for c in cells)
    stats.cut = sum(CUT in c.flags for c in cells)
    stats.below_floor = sum(BELOW_FLOOR in c.flags for c in cells)
    stats.thin = sum(THIN in c.flags or THIN_AT_FLOOR in c.flags or RAISED in c.flags for c in cells)
    stats.no_training = sum(NO_TRAINING in c.flags for c in cells)
    return objs, stats


def free_layers(z: np.ndarray, parts: list[tuple[float, float, int]]
                ) -> tuple[list[tuple[float, float, np.ndarray]], np.ndarray]:
    """FR-WF-7: the z intervals of a cell's column left free by the parts over it, as
    (low bound, high bound, mask of the returns in it) for every interval holding returns,
    bottom up, and the mask of returns inside a part's z range. Returns above and below a
    part become separate columns, so the cut-back never drops a measured side."""
    merged: list[list[float]] = []
    for zl, zh, _ in sorted(parts):
        if merged and zl <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], zh)
        else:
            merged.append([zl, zh])
    edges = [-math.inf] + [b for iv in merged for b in iv] + [math.inf]
    blocked = np.zeros(len(z), dtype=bool)
    for zl, zh in merged:
        blocked |= (z > zl + EPS) & (z < zh - EPS)
    out = []
    for lo, hi in zip(edges[::2], edges[1::2]):
        m = ~blocked & (z >= lo - EPS) & (z <= hi + EPS)
        if m.any():
            out.append((lo, hi, m))
    return out, blocked


def split_gaps(z: np.ndarray, layer: tuple[float, float, np.ndarray], gap: float
               ) -> list[tuple[float, float, np.ndarray]]:
    """FR-WF-3: a free layer whose returns leave a vertical gap longer than `gap` is two layers, split at
    the middle of the gap. A return from below shows the beam crossed the gap, so it is observed free;
    the upper layer's hang (at most waterfall.hang_max, under half the gap) never reaches the split."""
    lo, hi, m = layer
    idx = np.flatnonzero(m)
    zs = np.sort(z[idx])
    cuts = [float((a + b) / 2) for a, b in itertools.pairwise(zs) if b - a > gap]
    if not cuts:
        return [layer]
    edges = [lo, *cuts, hi]
    out = []
    for a, b in itertools.pairwise(edges):
        sub = np.zeros(len(z), dtype=bool)
        sub[idx] = (z[idx] >= a) & (z[idx] < b) if b < hi else (z[idx] >= a)
        if sub.any():
            out.append((a, b, sub))
    return out


def _objects(st: Structure, pl: Placement, cells: list[WaterfallCell], cell: float) -> list[WaterfallObject]:
    """FR-WF-5: 4-connected cells with overlapping levels form one object on the structure's lattice.
    A plan cell cut into layers by a part (FR-WF-7) has one cell per layer; two layers of one plan
    cell never join the same object, so each object keeps one cell per plan square. Joins run in
    (i, j, bottom) order."""
    cells = sorted(cells, key=lambda c: (c.i, c.j, c.bottom))
    at: dict[tuple[int, int], list[int]] = {}
    for n, c in enumerate(cells):
        at.setdefault((c.i, c.j), []).append(n)
    parent = list(range(len(cells)))
    plan = [{(c.i, c.j)} for c in cells]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n, c in enumerate(cells):
        for di, dj in ((1, 0), (0, 1)):
            for m in at.get((c.i + di, c.j + dj), []):
                if min(c.top, cells[m].top) - max(c.bottom, cells[m].bottom) <= EPS:
                    continue
                ra, rb = find(n), find(m)
                if ra == rb or plan[ra] & plan[rb]:
                    continue
                lo, hi = min(ra, rb), max(ra, rb)
                parent[hi] = lo
                plan[lo] |= plan[hi]
    groups: dict[int, list[WaterfallCell]] = {}
    for n, c in enumerate(cells):
        groups.setdefault(find(n), []).append(c)
    unknown = st.family in UNKNOWN
    out = []
    for g in groups.values():
        first = g[0]
        oid = stable_id("wf", st.id, first.i, first.j, round(first.bottom, 3), len(g))
        out.append(WaterfallObject(oid, None if unknown else st.id, "unknown" if unknown else "child",
                                   pl.x, pl.y, pl.heading, cell, g, measured(sum(c.points for c in g))))
    return sorted(out, key=lambda o: o.id)


def _rule_flags(book: RuleBook, ids: list[str]) -> list[str]:
    out = []
    for rid in ids:
        try:
            r = book.get(rid)
        except KeyError:
            continue
        out.append(rid)
        if r.placeholder:
            out.append(PLACEHOLDER)
    return _unique(out)


def _unique(xs: list[str]) -> list[str]:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
