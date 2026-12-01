"""Cells, levels, hang, cut-back and objects of one structure (FR-WF-2 to FR-WF-5, FR-WF-7).

Per cell, in order: levels from the points (FR-WF-3, D-011), cut the measured
span clear of every obstacle (FR-WF-7), attach a child's top to the parent part
just above it (FR-WF-5, D-010), hang (FR-SG-8) over the floor (FR-SG-9), and
raise the hung bottom clear of any obstacle below. Cells that touch edge to
edge with overlapping levels form one object.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from signer.model.provenance import measured
from signer.model.schema import UNKNOWN, Context, Structure, WaterfallCell, WaterfallObject
from signer.model.serialize import stable_id
from signer.rules.book import RuleBook
from signer.solids.floor import (
    BELOW_FLOOR,
    HANG_FADE,
    HANG_MAX,
    MIN_THICKNESS,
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


def build_objects(st: Structure, idx: np.ndarray, xyz: np.ndarray, holdout: np.ndarray, obstacles: Obstacles,
                  context: Context, cell: float, sparse: bool, book: RuleBook
                  ) -> tuple[list[WaterfallObject], StructureStats]:
    stats = StructureStats(residual_points=len(idx))
    if not len(idx):
        return [], stats
    pl = st.placement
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
    gap = params.value(book, params.ATTACH_GAP)
    child = st.family not in UNKNOWN
    hang_ids = _rule_flags(book, [HANG_MAX, HANG_FADE, *context.floor_rule_ids])
    thin_ids = _rule_flags(book, [MIN_THICKNESS])

    cells: list[WaterfallCell] = []
    for k in keep:
        i, j = int(keys[k, 0]), int(keys[k, 1])
        mine = idx[order[starts[k]:ends[k]]]
        z_all = xyz[mine, 2]
        flags: list[str] = []
        train = ~holdout[mine]
        z = z_all[train] if train.any() else z_all
        if not train.any():
            flags.append(NO_TRAINING)
        # FR-WF-3: conservative levels on the 0.05 m quantum
        if len(z) < small:
            top, bm = float(z.max()), float(z.min())
        else:
            top, bm = float(np.percentile(z, 95)), float(np.percentile(z, 5))
        top, bm = float(quantize_up(top)), float(quantize_down(bm))

        parts = obstacles.over_cell(pl.x, pl.y, pl.heading, cell, i, j)
        top, bm, cut, alive = _clear(top, bm, z_all, parts)
        if not alive:
            stats.dropped += 1
            stats.dropped_idx += mine.tolist()
            continue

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
        ext, bottom, hflags = hang(bm, top, floor, book)
        flags += hflags
        lowered = bottom
        for _ in range(len(parts) + 1):  # FR-WF-7: the hang never enters a part below
            hits = [zh for zl, zh, _ in parts if zl < top - EPS and zh > bottom + EPS]
            if not hits:
                break
            bottom = max(bottom, max(hits))
        if bottom != lowered:
            cut = True
            ext = min(ext, max(0.0, bm - bottom))
        if top - bottom <= EPS:
            stats.dropped += 1
            stats.dropped_idx += mine.tolist()
            continue
        if cut:
            flags.append(CUT)
        if ext > 0:
            flags += hang_ids
        if THIN in flags or THIN_AT_FLOOR in flags:
            flags += thin_ids
        cells.append(WaterfallCell(i, j, round(top, 6), round(bm, 6), round(ext, 6), round(bottom, 6),
                                   round(floor, 6), over, len(mine), _unique(flags)))

    objs = _objects(st, cells, cell)
    stats.cells = len(cells)
    stats.objects = len(objs)
    stats.attached = sum(ATTACHED in c.flags for c in cells)
    stats.cut = sum(CUT in c.flags for c in cells)
    stats.below_floor = sum(BELOW_FLOOR in c.flags for c in cells)
    stats.thin = sum(THIN in c.flags or THIN_AT_FLOOR in c.flags for c in cells)
    stats.no_training = sum(NO_TRAINING in c.flags for c in cells)
    return objs, stats


def _clear(top: float, bm: float, z: np.ndarray, parts: list[tuple[float, float, int]]):
    """FR-WF-7: cut the measured span [bm, top] off every part it enters, keeping the side with more points.
    (top, bm, cut, alive)."""
    cut = False
    for _ in range(len(parts) + 1):
        hits = [(zl, zh) for zl, zh, _ in parts if zl < top - EPS and zh > bm + EPS]
        if not hits:
            return top, bm, cut, True
        zl, zh = hits[0]
        below = int((z <= zl).sum())
        above = int((z >= zh).sum())
        if below == above == 0:
            return top, bm, True, False
        cut = True
        if below > above or (below == above and zl - bm > top - zh):
            top, bm = zl, min(bm, zl)
        else:
            bm, top = zh, max(top, zh)
    raise RuntimeError("FR-WF-7: cut-back did not converge")  # cannot happen: each cut clears one part


def _objects(st: Structure, cells: list[WaterfallCell], cell: float) -> list[WaterfallObject]:
    """FR-WF-5: 4-connected cells with overlapping levels form one object on the structure's lattice."""
    cells = sorted(cells, key=lambda c: (c.i, c.j))
    at = {(c.i, c.j): n for n, c in enumerate(cells)}
    parent = list(range(len(cells)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n, c in enumerate(cells):
        for di, dj in ((1, 0), (0, 1)):
            m = at.get((c.i + di, c.j + dj))
            if m is not None and min(c.top, cells[m].top) - max(c.bottom, cells[m].bottom) > EPS:
                ra, rb = find(n), find(m)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[WaterfallCell]] = {}
    for n, c in enumerate(cells):
        groups.setdefault(find(n), []).append(c)
    unknown = st.family in UNKNOWN
    pl = st.placement
    out = []
    for g in groups.values():
        first = g[0]
        oid = stable_id("wf", st.id, first.i, first.j, len(g))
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
