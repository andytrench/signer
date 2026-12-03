"""Levels of detail 1 and 2 as model geometry (FR-AS-1, AC-P3), and real-time embedding.

Pure geometry on template prisms and waterfall cells; `signer.solids.generate`
turns the results into meshes. Every coarser part is a convex prism or a
waterfall object that contains the finer parts it replaces, so a coarse
obstruction answer is conservative:

- Level 1: each truss span's nodes, chords, verticals, diagonals and struts
  become four closed chord-plane slabs (front and back faces at full node
  thickness, top and bottom between them); tubes, supports, panels,
  attachments, footings and other parts are kept. Waterfall is regridded to
  about 1 m cells.
- Level 2: each span is one box and each support one box (in the structure
  frame), panels are kept, footings and attachments are boxes already, and
  every other part becomes its own oriented bounding box. Waterfall is
  regridded to about 2 m cells.

Regridding merges `f = round(size / cell)` fine cells per side, so a coarse
cell covers its fine cells exactly. Per coarse plan square, fine intervals
whose vertical gap is under one coarse cell merge into one column from the
lowest bottom to the highest top; the top then rounds up and the bottom down
to `LOD_ZSTEP`, so the stepped walls split at fewer heights. A merged column
whose bottom would lie below the clearance floor of its larger footprint
(FR-SG-8, FR-SG-9) is not merged: its fine cells are kept at their native
size. A rounded bottom that would cross that floor keeps its exact value. So
coarsening never pushes geometry below the floor and never shrinks it.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np

from signer.model import parts as P
from signer.model.schema import Span, Structure, WaterfallCell, WaterfallObject

LOD_CELL = {1: 1.0, 2: 2.0}  # target waterfall cell size per level (FR-AS-1)
LOD_ZSTEP = {1: 0.25, 2: 0.5}  # coarse tops round up and bottoms down to this step, so walls have fewer levels
EMBED = 0.005  # real-time profile: members reach this far into the node they end on (no visible seam)
EMBED_PARTS = ("chord", "web", "strut", "tube")
FLOOR_TOL = 1e-6

FloorFn = Callable[[np.ndarray, np.ndarray, float, float], np.ndarray]  # (xs, ys, size, heading) -> floors, NaN unknown


# ----------------------------------------------------------------- real-time embedding


def along_member(pr: P.Prism) -> P.Prism:
    """The same box re-expressed with its longest side as the extrusion axis, so uv0 runs along the member
    (FR-AS-4) and its caps are its ends. Prisms that are not boxes with square caps are unchanged."""
    if len(pr.profile) != 4:
        return pr
    w = pr.w / np.linalg.norm(pr.w)
    if any(abs(abs(float(n @ w)) - np.linalg.norm(n)) > 1e-9 for n in (pr.start[1], pr.end[1])):
        return pr
    v = pr.vertices()
    axes = [pr.e1 / np.linalg.norm(pr.e1), pr.e2 / np.linalg.norm(pr.e2), w]
    if any(abs(float(axes[i] @ axes[j])) > 1e-9 for i, j in ((0, 1), (0, 2), (1, 2))):
        return pr
    if any(len(np.unique(np.round(pr.profile[:, k], 9))) != 2 for k in (0, 1)):
        return pr  # not a rectangle in (e1, e2)
    proj = np.column_stack([v @ a for a in axes])
    lo, hi = proj.min(0), proj.max(0)
    half = (hi - lo) / 2
    long = int(np.argmax(half[[2, 0, 1]]))  # ties keep the current axis
    long = (2, 0, 1)[long]
    if long == 2:
        return pr
    order = (1, 2, 0) if long == 0 else (2, 0, 1)
    centre = sum(((lo[i] + hi[i]) / 2) * axes[i] for i in range(3))
    return P.box_prism(pr.element_id, pr.structure_id, pr.part, pr.layer, pr.material, pr.index, centre,
                       axes[order[0]], axes[order[1]], axes[order[2]],
                       half[order[0]], half[order[1]], half[order[2]])


def embedded(prisms: list[P.Prism], embed: float = EMBED) -> list[P.Prism]:
    """Real-time profile only: span members whose caps lie on node faces are lengthened by `embed`
    at both ends, so they sink into the node and no seam shows (Export profiles, real-time). Their
    sections are smaller than the node faces, so no faces become coplanar. Boxes are first turned
    so their caps are their ends (`along_member`)."""
    prisms = [along_member(pr) for pr in prisms]
    out = []
    for pr in prisms:
        if pr.part in EMBED_PARTS and pr.layer == "S3":
            (p0, n0), (p1, n1) = pr.start, pr.end
            n0u, n1u = n0 / np.linalg.norm(n0), n1 / np.linalg.norm(n1)
            pr = dataclasses.replace(pr, start=(p0 + embed * n0u, n0), end=(p1 + embed * n1u, n1))
        out.append(pr)
    return out


# ----------------------------------------------------------------- boxes in frames


def _box_from_bounds(st: Structure, element_id: str, part: str, layer: str, material: str, index: int,
                     lo: np.ndarray, hi: np.ndarray, axes: tuple[np.ndarray, np.ndarray, np.ndarray],
                     origin: np.ndarray) -> P.Prism:
    mid = (lo + hi) / 2
    centre = origin + mid[0] * axes[0] + mid[1] * axes[1] + mid[2] * axes[2]
    h = np.maximum((hi - lo) / 2, 1e-4)
    return P.box_prism(element_id, st.id, part, layer, material, index, centre, axes[0], axes[1], axes[2],
                       h[0], h[1], h[2])


def structure_box(st: Structure, prisms: list[P.Prism], element_id: str, part: str, layer: str, material: str,
                  index: int = -1) -> P.Prism:
    """The box in the structure frame (u, v, z) bounding `prisms`."""
    o, U, V, Z = P.frame_axes(st.placement)
    v = np.vstack([p.vertices() for p in prisms]) - o
    local = np.column_stack([v @ U, v @ V, v @ Z])
    return _box_from_bounds(st, element_id, part, layer, material, index, local.min(0), local.max(0), (U, V, Z), o)


def oriented_box(st: Structure, pr: P.Prism) -> P.Prism:
    """A prism's bounding box in its own frame (e1, e2, w); a box prism with square caps is unchanged."""
    axes = (pr.e1, pr.e2, pr.w)
    v = pr.vertices() - pr.origin
    local = np.column_stack([v @ a for a in axes])
    return _box_from_bounds(st, pr.element_id, pr.part, pr.layer, pr.material, pr.index,
                            local.min(0), local.max(0), axes, pr.origin)


def _local_box(st: Structure, element_id, part, layer, material, index, u0, u1, v0, v1, z0, z1) -> P.Prism:
    o, U, V, Z = P.frame_axes(st.placement)
    return _box_from_bounds(st, element_id, part, layer, material, index, np.array([u0, v0, z0]),
                            np.array([u1, v1, z1]), (U, V, Z), o)


def truss_slabs(st: Structure, sp: Span) -> list[P.Prism]:
    """Level 1 of a truss span: front and back chord-plane slabs holding the node rows, chords, verticals
    and diagonals of each face, and top and bottom slabs between them holding the struts (FR-AS-1)."""
    s = sp.node
    zt, zb = sp.top_z - s / 2, sp.top_z - sp.depth + s / 2
    vf = sp.width / 2 - s / 2
    u0, u1 = sp.u_start - s / 2, sp.u_end + s / 2
    mat = "galvanized_steel"
    out = [
        _local_box(st, sp.id, "chord", "S3", mat, 0, u0, u1, vf - s / 2, vf + s / 2, zb - s / 2, zt + s / 2),
        _local_box(st, sp.id, "chord", "S3", mat, 1, u0, u1, -vf - s / 2, -vf + s / 2, zb - s / 2, zt + s / 2),
    ]
    if vf - s / 2 > -vf + s / 2 + 1e-6:
        out.append(_local_box(st, sp.id, "chord", "S3", mat, 2, u0, u1, -vf + s / 2, vf - s / 2, zt - s / 2, zt + s / 2))
        out.append(_local_box(st, sp.id, "chord", "S3", mat, 3, u0, u1, -vf + s / 2, vf - s / 2, zb - s / 2, zb + s / 2))
    return out


def template_prisms(st: Structure, level: int) -> list[P.Prism]:
    """The structure's template parts at level 0, 1 or 2 (FR-AS-1)."""
    base = P.structure_prisms(st)
    if level == 0:
        return base
    if level not in (1, 2):
        raise ValueError(f"no template level {level}")
    by_element: dict[str, list[P.Prism]] = {}
    for pr in base:
        by_element.setdefault(pr.element_id, []).append(pr)
    spans = {sp.id: sp for sp in st.spans}
    supports = {su.id for su in st.supports}
    out: list[P.Prism] = []
    for eid, prs in by_element.items():
        if level == 1:
            sp = spans.get(eid)
            out += truss_slabs(st, sp) if sp is not None and sp.kind == "truss" else prs
        elif eid in spans:
            part = "tube" if spans[eid].kind == "tube" else "chord"
            out.append(structure_box(st, prs, eid, part, "S3", prs[0].material))
        elif eid in supports:
            out.append(structure_box(st, prs, eid, prs[0].part, prs[0].layer, prs[0].material))
        else:
            out += [pr if pr.part == "panel" else oriented_box(st, pr) for pr in prs]
    return out


# ----------------------------------------------------------------- waterfall regrid


def _merge(cells: list[WaterfallCell], gap: float) -> list[list[WaterfallCell]]:
    """Group cells whose intervals overlap or lie within `gap` of each other vertically."""
    groups: list[list[WaterfallCell]] = []
    top = -math.inf
    for c in sorted(cells, key=lambda c: (c.bottom, c.top, c.i, c.j)):
        if groups and c.bottom <= top + gap + 1e-9:
            groups[-1].append(c)
            top = max(top, c.top)
        else:
            groups.append([c])
            top = c.top
    return groups


def _round_up(x: float, step: float) -> float:
    return math.ceil(x / step - 1e-9) * step + 0.0


def _round_down(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step + 0.0


def regrid(obj: WaterfallObject, size: float, floor: FloorFn | None = None,
           fills: list[tuple[int, int, float, float]] = (), zstep: float = 0.0) -> tuple[WaterfallObject,
                                                                                         WaterfallObject | None]:
    """(coarse object, object of the fine cells kept at native size or None) for a target cell size.

    Coarse cells carry the highest top and lowest bottom of the fine cells they merge (FR-AS-1).
    `fills` are the (i, j, bottom, top) voxels level 0 added to stay manifold (FR-SG-7, D-014); they
    count as cells, so the coarse level contains them too."""
    cells = [c for c in obj.cells if c.top > c.bottom]
    cells += [WaterfallCell(i, j, z1, z0, 0.0, z0, -math.inf, False, 0, ["FR-SG-7:filled"]) for i, j, z0, z1 in fills]
    f = max(1, round(size / obj.cell))
    if f == 1:
        return dataclasses.replace(obj, cells=list(cells)), None
    cf = f * obj.cell
    ca, sa = math.cos(obj.heading), math.sin(obj.heading)
    squares: dict[tuple[int, int], list[WaterfallCell]] = {}
    for c in cells:
        squares.setdefault((c.i // f, c.j // f), []).append(c)
    coarse, fine = [], []
    keys = sorted(squares)
    a = (np.array([k[0] for k in keys], float) + 0.5) * cf
    b = (np.array([k[1] for k in keys], float) + 0.5) * cf
    floors = (np.asarray(floor(obj.x + a * ca - b * sa, obj.y + a * sa + b * ca, cf, obj.heading), float)
              if floor is not None and keys else np.full(len(keys), np.nan))
    for (ci, cj), fl in zip(keys, floors.tolist(), strict=True):
        for group in _merge(squares[(ci, cj)], cf):
            bottom = min(c.bottom for c in group)
            top = max(c.top for c in group)
            if math.isfinite(fl) and bottom < fl - FLOOR_TOL:
                fine += group
                continue
            if zstep > 0:
                top = max(top, _round_up(top, zstep))
                low = min(bottom, _round_down(bottom, zstep))
                if not math.isfinite(fl) or low >= fl - FLOOR_TOL:
                    bottom = low
            coarse.append(WaterfallCell(
                i=ci, j=cj, top=top, bottom_measured=min(c.bottom_measured for c in group),
                extension=0.0, bottom=bottom, floor=fl if math.isfinite(fl) else min(c.floor for c in group),
                over_envelope=any(c.over_envelope for c in group), points=sum(c.points for c in group),
                flags=[f"FR-AS-1:regrid_{f}"]))
    fine_obj = dataclasses.replace(obj, cells=fine) if fine else None
    return dataclasses.replace(obj, cell=cf, cells=coarse), fine_obj
