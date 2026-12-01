"""Model geometry for the gates: every template prism and waterfall column of a
model as a `Part`, with vertical-line queries on its convex volume.

Parts come from `signer.model.parts` (structure_prisms, waterfall_columns), the
one decomposition every lane uses (D-009).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from signer.model import parts as P
from signer.model.schema import Grid, SignerModel, Structure, WaterfallCell

LATTICE = 0.25  # m: plan sampling step of part footprints (AC-H3, AC-H9)


@dataclass
class Part:
    structure: Structure
    prism: P.Prism
    element: object  # Support, Span, Panel, Attachment, Footing or WaterfallObject
    cell: WaterfallCell | None
    verts: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray

    @property
    def id(self) -> str:
        return self.prism.mesh_id

    @property
    def kind(self) -> str:
        return self.prism.part

    @property
    def waterfall(self) -> bool:
        return self.cell is not None

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, float) @ self.normals.T - self.offsets[None, :]).max(axis=1)

    def vertical(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest z of the part on vertical lines at (x, y); NaN where the line misses."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        n, d = self.normals, self.offsets
        rhs = d[None, :] - x[:, None] * n[None, :, 0] - y[:, None] * n[None, :, 1]
        nz = n[:, 2]
        down, up, flat = nz < -1e-9, nz > 1e-9, np.abs(nz) <= 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = rhs / nz[None, :]
        zlo = np.where(down[None, :], bound, -np.inf).max(axis=1)
        zhi = np.where(up[None, :], bound, np.inf).min(axis=1)
        inside = np.all(np.where(flat[None, :], rhs >= -1e-9, True), axis=1)
        ok = inside & (zlo <= zhi + 1e-9) & np.isfinite(zlo) & np.isfinite(zhi)
        return np.where(ok, zlo, np.nan), np.where(ok, zhi, np.nan)

    def footprint_samples(self, step: float = LATTICE) -> tuple[np.ndarray, np.ndarray]:
        """Plan points covering the footprint: a lattice over the plan bounds plus every
        vertex nudged toward the centre, kept where the vertical line hits the part."""
        lo, hi = self.lo, self.hi
        nx = max(2, int(np.ceil((hi[0] - lo[0]) / step)) + 1)
        ny = max(2, int(np.ceil((hi[1] - lo[1]) / step)) + 1)
        e = 1e-6
        gx, gy = np.meshgrid(np.linspace(lo[0] + e, hi[0] - e, nx), np.linspace(lo[1] + e, hi[1] - e, ny))
        c = self.verts[:, :2].mean(axis=0)
        vx = self.verts[:, :2] + (c - self.verts[:, :2]) * 1e-4
        x = np.concatenate([gx.ravel(), vx[:, 0], [c[0]]])
        y = np.concatenate([gy.ravel(), vx[:, 1], [c[1]]])
        zlo, _ = self.vertical(x, y)
        ok = np.isfinite(zlo)
        return x[ok], y[ok]


def make_part(st: Structure, pr: P.Prism, element, cell=None) -> Part:
    v = pr.vertices()
    n, d = pr.planes()
    return Part(st, pr, element, cell, v, v.min(axis=0), v.max(axis=0), n, d)


def structure_parts(st: Structure, waterfall: bool = True) -> list[Part]:
    elements = {e.id: e for e in [*st.supports, *st.spans, *st.panels, *st.attachments, *st.footings]}
    out = [make_part(st, pr, elements.get(pr.element_id)) for pr in P.structure_prisms(st)]
    if waterfall:
        for obj in st.waterfall:
            for pr, cell in zip(P.waterfall_columns(obj, st.id), obj.cells):
                out.append(make_part(st, pr, obj, cell))
    return out


def model_parts(model: SignerModel, waterfall: bool = True) -> list[Part]:
    return [p for st in model.structures for p in structure_parts(st, waterfall)]


def box_pairs(parts: list[Part], pad: float = 0.0) -> list[tuple[int, int]]:
    """Index pairs of parts whose bounds overlap by more than -pad (sweep along x)."""
    if len(parts) < 2:
        return []
    lo = np.array([p.lo for p in parts])
    hi = np.array([p.hi for p in parts])
    order = np.argsort(lo[:, 0], kind="stable")
    out = []
    xs = lo[order, 0]
    for a_pos, a in enumerate(order):
        stop = np.searchsorted(xs, hi[a, 0] + pad, side="right")
        cand = order[a_pos + 1 : stop]
        if len(cand) == 0:
            continue
        ok = np.all((lo[cand] < hi[a] + pad) & (lo[a] < hi[cand] + pad), axis=1)
        out += [(int(min(a, b)), int(max(a, b))) for b in cand[ok]]
    return sorted(out)


class FastGrid:
    """Grid sampling with the array built once."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self.a = grid.array()

    def sample(self, x, y) -> np.ndarray:
        g = self.grid
        i, j = g.index(x, y)
        i = np.atleast_1d(i)
        j = np.atleast_1d(j)
        ok = (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny)
        out = np.full(i.shape, np.nan)
        out[ok] = self.a[j[ok], i[ok]]
        return out

    def bilinear(self, x, y) -> np.ndarray:
        g = self.grid
        if g.nx < 2 or g.ny < 2:
            return self.sample(x, y)
        fx = np.atleast_1d((np.asarray(x, float) - g.x0) / g.cell - 0.5)
        fy = np.atleast_1d((np.asarray(y, float) - g.y0) / g.cell - 0.5)
        i0 = np.clip(np.floor(fx).astype(int), 0, g.nx - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, g.ny - 2)
        tx = np.clip(fx - i0, 0.0, 1.0)
        ty = np.clip(fy - j0, 0.0, 1.0)
        a = self.a
        v = (a[j0, i0] * (1 - tx) + a[j0, i0 + 1] * tx) * (1 - ty) + (a[j0 + 1, i0] * (1 - tx) + a[j0 + 1, i0 + 1] * tx) * ty
        out = np.where(np.isfinite(v), v, self.sample(x, y))
        inside = (fx >= -0.5) & (fx < g.nx - 0.5) & (fy >= -0.5) & (fy < g.ny - 0.5)
        return np.where(inside, out, np.nan)
