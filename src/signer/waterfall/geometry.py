"""Geometry the waterfall stage needs: point-to-part distance, the vertical
extent of a convex part over a plan cell, and "inside a column" (FR-WF-1,
FR-WF-7, AC-H8)."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog

from signer.model.parts import Prism
from signer.model.parts import _edges
from signer.model.schema import WaterfallObject

PLAN_EPS = 1e-6  # a part must reach this far into a cell's plan square to count as over or under it


def near_distance(xyz: np.ndarray, prisms: list[Prism], reach: float) -> np.ndarray:
    """Smallest Prism.signed_distance of each point over the prisms; inf where no prism is within `reach`
    of the point's bounding box."""
    out = np.full(len(xyz), np.inf)
    if not len(xyz):
        return out
    for pr in prisms:
        lo, hi = pr.bounds()
        idx = np.flatnonzero(np.all((xyz >= lo - reach) & (xyz <= hi + reach), axis=1))
        if len(idx):
            out[idx] = np.minimum(out[idx], pr.signed_distance(xyz[idx]))
    return out


def separation(a: Prism, b: Prism) -> float:
    """Largest gap between two convex prisms over the separating axes (face normals of both and
    edge cross products): a lower bound of their distance, exact for face-to-face gaps, and <= 0
    when they touch or overlap. Unlike `parts.overlap_depth`, it never short-cuts on bounding boxes,
    whose gap understates the distance to a long member at an angle (FR-WF-5, AC-H4)."""
    va, vb = a.vertices(), b.vertices()
    cr = np.cross(_edges(a)[:, None, :], _edges(b)[None, :, :]).reshape(-1, 3)
    nrm = np.linalg.norm(cr, axis=1)
    ax = np.vstack([a.planes()[0], b.planes()[0], cr[nrm > 1e-9] / nrm[nrm > 1e-9, None]])
    pa, pb = va @ ax.T, vb @ ax.T
    return float(np.max(np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0))))


class Obstacles:
    """Convex parts a waterfall column may not enter (FR-WF-7): template prisms and finished columns."""

    def __init__(self, prisms: list[Prism] | None = None):
        self.prisms: list[Prism] = []
        self._planes: list[tuple[np.ndarray, np.ndarray]] = []
        self._lo: list[np.ndarray] = []
        self._hi: list[np.ndarray] = []
        self.owner: list[str] = []
        for pr in prisms or []:
            self.add(pr)

    def add(self, pr: Prism) -> None:
        lo, hi = pr.bounds()
        self.prisms.append(pr)
        self._planes.append(pr.planes())
        self._lo.append(lo)
        self._hi.append(hi)
        self.owner.append(pr.structure_id)

    def over_cell(self, ox: float, oy: float, heading: float, cell: float, i: int, j: int) -> list[tuple[float, float, int]]:
        """(z_low, z_high, index) of every part whose interior reaches into the plan square of cell (i, j)
        of the lattice at (ox, oy, heading), sorted by z_low then index."""
        if not self.prisms:
            return []
        c, s = math.cos(heading), math.sin(heading)
        A, B = np.array([c, s]), np.array([-s, c])
        a0, a1, b0, b1 = i * cell, (i + 1) * cell, j * cell, (j + 1) * cell
        corners = np.array([[ox, oy]]) + np.array([[a, b] for a in (a0, a1) for b in (b0, b1)]) @ np.vstack([A, B])
        clo, chi = corners.min(0), corners.max(0)
        lo, hi = np.array(self._lo), np.array(self._hi)
        cand = np.flatnonzero(np.all((lo[:, :2] < chi) & (hi[:, :2] > clo), axis=1))
        oa, ob = ox * A[0] + oy * A[1], ox * B[0] + oy * B[1]
        col = np.array([[A[0], A[1], 0.0], [-A[0], -A[1], 0.0], [B[0], B[1], 0.0], [-B[0], -B[1], 0.0]])
        cb = np.array([oa + a1 - PLAN_EPS, -(oa + a0 + PLAN_EPS), ob + b1 - PLAN_EPS, -(ob + b0 + PLAN_EPS)])
        out = []
        for k in cand:
            n, d = self._planes[k]
            rng = _z_range(np.vstack([n, col]), np.concatenate([d, cb]))
            if rng is not None:
                out.append((rng[0], rng[1], int(k)))
        out.sort()
        return out


def _z_range(a_ub: np.ndarray, b_ub: np.ndarray) -> tuple[float, float] | None:
    """Lowest and highest z of the polytope a_ub @ x <= b_ub; None when it is empty."""
    bounds = [(None, None)] * 3
    lo = linprog([0.0, 0.0, 1.0], A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if lo.status != 0:
        return None
    hi = linprog([0.0, 0.0, -1.0], A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if hi.status != 0:
        return None
    return round(float(lo.x[2]), 9), round(float(hi.x[2]), 9)


def in_columns(xyz: np.ndarray, obj: WaterfallObject, tol: float) -> np.ndarray:
    """AC-H8: points inside a cell's plan square with z in [bottom - tol, top + tol]."""
    if not len(xyz) or not obj.cells:
        return np.zeros(len(xyz), dtype=bool)
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    dx, dy = xyz[:, 0] - obj.x, xyz[:, 1] - obj.y
    i = np.floor((c * dx + s * dy) / obj.cell).astype(np.int64)
    j = np.floor((-s * dx + c * dy) / obj.cell).astype(np.int64)
    keys = np.array([(cl.i, cl.j) for cl in obj.cells], dtype=np.int64)
    bottom = np.array([cl.bottom for cl in obj.cells])
    top = np.array([cl.top for cl in obj.cells])
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys, bottom, top = keys[order], bottom[order], top[order]
    code = keys[:, 0] * (1 << 32) + keys[:, 1]
    q = i * (1 << 32) + j
    pos = np.clip(np.searchsorted(code, q), 0, len(code) - 1)
    hit = code[pos] == q
    return hit & (xyz[:, 2] >= bottom[pos] - tol) & (xyz[:, 2] <= top[pos] + tol)
