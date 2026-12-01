"""Candidate selection, connected components and cluster geometry (FR-EV-2, FR-EV-3, FR-EV-5)."""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from signer.evidence import params
from signer.model.points import PointSet

GROUND_CLASS = 2
ABSORB_PASSES = 4
ROOF_NEIGHBOURS = 8
ROOF_TOL = 0.25  # m, RMS of a 3x3 patch of cell tops on a roof plane (scan noise, rooftop clutter)


def candidates(points: PointSet, has: np.ndarray, book) -> np.ndarray:
    """Sorted indices of object candidates: above the surface and not vendor ground (FR-IN-3)."""
    lo = params.value(book, "evidence.candidate_has")
    hi_ground = params.value(book, "evidence.ground_has")
    ground = points.classification == GROUND_CLASS
    ok = np.isfinite(has) & (has >= lo) & (~ground | (has > hi_ground))
    return np.flatnonzero(ok)


def components(xyz: np.ndarray, outside: np.ndarray, book) -> np.ndarray:
    """Component label per candidate (FR-EV-2).

    Points link within `evidence.link` in 3D. Beside the road (outside the
    travel envelope) points also link within `evidence.column_xy` in plan and
    `evidence.column_dz` vertically, so a sparse post or leg, which airborne
    lidar sees only as a few returns on its sides, stays with what it carries.
    Labels are numbered by first candidate index, so they do not depend on
    anything but the input order of the (sorted) candidates.
    """
    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=int)
    pairs = [cKDTree(xyz).query_pairs(params.value(book, "evidence.link"), output_type="ndarray")]
    out_idx = np.flatnonzero(outside)
    if len(out_idx) > 1:
        cp = cKDTree(xyz[out_idx, :2]).query_pairs(params.value(book, "evidence.column_xy"), output_type="ndarray")
        if len(cp):
            dz = np.abs(xyz[out_idx[cp[:, 0]], 2] - xyz[out_idx[cp[:, 1]], 2])
            cp = cp[dz <= params.value(book, "evidence.column_dz")]
            pairs.append(out_idx[cp])
    return _label(n, np.vstack(pairs) if pairs else np.zeros((0, 2), int))


def absorb_fragments(xyz: np.ndarray, lab: np.ndarray, book) -> np.ndarray:
    """Join each fragment (fewer than `evidence.noise_points` returns) to the nearest
    larger component within `evidence.absorb_radius`: sparse returns on a truck
    side or a truss leg belong to the object next to them, not to noise."""
    out = lab.copy()
    for _ in range(ABSORB_PASSES):  # a fragment next to an absorbed fragment joins on the next pass
        if len(out) == 0:
            return out
        counts = np.bincount(out)
        small = counts[out] < params.value(book, "evidence.noise_points")
        big = np.flatnonzero(~small)
        frag = np.flatnonzero(small)
        if len(big) == 0 or len(frag) == 0:
            return out
        d, k = cKDTree(xyz[big]).query(xyz[frag], k=1,
                                       distance_upper_bound=params.value(book, "evidence.absorb_radius"))
        hit = np.isfinite(d)
        if not hit.any():
            return out
        order = np.lexsort((frag[hit], d[hit], out[frag[hit]]))  # per fragment: closest first, ties by index
        fl, tgt = out[frag[hit]][order], out[big[k[hit]]][order]
        first = np.r_[True, fl[1:] != fl[:-1]]
        prev = out.copy()
        for f, t in zip(fl[first].tolist(), tgt[first].tolist()):
            out[prev == f] = t
    return out


def _label(n: int, pairs: np.ndarray) -> np.ndarray:
    pairs = pairs.reshape(-1, 2)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    first = np.full(lab.max() + 1, n)
    np.minimum.at(first, lab, np.arange(n))
    rank = np.empty_like(first)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[lab]


# ----------------------------------------------------------------- geometry


def pca(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns) of the covariance."""
    if len(xyz) < 2:
        return np.zeros(xyz.shape[1]), np.eye(xyz.shape[1])
    c = np.cov((xyz - xyz.mean(0)).T)
    w, v = np.linalg.eigh(c)
    order = np.argsort(w)[::-1]
    return np.maximum(w[order], 0.0), v[:, order]


def shape_features(xyz: np.ndarray) -> dict[str, float]:
    """Linearity, planarity, scatter (FR-EV-3) from 3D eigenvalues."""
    w, v = pca(xyz)
    if w[0] <= 1e-12:
        return {"linearity": 0.0, "planarity": 0.0, "scatter": 0.0, "upright": 0.0}
    return {
        "linearity": float((w[0] - w[1]) / w[0]),
        "planarity": float((w[1] - w[2]) / w[0]),
        "scatter": float(w[2] / w[0]),
        "upright": float(abs(v[2, 0])),  # 1: the main axis is vertical
    }


def plane_rms(xyz: np.ndarray) -> float:
    """RMS distance to the best-fit plane (sqrt of the smallest eigenvalue)."""
    w, _ = pca(xyz)
    return float(np.sqrt(w[-1])) if len(xyz) >= 3 else 0.0


def line_features(xyz: np.ndarray) -> dict[str, float]:
    """Plan line fit with a quadratic vertical profile: a catenary is linear in plan (FR-EV-5)."""
    xy = xyz[:, :2]
    w, v = pca(xy)
    if len(xyz) < 3 or w[0] <= 1e-12:
        return {"plan_linearity": 0.0, "length": 0.0, "cross_section": 0.0}
    d = xy - xy.mean(0)
    a = d @ v[:, 0]
    b = d @ v[:, 1]
    z = xyz[:, 2]
    if len(xyz) >= 4 and np.ptp(a) > 1e-6:
        coef = np.polyfit(a, z, 2)
        rz = z - np.polyval(coef, a)
    else:
        rz = z - z.mean()
    cross = max(float(np.percentile(np.abs(b - np.median(b)), 95)), float(np.percentile(np.abs(rz), 95)))
    return {
        "plan_linearity": float((w[0] - w[1]) / w[0]),
        "length": float(np.ptp(a)),
        "cross_section": 2.0 * cross,
    }


def min_rect(xy: np.ndarray) -> tuple[float, float, float]:
    """Oriented minimum-area rectangle: (width, length, heading of the long side)."""
    if len(xy) == 0:
        return 0.0, 0.0, 0.0
    pts = np.unique(np.round(xy, 3), axis=0)
    hull = pts
    if len(pts) >= 3:
        try:
            hull = pts[ConvexHull(pts).vertices]
        except QhullError:
            hull = pts
    best = None
    if len(hull) >= 2:
        edges = np.roll(hull, -1, axis=0) - hull
        angles = np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), math.pi / 2), 9))
    else:
        angles = np.array([0.0])
    for th in angles:
        c, s = math.cos(th), math.sin(th)
        u = hull @ np.array([c, s])
        v = hull @ np.array([-s, c])
        du, dv = float(np.ptp(u)), float(np.ptp(v))
        area = du * dv
        if best is None or area < best[0] - 1e-9:
            best = (area, du, dv, th)
    _, du, dv, th = best
    if du >= dv:
        return dv, du, float(th)
    return du, dv, float(th + math.pi / 2)


def hull_area(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return 0.0
    try:
        return float(ConvexHull(xy).volume)
    except QhullError:
        return 0.0


def top_cells(xyz: np.ndarray, cell: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Highest return per plan cell: (i, j, z)."""
    ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.lexsort((-xyz[:, 2], key))
    k = key[order]
    first = order[np.r_[True, k[1:] != k[:-1]]]
    return ij[first, 0], ij[first, 1], xyz[first, 2]


def roof_share(xyz: np.ndarray, cell: float = 1.0, tol: float = ROOF_TOL) -> float:
    """Share of top cells whose 3x3 neighbourhood of tops is planar within `tol` RMS."""
    i, j, z = top_cells(xyz, cell)
    if len(z) < 9:
        return 0.0
    lut = {(int(a), int(b)): float(c) for a, b, c in zip(i, j, z)}
    good = 0
    total = 0
    for a, b in zip(i.tolist(), j.tolist()):
        nb = [(a + da, b + db) for da in (-1, 0, 1) for db in (-1, 0, 1) if (a + da, b + db) in lut]
        if len(nb) < ROOF_NEIGHBOURS:  # interior cells only: eaves and walls are not roof
            continue
        total += 1
        A = np.array([[p[0], p[1], 1.0] for p in nb])
        zz = np.array([lut[p] for p in nb])
        coef, *_ = np.linalg.lstsq(A, zz, rcond=None)
        if math.sqrt(float(np.mean((A @ coef - zz) ** 2))) <= tol:
            good += 1
    return good / total if total else 0.0


def top_plane(xyz: np.ndarray, cell: float = 1.0) -> tuple[float, float]:
    """Least-squares plane through the per-cell tops: (|n_z|, RMS residual)."""
    i, j, z = top_cells(xyz, cell)
    if len(z) < 3:
        return 0.0, float("inf")
    A = np.column_stack([i * cell, j * cell, np.ones(len(z))])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    rms = math.sqrt(float(np.mean((A @ coef - z) ** 2)))
    nz = 1.0 / math.sqrt(coef[0] ** 2 + coef[1] ** 2 + 1.0)
    return nz, rms


# ----------------------------------------------------------------- wire chaining (FR-EV-5)


def is_wire(xyz: np.ndarray, book) -> tuple[bool, dict[str, float]]:
    f = line_features(xyz)
    ok = (
        f["length"] > params.value(book, "wire.length_min")
        and f["plan_linearity"] > params.value(book, "wire.linearity_min")
        and f["cross_section"] < params.value(book, "wire.cross_max")
    )
    return ok, f


def chain_wires(xyz: np.ndarray, has: np.ndarray, lab: np.ndarray, book) -> tuple[np.ndarray, set[int]]:
    """Merge wire fragments that a 1 m link breaks apart (sparse conductor returns).

    Small or thin elevated components are re-linked at `wire.chain_link`; a
    chained group whose union passes the wire test becomes one component.
    Returns the new labels and the set of labels that are chained wires.
    """
    if len(lab) == 0:
        return lab, set()
    low = params.value(book, "band.roadside_low")
    noise = params.value(book, "evidence.noise_points")
    cross_max = params.value(book, "wire.cross_max")
    order = np.argsort(lab, kind="stable")
    starts = np.flatnonzero(np.r_[True, lab[order][1:] != lab[order][:-1]])
    groups = np.split(order, starts[1:])
    chainable = np.zeros(len(lab), dtype=bool)
    for g in groups:
        if has[g].min() < low:
            continue
        if len(g) < noise:
            chainable[g] = True
            continue
        f = line_features(xyz[g])
        if f["plan_linearity"] > params.value(book, "wire.linearity_min") and f["cross_section"] < cross_max:
            chainable[g] = True
    idx = np.flatnonzero(chainable)
    if len(idx) < 2:
        return lab, set()
    pairs = cKDTree(xyz[idx]).query_pairs(params.value(book, "wire.chain_link"), output_type="ndarray")
    sup = _label(len(idx), pairs)
    out = lab.copy()
    wires: set[int] = set()
    for s in np.unique(sup):
        members = idx[sup == s]
        if len(np.unique(lab[members])) < 2:
            continue
        ok, _ = is_wire(xyz[members], book)
        if ok:
            target = int(lab[members].min())
            out[members] = target
            wires.add(target)
    return out, wires
