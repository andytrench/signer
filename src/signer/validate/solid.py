"""Native solid checks FR-SV-1 to FR-SV-6 on one Mesh (section 7, AC-H1).

`check_solid` returns sorted violation codes, empty for a valid closed solid:

- FR-SV-1:empty, FR-SV-1:open_edge (an undirected edge in fewer than two triangles)
- FR-SV-2:nonmanifold_edge (more than two triangles), FR-SV-2:nonmanifold_vertex (more than one fan)
- FR-SV-3:inconsistent_winding (two triangles run an edge the same way), FR-SV-3:negative_volume
- FR-SV-4:self_intersection (Moller-style triangle-triangle test between triangles that share no
  vertex; touching at a point, along a segment, or along opposite-facing coplanar faces is
  not an intersection)
- FR-SV-5:degenerate_face (area < 1e-8 m^2), FR-SV-5:duplicate_vertex (< 1 mm apart),
  FR-SV-5:short_edge (< 1 mm), FR-SV-5:t_junction (a vertex on the interior of an edge)
- FR-SV-6:multiple_components

`solid_violations` returns the same codes with counts. Everything is vectorised with
numpy and pruned with a uniform grid, so 40k triangles take well under a second.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MIN_AREA = 1e-8  # m^2
MIN_DIST = 1e-3  # m: duplicate vertices and short edges
T_TOL = 1e-5  # m: a vertex this close to the interior of an edge is a T-junction
PLANE_EPS = 1e-9  # m: signed distance treated as on the plane
OVERLAP_TOL = 1e-7  # m: shared segment length that counts as an intersection


def check_solid(mesh) -> list[str]:
    """FR-SV-1 to FR-SV-6 violation codes of one closed mesh (empty when valid)."""
    return sorted(solid_violations(mesh))


def solid_violations(mesh) -> dict[str, int]:
    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    out: dict[str, int] = {}

    def add(code: str, n: int) -> None:
        if n > 0:
            out[code] = out.get(code, 0) + int(n)

    if len(f) == 0 or len(v) == 0:
        return {"FR-SV-1:empty": 1}
    if f.min() < 0 or f.max() >= len(v):
        return {"FR-SV-1:bad_index": 1}
    used = np.unique(f)
    v = v - v[used].mean(axis=0)  # centred for numerical stability
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    degenerate = repeated | (area < MIN_AREA)
    add("FR-SV-5:degenerate_face", int(degenerate.sum()))

    # edges: directed (a, b) per face corner k -> k+1
    a = f.reshape(-1)
    b = f[:, [1, 2, 0]].reshape(-1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * len(v) + hi
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    add("FR-SV-1:open_edge", int((counts == 1).sum()))
    add("FR-SV-2:nonmanifold_edge", int((counts > 2).sum()))
    forward = a < b
    fwd_count = np.bincount(inv, weights=forward, minlength=len(uniq))
    pair = counts == 2
    add("FR-SV-3:inconsistent_winding", int((pair & (fwd_count != 1)).sum()))

    ue_lo, ue_hi = uniq // len(v), uniq % len(v)
    elen = np.linalg.norm(v[ue_hi] - v[ue_lo], axis=1)
    add("FR-SV-5:short_edge", int(((elen < MIN_DIST) & (ue_lo != ue_hi)).sum()))

    add("FR-SV-2:nonmanifold_vertex", _pinched_vertices(f, a, inv, counts))

    tree = cKDTree(v[used])
    add("FR-SV-5:duplicate_vertex", len(tree.query_pairs(MIN_DIST)))
    add("FR-SV-5:t_junction", _t_junctions(v, used, tree, ue_lo, ue_hi, elen))

    # FR-SV-6: components over vertices joined by face edges
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v)))
    _, labels = connected_components(g, directed=False)
    add("FR-SV-6:multiple_components", max(0, len(np.unique(labels[used])) - 1))

    vol = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)
    if vol <= 0:
        add("FR-SV-3:negative_volume", 1)

    add("FR-SV-4:self_intersection", _self_intersections(v, f, ~degenerate))
    return out


def _pinched_vertices(f, a, inv, counts) -> int:
    """Vertices whose incident triangles form more than one fan (FR-SV-2).

    Corner nodes (face, vertex) are joined across every two-triangle edge at both of the
    edge's vertices; a vertex is pinched when its corners fall in more than one group.
    Directed edge e = 3*face + k runs from corner e to corner 3*face + (k+1) % 3."""
    n = 3 * len(f)
    start = np.arange(n)
    end = (start // 3) * 3 + (start % 3 + 1) % 3
    order = np.argsort(inv, kind="stable")
    sinv = inv[order]
    first = np.flatnonzero(np.r_[True, sinv[1:] != sinv[:-1]])
    two = first[counts[sinv[first]] == 2]
    x, y = order[two], order[two + 1]
    same = a[x] == a[y]  # same direction: mis-wound (FR-SV-3) but still adjacent
    r = np.concatenate([start[x], end[x]])
    c = np.concatenate([np.where(same, start[y], end[y]), np.where(same, end[y], start[y])])
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    pairs = np.unique(np.column_stack([f.reshape(-1), lab]), axis=0)
    return int((np.bincount(pairs[:, 0]) > 1).sum())


def _t_junctions(v, used, tree, ue_lo, ue_hi, elen) -> int:
    keep = elen >= MIN_DIST
    if not keep.any():
        return 0
    lo, hi, ln = ue_lo[keep], ue_hi[keep], elen[keep]
    mid = (v[lo] + v[hi]) / 2
    hits = tree.query_ball_point(mid, ln / 2 + T_TOL)
    sizes = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
    if sizes.sum() == 0:
        return 0
    eidx = np.repeat(np.arange(len(lo)), sizes)
    vidx = used[np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if len(h)])]
    ok = (vidx != lo[eidx]) & (vidx != hi[eidx])
    eidx, vidx = eidx[ok], vidx[ok]
    a, b = v[lo[eidx]], v[hi[eidx]]
    d = b - a
    t = np.einsum("ij,ij->i", v[vidx] - a, d) / np.einsum("ij,ij->i", d, d)
    proj = a + t[:, None] * d
    dist = np.linalg.norm(v[vidx] - proj, axis=1)
    inner = (t * ln[eidx] > MIN_DIST / 2) & ((1 - t) * ln[eidx] > MIN_DIST / 2)
    hit = inner & (dist < T_TOL)
    return len(np.unique(vidx[hit]))


# ----------------------------------------------------------------- FR-SV-4


def candidate_pairs(lo: np.ndarray, hi: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """(k, 2) index pairs i < j whose axis-aligned boxes overlap (within pad), via a uniform grid."""
    n = len(lo)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    lo = lo - pad
    hi = hi + pad
    size = (hi - lo).max(axis=1)
    cell = max(float(np.median(size)), 1e-3)
    origin = lo.min(axis=0)
    while True:
        i0 = np.floor((lo - origin) / cell).astype(np.int64)
        i1 = np.floor((hi - origin) / cell).astype(np.int64)
        span = i1 - i0 + 1
        per = span.prod(axis=1)
        if per.sum() <= 16 * n + 1024:
            break
        cell *= 2.0
    owner = np.repeat(np.arange(n), per)
    local = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
    sx, sy = span[owner, 0], span[owner, 1]
    cx = i0[owner, 0] + local % sx
    cy = i0[owner, 1] + (local // sx) % sy
    cz = i0[owner, 2] + local // (sx * sy)
    dims = i1.max(axis=0) + 2
    ckey = (cz * dims[1] + cy) * dims[0] + cx
    order = np.lexsort((owner, ckey))
    ckey, owner = ckey[order], owner[order]
    start = np.flatnonzero(np.r_[True, ckey[1:] != ckey[:-1]])
    end = np.r_[start[1:], len(ckey)]
    gend = np.repeat(end, end - start)
    after = gend - np.arange(len(ckey)) - 1
    if after.sum() == 0:
        return np.zeros((0, 2), dtype=np.int64)
    first = np.repeat(np.arange(len(ckey)), after)
    offs = np.arange(after.sum()) - np.repeat(np.cumsum(after) - after, after)
    second = first + 1 + offs
    pa, pb = owner[first], owner[second]
    keep = pa != pb
    pkey = np.unique(np.minimum(pa, pb)[keep] * n + np.maximum(pa, pb)[keep])
    i, j = pkey // n, pkey % n
    pairs = np.column_stack([i, j])
    ov = np.all((lo[i] <= hi[j]) & (lo[j] <= hi[i]), axis=1)
    return pairs[ov]


def _self_intersections(v: np.ndarray, f: np.ndarray, good: np.ndarray) -> int:
    idx = np.flatnonzero(good)
    if len(idx) < 2:
        return 0
    tri = v[f[idx]]
    pairs = candidate_pairs(tri.min(axis=1), tri.max(axis=1), pad=OVERLAP_TOL)
    if len(pairs) == 0:
        return 0
    fa, fb = f[idx[pairs[:, 0]]], f[idx[pairs[:, 1]]]
    share = (fa[:, :, None] == fb[:, None, :]).any(axis=(1, 2))
    pairs = pairs[~share]
    hits = 0
    for s in range(0, len(pairs), 200_000):
        p = pairs[s : s + 200_000]
        hits += int(tri_tri_intersect(tri[p[:, 0]], tri[p[:, 1]]).sum())
    return hits


def tri_tri_intersect(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorised triangle-triangle intersection, (k, 3, 3) each -> (k,) bool.

    Non-coplanar pairs follow Moller: each triangle's crossing of the other's plane is an
    interval on the planes' common line; they intersect when the intervals share more than
    OVERLAP_TOL and at least one triangle crosses the other's plane (two triangles that only
    touch each other's plane meet along their boundaries). Coplanar pairs facing the same way
    intersect when their interiors overlap (2D separating axes); facing opposite ways they are
    two bodies in contact, not an intersection."""
    nA = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    nB = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
    nA /= np.linalg.norm(nA, axis=1, keepdims=True)
    nB /= np.linalg.norm(nB, axis=1, keepdims=True)
    dB = np.einsum("kij,kj->ki", B - A[:, :1], nA)  # B's vertices against A's plane
    dA = np.einsum("kij,kj->ki", A - B[:, :1], nB)
    dB[np.abs(dB) < PLANE_EPS] = 0.0
    dA[np.abs(dA) < PLANE_EPS] = 0.0
    sepB = np.all(dB > 0, axis=1) | np.all(dB < 0, axis=1)
    sepA = np.all(dA > 0, axis=1) | np.all(dA < 0, axis=1)
    coplanar = np.all(dB == 0, axis=1)
    crosses = ((dA > 0).any(1) & (dA < 0).any(1)) | ((dB > 0).any(1) & (dB < 0).any(1))
    out = np.zeros(len(A), dtype=bool)
    cand = ~sepA & ~sepB & ~coplanar & crosses
    if cand.any():
        L = np.cross(nA[cand], nB[cand])
        L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-300)
        ia = _interval(A[cand], dA[cand], L)
        ib = _interval(B[cand], dB[cand], L)
        overlap = np.minimum(ia[1], ib[1]) - np.maximum(ia[0], ib[0])
        out[np.flatnonzero(cand)] = overlap > OVERLAP_TOL
    cop = coplanar & (np.einsum("ij,ij->i", nA, nB) > 0)  # opposite-facing coplanar faces are contact
    if cop.any():
        out[np.flatnonzero(cop)] = _coplanar_overlap(A[cop], B[cop], nA[cop])
    return out


def _interval(T: np.ndarray, d: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interval along L of a triangle's crossing with a plane, given vertex distances d."""
    proj = np.einsum("kij,kj->ki", T, L)
    lo = np.full(len(T), np.inf)
    hi = np.full(len(T), -np.inf)
    for i in range(3):
        on = d[:, i] == 0
        lo = np.where(on, np.minimum(lo, proj[:, i]), lo)
        hi = np.where(on, np.maximum(hi, proj[:, i]), hi)
        j = (i + 1) % 3
        cross = d[:, i] * d[:, j] < 0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = d[:, i] / (d[:, i] - d[:, j])
        pt = proj[:, i] + t * (proj[:, j] - proj[:, i])
        lo = np.where(cross, np.minimum(lo, pt), lo)
        hi = np.where(cross, np.maximum(hi, pt), hi)
    return lo, hi


def _coplanar_overlap(A: np.ndarray, B: np.ndarray, n: np.ndarray) -> np.ndarray:
    ref = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n, e1)
    a2 = np.stack([np.einsum("kij,kj->ki", A, e1), np.einsum("kij,kj->ki", A, e2)], axis=2)
    b2 = np.stack([np.einsum("kij,kj->ki", B, e1), np.einsum("kij,kj->ki", B, e2)], axis=2)
    separated = np.zeros(len(A), dtype=bool)
    for T in (a2, b2):
        for i in range(3):
            edge = T[:, (i + 1) % 3] - T[:, i]
            axis = np.stack([-edge[:, 1], edge[:, 0]], axis=1)
            axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-300)
            pa = np.einsum("kij,kj->ki", a2, axis)
            pb = np.einsum("kij,kj->ki", b2, axis)
            gap = np.minimum(pa.max(1), pb.max(1)) - np.maximum(pa.min(1), pb.min(1))
            separated |= gap <= OVERLAP_TOL
    return ~separated
