"""Geometry helpers for the asset tests: closed-shell checks and point-in-solid by winding number."""

from __future__ import annotations

from collections import Counter

import numpy as np


def signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def closed_problems(v: np.ndarray, f: np.ndarray) -> list[str]:
    """FR-SV-1 and FR-SV-3 on a welded mesh: every directed edge once, its reverse once; volume positive."""
    out = []
    directed = Counter((int(t[i]), int(t[(i + 1) % 3])) for t in f for i in range(3))
    if any(n != 1 or directed.get((b, a), 0) != 1 for (a, b), n in directed.items()):
        out.append("not closed")
    if signed_volume(v, f) <= 0:
        out.append("volume not positive")
    return out


def winding(points: np.ndarray, v: np.ndarray, f: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Generalised winding number of each point with respect to a closed mesh (1 inside, 0 outside)."""
    points = np.asarray(points, float)
    out = np.zeros(len(points))
    tri = v[f]
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        a, b, c = (tri[None, :, k, :] - p[:, None, :] for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        num = np.einsum("ptk,ptk->pt", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ptk,ptk->pt", a, b) * lc + np.einsum("ptk,ptk->pt", b, c) * la
               + np.einsum("ptk,ptk->pt", c, a) * lb)
        out[s:s + chunk] = (2 * np.arctan2(num, den)).sum(axis=1) / (4 * np.pi)
    return out


def inner_samples(v: np.ndarray, f: np.ndarray, depth: float = 1e-4) -> np.ndarray:
    """A point just inside each face (centroid moved inward along the face normal)."""
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return tri.mean(axis=1) - depth * n


def inside_union(points: np.ndarray, meshes) -> np.ndarray:
    total = np.zeros(len(points))
    for m in meshes:
        lo, hi = m.vertices.min(0) - 1e-6, m.vertices.max(0) + 1e-6
        near = np.all((points >= lo) & (points <= hi), axis=1)
        if near.any():
            total[near] += winding(points[near], m.vertices, m.faces)
    return total > 0.5
