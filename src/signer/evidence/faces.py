"""Near-vertical planar patches in static clusters (FR-EV-6).

Seeded RANSAC: two points fix a vertical plane in plan, inliers lie within
`face.inlier_dist` of it, and the inliers' least-squares plane must be within
`face.vertical_tol` of vertical. A patch needs `face.width_min` of width,
`face.height_min` of height, and returns spread over its height (most
0.25 m rows occupied), so two horizontal edges on one vertical plane do not
pass as a face.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from signer.evidence import params
from signer.evidence.clusters import pca
from signer.evidence.types import FacePatch

ITERATIONS = 200
MAX_PATCHES = 8
ROW = 0.25  # m, vertical occupancy row
ROW_SHARE = 0.5


def _rng(cluster_id: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"signer-faces:{cluster_id}".encode()).hexdigest()[:16], 16))


def _patch(cluster_id: str, pts: np.ndarray, centre: np.ndarray, book) -> FacePatch | None:
    _, v = pca(pts)
    n = v[:, 2]
    if abs(n[2]) > math.sin(math.radians(params.value(book, "face.vertical_tol"))):
        return None
    h = np.array([n[0], n[1]])
    if np.linalg.norm(h) < 1e-9:
        return None
    h /= np.linalg.norm(h)
    along = pts[:, :2] @ np.array([-h[1], h[0]])
    width = float(np.ptp(along))
    z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
    if width < params.value(book, "face.width_min") or z1 - z0 < params.value(book, "face.height_min"):
        return None
    rows = math.ceil((z1 - z0) / ROW) or 1
    occ = len(np.unique(np.minimum(((pts[:, 2] - z0) / ROW).astype(int), rows - 1)))
    if occ / rows < ROW_SHARE:
        return None
    c = pts.mean(0)
    if float((c[:2] - centre[:2]) @ h) < 0:  # normal points away from the cluster centre
        h = -h
    return FacePatch(cluster_id, (float(c[0]), float(c[1]), float(c[2])), float(math.atan2(h[1], h[0])), width,
                     z0, z1, len(pts))


def find_faces(cluster_id: str, xyz: np.ndarray, book=None) -> list[FacePatch]:
    min_pts = int(params.value(book, "face.points_min"))
    dist = params.value(book, "face.inlier_dist")
    rng = _rng(cluster_id)
    centre = xyz.mean(0) if len(xyz) else np.zeros(3)
    left = np.arange(len(xyz))
    out: list[FacePatch] = []
    while len(left) >= min_pts and len(out) < MAX_PATCHES:
        pts = xyz[left]
        best = None
        for _ in range(ITERATIONS):
            a, b = rng.choice(len(pts), 2, replace=False)
            d = pts[b, :2] - pts[a, :2]
            L = float(np.hypot(*d))
            if L < 0.3:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            inl = np.flatnonzero(np.abs((pts[:, :2] - pts[a, :2]) @ nrm) <= dist)
            if len(inl) >= min_pts and (best is None or len(inl) > len(best)):
                best = inl
        if best is None:
            break
        patch = _patch(cluster_id, pts[best], centre, book)
        if patch is None:
            break
        out.append(patch)
        left = np.delete(left, best)
    return out
