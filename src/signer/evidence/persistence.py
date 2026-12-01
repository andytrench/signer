"""Strip persistence: is a return seen again by another flight strip? (FR-EV-1a)

Strips are `point_source_id` values. A candidate point is covered when some
return of another strip lies within `evidence.cover_radius` in plan (that strip
looked at this place), and persistent when some candidate of another strip lies
within `evidence.persist_radius` in 3D (that strip saw the object too).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from signer.evidence import params
from signer.model.points import PointSet


def strip_persistence(points: PointSet, cand: np.ndarray, book) -> tuple[np.ndarray, np.ndarray]:
    """Per candidate (aligned with `cand`): (covered, persistent) booleans."""
    covered = np.zeros(len(cand), dtype=bool)
    persistent = np.zeros(len(cand), dtype=bool)
    src = points.point_source_id
    strips = np.unique(src)
    if len(strips) < 2 or len(cand) == 0:
        return covered, persistent
    r_cov = params.value(book, "evidence.cover_radius")
    r_per = params.value(book, "evidence.persist_radius")
    cxyz = np.column_stack([points.x[cand], points.y[cand], points.z[cand]])
    csrc = src[cand]
    for s in strips.tolist():
        mine = csrc != s  # candidates of other strips, tested against strip s
        if not mine.any():
            continue
        sel = np.flatnonzero(src == s)
        plan = cKDTree(np.column_stack([points.x[sel], points.y[sel]]))
        d, _ = plan.query(cxyz[mine, :2], k=1, distance_upper_bound=r_cov)
        covered[np.flatnonzero(mine)[np.isfinite(d)]] = True
        theirs = csrc == s
        if not theirs.any():
            continue
        d3, _ = cKDTree(cxyz[theirs]).query(cxyz[mine], k=1, distance_upper_bound=r_per)
        persistent[np.flatnonzero(mine)[np.isfinite(d3)]] = True
    return covered, persistent


def transient(covered: np.ndarray, persistent: np.ndarray, book) -> tuple[bool, float, float]:
    """Cluster test: (transient, covered share, non-persistent share of covered points)."""
    n = len(covered)
    if n == 0:
        return False, 0.0, 0.0
    cov_share = float(covered.mean())
    nc = int(covered.sum())
    gone = float((covered & ~persistent).sum() / nc) if nc else 0.0
    is_t = cov_share >= params.value(book, "evidence.transient_cover") and gone >= params.value(
        book, "evidence.transient_share")
    return is_t, cov_share, gone
