"""Point-level vegetation filtering before clustering, and cluster-level checks (FR-EV-3).

Airborne returns from canopy are volumetric: their local covariance scatters
in all three directions, and canopy stands tall over the ground around it.
Returns from steel and panels lie on lines and planes even where, as on a
toll gantry, a lattice gives many multiple returns and the vendor classed
them as vegetation. So a candidate is a vegetation seed when

- its neighbourhood scatter (l3/l1), averaged over `veg.smooth_radius`, is at
  least `veg.scatter_min` (vendor classes 3 to 5 lower that by
  `veg.class_prior`, a weak prior only), and
- the candidates in the 3x3 plan cells around it span at least
  `veg.column_spread` of height above surface (canopy, not a thin layer), and
- at least `veg.smooth_count` candidates lie within the smoothing radius
  (a volume of returns, not a sparse post or a small box),

unless it sits on an upright line (a post: linear, vertical, not scattered).
Seeds are clustered on their own, so a post standing in trees keeps its own
cluster. Clusters of the remaining points are vegetation when they are not
structured (thin and linear, or on one plane) and most of their points touch
seeds, or their returns scatter locally on average, or they cover more than
`veg.canopy_area` in plan.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from signer.evidence import params
from signer.evidence.pointfeatures import local_features

VEG_CLASSES = (3, 4, 5)
SMOOTH_K = 32
POST_LINEARITY = 0.8
POST_UPRIGHT = 0.9
POST_SCATTER = 0.02


def column_spread(x: np.ndarray, y: np.ndarray, has: np.ndarray, cell: float = 1.0) -> np.ndarray:
    """Per point: HAS range of all given points in the 3x3 plan cells around its cell."""
    if len(x) == 0:
        return np.zeros(0)
    i = np.floor((x - x.min()) / cell).astype(np.int64)
    j = np.floor((y - y.min()) / cell).astype(np.int64)
    hi = np.full((j.max() + 1, i.max() + 1), -np.inf)
    lo = np.full_like(hi, np.inf)
    np.maximum.at(hi, (j, i), has)
    np.minimum.at(lo, (j, i), has)
    hi = ndimage.maximum_filter(hi, size=3, mode="constant", cval=-np.inf)
    lo = ndimage.minimum_filter(lo, size=3, mode="constant", cval=np.inf)
    return (hi - lo)[j, i]


def smoothed(xyz: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    """Mean of v over the SMOOTH_K nearest within `radius` (the point itself included)."""
    """Also returns how many of those neighbours there are (volumetric density)."""
    if len(xyz) == 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    d, idx = cKDTree(xyz).query(xyz, k=min(SMOOTH_K, len(xyz)), distance_upper_bound=radius)
    ok = np.isfinite(d)
    idx = np.where(ok, idx, 0)
    cnt = ok.sum(1)
    return (v[idx] * ok).sum(1) / cnt, cnt


def point_vegetation(xyz: np.ndarray, has: np.ndarray, cls: np.ndarray, book=None) -> tuple[np.ndarray, dict]:
    """Vegetation seeds among candidates (aligned with xyz) and the per-point features used."""
    f = local_features(xyz, book)
    f["scatter_smooth"], f["smooth_count"] = smoothed(xyz, f["scatter"], params.value(book, "veg.smooth_radius"))
    f["column_spread"] = column_spread(xyz[:, 0], xyz[:, 1], has)
    prior = np.isin(cls, VEG_CLASSES) * params.value(book, "veg.class_prior")
    post = (f["linearity"] >= POST_LINEARITY) & (f["upright"] >= POST_UPRIGHT) & (f["scatter"] <= POST_SCATTER)
    seed = ((f["scatter_smooth"] + prior >= params.value(book, "veg.scatter_min"))
            & (f["column_spread"] >= params.value(book, "veg.column_spread"))
            & (f["smooth_count"] >= params.value(book, "veg.smooth_count")) & ~post)
    return seed, f


class VegIndex:
    """Lookups against a set of vegetation points, built once and queried per cluster."""

    def __init__(self, veg_xyz: np.ndarray, book=None, cell: float = 1.0):
        self.book = book
        self.cell = cell
        self.n = len(veg_xyz)
        if self.n == 0:
            return
        self.tree = cKDTree(veg_xyz)
        self.x0 = float(veg_xyz[:, 0].min()) - cell
        self.y0 = float(veg_xyz[:, 1].min()) - cell
        si = np.floor((veg_xyz[:, 0] - self.x0) / cell).astype(np.int64)
        sj = np.floor((veg_xyz[:, 1] - self.y0) / cell).astype(np.int64)
        top = np.full((sj.max() + 2, si.max() + 2), -np.inf)
        np.maximum.at(top, (sj, si), veg_xyz[:, 2])
        self.occupied = np.isfinite(top)
        self.top = ndimage.maximum_filter(top, size=3, mode="constant", cval=-np.inf)
        self._canopy: np.ndarray | None = None

    def canopy(self, xyz: np.ndarray) -> np.ndarray:
        """Per point: share of the plan cells within `veg.forest_radius` (a square window) that hold
        vegetation returns, i.e. how much of the stand around it is canopy (FR-EV-3)."""
        out = np.zeros(len(xyz))
        if self.n == 0 or len(xyz) == 0:
            return out
        if self._canopy is None:
            size = 2 * int(round(params.value(self.book, "veg.forest_radius") / self.cell)) + 1
            self._canopy = ndimage.uniform_filter(self.occupied.astype(float), size=size, mode="constant", cval=0.0)
        i = np.floor((xyz[:, 0] - self.x0) / self.cell).astype(np.int64)
        j = np.floor((xyz[:, 1] - self.y0) / self.cell).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self._canopy.shape[1]) & (j < self._canopy.shape[0])
        out[ok] = self._canopy[j[ok], i[ok]]
        return out

    def contact(self, xyz: np.ndarray) -> np.ndarray:
        """Per point: some vegetation point lies within `veg.contact_radius`."""
        if self.n == 0 or len(xyz) == 0:
            return np.zeros(len(xyz), dtype=bool)
        d, _ = self.tree.query(xyz, k=1, distance_upper_bound=params.value(self.book, "veg.contact_radius"))
        return np.isfinite(d)

    def under(self, xyz: np.ndarray) -> np.ndarray:
        """Per point: vegetation in the 3x3 plan cells around it stands more than
        `veg.canopy_gap` above it (trunks and understory beneath a crown)."""
        out = np.zeros(len(xyz), dtype=bool)
        if self.n == 0 or len(xyz) == 0:
            return out
        i = np.floor((xyz[:, 0] - self.x0) / self.cell).astype(np.int64)
        j = np.floor((xyz[:, 1] - self.y0) / self.cell).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.top.shape[1]) & (j < self.top.shape[0])
        out[ok] = self.top[j[ok], i[ok]] > xyz[ok, 2] + params.value(self.book, "veg.canopy_gap")
        return out
