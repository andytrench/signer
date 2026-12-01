"""Per-point local geometry for vegetation filtering before clustering (FR-EV-3).

Each candidate gets the covariance of its neighbourhood among candidates:
the `veg.k` nearest within `veg.radius`, widened to the `veg.k_min` nearest
when the radius holds fewer (adaptive scale for sparse returns).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from signer.evidence import params

CHUNK = 200_000


def local_features(xyz: np.ndarray, book=None) -> dict[str, np.ndarray]:
    """linearity, planarity, scatter (l3/l1), verticality, upright, neighbours within the radius, radius used."""
    n = len(xyz)
    k = int(params.value(book, "veg.k"))
    k_min = int(params.value(book, "veg.k_min"))
    r = params.value(book, "veg.radius")
    out = {name: np.zeros(n) for name in ("linearity", "planarity", "scatter", "verticality", "upright", "count",
                                          "reach")}
    if n < 3:
        return out
    k = min(k, n)
    tree = cKDTree(xyz)
    for s in range(0, n, CHUNK):
        q = xyz[s:s + CHUNK]
        d, idx = tree.query(q, k=k)
        inside = d <= r
        inside[:, :min(k_min, k)] = True  # widen to the k_min nearest when the radius is too sparse
        cnt = inside.sum(1)
        pts = xyz[idx]
        w = inside[..., None].astype(float)
        mean = (pts * w).sum(1) / cnt[:, None]
        dev = (pts - mean[:, None, :]) * w
        cov = np.einsum("nki,nkj->nij", dev, dev) / np.maximum(cnt - 1, 1)[:, None, None]
        ev, vec = np.linalg.eigh(cov)  # ascending
        l3, l2, l1 = np.maximum(ev[:, 0], 0), np.maximum(ev[:, 1], 0), np.maximum(ev[:, 2], 1e-12)
        sl = slice(s, s + len(q))
        out["linearity"][sl] = (l1 - l2) / l1
        out["planarity"][sl] = (l2 - l3) / l1
        out["scatter"][sl] = l3 / l1
        out["verticality"][sl] = 1.0 - np.abs(vec[:, 2, 0])  # 1: the normal is horizontal (a vertical face)
        out["upright"][sl] = np.abs(vec[:, 2, 2])  # 1: the main direction is vertical (a post)
        out["count"][sl] = (d <= r).sum(1)
        out["reach"][sl] = np.where(inside, d, 0).max(1)
    return out
