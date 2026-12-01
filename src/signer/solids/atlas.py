"""UV set 1: a non-overlapping atlas from rectangular charts (FR-AS-4).

Charts keep one texel density per mesh: each is scaled by the same factor
and shelf-packed into the unit square with padding between charts and at the
border.
"""

from __future__ import annotations

import math

import numpy as np

PADDING = 0.02  # fraction of the atlas side, between charts and at the border
GROW = 1.05


def pack(sizes: np.ndarray) -> tuple[np.ndarray, float]:
    """Shelf-pack charts of (w, h) metres into a square of side L metres.

    Returns (offsets (n, 2) in metres, L); divide by L for [0, 1] coordinates.
    Charts are placed tallest first (ties by width, then index), left to right.
    """
    sizes = np.asarray(sizes, float).reshape(-1, 2)
    n = len(sizes)
    if n == 0:
        return np.zeros((0, 2)), 1.0
    pad = min(PADDING, 0.4 / math.ceil(math.sqrt(n)))  # 2% up to 400 charts, then padding shares 40% of the side
    order = sorted(range(n), key=lambda i: (-sizes[i, 1], -sizes[i, 0], i))
    area = float((sizes[:, 0] * sizes[:, 1]).sum())
    side = max(float(sizes.max()), math.sqrt(area)) / (1 - 2 * pad)
    while True:
        offsets = _shelves(sizes, order, side, pad * side)
        if offsets is not None:
            return offsets, side
        side *= GROW


def _shelves(sizes, order, side, pad) -> np.ndarray | None:
    out = np.zeros((len(sizes), 2))
    x = y = pad
    shelf = 0.0
    for i in order:
        w, h = sizes[i]
        if w + 2 * pad > side:
            return None
        if x + w + pad > side:
            y += shelf + pad
            x, shelf = pad, 0.0
        out[i] = (x, y)
        x += w + pad
        shelf = max(shelf, h)
    if y + shelf + pad > side:
        return None
    return out


def atlas(uv0: np.ndarray, chart: np.ndarray) -> np.ndarray:
    """uv1 (M, 3, 2) for faces whose uv0 (M, 3, 2) is in metres, grouped by chart id (M,)."""
    chart = np.asarray(chart)
    ids = np.unique(chart)
    lo = np.zeros((len(ids), 2))
    size = np.zeros((len(ids), 2))
    for n, c in enumerate(ids):
        pts = uv0[chart == c].reshape(-1, 2)
        lo[n] = pts.min(axis=0)
        size[n] = pts.max(axis=0) - lo[n]
    offsets, side = pack(size)
    idx = np.searchsorted(ids, chart)
    return (uv0 - lo[idx][:, None, :] + offsets[idx][:, None, :]) / side
