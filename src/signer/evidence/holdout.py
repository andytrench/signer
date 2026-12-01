"""Spatially blocked holdout of static returns (D-011, AC-A1 to AC-A3).

Each static cluster's points fall in plan blocks of `holdout.block` metres
(indices from the unit origin). Blocks are ranked by
sha256("signer-holdout:{cluster_id}:{bi}:{bj}") and held out in that order
until at least `holdout.share` of the cluster's points are held out. The
last block is never taken, so a cluster always keeps training points.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from signer.evidence import params
from signer.evidence.types import Cluster


def block_rank(cluster_id: str, bi: int, bj: int) -> str:
    return hashlib.sha256(f"signer-holdout:{cluster_id}:{bi}:{bj}".encode()).hexdigest()


def holdout_mask(n_points: int, x: np.ndarray, y: np.ndarray, static: list[Cluster], book=None) -> np.ndarray:
    size = params.value(book, "holdout.block")
    share = params.value(book, "holdout.share")
    out = np.zeros(n_points, dtype=bool)
    for cl in static:
        idx = cl.index
        bi = np.floor(x[idx] / size).astype(np.int64)
        bj = np.floor(y[idx] / size).astype(np.int64)
        keys, inv, counts = np.unique(np.column_stack([bi, bj]), axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        order = sorted(range(len(keys)), key=lambda k: block_rank(cl.id, int(keys[k, 0]), int(keys[k, 1])))
        need = math.ceil(share * len(idx))
        taken, held = set(), 0
        for k in order[:-1]:
            if held >= need:
                break
            taken.add(k)
            held += int(counts[k])
        if taken:
            out[idx[np.isin(inv, sorted(taken))]] = True
    return out
