"""Waterfall solids: the stepped union of an object's cell columns (FR-SG-7).

The object's cell columns are voxelized on a shared lattice: plan cells of the
object's grid (the same local grid as `parts.waterfall_columns`) and every
distinct top or bottom height as a level. Configurations that would make the
boundary non-manifold are filled, never cut, so the solid only grows:

- two voxels sharing only an edge or a vertex, or empty space meeting itself
  at an edge or vertex: each 2x2x2 block around a lattice vertex must have
  6-connected occupied voxels and 6-connected empty voxels; a block that
  fails gets the smallest set of voxels (first in a fixed order) that makes
  it pass, repeated to a fixed point;
- enclosed cavities, which would add an inner shell, are filled.

Each 6-connected component becomes one closed Mesh made of unit lattice quads
(no coplanar merging, so no T-junctions), two triangles per quad.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage

from signer.assets.materials import rf_class
from signer.model.mesh import Mesh
from signer.model.schema import Structure, WaterfallObject
from signer.solids.atlas import atlas
from signer.solids.prism import element_provenance

MATERIAL = "unknown_rigid"
PAD = 1
LEVEL_DIGITS = 6


@dataclass
class Fill:
    """A voxel added to keep the solid manifold: plan cell (i, j) from z0 to z1."""

    i: int
    j: int
    z0: float
    z1: float
    reason: str  # "manifold" or "cavity"


@lru_cache(maxsize=1)
def _tables() -> tuple[np.ndarray, np.ndarray]:
    """(good (256,) bool, fill (256,) bitmask) for 2x2x2 codes, bit = dx + 2*dy + 4*dz."""

    def connected(mask: int) -> bool:
        bits = [b for b in range(8) if mask >> b & 1]
        if not bits:
            return True
        seen, todo = {bits[0]}, [bits[0]]
        while todo:
            b = todo.pop()
            for d in (1, 2, 4):
                nb = b ^ d
                if mask >> nb & 1 and nb not in seen:
                    seen.add(nb)
                    todo.append(nb)
        return len(seen) == len(bits)

    good = np.array([connected(c) and connected(~c & 255) for c in range(256)])
    fill = np.zeros(256, dtype=np.int64)
    for c in range(256):
        if good[c]:
            continue
        empty = [b for b in range(8) if not c >> b & 1]
        fill[c] = next(add for r in range(1, len(empty) + 1) for combo in itertools.combinations(empty, r)
                       if good[c | (add := sum(1 << b for b in combo))])
    return good, fill


def _codes(occ: np.ndarray) -> np.ndarray:
    nx, ny, nz = occ.shape
    code = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int64)
    for b in range(8):
        dx, dy, dz = b & 1, b >> 1 & 1, b >> 2 & 1
        code |= occ[dx:dx + nx - 1, dy:dy + ny - 1, dz:dz + nz - 1].astype(np.int64) << b
    return code


@dataclass
class Voxels:
    occ: np.ndarray  # (nx, ny, nz) bool, padded by PAD on every side
    levels: np.ndarray  # (nz - 2 * PAD + 1,) heights
    i0: int
    j0: int
    fills: list[Fill]

    def cell(self, a: int, b: int) -> tuple[int, int]:
        return a - PAD + self.i0, b - PAD + self.j0

    def z(self, c) -> np.ndarray:
        return self.levels[np.asarray(c) - PAD]

    def fill(self, idx: tuple[int, int, int], reason: str) -> None:
        a, b, c = idx
        if min(idx) < PAD or a >= self.occ.shape[0] - PAD or b >= self.occ.shape[1] - PAD \
                or c >= self.occ.shape[2] - PAD:
            raise RuntimeError("FR-SG-7: fill outside the object's bounds")  # cannot happen: fills stay in the hull
        self.occ[idx] = True
        i, j = self.cell(a, b)
        self.fills.append(Fill(i, j, float(self.z(c)), float(self.z(c + 1)), reason))


def voxelize(obj: WaterfallObject) -> Voxels | None:
    """The object's occupied lattice after the manifold and cavity fills; None when it has no volume."""
    cells = [c for c in obj.cells if c.top > c.bottom]
    if not cells:
        return None
    levels = np.unique(np.round([h for c in cells for h in (c.bottom, c.top)], LEVEL_DIGITS))
    i0, j0 = min(c.i for c in cells), min(c.j for c in cells)
    nx = max(c.i for c in cells) - i0 + 1
    ny = max(c.j for c in cells) - j0 + 1
    occ = np.zeros((nx + 2 * PAD, ny + 2 * PAD, len(levels) - 1 + 2 * PAD), dtype=bool)
    for c in cells:
        k0 = int(np.searchsorted(levels, round(c.bottom, LEVEL_DIGITS)))
        k1 = int(np.searchsorted(levels, round(c.top, LEVEL_DIGITS)))
        occ[c.i - i0 + PAD, c.j - j0 + PAD, k0 + PAD:k1 + PAD] = True
    vox = Voxels(occ, levels, i0, j0, [])
    _resolve(vox)
    return vox


def _resolve(vox: Voxels) -> None:
    good, fill = _tables()
    while True:
        changed = _fill_cavities(vox)
        for a, b, c in np.argwhere(~good[_codes(vox.occ)]):
            block = vox.occ[a:a + 2, b:b + 2, c:c + 2]
            code = sum(int(block[bit & 1, bit >> 1 & 1, bit >> 2 & 1]) << bit for bit in range(8))
            if good[code]:
                continue
            for bit in range(8):
                if fill[code] >> bit & 1:
                    vox.fill((int(a) + (bit & 1), int(b) + (bit >> 1 & 1), int(c) + (bit >> 2 & 1)), "manifold")
            changed = True
        if not changed:
            return


def _fill_cavities(vox: Voxels) -> bool:
    labels = ndimage.label(~vox.occ)[0]
    outside = labels[0, 0, 0]
    changed = False
    for idx in np.argwhere((labels != outside) & (labels > 0)):
        vox.fill(tuple(int(t) for t in idx), "cavity")
        changed = True
    return changed


def _quads(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary quads of a voxel mask: (Q, 4) lattice corners, counter-clockwise from outside, and (Q,) axis*2+side."""
    corners, kinds = [], []
    for d in range(3):
        e = np.eye(3, dtype=np.int64)
        e1, e2 = e[(d + 1) % 3], e[(d + 2) % 3]
        step = [0, 0, 0]
        step[d] = 1
        nxt = np.roll(mask, -1, axis=d)  # padding keeps the wrap-around empty
        for side, faces in ((1, mask & ~nxt), (0, ~mask & nxt)):
            v = np.argwhere(faces)
            base = v + e[d]  # the lattice plane between voxel v and v + e_d
            ring = (base, base + e1, base + e1 + e2, base + e2) if side else (base, base + e2, base + e1 + e2, base + e1)
            corners.append(np.stack(ring, axis=1))
            kinds.append(np.full(len(v), 2 * d + side))
    return np.concatenate(corners), np.concatenate(kinds)


def waterfall_meshes(obj: WaterfallObject, structure: Structure, fills: list[Fill] | None = None) -> list[Mesh]:
    """FR-SG-7: one closed stepped Mesh per 6-connected component, ids f'{obj.id}:waterfall:{k}' in order of
    each component's first voxel. Voxels added to keep the solids manifold are appended to `fills` when given."""
    vox = voxelize(obj)
    if vox is None:
        return []
    if fills is not None:
        fills.extend(vox.fills)
    labels = ndimage.label(vox.occ)[0]
    flat = labels.ravel()
    first = np.unique(flat[flat > 0], return_index=True)[1]
    order = np.argsort(np.flatnonzero(flat > 0)[first], kind="stable")
    prov = obj.prov or element_provenance(structure, obj.id)
    reasons = Counter(f.reason for f in vox.fills)
    flags = [f"FR-SG-7:filled_{r}={n}" for r, n in sorted(reasons.items())]
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    axes = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    out = []
    for k, lab in enumerate(order + 1):
        q, kind = _quads(labels == lab)
        pts, inv = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
        inv = inv.reshape(-1, 4)
        i, j = vox.cell(pts[:, 0], pts[:, 1])
        la, lb, lz = i * obj.cell, j * obj.cell, vox.z(pts[:, 2])
        verts = np.column_stack([obj.x + la * c - lb * s, obj.y + la * s + lb * c, lz])
        faces = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]])
        fkind = np.concatenate([kind, kind])
        d = fkind // 2
        sign = np.where(fkind % 2 == 1, 1.0, -1.0)
        normals = np.repeat((axes[d] * sign[:, None])[:, None, :], 3, axis=1)
        local = np.column_stack([la, lb, lz])[faces]  # (M, 3, 3)
        uv0 = np.stack([local[np.arange(len(faces)), :, (d + 1) % 3], local[np.arange(len(faces)), :, (d + 2) % 3]],
                       axis=-1)
        plane = np.concatenate([q[:, 0, :], q[:, 0, :]])[np.arange(len(faces)), d]
        uv1 = atlas(uv0, d * (1 << 20) + plane)
        out.append(Mesh(
            id=f"{obj.id}:waterfall:{k}",
            element_id=obj.id,
            structure_id=structure.id,
            family=structure.family,
            layer="S9",
            part="waterfall",
            material=MATERIAL,
            rf_class=rf_class(MATERIAL),
            source=prov.source,
            confidence=prov.confidence,
            vertices=verts,
            faces=faces,
            normals=normals,
            uv0=uv0,
            uv1=uv1,
            flags=list(flags),
        ))
    return out
