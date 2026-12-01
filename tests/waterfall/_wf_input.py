"""Waterfall input built from the synthetic truth until lane fit lands.

Structures: the truth structures; the unknowns (UNK-OH, UNK-RS) lose their
attachments, and the truth tube already excludes the bracket. Every static
cluster goes to the structure whose truth parts (bracket and unknown boxes
included) are nearest to its points.
"""

import copy
import dataclasses

import numpy as np

from signer.evidence.types import Label
from signer.model import parts as P
from signer.model.points import PointSet
from signer.model.schema import Structure
from signer.model.synthetic import bracket_truth


def truth_prisms(scene) -> dict[str, list]:
    tube, bracket = bracket_truth(scene)
    out = {}
    for st in scene.truth.structures:
        prisms = P.structure_prisms(st)
        if st.id == tube.id:
            prisms += P.structure_prisms(Structure(st.id, st.family, st.placement, attachments=[bracket]))
        out[st.id] = prisms
    return out


def assign_clusters(scene, evidence) -> dict[str, list[str]]:
    """Cluster ids per truth structure id: nearest by median point distance to the structure's truth parts."""
    prisms = truth_prisms(scene)
    xyz = scene.points.xyz
    out: dict[str, list[str]] = {sid: [] for sid in prisms}
    for cl in sorted(evidence.static, key=lambda c: c.id):
        pts = xyz[cl.index]
        best = min(prisms, key=lambda sid: (float(np.median(
            np.min([pr.signed_distance(pts) for pr in prisms[sid]], axis=0))), sid))
        out[best].append(cl.id)
    return out


def fit_like_structures(scene, evidence) -> list[Structure]:
    owners = assign_clusters(scene, evidence)
    out = []
    for st in scene.truth.structures:
        s = copy.deepcopy(st)
        if s.id in scene.unknown_ids:
            s.attachments = []
        s.cluster_ids = owners[s.id]
        out.append(s)
    return out


def box_surface(st: Structure, at, spacing: float = 0.1, faces=("top", "u", "v", "bottom")) -> np.ndarray:
    """Points on the faces of an attachment box of `st` (structure frame), `spacing` apart."""
    u0, u1 = at.u - at.du / 2, at.u + at.du / 2
    v0, v1 = at.v - at.dv / 2, at.v + at.dv / 2
    z0, z1 = at.z - at.dz / 2, at.z + at.dz / 2

    def grid(lo, hi):
        n = max(2, round((hi - lo) / spacing) + 1)
        return np.linspace(lo, hi, n)

    pts = []
    if "top" in faces or "bottom" in faces:
        uu, vv = np.meshgrid(grid(u0, u1), grid(v0, v1))
        for name, z in (("top", z1), ("bottom", z0)):
            if name in faces:
                pts.append(np.column_stack([uu.ravel(), vv.ravel(), np.full(uu.size, z)]))
    if "u" in faces:
        vv, zz = np.meshgrid(grid(v0, v1), grid(z0, z1))
        for u in (u0, u1):
            pts.append(np.column_stack([np.full(vv.size, u), vv.ravel(), zz.ravel()]))
    if "v" in faces:
        uu, zz = np.meshgrid(grid(u0, u1), grid(z0, z1))
        for v in (v0, v1):
            pts.append(np.column_stack([uu.ravel(), np.full(uu.size, v), zz.ravel()]))
    loc = np.vstack(pts)
    x, y = st.placement.to_unit(loc[:, 0], loc[:, 1])
    return np.column_stack([x, y, loc[:, 2]])


def inject(scene, evidence, structures, sid: str, xyz: np.ndarray):
    """(points, evidence, structures) with `xyz` added as static returns of structure `sid`'s first cluster."""
    p = scene.points
    n, k = len(p), len(xyz)
    z8 = np.zeros(k, dtype=np.uint8)
    extra = PointSet(xyz[:, 0], xyz[:, 1], xyz[:, 2], np.full(k, 90, np.uint16), z8 + 1, z8 + 1, z8 + 1,
                     np.zeros(k), np.zeros(k), np.ones(k, np.uint16))
    points = PointSet.concat([p, extra])
    owner = next(s for s in structures if s.id == sid)
    cid = owner.cluster_ids[0]
    static = [dataclasses.replace(c, index=np.r_[c.index, np.arange(n, n + k)]) if c.id == cid else c
              for c in evidence.static]
    has = np.r_[evidence.has, xyz[:, 2] - evidence.context.surface.bilinear(xyz[:, 0], xyz[:, 1])]
    label = np.r_[evidence.label, np.full(k, Label.STATIC, dtype=evidence.label.dtype)]
    holdout = np.r_[evidence.holdout, np.zeros(k, dtype=bool)]
    return points, dataclasses.replace(evidence, has=has, label=label, static=static, holdout=holdout), structures
