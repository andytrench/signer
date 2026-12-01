"""Template prisms as meshes with shading normals and UVs (FR-SG-1, FR-AS-3, FR-AS-4).

Positions stay welded (`Mesh.vertices`, `Mesh.faces`); normals and UVs are per
face corner, shape (M, 3, k), so hard edges and chart seams need no split
vertices.
"""

from __future__ import annotations

import numpy as np

from signer.assets.materials import rf_class
from signer.model.mesh import Mesh
from signer.model.parts import Prism
from signer.model.provenance import Provenance, Source
from signer.model.schema import Structure
from signer.solids.atlas import atlas

ROUND_SIDES = 12  # profiles with at least this many sides are round tubes: smooth side normals (FR-AS-3)


def element_provenance(structure: Structure, element_id: str) -> Provenance:
    """The provenance of the element that owns a part; the structure's when the part is the structure itself."""
    for group in (structure.supports, structure.spans, structure.panels, structure.attachments, structure.footings,
                  structure.waterfall):
        for el in group:
            if el.id == element_id and el.prov is not None:
                return el.prov
    if structure.prov is not None:
        return structure.prov
    return Provenance(Source.RULE, 0.0)


def face_normals(tri: np.ndarray) -> np.ndarray:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def prism_mesh(prism: Prism, structure: Structure) -> Mesh:
    """One closed prism mesh: sides, then the +w cap, then the -w cap (Prism.faces order)."""
    v = prism.vertices()
    f = prism.faces()
    k = len(prism.profile)
    n_side = 2 * k
    n_cap = k - 2
    rel = v - prism.origin[None, :]

    normals = np.repeat(face_normals(v[f])[:, None, :], 3, axis=1)
    round_tube = k >= ROUND_SIDES
    if round_tube:
        radial = prism.profile - prism.profile.mean(axis=0)
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        radial3 = radial[:, :1] * prism.e1[None, :] + radial[:, 1:] * prism.e2[None, :]
        normals[:n_side] = radial3[f[:n_side] % k]

    # uv0 in metres: sides (along the axis, around the perimeter); caps planar in the profile plane
    edge = np.linalg.norm(np.roll(prism.profile, -1, axis=0) - prism.profile, axis=1)
    perim = np.concatenate([[0.0], np.cumsum(edge)])
    axial = rel @ prism.w
    side = np.arange(n_side) // 2
    fs = f[:n_side]
    around = np.where(fs % k == side[:, None], perim[side][:, None], perim[side + 1][:, None])
    uv0 = np.zeros((len(f), 3, 2))
    uv0[:n_side, :, 0] = axial[fs]
    uv0[:n_side, :, 1] = around
    p1, p2 = rel @ prism.e1, rel @ prism.e2
    end, start = slice(n_side, n_side + n_cap), slice(n_side + n_cap, None)
    uv0[end, :, 0], uv0[end, :, 1] = p1[f[end]], p2[f[end]]
    uv0[start, :, 0], uv0[start, :, 1] = -p1[f[start]], p2[f[start]]  # mirrored so the -w cap reads unflipped

    chart = np.empty(len(f), dtype=np.int64)
    chart[:n_side] = 0 if round_tube else side
    chart[end] = k
    chart[start] = k + 1
    uv1 = atlas(uv0, chart)

    prov = element_provenance(structure, prism.element_id)
    return Mesh(
        id=prism.mesh_id,
        element_id=prism.element_id,
        structure_id=structure.id,
        family=structure.family,
        layer=prism.layer,
        part=prism.part,
        material=prism.material,
        rf_class=rf_class(prism.material),
        source=prov.source,
        confidence=prov.confidence,
        vertices=v,
        faces=f,
        normals=normals,
        uv0=uv0,
        uv1=uv1,
    )
