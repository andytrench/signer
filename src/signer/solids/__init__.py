"""Stage 9: solids from the model (lane solids).

Contract:

    generate(model: SignerModel, *, profile: str = "analytic", lod: int = 0) -> list[Mesh]
        Every template prism and every waterfall object of every structure as a
        closed Mesh with normals and UVs; sorted by mesh id.
    hang(bottom_measured, top, floor, book) -> tuple[float, float, float, list[str]]
        FR-SG-8: (extension, bottom, flags) for one cell.
    waterfall_meshes(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        FR-SG-7: the stepped solid(s) of one waterfall object.
    waterfall_surface(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        D-031: the real-time profile's surface of one waterfall object (signer.solids.surface).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from signer.model import parts as P
from signer.model.mesh import Mesh
from signer.model.schema import SignerModel, Structure
from signer.solids.floor import cell_floor, hang
from signer.solids.prism import prism_mesh
from signer.solids.surface import waterfall_surface
from signer.solids.waterfall import waterfall_meshes

__all__ = ["cell_floor", "envelope_mesh", "generate", "hang", "prism_mesh", "structure_meshes", "waterfall_meshes"]

PROFILES = ("analytic", "realtime")


def structure_meshes(st: Structure, profile: str = "analytic") -> list[Mesh]:
    """Level 0 of one structure: every template prism and every waterfall object, sorted by mesh id.
    The real-time profile shapes waterfall objects to their returns (D-031)."""
    out = [prism_mesh(pr, st) for pr in P.structure_prisms(st)]
    shape = waterfall_surface if profile == "realtime" else waterfall_meshes
    for obj in st.waterfall:
        out += shape(obj, st)
    return sorted(out, key=lambda m: m.id)


def envelope_mesh(st: Structure, meshes: list[Mesh]) -> Mesh:
    """Level 3 (FR-AS-1): the box in the structure frame bounding every level 0 mesh, so it never shrinks
    the occupied volume and its bottom is the lowest part bottom. Layer S0 (whole structure); material is
    the structure's most frequent part material."""
    v = np.vstack([m.vertices for m in meshes])
    u, w = st.placement.to_local(v[:, 0], v[:, 1])
    lo = np.array([u.min(), w.min(), v[:, 2].min()])
    hi = np.array([u.max(), w.max(), v[:, 2].max()])
    mid = (lo + hi) / 2
    _, U, V, Z = P.frame_axes(st.placement)
    centre = P.local_point(st.placement, mid[0], mid[1], mid[2])
    layer = "S0"
    material = min(Counter(m.material for m in meshes).items(), key=lambda kv: (-kv[1], kv[0]))[0]
    h = (hi - lo) / 2
    box = P.box_prism(st.id, st.id, "envelope", layer, material, -1, centre, U, V, Z, h[0], h[1], h[2])
    return prism_mesh(box, st)


def generate(model: SignerModel, *, profile: str = "analytic", lod: int = 0) -> list[Mesh]:
    """Every structure's solids, sorted by mesh id.

    profile "realtime" returns the analytic geometry in milestones 1 and 2 (no
    embedding yet). lod 0 is the full model; lod 3 is one envelope box per
    structure. Levels 1 and 2 come in milestone 3.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}")
    if lod in (1, 2):
        raise NotImplementedError("milestone 3")
    if lod not in (0, 3):
        raise ValueError(f"unknown level of detail {lod}")
    out: list[Mesh] = []
    for st in model.structures:
        meshes = structure_meshes(st, profile)
        if lod == 3 and meshes:
            meshes = [envelope_mesh(st, meshes)]
        out += meshes
    return sorted(out, key=lambda m: m.id)
