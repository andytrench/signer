"""Stage 9: solids from the model (lane solids).

Contract:

    generate(model: SignerModel, *, profile: str = "analytic", lod: int = 0) -> list[Mesh]
        Every template prism and every waterfall object of every structure as a
        closed Mesh with normals and UVs, at one level of detail (FR-AS-1);
        sorted by mesh id.
    hang(bottom_measured, top, floor, book) -> tuple[float, float, float, list[str]]
        FR-SG-8: (extension, bottom, flags) for one cell.
    waterfall_meshes(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        FR-SG-7: the stepped solid(s) of one waterfall object.
    waterfall_surface(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        D-031: the real-time profile's surface of one waterfall object (signer.solids.surface).
"""

from __future__ import annotations

import dataclasses
from collections import Counter

import numpy as np

from signer.assets import lod as L
from signer.model import parts as P
from signer.model.mesh import Mesh
from signer.model.schema import Context, SignerModel, Structure
from signer.solids.floor import cell_floor, hang
from signer.solids.prism import prism_mesh
from signer.solids.surface import waterfall_surface
from signer.solids.waterfall import voxelize, waterfall_meshes

__all__ = ["cell_floor", "envelope_mesh", "generate", "generate_levels", "hang", "lod_meshes", "prism_mesh",
           "structure_meshes", "waterfall_meshes"]

PROFILES = ("analytic", "realtime")
LEVELS = (0, 1, 2, 3)


def structure_meshes(st: Structure, profile: str = "analytic") -> list[Mesh]:
    """Level 0 of one structure: every template prism and every waterfall object, sorted by mesh id.
    The real-time profile shapes waterfall objects to their returns (D-031) and sinks span members into
    their nodes by `assets.lod.EMBED` (Export profiles, real-time)."""
    prisms = P.structure_prisms(st)
    if profile == "realtime":
        prisms = L.embedded(prisms)
    out = [prism_mesh(pr, st) for pr in prisms]
    shape = waterfall_surface if profile == "realtime" else waterfall_meshes
    for obj in st.waterfall:
        out += shape(obj, st)
    return sorted(out, key=lambda m: m.id)


def _floor_fn(context: Context | None):
    if context is None:
        return None
    return lambda x, y, size, heading: cell_floor(context, x, y, size, heading)[0]


def _level_meshes(st: Structure, level: int, wf: dict[str, list], profile: str) -> list[Mesh]:
    prisms = L.template_prisms(st, level)
    if profile == "realtime":
        prisms = [L.along_member(pr) for pr in prisms]
    out = [prism_mesh(pr, st) for pr in prisms]
    for obj in st.waterfall:
        meshes: list[Mesh] = []
        for o in wf[obj.id]:
            meshes += [dataclasses.replace(m, id=f"{obj.id}:waterfall:{len(meshes) + k}")
                       for k, m in enumerate(waterfall_meshes(o, st))]
        out += meshes
    return sorted(out, key=lambda m: m.id)


def lod_meshes(st: Structure, level: int, context: Context | None = None, profile: str = "analytic") -> list[Mesh]:
    """Level 1 or 2 of one structure (FR-AS-1): coarser template prisms (`assets.lod.template_prisms`) and
    waterfall regridded by `waterfall_levels`, the cells that cannot merge above the floor kept at their
    native size. The real-time profile has the same geometry with boxes turned so uv0 runs along them.
    Sorted by mesh id."""
    floor = _floor_fn(context)
    wf = {obj.id: waterfall_levels(obj, level, floor) for obj in st.waterfall}
    return _level_meshes(st, level, wf, profile)


def structure_levels(st: Structure, profile: str = "analytic", context: Context | None = None,
                     level0: list[Mesh] | None = None) -> dict[int, list[Mesh]]:
    """Levels 1, 2 and 3 of one structure in one pass (the waterfall regrid chain runs once).
    `level0` is the profile's level 0 when the caller has it already."""
    floor = _floor_fn(context)
    chain = {obj.id: [obj] for obj in st.waterfall}
    out = {}
    for k in (1, 2):
        chain = {oid: _regrid_step(objs, k, floor) for oid, objs in chain.items()}
        out[k] = _level_meshes(st, k, chain, profile)
    inner = out[2] + (level0 if level0 is not None else structure_meshes(st, profile))
    out[3] = [envelope_mesh(st, inner)] if inner else []
    return out


def _triangles(objs) -> int:
    total = 0
    for o in objs:
        vox = voxelize(o)
        if vox is not None:
            occ = vox.occ
            total += 2 * sum(int((occ ^ np.roll(occ, -1, axis=d)).sum()) for d in range(3))
    return total


def _regrid_step(objs: list, k: int, floor) -> list:
    nxt = []
    for o in objs:
        vox = voxelize(o)
        fills = [(f.i, f.j, f.z0, f.z1) for f in vox.fills] if vox is not None else []
        coarse, fine = L.regrid(o, L.LOD_CELL[k], floor, fills, L.LOD_ZSTEP[k])
        cand = [coarse] + ([fine] if fine is not None else [])
        nxt += cand if _triangles(cand) < _triangles([o]) else [o]
    return nxt


def waterfall_levels(obj, level: int, floor=None) -> list:
    """The waterfall objects of one object at a level of detail (FR-AS-1): level k regrids each object of
    level k - 1 (cells plus the voxels level k - 1 filled to stay manifold) to `LOD_CELL[k]` cells and
    `LOD_ZSTEP[k]` heights, so it contains level k - 1. An object whose regrid has no fewer triangles keeps
    its finer cells, which contain themselves."""
    objs = [obj]
    for k in range(1, level + 1):
        objs = _regrid_step(objs, k, floor)
    return objs


def envelope_mesh(st: Structure, meshes: list[Mesh]) -> Mesh:
    """Level 3 (FR-AS-1): the box in the structure frame bounding every given mesh, so it never shrinks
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


def structure_lod(st: Structure, level: int, profile: str = "analytic", context: Context | None = None) -> list[Mesh]:
    """One structure at one level of detail. Level 3 bounds level 2 and the profile's level 0, so every
    coarser level contains the finer ones (AC-P3)."""
    if level == 0:
        return structure_meshes(st, profile)
    if level in (1, 2):
        return lod_meshes(st, level, context, profile)
    return structure_levels(st, profile, context)[3]


def generate_levels(model: SignerModel, *, profile: str = "analytic",
                    level0: list[Mesh] | None = None) -> dict[int, list[Mesh]]:
    """Levels 1, 2 and 3 of every structure (as `generate(model, profile=..., lod=k)`), each sorted by mesh id."""
    by_st: dict[str, list[Mesh]] = {}
    for m in level0 or []:
        by_st.setdefault(m.structure_id, []).append(m)
    out: dict[int, list[Mesh]] = {1: [], 2: [], 3: []}
    for st in model.structures:
        levels = structure_levels(st, profile, model.context, by_st.get(st.id, []) if level0 is not None else None)
        for k, ms in levels.items():
            out[k] += ms
    return {k: sorted(v, key=lambda m: m.id) for k, v in out.items()}


def generate(model: SignerModel, *, profile: str = "analytic", lod: int = 0) -> list[Mesh]:
    """Every structure's solids at one level of detail (FR-AS-1), sorted by mesh id.

    lod 0 is the full model; 1 merges truss webs into chord-plane slabs and regrids waterfall to about
    1 m; 2 makes spans and supports boxes and regrids waterfall to about 2 m; 3 is one envelope box per
    structure. Panels are kept at levels 0 to 2. Levels 1 to 3 are the same in both profiles, except
    that level 3 also bounds the real-time level 0.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}")
    if lod not in LEVELS:
        raise ValueError(f"unknown level of detail {lod}")
    out: list[Mesh] = []
    for st in model.structures:
        out += structure_lod(st, lod, profile, model.context)
    return sorted(out, key=lambda m: m.id)
