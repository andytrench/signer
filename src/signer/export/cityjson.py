"""CityJSON 2.0 export: one CityFurniture per structure (FR-EX-3).

Each structure is a MultiSolid at LoD 2 whose solids are that structure's
meshes, one exterior shell each, one triangle per surface:
boundaries[solid][shell][surface][ring][vertex]. Coordinates are the unit
frame (D-002) quantised to 1 mm. The frame is a custom transverse Mercator
with no EPSG code, so `metadata.referenceSystem` is left out and the frame
record goes in `metadata["signer:frame"]` instead.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable

import numpy as np

from signer.model.mesh import Mesh
from signer.model.schema import SignerModel
from signer.model.serialize import to_plain

SCALE = 0.001


def _quantise(meshes: list[Mesh]) -> tuple[list[float], np.ndarray, list[np.ndarray]]:
    """translate, integer vertices (deduplicated in first-use order) and per-mesh vertex indices."""
    if not meshes:
        return [0.0, 0.0, 0.0], np.zeros((0, 3), dtype=np.int64), []
    allv = np.vstack([m.vertices for m in meshes])
    translate = [float(math.floor(v)) for v in allv.min(axis=0)]
    q = np.rint((allv - np.array(translate)) / SCALE).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    remap = rank[inverse.ravel()]
    out, start = [], 0
    for m in meshes:
        out.append(remap[start:start + len(m.vertices)])
        start += len(m.vertices)
    return translate, q[first[order]], out


def _solid(mesh: Mesh, index: np.ndarray) -> list:
    tris = index[mesh.faces]
    return [[[[int(a), int(b), int(c)]] for a, b, c in tris]]


def cityjson(model: SignerModel, meshes: Iterable[Mesh], *, title: str | None = None) -> dict:
    meshes = sorted(meshes, key=lambda m: m.id)
    translate, verts, index = _quantise(meshes)
    by_structure: dict[str, list[int]] = {}
    for k, m in enumerate(meshes):
        by_structure.setdefault(m.structure_id, []).append(k)
    known = {s.id: s for s in model.structures}
    objects = {}
    for sid in sorted(set(known) | set(by_structure)):
        ks = by_structure.get(sid, [])
        st = known.get(sid)
        attrs = {
            "family": st.family if st else meshes[ks[0]].family,
            "review": bool(st.review) if st else None,
            "flags": sorted(st.flags) if st else [],
            "era": st.era if st else None,
            "mesh_ids": [meshes[k].id for k in ks],
            "sources": [meshes[k].source.value for k in ks],
            "confidences": [round(float(meshes[k].confidence), 6) for k in ks],
        }
        obj: dict = {"type": "CityFurniture", "attributes": attrs, "geometry": []}
        if ks:
            obj["geometry"] = [{"type": "MultiSolid", "lod": "2", "boundaries": [_solid(meshes[k], index[k]) for k in ks]}]
        objects[sid] = obj
    metadata: dict = {"title": title or f"Signer unit {model.unit.site_id}", "signer:frame": model.frame.extras()}
    if len(verts):
        lo = verts.min(axis=0) * SCALE + np.array(translate)
        hi = verts.max(axis=0) * SCALE + np.array(translate)
        metadata["geographicalExtent"] = [round(float(v), 3) for v in (*lo, *hi)]
    return {
        "type": "CityJSON",
        "version": "2.0",
        "transform": {"scale": [SCALE, SCALE, SCALE], "translate": translate},
        "metadata": metadata,
        "CityObjects": objects,
        "vertices": verts.tolist(),
    }


def cityjson_bytes(model: SignerModel, meshes: Iterable[Mesh], *, title: str | None = None) -> bytes:
    text = json.dumps(to_plain(cityjson(model, meshes, title=title)), sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    return (text + "\n").encode("utf-8")
