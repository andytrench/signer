"""glTF 2.0 binary writer (FR-EX-3, FR-EX-6, FR-EX-7, FR-RH-1, AC-H5).

Pure numpy. The unit frame (x east, y north, z up) maps to glTF's Y-up frame
as gltf(X, Y, Z) = unit(x, z, -y). Every mesh is one node named by its mesh
id; per-corner attributes are unwelded and deduplicated in first-use order so
the same meshes always give the same bytes.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable, Mapping

import numpy as np

from signer.assets.materials import PROVENANCE_COLORS, materials
from signer.model.frame import Frame
from signer.model.mesh import Mesh

AXIS = "gltf(X,Y,Z)=unit(x,z,-y)"
GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
FLOAT = 5126
UNSIGNED_INT = 5125

NODE_EXTRAS = ("element_id", "structure_id", "family", "layer", "part", "material", "rf_class", "source", "confidence")


def signer_version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover
        return "0.0.0"
    try:
        return version("signer")
    except PackageNotFoundError:
        return "0.0.0"


def to_gltf(xyz: np.ndarray) -> np.ndarray:
    """Unit (x, y, z) to glTF (X, Y, Z) = (x, z, -y) (FR-EX-6)."""
    a = np.asarray(xyz, dtype=np.float64)
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)


def corner_attributes(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-corner (M, 3, k) position, normal, uv0, uv1 in the unit frame.

    Missing normals become flat face normals; missing uvs become zeros."""
    pos = mesh.vertices[mesh.faces]
    m = len(mesh.faces)
    if mesh.normals is not None:
        nrm = np.asarray(mesh.normals, dtype=np.float64).reshape(m, 3, 3)
    else:
        fn = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
        nrm = np.repeat(fn[:, None, :], 3, axis=1)
    length = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(length > 1e-12, nrm / np.maximum(length, 1e-12), np.array([0.0, 0.0, 1.0]))
    uv0 = np.zeros((m, 3, 2)) if mesh.uv0 is None else np.asarray(mesh.uv0, dtype=np.float64).reshape(m, 3, 2)
    uv1 = np.zeros((m, 3, 2)) if mesh.uv1 is None else np.asarray(mesh.uv1, dtype=np.float64).reshape(m, 3, 2)
    return pos, nrm, uv0, uv1


def unweld(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """glTF-frame float32 (position, normal, uv0, uv1) per vertex and uint32 indices.

    Corners with identical (position, normal, uv0, uv1) share a vertex; vertices
    are numbered in order of first use."""
    pos, nrm, uv0, uv1 = corner_attributes(mesh)
    data = np.concatenate([to_gltf(pos), to_gltf(nrm), uv0, uv1], axis=-1).reshape(-1, 10).astype(np.float32)
    data = data + np.float32(0.0)  # -0.0 -> 0.0 so equal values dedupe
    data = np.ascontiguousarray(data)
    keys = data.view(np.dtype((np.void, data.dtype.itemsize * data.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    verts = data[first[order]]
    indices = rank[inverse.ravel()].astype(np.uint32)
    return verts[:, 0:3], verts[:, 3:6], verts[:, 6:8], verts[:, 8:10], indices


class _Builder:
    def __init__(self) -> None:
        self.blob = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def add(self, array: np.ndarray, kind: str, component: int, target: int, minmax: bool = False) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        raw = np.ascontiguousarray(array).tobytes()
        self.views.append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(raw), "target": target})
        self.blob += raw
        acc = {"bufferView": len(self.views) - 1, "componentType": component, "count": len(array), "type": kind}
        if minmax:
            acc["min"] = [float(v) for v in array.min(axis=0)]
            acc["max"] = [float(v) for v in array.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _node_extras(mesh: Mesh, lod: int | None) -> dict:
    out = {
        "element_id": mesh.element_id,
        "structure_id": mesh.structure_id,
        "family": mesh.family,
        "layer": mesh.layer,
        "part": mesh.part,
        "material": mesh.material,
        "rf_class": mesh.rf_class,
        "source": mesh.source.value,
        "confidence": round(float(mesh.confidence), 6),
    }
    if lod is not None:
        out["lod"] = int(lod)
    return out


def _materials(meshes: list[Mesh], provenance: bool) -> tuple[list[dict], dict[str, int]]:
    out, index = [], {}
    if provenance:
        for src in sorted({m.source.value for m in meshes}):
            r, g, b = PROVENANCE_COLORS[src]
            index[src] = len(out)
            out.append({
                "name": f"provenance:{src}",
                "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, 1.0], "metallicFactor": 0.0,
                                         "roughnessFactor": 1.0},
                "extras": {"source": src},
            })
        return out, index
    table = materials()
    for slot in sorted({m.material for m in meshes}):
        if slot not in table:
            raise KeyError(f"material slot {slot!r} is not in rf_materials.toml (FR-AS-5)")
        mat = table[slot]
        r, g, b = mat.base_color
        index[slot] = len(out)
        out.append({
            "name": slot,
            "pbrMetallicRoughness": {"baseColorFactor": [float(r), float(g), float(b), 1.0],
                                     "metallicFactor": float(mat.metallic), "roughnessFactor": float(mat.roughness)},
            "extras": {"rf_class": mat.rf_class},
        })
    return out, index


def _check(meshes: list[Mesh], what: str) -> list[Mesh]:
    out = sorted(meshes, key=lambda m: m.id)
    seen = set()
    for m in out:
        if m.triangles == 0:
            raise ValueError(f"{what}: mesh {m.id} has no triangles (FR-AS-8)")
        if m.id in seen:
            raise ValueError(f"{what}: duplicate mesh id {m.id}")
        seen.add(m.id)
    return out


def gltf_document(meshes: Iterable[Mesh], frame: Frame, *, provenance: bool = False,
                  lods: Mapping[int, Iterable[Mesh]] | None = None) -> tuple[dict, bytes]:
    """The glTF JSON document and its binary buffer."""
    base = _check(list(meshes), "meshes")
    levels: dict[int, list[Mesh]] = {}
    if lods:
        for level in sorted(lods):
            if int(level) == 0:
                continue  # level 0 is `meshes`
            levels[int(level)] = _check(list(lods[level]), f"lod {level}")
    everything = base + [m for level in sorted(levels) for m in levels[level]]
    mats, mat_index = _materials(everything, provenance)

    b = _Builder()
    gl_meshes: list[dict] = []
    nodes: list[dict] = []

    def emit(mesh: Mesh, lod: int | None) -> int:
        p, n, t0, t1, idx = unweld(mesh)
        attrs = {
            "POSITION": b.add(p, "VEC3", FLOAT, ARRAY_BUFFER, minmax=True),
            "NORMAL": b.add(n, "VEC3", FLOAT, ARRAY_BUFFER),
            "TEXCOORD_0": b.add(t0, "VEC2", FLOAT, ARRAY_BUFFER),
            "TEXCOORD_1": b.add(t1, "VEC2", FLOAT, ARRAY_BUFFER),
        }
        ind = b.add(idx, "SCALAR", UNSIGNED_INT, ELEMENT_ARRAY_BUFFER)
        key = mesh.source.value if provenance else mesh.material
        gl_meshes.append({"name": mesh.id, "primitives": [
            {"attributes": attrs, "indices": ind, "material": mat_index[key], "mode": 4}]})
        nodes.append({"name": mesh.id, "mesh": len(gl_meshes) - 1, "extras": _node_extras(mesh, lod)})
        return len(nodes) - 1

    base_nodes = [emit(m, None) for m in base]
    doc: dict = {}
    if not levels:
        roots = base_nodes
    else:
        lod_nodes = {level: [emit(m, level) for m in ms] for level, ms in levels.items()}
        by_structure: dict[str, dict[int, list[int]]] = {}
        for i in base_nodes:
            by_structure.setdefault(nodes[i]["extras"]["structure_id"], {}).setdefault(0, []).append(i)
        for level, ids in lod_nodes.items():
            for i in ids:
                by_structure.setdefault(nodes[i]["extras"]["structure_id"], {}).setdefault(level, []).append(i)
        roots = []
        for sid in sorted(by_structure):
            group = by_structure[sid]
            parents = {}
            for level in sorted(group):
                name = sid if level == 0 else f"{sid}:lod{level}"
                nodes.append({"name": name, "children": group[level],
                              "extras": {"structure_id": sid, "lod": level}})
                parents[level] = len(nodes) - 1
            coarser = [parents[level] for level in sorted(parents) if level > 0]
            if 0 not in parents:
                raise ValueError(f"structure {sid} has coarser levels but no level 0 meshes (FR-AS-1)")
            if coarser:
                nodes[parents[0]]["extensions"] = {"MSFT_lod": {"ids": coarser}}
            roots.append(parents[0])
        doc["extensionsUsed"] = ["MSFT_lod"]

    doc["asset"] = {
        "version": "2.0",
        "generator": f"signer {signer_version()}",
        "extras": {"frame": {**frame.extras(), "axis": AXIS}},
    }
    doc["scene"] = 0
    doc["scenes"] = [{"nodes": roots}]
    doc["nodes"] = nodes
    if gl_meshes:
        doc["meshes"] = gl_meshes
        doc["materials"] = mats
        doc["accessors"] = b.accessors
        doc["bufferViews"] = b.views
        doc["buffers"] = [{"byteLength": len(b.blob)}]
    return doc, bytes(b.blob)


def pack_glb(doc: dict, blob: bytes) -> bytes:
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<II", len(text), CHUNK_JSON) + text
    if blob:
        blob = blob + b"\x00" * (-len(blob) % 4)
        chunks += struct.pack("<II", len(blob), CHUNK_BIN) + blob
    return struct.pack("<III", GLB_MAGIC, GLB_VERSION, 12 + len(chunks)) + chunks


def glb_bytes(meshes: Iterable[Mesh], frame: Frame, *, provenance: bool = False,
              lods: Mapping[int, Iterable[Mesh]] | None = None) -> bytes:
    """meshes.glb (or meshes_provenance.glb with provenance=True) as bytes.

    lods maps a level (1, 2, 3) to its meshes; level 0 is `meshes`. With lods,
    each structure gets a parent node holding its level 0 mesh nodes and an
    `MSFT_lod` extension pointing at one parent node per coarser level."""
    doc, blob = gltf_document(meshes, frame, provenance=provenance, lods=lods)
    return pack_glb(doc, blob)
