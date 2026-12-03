"""meshes_realtime.glb: the real-time profile as a game-engine asset (D-031, FR-AS-1 to FR-AS-8, FR-EX-6, FR-EX-7).

Layout (docs/REALTIME.md):

- Scene 0 "realtime" (the default): one root node per structure, named by its
  id, holding its level 0 part nodes. A structure with repeated identical
  parts (FR-AS-7) has a second root, `<id>:instances`, whose plain nodes
  reuse one shared prototype mesh each, so every glTF reader draws them and
  engines import one mesh asset per prototype.
- Scene 1 "realtime_gpu_instances": only the `<id>:instances:gpu` roots, one
  `EXT_mesh_gpu_instancing` node per prototype (TRANSLATION, SCALE and a
  `_UV1_ST` lightmap rectangle per instance). A renderer with the extension
  draws scene 0 without its `<id>:instances` roots, plus scene 1. Scenes
  share no nodes (glTF readers give a node one parent).
- Scene 2 "collision": one node per structure, `<structure id>:collision`,
  whose mesh (positions only, no material) holds its convex boxes: the level
  2 template boxes and one box per waterfall object. Its extras list each
  box (`boxes`: element id, part, glTF-frame centre, rotation and half
  extents) so an engine can build box colliders without reading the mesh.
- Levels 1 to 3 (FR-AS-1): each structure root carries `MSFT_lod` with the
  ids of its `<id>:lod1`, `:lod2` and `:lod3` nodes and `MSFT_screencoverage`
  hints; readers without `MSFT_lod` draw level 0. A coarse level is one mesh
  per structure (one primitive per slot); a level with no fewer triangles
  than the one before it reuses that level's mesh.

Geometry is quantized with `KHR_mesh_quantization` (required): positions as
SHORT on a power-of-two grid of at least 2^-10 m per mesh, dequantized by the
node's translation and uniform scale; normals as normalized BYTE; TEXCOORD_0
as float metres less a whole number of metres per mesh (tiles are 1 m, so
nothing moves); TEXCOORD_1 as normalized UNSIGNED_SHORT. Indices are
UNSIGNED_SHORT where a mesh has under 65,536 vertices. Materials are
metallic-roughness PBR per real-time slot with the shared procedural textures
embedded once (FR-AS-5). The frame is `asset.extras.frame` as in meshes.glb.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

import numpy as np

from signer.assets import lod as L
from signer.assets.instancing import Prototype, find_prototypes
from signer.assets.materials import materials, rf_class, surface_slots
from signer.assets.textures import KINDS, texture_png
from signer.export.glb import AXIS, corner_attributes, pack_glb, signer_version, to_gltf
from signer.model import parts as P
from signer.model.mesh import Mesh
from signer.model.schema import SignerModel, Structure
from signer.solids.atlas import mesh_side, structure_atlas
from signer.solids.prism import prism_mesh

QUANT_STEP = 2.0 ** -10  # finest position grid, metres
QMAX = 32767
LEVELS = (1, 2, 3)
SCREEN_COVERAGE = [0.3, 0.1, 0.03, 0.0]  # MSFT_screencoverage for levels 0..3: nothing is ever culled
SCENE_NAMES = ("realtime", "realtime_gpu_instances", "collision")
FRONT_DOT = 0.9

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
BYTE, UNSIGNED_BYTE, SHORT, UNSIGNED_SHORT, UNSIGNED_INT, FLOAT = 5120, 5121, 5122, 5123, 5125, 5126
LINEAR, LINEAR_MIPMAP_LINEAR, REPEAT = 9729, 9987, 10497


# ----------------------------------------------------------------- slots


def face_slots(mesh: Mesh, st: Structure | None) -> list[str]:
    """The real-time slot of each face (FR-AS-5). A mesh matching a `[[surface]]` rule gets its front slot on
    the broad faces looking away from the structure's u axis (both broad faces when the mesh sits on the
    axis) and its body slot elsewhere; any other mesh keeps its own slot."""
    rule = surface_slots(mesh.part, mesh.material)
    if rule is None:
        return [mesh.material] * mesh.triangles
    front, body = rule
    tri = mesh.vertices[mesh.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-12)[:, None]
    broad = n[int(np.argmax(np.round(area, 9)))]
    side = 0.0
    if st is not None:
        o, _, V, _ = P.frame_axes(st.placement)
        offset = float((mesh.vertices.mean(axis=0) - o) @ V)
        if abs(offset) > 1e-3 and abs(float(broad @ V)) > 1e-3:
            side = math.copysign(1.0, offset * float(broad @ V))
    dots = n @ broad
    is_front = dots > FRONT_DOT if side > 0 else dots < -FRONT_DOT if side < 0 else np.abs(dots) > FRONT_DOT
    return [front if f else body for f in is_front]


# ----------------------------------------------------------------- buffer


class _Buffer:
    VIEWS = (("position", 8, ARRAY_BUFFER), ("normal", 4, ARRAY_BUFFER), ("vec3_f", 12, ARRAY_BUFFER),
             ("vec4_f", 16, ARRAY_BUFFER), ("uv0", 8, ARRAY_BUFFER), ("uv1", 4, ARRAY_BUFFER),
             ("index", None, ELEMENT_ARRAY_BUFFER), ("instance", None, None))

    def __init__(self) -> None:
        self.data = {name: bytearray() for name, _, _ in self.VIEWS}
        self.accessors: list[dict] = []
        self.images: list[bytes] = []

    def add(self, view: str, raw: bytes, acc: dict, align: int = 4) -> int:
        buf = self.data[view]
        while len(buf) % align:
            buf.append(0)
        self.accessors.append({**acc, "_view": view, "byteOffset": len(buf)})
        buf += raw
        return len(self.accessors) - 1

    def view_of(self, index: int, first: int, count: int, minmax: dict | None) -> int:
        """An accessor over elements [first, first + count) of accessor `index`'s data, without copying it."""
        acc = self.accessors[index]
        stride = {name: st for name, st, _ in self.VIEWS}[acc["_view"]]
        sub = {**acc, "byteOffset": acc["byteOffset"] + first * stride, "count": count}
        sub.pop("min", None)
        sub.pop("max", None)
        if minmax:
            sub.update(minmax)
        self.accessors.append(sub)
        return len(self.accessors) - 1

    def finish(self) -> tuple[list[dict], list[dict], list[int], bytes]:
        """(bufferViews, accessors, image bufferView ids, blob)."""
        blob = bytearray()
        views, index = [], {}
        for name, stride, target in self.VIEWS:
            raw = self.data[name]
            if not raw:
                continue
            while len(blob) % 8:
                blob.append(0)
            view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)}
            if stride:
                view["byteStride"] = stride
            if target:
                view["target"] = target
            index[name] = len(views)
            views.append(view)
            blob += raw
        image_views = []
        for img in self.images:
            while len(blob) % 8:
                blob.append(0)
            image_views.append(len(views))
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(img)})
            blob += img
        accessors = []
        for acc in self.accessors:
            a = {k: v for k, v in acc.items() if k != "_view"}
            a["bufferView"] = index[acc["_view"]]
            if a["byteOffset"] == 0:
                del a["byteOffset"]
            accessors.append(a)
        return views, accessors, image_views, bytes(blob)


# (attribute, numpy dtype) -> (buffer view, componentType, type, normalized, padded width)
_ATTRIBUTE = {
    ("POSITION", "<i2"): ("position", SHORT, "VEC3", False, 4),
    ("POSITION", "<f4"): ("vec3_f", FLOAT, "VEC3", False, 3),
    ("NORMAL", "|i1"): ("normal", BYTE, "VEC3", True, 4),
    ("NORMAL", "<f4"): ("vec3_f", FLOAT, "VEC3", False, 3),
    ("TANGENT", "|i1"): ("normal", BYTE, "VEC4", True, 4),
    ("TANGENT", "<f4"): ("vec4_f", FLOAT, "VEC4", False, 4),
    ("TEXCOORD_0", "<f4"): ("uv0", FLOAT, "VEC2", False, 2),
    ("TEXCOORD_1", "<u2"): ("uv1", UNSIGNED_SHORT, "VEC2", True, 2),
    ("TEXCOORD_1", "<f4"): ("uv0", FLOAT, "VEC2", False, 2),
}


def corner_tangents(pos: np.ndarray, nrm: np.ndarray, uv0: np.ndarray) -> np.ndarray:
    """(M, 3, 4) tangents for normal maps: the face's dP/du from uv0, made orthogonal to each corner normal,
    with w the bitangent sign (glTF: bitangent = cross(normal, tangent.xyz) * w)."""
    e1, e2 = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
    d1, d2 = uv0[:, 1] - uv0[:, 0], uv0[:, 2] - uv0[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-12
    r = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    fallback = np.cross(nrm[:, 0], np.where(np.abs(nrm[:, 0, 2:3]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]))
    t = np.where(ok[:, None] & (np.linalg.norm(t, axis=1, keepdims=True) > 1e-12), t, fallback)
    t3 = np.repeat(t[:, None, :], 3, axis=1)
    t3 = t3 - nrm * np.einsum("mck,mck->mc", nrm, t3)[..., None]
    length = np.linalg.norm(t3, axis=-1, keepdims=True)
    alt = np.cross(nrm, np.where(np.abs(nrm[..., 2:3]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]))
    t3 = np.where(length > 1e-9, t3 / np.maximum(length, 1e-12), alt / np.linalg.norm(alt, axis=-1, keepdims=True))
    sign = np.where(np.einsum("mck,mk->mc", np.cross(nrm, t3), b) < 0, -1.0, 1.0)
    return np.concatenate([t3, sign[..., None]], axis=-1)


def _minmax(v: np.ndarray, quantized: bool) -> dict:
    cast = int if quantized else float
    return {"min": [cast(x) for x in v.min(0)], "max": [cast(x) for x in v.max(0)]}


def _chunks(tri: np.ndarray, limit: int = 65535) -> list[tuple[int, int, int, int]]:
    """Split triangles (in order) into runs whose vertex index range spans at most `limit` vertices, so each
    run indexes a contiguous slice of the vertex arrays with 16-bit indices: (first, end, lo, hi)."""
    out, f0 = [], 0
    tmin, tmax = tri.min(axis=1), tri.max(axis=1)
    lo, hi = int(tmin[0]), int(tmax[0])
    for f in range(1, len(tri)):
        nlo, nhi = min(lo, int(tmin[f])), max(hi, int(tmax[f]))
        if nhi - nlo >= limit:
            out.append((f0, f, lo, hi))
            f0, nlo, nhi = f, int(tmin[f]), int(tmax[f])
        lo, hi = nlo, nhi
    out.append((f0, len(tri), lo, hi))
    return out


def _padded(a: np.ndarray, width: int) -> np.ndarray:
    out = np.zeros((len(a), width), dtype=a.dtype)
    out[:, :a.shape[1]] = a
    return out


# ----------------------------------------------------------------- writer


class _Writer:
    def __init__(self, model: SignerModel, quantize: bool) -> None:
        self.model = model
        self.quantize = quantize
        self.buf = _Buffer()
        self.meshes: list[dict] = []
        self.nodes: list[dict] = []
        self.slot_index: dict[str, int] = {}
        self.structures = {st.id: st for st in model.structures}

    # --- geometry

    def _quantize_positions(self, pos: np.ndarray) -> tuple[np.ndarray, list[float], float]:
        """(int16 corners, node translation, node scale) on a power-of-two grid."""
        lo, hi = pos.reshape(-1, 3).min(0), pos.reshape(-1, 3).max(0)
        step = QUANT_STEP
        while float((hi - lo).max()) / 2 / step > QMAX - 2:
            step *= 2
        off = np.round((lo + hi) / 2 / step) * step
        q = np.round((pos - off) / step)
        assert np.abs(q).max() <= QMAX
        return q.astype(np.int16), [float(v) for v in off], float(step)

    def emit_mesh(self, name: str, mesh: Mesh, slots: list[str] | None, uv1: np.ndarray | None,
                  extras: dict) -> tuple[int, dict]:
        """A glTF mesh with one primitive per slot (None: positions only, for collision); returns
        (mesh index, node TRS dict that dequantizes it). Corners with equal quantized attributes share a
        vertex, numbered in order of first use."""
        pos, nrm, uv0, _ = corner_attributes(mesh)
        m = len(mesh.faces)
        q = self.quantize
        cols: list[tuple[str, np.ndarray]] = []  # (attribute, (m * 3, k) array)
        trs: dict = {}
        g = to_gltf(pos).reshape(-1, 3)
        if q:
            qp, off, step = self._quantize_positions(g)
            cols.append(("POSITION", qp))
            if any(off):
                trs["translation"] = off
            trs["scale"] = [step, step, step]
        else:
            cols.append(("POSITION", g.astype(np.float32)))
        if slots is not None:
            n3 = to_gltf(nrm).reshape(-1, 3)
            cols.append(("NORMAL", np.round(n3 * 127).astype(np.int8) if q else n3.astype(np.float32)))
            table = materials()
            if any(table[s].realtime.normal_texture for s in set(slots)):
                t = corner_tangents(pos, nrm, uv0)
                t4 = np.concatenate([to_gltf(t[..., :3]), t[..., 3:]], axis=-1).reshape(-1, 4)
                cols.append(("TANGENT", np.round(t4 * 127).astype(np.int8) if q else t4.astype(np.float32)))
            flat0 = uv0.reshape(-1, 2)
            cols.append(("TEXCOORD_0", (flat0 - np.floor(flat0.min(axis=0))).astype(np.float32)))
            if uv1 is not None:
                flat1 = np.clip(uv1.reshape(-1, 2), 0.0, 1.0)
                cols.append(("TEXCOORD_1", np.round(flat1 * 65535).astype(np.uint16) if q else flat1.astype(np.float32)))
        raw = [np.ascontiguousarray(a).view(np.uint8).reshape(m * 3, -1) for _, a in cols]
        data = np.ascontiguousarray(np.concatenate(raw, axis=1))
        keys = data.view(np.dtype((np.void, data.shape[1]))).ravel()
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        indices = rank[inverse.ravel()].reshape(m, 3)
        n = len(order)
        picked = first[order]
        b = self.buf
        attrs, values = {}, {}
        for attr, a in cols:
            v = np.ascontiguousarray(a[picked])
            spec = _ATTRIBUTE[(attr, v.dtype.str)]
            acc = {"componentType": spec[1], "count": n, "type": spec[2]}
            if spec[3]:
                acc["normalized"] = True
            if attr == "POSITION":
                acc.update(_minmax(v, q))
                values[attr] = v
            width = spec[4]
            attrs[attr] = b.add(spec[0], (_padded(v, width) if width != v.shape[1] else v).tobytes(), acc)
        prims = []
        groups = [(None, np.arange(m))] if slots is None else [
            (s, np.flatnonzero(np.array(slots) == s)) for s in sorted(set(slots))]
        for slot, faces in groups:
            for f0, f1, lo, hi in _chunks(indices[faces]) if n > 65535 else [(0, len(faces), 0, n - 1)]:
                idx = indices[faces[f0:f1]].ravel() - lo
                small = hi - lo < 65535
                acc = b.add("index", idx.astype(np.uint16 if small else np.uint32).tobytes(),
                            {"componentType": UNSIGNED_SHORT if small else UNSIGNED_INT, "count": len(idx),
                             "type": "SCALAR"})
                sub = attrs if (lo, hi) == (0, n - 1) else {
                    k: b.view_of(a, lo, hi - lo + 1, _minmax(values[k][lo:hi + 1], q) if k == "POSITION" else None)
                    for k, a in attrs.items()}
                prim = {"attributes": sub, "indices": acc, "mode": 4}
                if slot is not None:
                    prim["material"] = self.slot_index[slot]
                prims.append(prim)
        self.meshes.append({"name": name, "primitives": prims, **({"extras": extras} if extras else {})})
        return len(self.meshes) - 1, trs

    def node(self, node: dict) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    # --- extras

    def part_extras(self, mesh: Mesh, slots: list[str], lod: int) -> dict:
        main = Counter(slots).most_common(1)[0][0] if slots else mesh.material
        return {
            "element_id": mesh.element_id, "structure_id": mesh.structure_id,
            "family": mesh.family, "layer": mesh.layer, "part": mesh.part, "material": main,
            "slots": sorted(set(slots)), "rf_class": rf_class(mesh.material), "source": mesh.source.value,
            "confidence": round(float(mesh.confidence), 6), "lod": lod,
        }

    def structure_extras(self, st: Structure, meshes: list[Mesh], lod: int) -> dict:
        slot = min(Counter(m.material for m in meshes).items(), key=lambda kv: (-kv[1], kv[0]))[0]
        prov = st.prov
        return {
            "element_id": st.id, "structure_id": st.id, "family": st.family, "layer": "S0", "part": "structure",
            "material": slot, "rf_class": rf_class(slot), "source": prov.source.value if prov else "rule",
            "confidence": round(float(prov.confidence), 6) if prov else 0.0, "lod": lod,
        }


def _collision_boxes(st: Structure) -> list[P.Prism]:
    """Convex collision boxes of one structure: the level 2 template boxes, then one box per waterfall object
    in its grid frame, bounding its cells."""
    out = [L.oriented_box(st, pr) for pr in L.template_prisms(st, 2)]
    for obj in st.waterfall:
        cells = [c for c in obj.cells if c.top > c.bottom]
        if not cells:
            continue
        ca, sa = math.cos(obj.heading), math.sin(obj.heading)
        A, B, Z = np.array([ca, sa, 0.0]), np.array([-sa, ca, 0.0]), np.array([0.0, 0.0, 1.0])
        a0, a1 = min(c.i for c in cells) * obj.cell, (max(c.i for c in cells) + 1) * obj.cell
        b0, b1 = min(c.j for c in cells) * obj.cell, (max(c.j for c in cells) + 1) * obj.cell
        z0, z1 = min(c.bottom for c in cells), max(c.top for c in cells)
        centre = np.array([obj.x, obj.y, 0.0]) + (a0 + a1) / 2 * A + (b0 + b1) / 2 * B + (z0 + z1) / 2 * Z
        out.append(P.box_prism(obj.id, st.id, "waterfall", "S9", "unknown_rigid", -1, centre, A, B, Z,
                               (a1 - a0) / 2, (b1 - b0) / 2, (z1 - z0) / 2))
    return out


def concat(meshes: list[Mesh], name: str) -> Mesh:
    """One mesh holding several closed bodies (a structure's coarse level or its collision boxes)."""
    first = meshes[0]
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    stack = [np.concatenate([getattr(m, a) for m in meshes]) if all(getattr(m, a) is not None for m in meshes)
             else None for a in ("normals", "uv0")]
    return Mesh(name, first.structure_id, first.structure_id, first.family, "S0", "envelope", first.material,
                first.rf_class, first.source, first.confidence, np.vstack([m.vertices for m in meshes]),
                np.vstack([m.faces + o for m, o in zip(meshes, offsets, strict=True)]), stack[0], stack[1])


def _quaternion(r: np.ndarray) -> list[float]:
    """(x, y, z, w) of a rotation matrix."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    if q[3] < 0:
        q = [-c for c in q]
    return [round(float(c), 6) + 0.0 for c in q]


def box_params(pr: P.Prism) -> dict:
    """A collision box in the glTF frame: centre, rotation (x, y, z, w) and half extents, metres."""
    axes = [pr.e1 / np.linalg.norm(pr.e1), pr.e2 / np.linalg.norm(pr.e2), pr.w / np.linalg.norm(pr.w)]
    v = pr.vertices()
    proj = np.column_stack([v @ a for a in axes])
    lo, hi = proj.min(0), proj.max(0)
    centre = sum(((lo[i] + hi[i]) / 2) * axes[i] for i in range(3))
    rot = np.column_stack([to_gltf(a) for a in axes])
    return {"element_id": pr.element_id, "part": pr.part,
            "center": [round(float(c), 4) + 0.0 for c in to_gltf(centre)], "rotation": _quaternion(rot),
            "half_extents": [round(float(h), 4) for h in (hi - lo) / 2]}


def _material(slot: str, textures: dict[str, int]) -> dict:
    mat = materials()[slot]
    pbr = mat.realtime
    out: dict = {"name": slot, "extras": {"slot": slot, "rf_class": mat.rf_class, "placeholder": mat.placeholder}}
    r, g, b = pbr.base_color
    mr: dict = {"baseColorFactor": [float(r), float(g), float(b), 1.0], "metallicFactor": float(pbr.metallic),
                "roughnessFactor": float(pbr.roughness)}
    if pbr.base_color_texture:
        mr["baseColorTexture"] = {"index": textures[pbr.base_color_texture]}
    if pbr.orm_texture:
        mr["metallicRoughnessTexture"] = {"index": textures[pbr.orm_texture]}
        out["occlusionTexture"] = {"index": textures[pbr.orm_texture]}
    if pbr.normal_texture:
        out["normalTexture"] = {"index": textures[pbr.normal_texture], "scale": float(pbr.normal_scale)}
    out["pbrMetallicRoughness"] = mr
    return out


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


def realtime_document(model: SignerModel, level0: list[Mesh], levels: Mapping[int, list[Mesh]] | None = None, *,
                      quantize: bool = True, collision: bool = True) -> tuple[dict, bytes]:
    """The real-time glTF document and its binary buffer. `levels` maps 1, 2, 3 to their meshes; by default
    they come from `signer.solids.generate_levels(model, profile="realtime")`."""
    if levels is None:
        from signer.solids import generate_levels

        levels = generate_levels(model, profile="realtime", level0=list(level0))
    w = _Writer(model, quantize)
    base = _check(list(level0), "level 0")
    coarse = {int(k): _check(list(v), f"level {k}") for k, v in sorted(levels.items()) if int(k) > 0}

    def st_of(m: Mesh) -> Structure | None:
        return w.structures.get(m.structure_id)

    slots0 = {m.id: face_slots(m, st_of(m)) for m in base}
    slots_c = {k: {m.id: face_slots(m, st_of(m)) for m in ms} for k, ms in coarse.items()}

    # materials and textures (FR-AS-5): one per slot in use, textures embedded once
    used = sorted({s for v in slots0.values() for s in v} | {s for d in slots_c.values() for v in d.values() for s in v})
    table = materials()
    for s in used:
        if s not in table or table[s].realtime is None:
            raise KeyError(f"material slot {s!r} has no real-time PBR in rf_materials.toml (FR-AS-5)")
    tex_names = sorted({t for s in used for t in (table[s].realtime.base_color_texture, table[s].realtime.normal_texture,
                                                   table[s].realtime.orm_texture) if t})
    for t in tex_names:
        if t not in KINDS:
            raise KeyError(f"unknown texture {t!r}")
    tex_index = {t: i for i, t in enumerate(tex_names)}
    w.buf.images = [texture_png(t) for t in tex_names]
    mats = []
    for s in used:
        w.slot_index[s] = len(mats)
        mats.append(_material(s, tex_index))

    # FR-AS-7: prototypes over level 0, keyed with their face slots
    protos, _ = find_prototypes(base, extra=lambda m: "|".join(slots0[m.id]).encode())
    proto_of: dict[str, Prototype] = {m.id: p for p in protos for m in p.instances}

    by_st: dict[str, list[Mesh]] = {}
    for m in base:
        by_st.setdefault(m.structure_id, []).append(m)

    proto_gl: dict[str, tuple[int, dict]] = {}
    roots0, roots_gpu, roots_col = [], [], []
    for sid in sorted(by_st):
        meshes = by_st[sid]
        st = w.structures.get(sid)
        # FR-AS-4 set 1: one atlas per structure, one square per part (instances get their own square)
        sides = []
        for m in meshes:
            src = proto_of[m.id].mesh if m.id in proto_of else m
            sides.append(mesh_side(src.uv1, src.vertices[src.faces]) if src.uv1 is not None else 1.0)
        rects = structure_atlas(sides)
        part_nodes, inst_nodes, gpu_groups = [], [], {}
        for m, (scale, ou, ov) in zip(meshes, rects, strict=True):
            extras = w.part_extras(m, slots0[m.id], 0)
            p = proto_of.get(m.id)
            if p is None:
                uv1 = None if m.uv1 is None else m.uv1 * scale + np.array([ou, ov])
                gi, trs = w.emit_mesh(m.id, m, slots0[m.id], uv1, {})
                part_nodes.append(w.node({"name": m.id, "mesh": gi, **trs, "extras": extras}))
                continue
            if p.key not in proto_gl:
                proto_gl[p.key] = w.emit_mesh(f"prototype:{p.key}", p.mesh, slots0[p.mesh.id], p.mesh.uv1,
                                              {"prototype": p.key, "instances": len(p.instances)})
            gi, trs = proto_gl[p.key]
            t = to_gltf(p.translation(m))
            tr = np.array(trs.get("translation", [0.0, 0.0, 0.0])) + t
            extras = {**extras, "prototype": p.key, "uv1_st": [scale, scale, ou, ov]}
            node = {"name": m.id, "mesh": gi, "translation": [float(v) for v in tr], "extras": extras}
            if "scale" in trs:
                node["scale"] = trs["scale"]
            inst_nodes.append(w.node(node))
            gpu_groups.setdefault(p.key, []).append((m, node, extras))

        root_extras = w.structure_extras(st, meshes, 0) if st else w.part_extras(meshes[0], [], 0)
        lod_ids, prev = [], None
        for k, ms in coarse.items():
            ms = [m for m in ms if m.structure_id == sid]
            if not ms:
                continue
            merged = concat(ms, f"{sid}:lod{k}")
            mslots = [s for m in ms for s in slots_c[k][m.id]]
            if prev is not None and merged.triangles >= prev[0]:
                gi, trs = prev[1]  # not simpler than the finer level: draw that one (it contains itself)
            else:
                gi, trs = w.emit_mesh(merged.id, merged, mslots, None, {})
                prev = (merged.triangles, (gi, trs))
            ex = w.structure_extras(st, ms, k) if st else w.part_extras(ms[0], [], k)
            ex.update({"slots": sorted(set(mslots)), "parts": sorted({m.part for m in ms})})
            lod_ids.append(w.node({"name": merged.id, "mesh": gi, **trs, "extras": ex}))
        root = {"name": sid, "children": part_nodes, "extras": dict(root_extras)}
        if lod_ids:
            root["extensions"] = {"MSFT_lod": {"ids": lod_ids}}
            root["extras"]["MSFT_screencoverage"] = SCREEN_COVERAGE[:len(lod_ids) + 1]
        roots0.append(w.node(root))
        if gpu_groups:
            # FR-AS-7: repeated parts sit in their own roots, plain nodes in scene 0 and one
            # EXT_mesh_gpu_instancing node per prototype in scene 1; their coarser levels are empty,
            # since the structure's coarse meshes already hold them.
            empties = [w.node({"name": f"{sid}:instances:lod{k}", "extras": {**w.structure_extras(st, meshes, k),
                                                                             "instances": "none"}})
                       for k in range(1, len(lod_ids) + 1)]
            lod_ext = {"extensions": {"MSFT_lod": {"ids": empties}}} if empties else {}
            cover = {"MSFT_screencoverage": SCREEN_COVERAGE[:len(empties) + 1]} if empties else {}
            roots0.append(w.node({"name": f"{sid}:instances", "children": inst_nodes, **lod_ext,
                                  "extras": {**root_extras, "instances": "plain", **cover}}))
            kids = []
            for key in sorted(gpu_groups, key=lambda k: gpu_groups[k][0][0].id):
                group = gpu_groups[key]
                gi, trs = proto_gl[key]
                step = trs.get("scale", [1.0, 1.0, 1.0])
                tr = np.array([n["translation"] for _, n, _ in group], dtype=np.float32)
                sc = np.array([step] * len(group), dtype=np.float32)
                st4 = np.array([e["uv1_st"] for _, _, e in group], dtype=np.float32)
                attrs = {
                    "TRANSLATION": w.buf.add("instance", tr.tobytes(), {"componentType": FLOAT, "count": len(group),
                                                                        "type": "VEC3"}),
                    "SCALE": w.buf.add("instance", sc.tobytes(), {"componentType": FLOAT, "count": len(group),
                                                                  "type": "VEC3"}),
                    "_UV1_ST": w.buf.add("instance", st4.tobytes(), {"componentType": FLOAT, "count": len(group),
                                                                     "type": "VEC4"}),
                }
                first = group[0][2]
                ex = {k: first[k] for k in ("element_id", "structure_id", "family", "layer", "part", "material",
                                             "slots", "rf_class", "source", "confidence", "lod", "prototype")}
                ex["instances"] = [{"mesh_id": m.id, **{k: e[k] for k in ("element_id", "source", "confidence")}}
                                   for m, _, e in group]
                kids.append(w.node({"name": f"{sid}:instances:{key}", "mesh": gi,
                                    "extensions": {"EXT_mesh_gpu_instancing": {"attributes": attrs}}, "extras": ex}))
            roots_gpu.append(w.node({"name": f"{sid}:instances:gpu", "children": kids, **lod_ext,
                                     "extras": {**root_extras, "instances": "gpu", **cover}}))

        if collision and st is not None:
            boxes = _collision_boxes(st)
            if boxes:
                bms = [prism_mesh(pr, st) for pr in boxes]
                name = f"{sid}:collision"
                gi, trs = w.emit_mesh(name, concat(bms, name), None, None, {})
                ex = {**w.structure_extras(st, meshes, 2), "collision": "boxes",
                      "boxes": [box_params(pr) for pr in boxes]}
                roots_col.append(w.node({"name": name, "mesh": gi, **trs, "extras": ex}))

    views, accessors, image_views, blob = w.buf.finish()
    doc: dict = {
        "asset": {
            "version": "2.0",
            "generator": f"signer {signer_version()}",
            "extras": {
                "frame": {**model.frame.extras(), "axis": AXIS},
                "realtime": {
                    "profile": "realtime", "lod_levels": [0, *sorted(coarse)], "scenes": list(SCENE_NAMES),
                    "uv0": "metres", "uv1": "per-structure atlas; instances: uv1 * uv1_st[0:2] + uv1_st[2:4]",
                    "embed_m": L.EMBED, "collision": "scene 2: per structure, convex boxes in extras.boxes",
                    "quantization": "KHR_mesh_quantization" if quantize else "none",
                },
            },
        },
        "scene": 0,
        "scenes": [{"name": name, **({"nodes": roots} if roots else {})}  # glTF forbids empty arrays
                   for name, roots in zip(SCENE_NAMES, (roots0, roots_gpu, roots_col), strict=True)],
        "nodes": w.nodes,
    }
    used_ext = ["MSFT_lod"] if any("extensions" in n and "MSFT_lod" in n["extensions"] for n in w.nodes) else []
    if any("extensions" in n and "EXT_mesh_gpu_instancing" in n["extensions"] for n in w.nodes):
        used_ext.append("EXT_mesh_gpu_instancing")
    if quantize and w.meshes:
        used_ext.append("KHR_mesh_quantization")
        doc["extensionsRequired"] = ["KHR_mesh_quantization"]
    if used_ext:
        doc["extensionsUsed"] = sorted(used_ext)
    if w.meshes:
        doc["meshes"] = w.meshes
        doc["materials"] = mats
        doc["accessors"] = accessors
        doc["bufferViews"] = views
        doc["buffers"] = [{"byteLength": len(blob)}]
        if tex_names:
            doc["samplers"] = [{"magFilter": LINEAR, "minFilter": LINEAR_MIPMAP_LINEAR, "wrapS": REPEAT,
                                "wrapT": REPEAT}]
            doc["images"] = [{"name": t, "bufferView": v, "mimeType": "image/png"}
                             for t, v in zip(tex_names, image_views, strict=True)]
            doc["textures"] = [{"name": t, "sampler": 0, "source": i} for i, t in enumerate(tex_names)]
    return doc, blob


def realtime_glb_bytes(model: SignerModel, level0: list[Mesh], levels: Mapping[int, list[Mesh]] | None = None, *,
                       quantize: bool = True, collision: bool = True) -> bytes:
    """meshes_realtime.glb as bytes (AC-H5: the same model gives the same bytes)."""
    doc, blob = realtime_document(model, level0, levels, quantize=quantize, collision=collision)
    return pack_glb(doc, blob)
