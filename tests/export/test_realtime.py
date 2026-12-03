"""meshes_realtime.glb: the real-time profile as a game asset (D-031, FR-AS-1 to FR-AS-8, FR-EX-6, FR-EX-7, AC-H5)."""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pytest

from signer.assets.lod import EMBED
from signer.assets.materials import materials
from signer.export.glb import AXIS, glb_bytes, to_gltf
from signer.export.realtime import SCENE_NAMES, face_slots, realtime_glb_bytes
from signer.model import parts as P
from signer.model.mesh import Mesh
from signer.model.provenance import Provenance, Source
from signer.model.schema import WaterfallCell, WaterfallObject
from signer.model.synthetic import make_scene
from signer.solids import generate

EXTRAS = {"element_id", "structure_id", "family", "part", "material", "rf_class", "source", "confidence", "lod"}
DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read(doc: dict, blob: bytes, index: int) -> np.ndarray:
    """An accessor as floats (normalized integers mapped to [-1, 1] or [0, 1]), honouring byteStride."""
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dt = np.dtype(DTYPE[acc["componentType"]])
    k = WIDTH[acc["type"]]
    stride = view.get("byteStride", dt.itemsize * k)
    start = view["byteOffset"] + acc.get("byteOffset", 0)
    assert start % dt.itemsize == 0
    assert acc.get("byteOffset", 0) + stride * (acc["count"] - 1) + dt.itemsize * k <= view["byteLength"]
    raw = np.frombuffer(blob, dtype=np.uint8, count=stride * acc["count"], offset=start)
    a = np.stack([raw[i * stride:i * stride + dt.itemsize * k].view(dt) for i in range(acc["count"])]) \
        if stride != dt.itemsize * k else raw[:dt.itemsize * k * acc["count"]].view(dt).reshape(-1, k)
    a = a.astype(np.float64)
    if acc.get("normalized"):
        a = np.maximum(a / np.iinfo(dt).max, -1.0)
    return a if k > 1 else a.ravel()


def _waterfall(structure_id: str) -> WaterfallObject:
    cells = [WaterfallCell(i, j, 8.0 + 0.05 * ((i + 2 * j) % 4), 6.5, 0.0, 6.5, 5.5, True, 4)
             for i in range(5) for j in range(3) if (i, j) != (4, 2)]
    return WaterfallObject(f"sgwf_{structure_id}", structure_id, "other", -2.0, 1.0, 0.3, 0.5, cells,
                           Provenance(Source.MEASURED, 0.7))


@pytest.fixture(scope="module")
def rt_model():
    m = copy.deepcopy(make_scene().truth)
    unk = next(st for st in m.structures if st.family == "UNK-OH")
    unk.waterfall = [_waterfall(unk.id)]
    return m


@pytest.fixture(scope="module")
def level0(rt_model):
    return generate(rt_model, profile="realtime")


@pytest.fixture(scope="module")
def glb(rt_model, level0):
    return realtime_glb_bytes(rt_model, level0)


@pytest.fixture(scope="module")
def doc_blob(h, glb):
    return h.read_glb(glb)


def _scene_nodes(doc, scene):
    out, todo = [], list(doc["scenes"][scene].get("nodes", []))
    while todo:
        i = todo.pop(0)
        out.append(i)
        todo += doc["nodes"][i].get("children", [])
    return out


def _lod_nodes(doc):
    out = []
    for i in doc["scenes"][0]["nodes"]:
        for j in doc["nodes"][i].get("extensions", {}).get("MSFT_lod", {}).get("ids", []):
            todo = [j]
            while todo:
                k = todo.pop()
                out.append(k)
                todo += doc["nodes"][k].get("children", [])
    return out


def _world_positions(doc, blob, node: dict) -> np.ndarray:
    prim = doc["meshes"][node["mesh"]]["primitives"][0]
    p = read(doc, blob, prim["attributes"]["POSITION"])
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]))
    t = np.array(node.get("translation", [0.0, 0.0, 0.0]))
    return p * s + t


def _tris(doc, node) -> int:
    return sum(doc["accessors"][p["indices"]]["count"] // 3 for p in doc["meshes"][node["mesh"]]["primitives"])


def test_fr_ex_3_realtime_layout(doc_blob):
    doc, _ = doc_blob
    owners = [i for k in range(len(doc["scenes"])) for i in _scene_nodes(doc, k)]
    assert len(owners) == len(set(owners))  # scenes share no nodes: readers give a node one parent
    assert doc["asset"]["version"] == "2.0"
    assert doc["scene"] == 0
    assert [s["name"] for s in doc["scenes"]] == list(SCENE_NAMES)
    assert doc["extensionsUsed"] == ["EXT_mesh_gpu_instancing", "KHR_mesh_quantization", "MSFT_lod"]
    assert doc["extensionsRequired"] == ["KHR_mesh_quantization"]
    for view in doc["bufferViews"]:
        assert view["byteOffset"] % 4 == 0
        assert view.get("byteStride", 4) % 4 == 0


def test_fr_ex_6_frame_extras_unchanged(doc_blob, h, rt_model):
    doc, _ = doc_blob
    ana, _ = h.read_glb(glb_bytes(generate(rt_model), rt_model.frame))
    assert doc["asset"]["extras"]["frame"] == ana["asset"]["extras"]["frame"]
    assert doc["asset"]["extras"]["frame"]["axis"] == AXIS == "gltf(X,Y,Z)=unit(x,z,-y)"


def test_fr_ex_7_every_node_carries_extras(doc_blob):
    doc, _ = doc_blob
    for n in doc["nodes"]:
        assert EXTRAS <= set(n["extras"]), n["name"]
        assert n["extras"]["rf_class"] in {"conductor", "dielectric", "composite"}
        assert n["extras"]["source"] in {"measured", "inventory", "vector", "rule"}


def test_fr_as_8_names_stable_and_no_empty_meshes(doc_blob, level0):
    doc, _ = doc_blob
    names = [doc["nodes"][i]["name"] for i in _scene_nodes(doc, 0)]
    assert len(names) == len(set(names))
    parts = {doc["nodes"][i]["name"] for i in _scene_nodes(doc, 0) if "mesh" in doc["nodes"][i]}
    assert parts == {m.id for m in level0}
    for gm in doc["meshes"]:
        assert gm["primitives"]
        for prim in gm["primitives"]:
            assert doc["accessors"][prim["indices"]]["count"] > 0
    used = {doc["nodes"][i]["mesh"] for i in range(len(doc["nodes"])) if "mesh" in doc["nodes"][i]}
    assert used == set(range(len(doc["meshes"])))


def test_fr_as_5_materials_per_slot_with_pbr(doc_blob):
    doc, _ = doc_blob
    table = materials()
    names = [m["name"] for m in doc["materials"]]
    assert names == sorted(set(names))
    assert {"galvanized_steel", "retroreflective_sheeting", "aluminum_panel", "concrete"} <= set(names)
    for mat in doc["materials"]:
        pbr = table[mat["name"]].realtime
        mr = mat["pbrMetallicRoughness"]
        assert mr["baseColorFactor"][:3] == list(pbr.base_color)
        assert mr["metallicFactor"] == pbr.metallic and mr["roughnessFactor"] == pbr.roughness
        assert mat["extras"]["rf_class"] == table[mat["name"]].rf_class
        if pbr.normal_texture:
            assert doc["textures"][mat["normalTexture"]["index"]]["name"] == pbr.normal_texture


def test_fr_as_5_textures_embedded_once(doc_blob, h):
    doc, blob = doc_blob
    names = [im["name"] for im in doc["images"]]
    assert len(names) == len(set(names)) == len(doc["textures"])
    datas = []
    for im in doc["images"]:
        v = doc["bufferViews"][im["bufferView"]]
        data = blob[v["byteOffset"]:v["byteOffset"] + v["byteLength"]]
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and im["mimeType"] == "image/png"
        w, hh = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        assert w <= 512 and hh <= 512
        datas.append(data)
    assert len(set(datas)) == len(datas)
    assert doc["samplers"][0]["wrapS"] == doc["samplers"][0]["wrapT"] == 10497


def test_fr_as_5_sign_panel_front_is_sheeting_facing_away_from_span(rt_model, level0):
    for st in rt_model.structures:
        _, _, V, _ = P.frame_axes(st.placement)
        for pn in st.panels:
            (m,) = [m for m in level0 if m.element_id == pn.id]
            slots = np.array(face_slots(m, st))
            tri = m.vertices[m.faces]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            front = slots == "retroreflective_sheeting"
            assert front.sum() == 2 and set(slots[~front]) == {"aluminum_panel"}
            assert np.allclose(n[front] @ V, pn.side)


def test_fr_as_4_uv_sets(doc_blob, rt_model):
    doc, blob = doc_blob
    rects: dict[str, list] = {}
    for i in _scene_nodes(doc, 0):
        node = doc["nodes"][i]
        if "mesh" not in node:
            continue
        attrs = doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]
        uv1 = read(doc, blob, attrs["TEXCOORD_1"])
        assert uv1.min() >= 0.0 and uv1.max() <= 1.0
        if "uv1_st" in node["extras"]:
            su, sv, ou, ov = node["extras"]["uv1_st"]
            uv1 = uv1 * [su, sv] + [ou, ov]
        rects.setdefault(node["extras"]["structure_id"], []).append((uv1.min(0), uv1.max(0), node["name"]))
        uv0 = read(doc, blob, attrs["TEXCOORD_0"])
        if node["extras"]["part"] == "chord":  # set 0 in metres: the chord's axial range is its length
            p = _world_positions(doc, blob, node)
            assert np.ptp(uv0, axis=0).max() == pytest.approx(np.ptp(p, axis=0).max(), abs=0.01)
    for sid, rs in rects.items():  # set 1: one non-overlapping atlas per structure
        for (lo1, hi1, a), (lo2, hi2, b) in itertools.combinations(rs, 2):
            assert np.any(hi1 <= lo2 + 1e-4) or np.any(hi2 <= lo1 + 1e-4), (sid, a, b)


def test_fr_as_3_hard_and_smooth_normals(doc_blob):
    doc, blob = doc_blob
    seen = set()
    for node in doc["nodes"]:
        if "mesh" not in node or node["extras"].get("collision") or node["extras"]["lod"] != 0:
            continue
        attrs = doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]
        nrm = read(doc, blob, attrs["NORMAL"])
        assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=0.02)
        mapped = any("normalTexture" in doc["materials"][p["material"]] for p in doc["meshes"][node["mesh"]]["primitives"])
        assert ("TANGENT" in attrs) == mapped, node["name"]
        if mapped:
            tan = read(doc, blob, attrs["TANGENT"])
            assert np.allclose(np.abs(tan[:, 3]), 1.0)
            assert np.allclose(np.abs((tan[:, :3] * nrm).sum(1)), 0, atol=0.03)
        distinct = len(np.unique(np.round(nrm, 2), axis=0))
        part = node["extras"]["part"]
        if part in ("panel", "footing", "node", "support_leg"):
            assert distinct == 6, node["name"]  # boxes: hard at every edge
            seen.add("box")
        if part == "tube":
            assert distinct >= 16 + 2, node["name"]  # smooth around the tube, hard caps
            seen.add("tube")
    assert seen == {"box", "tube"}


def test_fr_as_1_msft_lod_levels(doc_blob, rt_model):
    doc, _ = doc_blob
    roots = [i for i in doc["scenes"][0]["nodes"] if "instances" not in doc["nodes"][i]["extras"]]
    assert sorted(doc["nodes"][i]["name"] for i in roots) == sorted(st.id for st in rt_model.structures)
    plain = {doc["nodes"][i]["name"] for i in doc["scenes"][0]["nodes"] if doc["nodes"][i]["name"].endswith(":instances")}
    assert {doc["nodes"][i]["name"] for i in doc["scenes"][1]["nodes"]} == {n + ":gpu" for n in plain} != set()
    for i in doc["scenes"][0]["nodes"] + doc["scenes"][1]["nodes"]:
        node = doc["nodes"][i]
        if node["extras"].get("instances") in ("plain", "gpu"):  # repeated parts: empty at coarser levels
            ids = node["extensions"]["MSFT_lod"]["ids"]
            assert all("mesh" not in doc["nodes"][j] and not doc["nodes"][j].get("children") for j in ids)
    for i in roots:
        root = doc["nodes"][i]
        ids = root["extensions"]["MSFT_lod"]["ids"]
        assert [doc["nodes"][j]["name"] for j in ids] == [f"{root['name']}:lod{k}" for k in (1, 2, 3)]
        assert [doc["nodes"][j]["extras"]["lod"] for j in ids] == [1, 2, 3]
        assert root["extras"]["MSFT_screencoverage"] == [0.3, 0.1, 0.03, 0.0]
        inst = [doc["nodes"][j] for j in doc["scenes"][0]["nodes"] if doc["nodes"][j]["name"] == root["name"] + ":instances"]
        tris = [sum(_tris(doc, doc["nodes"][c]) for r in [root, *inst] for c in r["children"])]
        tris += [_tris(doc, doc["nodes"][j]) for j in ids]
        assert tris == sorted(tris, reverse=True) and tris[-1] == 12, (root["name"], tris)
        for j in ids:
            assert doc["nodes"][j]["extras"]["parts"]
    for j in _lod_nodes(doc):
        assert j not in _scene_nodes(doc, 0)


def test_fr_as_7_instances_reproduce_the_original_vertices(doc_blob, level0):
    doc, blob = doc_blob
    by_id = {m.id: m for m in level0}
    plain = 0
    for i in _scene_nodes(doc, 0):
        node = doc["nodes"][i]
        if "prototype" not in node.get("extras", {}):
            continue
        plain += 1
        got = _world_positions(doc, blob, node)
        want = to_gltf(by_id[node["name"]].vertices)
        step = node["scale"][0]
        d = np.abs(got[:, None, :] - want[None, :, :]).max(-1)
        assert d.min(1).max() <= step and d.min(0).max() <= step, node["name"]
    assert plain > 0
    gpu = 0
    for i in _scene_nodes(doc, 1):
        node = doc["nodes"][i]
        ext = node.get("extensions", {}).get("EXT_mesh_gpu_instancing")
        if ext is None:
            continue
        a = ext["attributes"]
        tr, sc = read(doc, blob, a["TRANSLATION"]), read(doc, blob, a["SCALE"])
        p = read(doc, blob, doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"])
        for k, inst in enumerate(node["extras"]["instances"]):
            got = p * sc[k] + tr[k]
            want = to_gltf(by_id[inst["mesh_id"]].vertices)
            d = np.abs(got[:, None, :] - want[None, :, :]).max(-1)
            assert d.min(1).max() <= sc[k][0] + 1e-6 and d.min(0).max() <= sc[k][0] + 1e-6
            gpu += 1
    assert gpu == plain
    shared = [gm for gm in doc["meshes"] if gm["name"].startswith("prototype:")]
    assert shared and all(gm["extras"]["instances"] >= 2 for gm in shared)


def test_realtime_members_embed_into_nodes(rt_model, level0):
    ana = {m.id: m for m in generate(rt_model)}
    chord = next(m for m in level0 if m.part == "chord")
    assert np.ptp(chord.vertices, axis=0).max() > np.ptp(ana[chord.id].vertices, axis=0).max() + 1.5 * EMBED


def test_collision_scene_convex_boxes(doc_blob, rt_model):
    doc, blob = doc_blob
    roots = doc["scenes"][2]["nodes"]
    assert sorted(doc["nodes"][i]["name"] for i in roots) == sorted(f"{st.id}:collision" for st in rt_model.structures)
    for i in roots:
        node = doc["nodes"][i]
        assert node["extras"]["collision"] == "boxes" and not node.get("children")
        (prim,) = doc["meshes"][node["mesh"]]["primitives"]
        assert set(prim["attributes"]) == {"POSITION"} and "material" not in prim
        boxes = node["extras"]["boxes"]
        assert doc["accessors"][prim["indices"]]["count"] == 36 * len(boxes)
        p = _world_positions(doc, blob, node)
        for b in boxes:  # every box corner is a mesh vertex
            x, y, z, w = b["rotation"]
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            for sx, sy, sz in itertools.product((-1, 1), repeat=3):
                c = np.array(b["center"]) + r @ (np.array(b["half_extents"]) * [sx, sy, sz])
                assert np.abs(p - c).max(1).min() < 2e-3, (node["name"], b)
    wf = [b for i in roots for b in doc["nodes"][i]["extras"]["boxes"] if b["part"] == "waterfall"]
    assert len(wf) == sum(len(st.waterfall) for st in rt_model.structures)


def test_ac_h5_realtime_deterministic(rt_model, glb):
    again = realtime_glb_bytes(rt_model, generate(rt_model, profile="realtime"))
    assert again == glb


def test_quantization_optional_same_layout(rt_model, level0, h, doc_blob):
    doc_f, _ = h.read_glb(realtime_glb_bytes(rt_model, level0, quantize=False))
    doc, _ = doc_blob
    assert "extensionsRequired" not in doc_f
    assert [n["name"] for n in doc_f["nodes"]] == [n["name"] for n in doc["nodes"]]



def test_d_031_write_unit_adds_realtime_and_keeps_analytic_bytes(tmp_path, h, rt_model, level0, glb):
    from signer.export import write_unit

    meshes = generate(rt_model)
    a = write_unit(rt_model, meshes, h.gate_report(), tmp_path / "a", realtime=level0)
    b = write_unit(rt_model, meshes, h.gate_report(), tmp_path / "b")
    assert (a / "meshes_realtime.glb").read_bytes() == glb
    assert not (b / "meshes_realtime.glb").exists()
    for name in ("meshes.glb", "meshes_provenance.glb", "model.json", "model.city.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert (a / "meshes.glb").read_bytes() == glb_bytes(meshes, rt_model.frame)


def test_fr_as_8_large_meshes_keep_16_bit_indices(h, rt_model):
    """Over 65,535 vertices a mesh splits into primitives over contiguous vertex slices, so indices stay 16-bit."""
    n = 25_000
    rng = np.arange(n, dtype=float)
    base = np.column_stack([rng % 200, rng // 200, np.zeros(n)]) * 0.5
    v = np.concatenate([base, base + [0.4, 0.0, 0.0], base + [0.0, 0.4, 0.1]])
    f = np.column_stack([np.arange(n), np.arange(n) + n, np.arange(n) + 2 * n])
    st = next(s for s in rt_model.structures if s.family == "UNK-OH")
    m = Mesh("sgwf_big:waterfall:0", "sgwf_big", st.id, st.family, "S9", "waterfall", "unknown_rigid", "composite",
             Source.MEASURED, 0.5, v, f)
    doc, blob = h.read_glb(realtime_glb_bytes(rt_model, [m], {}, collision=False))
    (gm,) = doc["meshes"]
    assert len(gm["primitives"]) >= 2
    got = []
    node = next(x for x in doc["nodes"] if x.get("mesh") == 0)
    for prim in gm["primitives"]:
        assert doc["accessors"][prim["indices"]]["componentType"] == 5123
        p = read(doc, blob, prim["attributes"]["POSITION"]) * node["scale"] + node["translation"]
        got.append(p[read(doc, blob, prim["indices"]).astype(int)].reshape(-1, 3, 3))
    got = np.concatenate(got)
    want = to_gltf(v[f])
    assert got.shape == want.shape and np.abs(got - want).max() <= node["scale"][0]


def test_fr_as_8_no_empty_arrays_without_instances(h, rt_model):
    """A unit with no repeated parts has an empty GPU-instances scene: it carries no `nodes` (glTF: no empty arrays)."""
    unk = [m for m in generate(rt_model, profile="realtime") if m.family == "UNK-OH"]
    doc, _ = h.read_glb(realtime_glb_bytes(rt_model, unk))

    def walk(x, path=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if k != "extras":
                    walk(v, f"{path}/{k}")
        elif isinstance(x, list):
            assert x, path
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}")

    walk(doc)
    assert "nodes" not in doc["scenes"][1] and doc["scenes"][1]["name"] == SCENE_NAMES[1]
