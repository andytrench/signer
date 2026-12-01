"""glTF 2.0 binary export (FR-EX-3, FR-EX-6, FR-EX-7, FR-RH-1, FR-AS-5, AC-H5)."""

import numpy as np
import pytest

from signer.assets.materials import PROVENANCE_COLORS, materials
from signer.export import glb_bytes
from signer.export.glb import AXIS
from signer.model import parts as P
from signer.model.frame import Frame
from signer.model.mesh import Mesh
from signer.model.provenance import Source

FRAME_KEYS = {"anchor_lon", "anchor_lat", "proj", "vertical_datum", "geoid"}


def _box(h, eid="el", sid="st", center=(10.0, 20.0, 30.0), **kw):
    pr = P.box_prism(eid, sid, "attachment", "S5", "equipment_housing", -1, center,
                     [1, 0, 0], [0, 1, 0], [0, 0, 1], 0.5, 1.0, 1.5)
    return h.prism_mesh(pr, "UNK-OH", **kw)


@pytest.fixture(scope="module")
def doc_blob(h, meshes, model):
    return h.read_glb(glb_bytes(meshes, model.frame))


def test_fr_ex_3_glb_header_chunks_and_accessors(h, doc_blob, meshes):
    doc, blob = doc_blob
    assert doc["asset"]["version"] == "2.0"
    assert doc["asset"]["generator"].startswith("signer ")
    assert len(doc["nodes"]) == len(meshes) == len(doc["meshes"])
    assert doc["scenes"][doc["scene"]]["nodes"] == list(range(len(meshes)))
    for gm in doc["meshes"]:
        (prim,) = gm["primitives"]
        attrs = prim["attributes"]
        assert set(attrs) == {"POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1"}
        pos = h.accessor(doc, blob, attrs["POSITION"])
        acc = doc["accessors"][attrs["POSITION"]]
        assert acc["min"] == [float(v) for v in pos.min(0)]
        assert acc["max"] == [float(v) for v in pos.max(0)]
        n = len(pos)
        for k in ("NORMAL", "TEXCOORD_0", "TEXCOORD_1"):
            assert doc["accessors"][attrs[k]]["count"] == n
        nrm = h.accessor(doc, blob, attrs["NORMAL"])
        assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-5)
        idx = h.accessor(doc, blob, prim["indices"])
        assert doc["accessors"][prim["indices"]]["componentType"] == 5125
        assert len(idx) % 3 == 0
        assert idx.max() < n
        assert set(np.unique(idx)) == set(range(n))  # no unreferenced vertices
    for view in doc["bufferViews"]:
        assert view["byteOffset"] % 4 == 0


def test_fr_ex_6_axis_conversion_known_vertex(h):
    m = _box(h)
    doc, blob = h.read_glb(glb_bytes([m], Frame(-71.5, 42.4)))
    pos = h.accessor(doc, blob, doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    # unit (x, y, z) = (10.5, 21, 31.5) is a box corner; glTF (X, Y, Z) = (x, z, -y)
    assert np.any(np.all(np.isclose(pos, [10.5, 31.5, -21.0]), axis=1))
    lo, hi = np.array(doc["accessors"][0]["min"]), np.array(doc["accessors"][0]["max"])
    assert np.allclose(lo, [9.5, 28.5, -21.0])
    assert np.allclose(hi, [10.5, 31.5, -19.0])


def test_fr_ex_6_triangles_wind_outward_after_axis_change(h):
    m = _box(h)
    doc, blob = h.read_glb(glb_bytes([m], Frame(-71.5, 42.4)))
    prim = doc["meshes"][0]["primitives"][0]
    pos = h.accessor(doc, blob, prim["attributes"]["POSITION"]).astype(float)
    nrm = h.accessor(doc, blob, prim["attributes"]["NORMAL"]).astype(float)
    tri = h.accessor(doc, blob, prim["indices"]).reshape(-1, 3)
    a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    assert vol == pytest.approx(1.0 * 2.0 * 3.0, rel=1e-5)
    fn = np.cross(b - a, c - a)
    assert np.all(np.einsum("ij,ij->i", fn, nrm[tri[:, 0]]) > 0)
    assert len(pos) == 24  # flat normals: 6 faces x 4 corners after dedupe


def test_fr_ex_6_asset_extras_frame_keys(doc_blob, model):
    doc, _ = doc_blob
    fr = doc["asset"]["extras"]["frame"]
    assert FRAME_KEYS <= set(fr)
    assert set(fr) == set(model.frame.extras()) | {"axis"}
    assert fr["axis"] == AXIS == "gltf(X,Y,Z)=unit(x,z,-y)"
    assert fr["anchor_lon"] == model.frame.anchor_lon
    assert fr["anchor_lat"] == model.frame.anchor_lat
    assert fr["proj"] == model.frame.proj
    assert fr["geoid"] == "GEOID18"


def test_fr_ex_7_node_extras(doc_blob, meshes):
    doc, _ = doc_blob
    by_id = {m.id: m for m in meshes}
    names = [n["name"] for n in doc["nodes"]]
    assert names == sorted(by_id)
    for node in doc["nodes"]:
        m = by_id[node["name"]]
        ex = node["extras"]
        assert {"element_id", "structure_id", "family", "layer", "part", "material", "rf_class", "source",
                "confidence"} <= set(ex)
        assert ex["element_id"] == m.element_id
        assert ex["structure_id"] == m.structure_id
        assert ex["material"] == m.material
        assert ex["rf_class"] == m.rf_class
        assert ex["source"] == m.source.value
        assert doc["meshes"][node["mesh"]]["name"] == m.id


def test_fr_as_5_one_material_per_slot(doc_blob, meshes):
    doc, _ = doc_blob
    slots = sorted({m.material for m in meshes})
    assert [m["name"] for m in doc["materials"]] == slots
    table = materials()
    for mat in doc["materials"]:
        ref = table[mat["name"]]
        assert mat["extras"]["rf_class"] == ref.rf_class
        pbr = mat["pbrMetallicRoughness"]
        assert pbr["baseColorFactor"][:3] == list(ref.base_color)
        assert pbr["metallicFactor"] == ref.metallic
        assert pbr["roughnessFactor"] == ref.roughness
    for gm, node in zip(doc["meshes"], doc["nodes"]):
        assert doc["materials"][gm["primitives"][0]["material"]]["name"] == node["extras"]["material"]


def test_fr_rh_1_provenance_glb_same_geometry(h, meshes, model, doc_blob):
    doc, blob = doc_blob
    pdoc, pblob = h.read_glb(glb_bytes(meshes, model.frame, provenance=True))
    assert pblob == blob
    assert pdoc["accessors"] == doc["accessors"]
    assert [n["name"] for n in pdoc["nodes"]] == [n["name"] for n in doc["nodes"]]
    srcs = sorted({m.source.value for m in meshes})
    assert srcs == ["measured", "rule"]
    assert [m["extras"]["source"] for m in pdoc["materials"]] == srcs
    for mat in pdoc["materials"]:
        assert mat["pbrMetallicRoughness"]["baseColorFactor"][:3] == list(PROVENANCE_COLORS[mat["extras"]["source"]])
    for gm, node in zip(pdoc["meshes"], pdoc["nodes"]):
        assert pdoc["materials"][gm["primitives"][0]["material"]]["extras"]["source"] == node["extras"]["source"]


def test_ac_h5_glb_bytes_deterministic(h, meshes, model):
    a = glb_bytes(meshes, model.frame)
    b = glb_bytes(list(reversed(meshes)), model.frame)
    assert a == b
    doc, _ = h.read_glb(a)
    assert set(doc["asset"]) == {"version", "generator", "extras"}  # no timestamps


def test_fr_as_3_given_normals_and_uvs_are_written(h):
    m = _box(h)
    k = len(m.faces)
    normals = np.repeat(np.array([[0.0, 0.0, 2.0]]), 3 * k, axis=0).reshape(k, 3, 3)
    uv0 = np.arange(k * 6, dtype=float).reshape(k, 3, 2)
    uv1 = np.full((k, 3, 2), 0.25)
    m2 = Mesh(m.id, m.element_id, m.structure_id, m.family, m.layer, m.part, m.material, m.rf_class, m.source,
              m.confidence, m.vertices, m.faces, normals, uv0, uv1)
    doc, blob = h.read_glb(glb_bytes([m2], Frame(-71.5, 42.4)))
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    nrm = h.accessor(doc, blob, attrs["NORMAL"])
    assert np.allclose(nrm, [0.0, 1.0, 0.0])  # unit +z is glTF +Y, normalised
    assert len(nrm) == 3 * k  # every corner has a distinct uv0
    assert np.allclose(h.accessor(doc, blob, attrs["TEXCOORD_1"]), 0.25)


def test_fr_as_8_rejects_empty_and_duplicate_meshes(h):
    m = _box(h)
    empty = Mesh("e", "e", "st", "UNK-OH", "S5", "attachment", "equipment_housing", "conductor", Source.MEASURED,
                 0.5, np.zeros((0, 3)), np.zeros((0, 3)))
    with pytest.raises(ValueError):
        glb_bytes([m, empty], Frame(-71.5, 42.4))
    with pytest.raises(ValueError):
        glb_bytes([m, m], Frame(-71.5, 42.4))


def test_fr_as_1_msft_lod_parent_nodes(h):
    fine = [_box(h, "a", "st1"), _box(h, "b", "st1", center=(12.0, 20.0, 30.0)), _box(h, "c", "st2")]
    coarse = [_box(h, "a_lod1", "st1"), _box(h, "c_lod1", "st2")]
    doc, _ = h.read_glb(glb_bytes(fine, Frame(-71.5, 42.4), lods={1: coarse}))
    assert doc["extensionsUsed"] == ["MSFT_lod"]
    roots = [doc["nodes"][i] for i in doc["scenes"][0]["nodes"]]
    assert [r["name"] for r in roots] == ["st1", "st2"]
    for r in roots:
        (lod1,) = r["extensions"]["MSFT_lod"]["ids"]
        assert doc["nodes"][lod1]["name"] == f"{r['name']}:lod1"
        for c in doc["nodes"][lod1]["children"]:
            assert doc["nodes"][c]["extras"]["lod"] == 1
    assert [doc["nodes"][c]["name"] for c in roots[0]["children"]] == ["a:attachment", "b:attachment"]
