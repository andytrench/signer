"""CityJSON 2.0 export (FR-EX-3, AC-H5)."""

import json

import numpy as np
import pytest

from signer.export.cityjson import cityjson, cityjson_bytes


@pytest.fixture(scope="module")
def cj(model, meshes):
    return json.loads(cityjson_bytes(model, meshes))


def _depth(x) -> int:
    return 1 + _depth(x[0]) if isinstance(x, list) and x else (1 if isinstance(x, list) else 0)


def test_fr_ex_3_cityjson_root(cj, model):
    assert cj["type"] == "CityJSON"
    assert cj["version"] == "2.0"
    assert cj["transform"]["scale"] == [0.001, 0.001, 0.001]
    assert all(float(t).is_integer() for t in cj["transform"]["translate"])
    assert "referenceSystem" not in cj["metadata"]
    assert cj["metadata"]["signer:frame"] == model.frame.extras()
    assert "referenceDate" not in cj["metadata"]
    assert all(isinstance(c, int) for v in cj["vertices"] for c in v)
    assert set(cj) == {"type", "version", "transform", "metadata", "CityObjects", "vertices"}


def test_fr_ex_3_cityfurniture_multisolid_structure(cj, model, meshes):
    assert sorted(cj["CityObjects"]) == sorted(s.id for s in model.structures)
    nv = len(cj["vertices"])
    by_structure = {}
    for m in sorted(meshes, key=lambda m: m.id):
        by_structure.setdefault(m.structure_id, []).append(m)
    for sid, obj in cj["CityObjects"].items():
        assert obj["type"] == "CityFurniture"
        (geom,) = obj["geometry"]
        assert geom["type"] == "MultiSolid"
        assert geom["lod"] == "2"
        b = geom["boundaries"]
        ms = by_structure[sid]
        assert obj["attributes"]["mesh_ids"] == [m.id for m in ms]
        assert obj["attributes"]["sources"] == [m.source.value for m in ms]
        assert len(obj["attributes"]["confidences"]) == len(ms)
        assert obj["attributes"]["family"] == model.structure(sid).family
        assert {"review", "flags", "era"} <= set(obj["attributes"])
        assert len(b) == len(ms)
        assert _depth(b) == 5  # multisolid > solid > shell > surface > ring > index
        for solid, m in zip(b, ms):
            assert len(solid) == 1  # exterior shell only
            (shell,) = solid
            assert len(shell) == m.triangles
            for surface in shell:
                assert len(surface) == 1  # one ring, no holes
                (ring,) = surface
                assert len(ring) == 3
                assert all(0 <= i < nv for i in ring)


def test_fr_ex_3_cityjson_dequantised_within_1mm(cj, meshes):
    s = np.array(cj["transform"]["scale"])
    t = np.array(cj["transform"]["translate"])
    v = np.array(cj["vertices"], dtype=float) * s + t
    for obj in cj["CityObjects"].values():
        b = obj["geometry"][0]["boundaries"]
        for solid, mid in zip(b, obj["attributes"]["mesh_ids"]):
            m = next(x for x in meshes if x.id == mid)
            tris = np.array([surface[0] for surface in solid[0]])
            assert np.abs(v[tris] - m.vertices[m.faces]).max() <= 0.0005 + 1e-9


def test_fr_sv_3_cityjson_shells_keep_outward_winding(cj):
    s = np.array(cj["transform"]["scale"])
    t = np.array(cj["transform"]["translate"])
    v = np.array(cj["vertices"], dtype=float) * s + t
    for obj in cj["CityObjects"].values():
        for solid in obj["geometry"][0]["boundaries"]:
            tri = v[np.array([surface[0] for surface in solid[0]])]
            c = tri.mean(axis=(0, 1))
            a, b_, d = tri[:, 0] - c, tri[:, 1] - c, tri[:, 2] - c
            assert np.einsum("ij,ij->i", a, np.cross(b_, d)).sum() > 0


def test_ac_h5_cityjson_deterministic(model, meshes):
    assert cityjson_bytes(model, meshes) == cityjson_bytes(model, list(reversed(meshes)))
    assert cityjson(model, [])["CityObjects"][model.structures[0].id]["geometry"] == []
