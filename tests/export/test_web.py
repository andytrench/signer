"""meshes_realtime_web.glb: lossless EXT_meshopt_compression of the real-time GLB (D-034, FR-EX-7, AC-H5)."""

from __future__ import annotations

import copy

import pytest

from signer.export.realtime import realtime_glb_bytes
from signer.export.web import WEB_NAME, encoder, write_web_glb
from signer.model.synthetic import make_scene
from signer.solids import generate

EXT = "EXT_meshopt_compression"
needs_encoder = pytest.mark.skipif(encoder() is None, reason="optional meshopt encoder not installed")


@pytest.fixture(scope="module")
def pair(tmp_path_factory, h):
    model = copy.deepcopy(make_scene().truth)
    src = tmp_path_factory.mktemp("web") / "meshes_realtime.glb"
    src.write_bytes(realtime_glb_bytes(model, generate(model, profile="realtime")))
    dst = src.with_name(WEB_NAME)
    assert write_web_glb(src, dst)
    return h.read_glb(src.read_bytes()), h.read_glb(dst.read_bytes()), src, dst


@needs_encoder
def test_d034_web_copy_keeps_everything_but_buffers(pair):
    (doc, _), (web, _), _, _ = pair
    for key in ("scene", "scenes", "nodes", "meshes", "materials", "textures", "samplers"):
        assert web.get(key) == doc.get(key), key
    assert web["asset"]["extras"]["frame"] == doc["asset"]["extras"]["frame"]
    assert EXT in web["extensionsRequired"] and set(doc["extensionsRequired"]) <= set(web["extensionsRequired"])
    strip = ("bufferView", "byteOffset")
    assert [{k: v for k, v in a.items() if k not in strip} for a in web["accessors"]] == \
           [{k: v for k, v in a.items() if k not in strip} for a in doc["accessors"]]


@needs_encoder
def test_d034_vertex_and_index_views_are_compressed(pair):
    _, (web, blob), src, dst = pair
    compressed = [v for v in web["bufferViews"] if EXT in v.get("extensions", {})]
    modes = {v["extensions"][EXT]["mode"] for v in compressed}
    assert modes == {"ATTRIBUTES", "TRIANGLES"}
    assert web["buffers"][1]["extensions"][EXT]["fallback"] is True
    for v in compressed:
        e = v["extensions"][EXT]
        assert e["buffer"] == 0 and e["byteOffset"] + e["byteLength"] <= len(blob)
        assert e["count"] * e["byteStride"] == v["byteLength"]
    assert dst.stat().st_size < src.stat().st_size


@needs_encoder
def test_ac_h5_web_copy_is_deterministic(pair, tmp_path):
    _, _, src, dst = pair
    again = tmp_path / WEB_NAME
    assert write_web_glb(src, again)
    assert again.read_bytes() == dst.read_bytes()


def test_d034_disabled_encoder_skips(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGNER_MESHOPT", "0")
    assert encoder() is None
    assert write_web_glb(tmp_path / "in.glb", tmp_path / WEB_NAME) is False
    assert not (tmp_path / WEB_NAME).exists()
