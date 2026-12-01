"""Fixtures for the export tests: meshes built from the synthetic truth and a tiny GLB reader."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from signer.assets.materials import rf_class
from signer.model import parts as P
from signer.model.mesh import Mesh
from signer.model.provenance import Source
from signer.model.synthetic import make_scene
from signer.validate.report import GateReport, GateResult

GATE_IDS = ("AC-H1", "AC-H3", "AC-H4", "AC-H5", "AC-H6", "AC-H8")


def prism_mesh(pr: P.Prism, family: str, source: Source = Source.MEASURED, confidence: float = 0.9) -> Mesh:
    return Mesh(pr.mesh_id, pr.element_id, pr.structure_id, family, pr.layer, pr.part, pr.material,
                rf_class(pr.material), source, confidence, pr.vertices(), pr.faces())


def truth_meshes(model) -> list[Mesh]:
    """Every template part of every truth structure; panels are rule-sourced so two provenance colours show."""
    out = []
    for st in model.structures:
        for pr in P.structure_prisms(st):
            src = Source.RULE if pr.part == "panel" else Source.MEASURED
            out.append(prism_mesh(pr, st.family, src, 0.4 if src is Source.RULE else 0.9))
    return out


def gate_report(publishable: bool = True) -> GateReport:
    gates = [GateResult(g, True, True, f"{g} ok") for g in GATE_IDS]
    gates.append(GateResult("AC-A10", False, False, "soft miss", values={"rms": 0.2}))
    if not publishable:
        gates[0] = GateResult("AC-H1", True, False, "2 invalid solids", violations=["a", "b"])
    return GateReport(gates)


def read_glb(data: bytes) -> tuple[dict, bytes]:
    """Parse a GLB: checks header, chunk layout and padding; returns (json, bin)."""
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67
    assert version == 2
    assert length == len(data)
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A
    assert jlen % 4 == 0
    jtext = data[20:20 + jlen]
    doc = json.loads(jtext.decode("utf-8"))
    assert len(jtext) - len(jtext.rstrip(b" ")) < 4
    off = 20 + jlen
    blob = b""
    if off < len(data):
        blen, btype = struct.unpack_from("<II", data, off)
        assert btype == 0x004E4942
        assert blen % 4 == 0
        blob = data[off + 8:off + 8 + blen]
        assert off + 8 + blen == len(data)
        used = doc["buffers"][0]["byteLength"]
        assert used <= blen < used + 4
        assert set(blob[used:]) <= {0}
    return doc, blob


_COMPONENTS = {5126: np.float32, 5125: np.uint32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    assert view["byteOffset"] % 4 == 0
    dt = _COMPONENTS[acc["componentType"]]
    n = acc["count"] * _WIDTH[acc["type"]]
    a = np.frombuffer(blob, dtype=dt, count=n, offset=view["byteOffset"] + acc.get("byteOffset", 0))
    assert a.nbytes <= view["byteLength"]
    return a.reshape(acc["count"], -1) if acc["type"] != "SCALAR" else a


class Helpers:
    prism_mesh = staticmethod(prism_mesh)
    truth_meshes = staticmethod(truth_meshes)
    gate_report = staticmethod(gate_report)
    read_glb = staticmethod(read_glb)
    accessor = staticmethod(accessor)


@pytest.fixture(scope="session")
def h():
    return Helpers


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def model(scene):
    return scene.truth


@pytest.fixture(scope="session")
def meshes(model):
    return truth_meshes(model)
