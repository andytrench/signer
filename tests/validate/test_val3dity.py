"""val3dity as the external AC-H1 oracle (D-004). Skipped when the binary is absent."""

from __future__ import annotations

import pytest
from vhelpers import BOX_F, BOX_V, mesh_of

from signer.validate import val3dity as v3

needs_val3dity = pytest.mark.skipif(not v3.available(), reason="val3dity not installed")


def test_d004_parse_report_maps_objects_to_meshes():
    report = {"val3dity_version": "2.7.0", "features": [
        {"id": "m0", "validity": True, "errors": []},
        {"id": "m1", "validity": False, "errors": [{"code": 302, "description": "SHELL_NOT_CLOSED"}]},
    ], "dataset_errors": []}
    res = v3.parse_report(report, {"m0": "good", "m1": "open", "m2": "lost"})
    assert res.ran and not res.passed
    assert res.valid == {"good": True, "open": False, "lost": False}
    assert res.errors == {"open": [302]}


def test_d004_missing_binary_not_run(tmp_path):
    res = v3.run([mesh_of(BOX_V, BOX_F)], binary=tmp_path / "missing")
    assert not res.ran and not res.passed


@needs_val3dity
def test_ac_h1_val3dity_valid_and_open_box():
    res = v3.run([mesh_of(BOX_V, BOX_F, "good"), mesh_of(BOX_V, BOX_F[:-2], "open")])
    assert res.ran and res.version.startswith("2.")
    assert res.valid == {"good": True, "open": False}
    assert 302 in res.errors["open"]


@needs_val3dity
def test_ac_h1_val3dity_accepts_template_prisms(truth_model):
    from vhelpers import model_meshes

    res = v3.run(model_meshes(truth_model))
    assert res.passed, res.invalid()[:5]
