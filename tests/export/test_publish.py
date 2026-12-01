"""Unit folders, report and manifest (FR-EX-1, FR-EX-3, FR-EX-4, FR-AS-2, AC-H5)."""

import hashlib
import json

import pytest

from signer.export import write_unit
from signer.export.publish import CITYJSON_NAME
from signer.model.serialize import dumps

UNIT_FILES = {"meshes.glb", "meshes_provenance.glb", "model.json", CITYJSON_NAME, "report.json", "report.md",
              "manifest.json"}


@pytest.fixture(scope="module")
def published(tmp_path_factory, h, model, meshes, scene):
    out = tmp_path_factory.mktemp("out")
    extra = {"waterfall": {"coverage": 0.99}}
    d = write_unit(model, meshes, h.gate_report(True), out, points=scene.points, report_extra=extra)
    return out, d


def test_fr_ex_3_published_unit_files(published, model):
    out, d = published
    assert d == out / "published" / model.unit.site_id
    names = {p.name for p in d.iterdir()}
    assert UNIT_FILES <= names
    assert "HELD.json" not in names
    figs = sorted(p.name for p in (d / "figures").iterdir())
    assert figs == ["elevation_syn_truss.png", "elevation_syn_tube.png", "plan.png"]
    assert (d / "model.json").read_bytes() == dumps(model)
    assert not (out / "held").exists() or not (out / "held" / model.unit.site_id).exists()
    assert [p.name for p in (out / "published").iterdir()] == [model.unit.site_id]  # no temp dirs left


def test_ac_h5_manifest_lists_every_file(published):
    _, d = published
    man = json.loads((d / "manifest.json").read_text())
    files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name != "manifest.json")
    assert list(man["files"]) == files
    for rel, digest in man["files"].items():
        assert hashlib.sha256((d / rel).read_bytes()).hexdigest() == digest


def test_ac_h5_two_runs_identical(tmp_path, h, model, meshes, scene, published):
    _, d1 = published
    d2 = write_unit(model, list(reversed(meshes)), h.gate_report(True), tmp_path, points=scene.points,
                    report_extra={"waterfall": {"coverage": 0.99}})
    assert (d1 / "manifest.json").read_bytes() == (d2 / "manifest.json").read_bytes()


def test_fr_ex_1_held_unit_and_stale_copy_removed(tmp_path, h, model, meshes):
    pub = write_unit(model, meshes, h.gate_report(True), tmp_path)
    assert pub.exists()
    held = write_unit(model, meshes, h.gate_report(False), tmp_path)
    assert held == tmp_path / "held" / model.unit.site_id
    assert not pub.exists()
    rec = json.loads((held / "HELD.json").read_text())
    assert rec["publishable"] is False
    assert [g["id"] for g in rec["failed_gates"]] == ["AC-H1"]
    assert rec["failed_gates"][0]["violations"] == ["a", "b"]
    man = json.loads((held / "manifest.json").read_text())
    assert "HELD.json" in man["files"]
    again = write_unit(model, meshes, h.gate_report(True), tmp_path)
    assert again == pub and pub.exists()
    assert not held.exists()


def test_fr_ex_1_rewrite_replaces_folder(tmp_path, h, model, meshes):
    d = write_unit(model, meshes, h.gate_report(True), tmp_path)
    (d / "junk.txt").write_text("stale")
    d = write_unit(model, meshes, h.gate_report(True), tmp_path)
    assert not (d / "junk.txt").exists()


def test_fr_ex_4_report_contents(published, model, meshes):
    _, d = published
    rep = json.loads((d / "report.json").read_text())
    md = (d / "report.md").read_text()
    assert "| Gate | Hard | Passed | Skipped | Proposed | Summary |" in md
    assert "| AC-H1 | yes | yes | no | yes | AC-H1 ok |" in md
    assert "| AC-A10 | no | no | no | yes | soft miss |" in md
    for st in model.structures:
        assert f"| {st.id} | {st.family} |" in md
    assert "osm:node/2002" in md and "removed" in md
    assert "![plan](figures/plan.png)" in md
    assert rep["extra"] == {"waterfall": {"coverage": 0.99}}
    assert rep["publishable"] is True
    assert [g["id"] for g in rep["gates"]][-1] == "AC-A10"
    assert len(rep["meshes"]) == len(meshes)
    assert rep["triangles_total"] == sum(m.triangles for m in meshes)
    rows = {s["id"]: s for s in rep["structures"]}
    assert rows["syn_truss"]["span_length"] == 30.0
    assert rows["syn_truss"]["parts"] == sum(1 for m in meshes if m.structure_id == "syn_truss")


def test_fr_as_2_budgets(published):
    _, d = published
    rep = json.loads((d / "report.json").read_text())
    b = {r["id"]: r for r in rep["budgets"]}
    assert b["syn_truss"]["budget"] == 40000 and b["syn_truss"]["within"] is True
    assert b["syn_tube"]["budget"] == 10000 and b["syn_tube"]["within"] is True
    assert b["syn_unk_oh"]["budget"] is None and b["syn_unk_oh"]["triangles"] == 12
