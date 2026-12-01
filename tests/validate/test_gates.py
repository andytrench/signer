"""Section 9 gates on a model hand-built from the synthetic truth structures."""

from __future__ import annotations

import math

import numpy as np
import pytest
from vhelpers import BOX_F, BOX_V, evidence_for, mesh_of, model_meshes, references_for

from signer.model import parts as P
from signer.model import synthetic as S
from signer.model.provenance import Provenance, Source
from signer.model.schema import Attachment, WaterfallCell, WaterfallObject
from signer.validate import run_gates
from signer.validate import val3dity as v3
from signer.validate.references import RefVehicle

HARD = [f"AC-H{i}" for i in range(1, 10)]


def _run(model, *, refs=None, evidence=None, **kw):
    pts, ev = evidence if evidence is not None else evidence_for(model)
    refs = refs if refs is not None else references_for(model)
    kw.setdefault("rerun_hashes", ["h", "h"])
    kw.setdefault("val3dity", False)
    return run_gates(model, model_meshes(model), pts, ev, refs, **kw)


def test_ac_gates_truth_passes_every_hard_gate_but_val3dity(truth_model):
    rep = _run(truth_model)
    assert [g.id for g in rep.gates] == HARD + [f"AC-A{i}" for i in range(1, 12)]
    for gid in HARD[1:]:
        g = rep.get(gid)
        assert g.passed, (gid, g.summary, g.violations[:5])
    h1 = rep.get("AC-H1")
    assert not h1.passed and h1.values["native_violations"] == 0
    assert "val3dity not run" in h1.summary
    assert not rep.publishable
    for gid in ("AC-A5", "AC-A6", "AC-A8", "AC-A9"):
        g = rep.get(gid)
        assert g.skipped and not g.hard and g.summary == "milestone 3+"
    assert rep.get("AC-H7").skipped
    for gid in ("AC-A1", "AC-A2", "AC-A3", "AC-A7", "AC-A11"):
        g = rep.get(gid)
        assert g.passed and not g.hard and g.proposed, (gid, g.summary)


@pytest.mark.skipif(not v3.available(), reason="val3dity not installed")
def test_ac_h1_val3dity_makes_truth_publishable(truth_model):
    rep = _run(truth_model, val3dity=None)
    assert rep.get("AC-H1").passed, rep.get("AC-H1").violations[:5]
    assert rep.publishable


def test_ac_h1_native_violation_reported(truth_model):
    pts, ev = evidence_for(truth_model)
    meshes = model_meshes(truth_model) + [mesh_of(BOX_V + [0, 0, 60], BOX_F[:-2], "open", "syn_unk_oh")]
    rep = run_gates(truth_model, meshes, pts, ev, references_for(truth_model), val3dity=False)
    h1 = rep.get("AC-H1")
    assert not h1.passed
    assert "FR-SV-1:open_edge:open" in h1.violations


def test_ac_h2_unreviewed_reference_fails(truth_model):
    rep = _run(truth_model, refs=references_for(truth_model, reviewed=False))
    g = rep.get("AC-H2")
    assert not g.passed and g.summary == "no reviewed reference"


def test_ac_h2_missing_extra_and_flagged(truth_model):
    refs = references_for(truth_model)
    gone = truth_model.structures.pop(2)  # the unknown overhead box is no longer modelled
    g = _run(truth_model, refs=refs).get("AC-H2")
    assert not g.passed and g.violations == [f"AC-H2:missing:ref_{gone.id}:UNK-OH"]
    truth_model.flags.append(f"AC-H2:ref_{gone.id}:removed since the lidar")
    assert _run(truth_model, refs=refs).get("AC-H2").passed
    refs.unknowns = [r for r in refs.unknowns if r.id != f"ref_{gone.id}"]
    truth_model.structures.append(gone)
    g = _run(truth_model, refs=refs).get("AC-H2")
    assert g.violations == [f"AC-H2:extra:{gone.id}:UNK-OH"]


def test_ac_h2_family_must_match(truth_model):
    refs = references_for(truth_model)
    refs.structures[0].family = "OH-TUBE"  # the truss reference now says monotube
    g = _run(truth_model, refs=refs).get("AC-H2")
    assert not g.passed
    assert "AC-H2:missing:ref_syn_truss:OH-TUBE" in g.violations


def test_ac_h3_lowered_panel_violates_clearance(truth_model):
    tube = truth_model.structure("syn_tube")
    tube.panels[0].top_z -= 2.0  # bottom now 3.4 m over the road, floor is 5.2 m
    g = _run(truth_model).get("AC-H3")
    assert not g.passed
    assert len(g.violations) == 1 and g.violations[0].startswith("AC-H3:below_floor:syn_tube_pn0:panel:")
    tube.panels[0].bottom_prov = Provenance(Source.MEASURED, 0.9, 40, flags=["FR-SG-8:below_floor"])
    g = _run(truth_model).get("AC-H3")
    assert g.passed and g.values["exempt_measured"] == 1


def _child(tube, top_offset=0.0, cells=((0, 0), (1, 0), (0, 1), (1, 1))) -> WaterfallObject:
    sp = tube.spans[0]
    under = sp.top_z - sp.depth + top_offset
    o = P.local_point(tube.placement, -6.5, -0.5, 0.0)
    wc = [WaterfallCell(i, j, under, under - 0.9, 0.0, under - 0.9, 0.0, True, 5) for i, j in cells]
    return WaterfallObject("wf_child", "syn_tube", "attached", float(o[0]), float(o[1]), tube.placement.heading,
                           0.5, wc, Provenance(Source.MEASURED, 0.8))


def test_ac_h4_waterfall_child_touches_parent(truth_model):
    tube = truth_model.structure("syn_tube")
    tube.waterfall = [_child(tube)]
    rep = _run(truth_model)
    assert rep.get("AC-H4").passed, rep.get("AC-H4").violations
    assert rep.get("AC-H4").values["waterfall_children"] == 1
    assert rep.get("AC-H1").values["native_violations"] == 0
    tube.waterfall = [_child(tube, top_offset=-1.0)]
    assert _run(truth_model).get("AC-H4").violations == ["AC-H4:child_detached:wf_child:syn_tube"]


def test_ac_h4_waterfall_object_must_be_one_solid(truth_model):
    tube = truth_model.structure("syn_tube")
    tube.waterfall = [_child(tube, cells=((0, 0), (1, 1)))]
    assert "AC-H4:waterfall_not_one_solid:wf_child" in _run(truth_model).get("AC-H4").violations


def test_ac_h4_footing_off_the_ground(truth_model):
    truss = truth_model.structure("syn_truss")
    for ft in truss.footings:
        if ft.support_id == "syn_truss_su0":
            ft.bottom_z += 0.2
    g = _run(truth_model).get("AC-H4")
    assert not g.passed
    assert all(v.startswith("AC-H4:not_grounded:syn_truss_su0:support_leg") for v in g.violations)
    assert len(g.violations) == 2


def test_ac_h4_floating_part_disconnected(truth_model):
    truth_model.structure("syn_truss").attachments[0].z -= 0.5  # catwalk drops off the panels
    g = _run(truth_model).get("AC-H4")
    assert any(v.startswith("AC-H4:disconnected:syn_truss:") for v in g.violations)


def test_ac_h5_hashes():
    from signer.validate.gates import gate_h5

    assert not gate_h5(None).passed and gate_h5(None).summary == "not rerun"
    assert not gate_h5(["a"]).passed
    assert not gate_h5(["a", "b"]).passed
    assert gate_h5(["a", "a", "a"]).passed


def test_ac_h6_missing_and_rule_provenance(truth_model):
    truss = truth_model.structure("syn_truss")
    truss.panels[0].prov = None
    truss.spans[0].prov = Provenance(Source.RULE, 0.3)
    g = _run(truth_model).get("AC-H6")
    assert not g.passed
    assert g.violations == ["AC-H6:no_prov:syn_truss/panel:syn_truss_pn0",
                            "AC-H6:rule_without_id:syn_truss/span:syn_truss_span"]


def test_ac_h8_unexplained_point_detected(truth_model):
    xy = S.road_point(200.0, 0.0)
    stray = (float(xy[0]), float(xy[1]), float(S.road_z_so(200.0, 0.0)) + 8.0)
    g = _run(truth_model, evidence=evidence_for(truth_model, extra_static=[stray])).get("AC-H8")
    assert not g.passed and g.values["unexplained"] == 1
    assert g.violations[0].startswith("AC-H8:unexplained:cl_0:")
    a11 = _run(truth_model, evidence=evidence_for(truth_model, extra_static=[stray] * 10)).get("AC-A11")
    assert not a11.passed and a11.values["explained_share"] < 0.98


def test_ac_h8_cluster_must_be_accounted_for(truth_model):
    truth_model.structure("syn_tube").cluster_ids = []
    g = _run(truth_model).get("AC-H8")
    assert g.violations == ["AC-H8:cluster_unaccounted:cl_1"]


def test_ac_h8_skipped_without_waterfall(truth_model):
    rep = _run(truth_model, waterfall=False)
    assert rep.get("AC-H8").skipped and rep.get("AC-H8").passed
    assert rep.get("AC-A10").skipped and rep.get("AC-A11").skipped


def test_ac_h9_vehicle_sized_solid_on_the_road(truth_model):
    unk = truth_model.structure("syn_unk_oh")
    road = float(S.road_z_so(320.0, 3.0))
    unk.attachments.append(Attachment("fake_truck", "unknown", -3.0, 8.0, road + 2.0, 2.5, 12.0, 4.0,
                                      Provenance(Source.MEASURED, 0.5)))
    xy = unk.placement.to_unit(-3.0, 8.0)
    truck = {"id": "truck_x", "strip": 0, "x": float(xy[0]), "y": float(xy[1])}
    refs = references_for(truth_model, vehicles=S.vehicles() + [truck])
    pts, ev = evidence_for(truth_model, vehicle_points=[(float(xy[0]), float(xy[1]), road + 3.0)])
    truth_model.exclusions = ev.exclusions()
    g = _run(truth_model, refs=refs, evidence=(pts, ev)).get("AC-H9")
    assert not g.passed
    kinds = {v.split(":")[1] for v in g.violations}
    assert kinds == {"on_road", "near_vehicle", "vehicle_point_inside"}
    assert all("fake_truck:attachment" in v for v in g.violations)


def test_ac_h9_unreviewed_vehicles_fail(truth_model):
    refs = references_for(truth_model)
    refs.vehicles_reviewed = False
    g = _run(truth_model, refs=refs).get("AC-H9")
    assert not g.passed and g.violations == ["AC-H9:no reviewed vehicle reference"]


def test_ac_h9_listed_vehicle_under_a_span_is_fine(truth_model):
    refs = references_for(truth_model)
    lon, lat = truth_model.frame.to_lonlat(truth_model.structure("syn_truss").placement.x,
                                           truth_model.structure("syn_truss").placement.y)
    refs.vehicles.append(RefVehicle("under_truss", (float(lon), float(lat))))
    assert _run(truth_model, refs=refs).get("AC-H9").passed


def test_ac_a1_top_rms_against_holdout(truth_model):
    g = _run(truth_model).get("AC-A1")
    assert g.passed and g.values["rms"] < 0.01
    pts, ev = evidence_for(truth_model)
    truth_model.structure("syn_truss").spans[0].top_z += 0.2  # the model now sits 0.2 m above its returns
    g = _run(truth_model, evidence=(pts, ev)).get("AC-A1")
    assert not g.passed and g.values["spans"]["syn_truss_span"]["bias"] == pytest.approx(-0.2, abs=0.01)


def test_ac_a2_a3_against_reference(truth_model):
    refs = references_for(truth_model)
    refs.structures[0].span_m += 1.0
    lon, lat = refs.structures[0].supports[0]
    refs.structures[0].supports[0] = (lon + 1e-5 / math.cos(math.radians(lat)), lat)  # about 1.1 m east
    rep = _run(truth_model, refs=refs)
    assert not rep.get("AC-A3").passed and rep.get("AC-A3").values["worst"] == pytest.approx(1.0)
    assert rep.get("AC-A2").values["structures"]["ref_syn_truss"][0] > 0.5


def _a10_run(truth_model, kept_dz, held_dz):
    """One waterfall child of the tube; per cell, kept and held-out returns at top + dz."""
    tube = truth_model.structure("syn_tube")
    child = _child(tube)
    tube.waterfall = [child]
    cols = P.waterfall_columns(child, tube.id)
    top = child.cells[0].top
    pts = [(*pr.vertices().mean(axis=0)[:2], top + dz) for pr in cols for dz in (*kept_dz, *held_dz)]
    pts2, ev2 = evidence_for(truth_model, extra_static=pts)
    ev2.holdout[:] = False
    mask = np.array([k >= len(kept_dz) for _ in cols for k in range(len(kept_dz) + len(held_dz))])
    ev2.holdout[-len(pts):] = mask
    return _run(truth_model, evidence=(pts2, ev2)).get("AC-A10"), top


def test_ac_a10_waterfall_tops_from_kept_returns(truth_model):
    """D-011: the top re-derived from a cell's kept returns (FR-WF-3, quantized up) against the
    FR-WF-3 top of its held-out returns."""
    from signer.solids.floor import quantize_up

    g, top = _a10_run(truth_model, (-0.2, -0.45), (-0.3, -0.1))
    expected = (top - 0.1) - float(quantize_up(top - 0.2))
    assert g.values["cells"] == 4 and g.values["rms"] == pytest.approx(abs(expected), abs=1e-6)
    assert g.passed


def test_ac_a10_cells_without_kept_or_with_one_heldout_return_do_not_count(truth_model):
    g, _ = _a10_run(truth_model, (), (-0.05, -0.3))  # no training: the top came from the held-out returns
    assert g.skipped and g.values["cells"] == 0
    g, _ = _a10_run(truth_model, (-0.2,), (-2.0,))  # one held-out return is not a top
    assert g.skipped and g.values["skipped_without_kept_or_sparse"] == 4
