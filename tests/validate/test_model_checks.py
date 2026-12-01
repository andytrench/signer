"""FR-SV-7 (no interior overlap between solids, D-009) and FR-SV-8 (unit AOI)."""

from __future__ import annotations

import numpy as np
from vhelpers import model_meshes

from signer.model import parts as P
from signer.model.schema import Structure
from signer.validate.geometry import make_part
from signer.validate.model_checks import aoi_violations, model_overlaps, overlap_violations

X, Y, Z = np.eye(3)


def _box(eid: str, center) -> P.Prism:
    return P.box_prism(eid, "s", "attachment", "S5", "unknown_rigid", -1, center, X, Y, Z, 0.5, 0.5, 0.5)


def _parts(*prisms):
    st = Structure("s", "UNK-OH", None)
    return [make_part(st, pr, None) for pr in prisms]


def test_fr_sv_7_touching_prisms_allowed():
    assert overlap_violations(_parts(_box("a", [0, 0, 0]), _box("b", [1.0, 0, 0]))) == []
    assert overlap_violations(_parts(_box("a", [0, 0, 0]), _box("b", [1.0 - 5e-7, 0.3, 0.2]))) == []


def test_fr_sv_7_penetrating_prisms_flagged():
    v = overlap_violations(_parts(_box("a", [0, 0, 0]), _box("b", [0.99, 0, 0])))
    assert len(v) == 1 and v[0].startswith("FR-SV-7:overlap:a:attachment|b:attachment")


def test_fr_sv_7_synthetic_truth_has_no_overlaps(truth_model):
    assert model_overlaps(truth_model) == []


def test_fr_sv_7_panel_pushed_into_span(truth_model):
    truss = truth_model.structure("syn_truss")
    truss.panels[0].v_back -= 0.05
    v = model_overlaps(truth_model)
    assert v and all(s.startswith("FR-SV-7:overlap:") for s in v)
    assert any("syn_truss_pn0:panel" in s for s in v)


def test_fr_sv_8_inside_aoi(truth_model):
    assert aoi_violations(truth_model, model_meshes(truth_model)) == []


def test_fr_sv_8_structure_crossing_aoi(truth_model):
    unk = truth_model.structure("syn_unk_rs")
    unk.attachments[0].u += 250.0  # the pole leaves the AOI box
    v = aoi_violations(truth_model, model_meshes(truth_model))
    assert len(v) == 1 and v[0].startswith("FR-SV-8:outside_aoi:syn_unk_rs:")
