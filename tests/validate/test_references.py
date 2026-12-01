"""Site references (D-012): structures.yaml and vehicles.yaml."""

from __future__ import annotations

import numpy as np
import pytest
from vhelpers import references_for

from signer.validate import load_references
from signer.validate.references import dump_references

STRUCTURES = """\
site: demo
reviewed: false
reviewed_by: null
structures:
  - id: ref_1
    family: OH-TRUSS
    lonlat: [-71.5, 42.4]
    supports: [[-71.5001, 42.4], [-71.4999, 42.4]]
    span_m: 30.0
    top_z: 61.2
    clearance_m: 5.6
    note: ''
unknowns:
  - id: ref_u1
    family: UNK-OH
    lonlat: [-71.4995, 42.4002]
"""


def test_d012_load_structures_yaml(tmp_path):
    (tmp_path / "structures.yaml").write_text(STRUCTURES)
    refs = load_references(tmp_path)
    assert refs.site == "demo" and refs.has_structures and not refs.structures_reviewed
    assert not refs.has_vehicles and not refs.vehicles_reviewed and refs.vehicles == []
    r = refs.structures[0]
    assert (r.id, r.family, r.span_m, r.top_z, r.clearance_m) == ("ref_1", "OH-TRUSS", 30.0, 61.2, 5.6)
    assert len(r.supports) == 2 and r.xy is None
    assert refs.unknowns[0].unknown and refs.unknowns[0].family == "UNK-OH"


def test_d012_missing_site_is_none(tmp_path):
    assert load_references(tmp_path / "nope") is None
    assert load_references(tmp_path) is None


def test_d012_round_trip_and_frame(tmp_path, truth_model):
    refs = references_for(truth_model)
    dump_references(refs, tmp_path)
    back = load_references(tmp_path, truth_model.frame)
    assert back.structures_reviewed and back.vehicles_reviewed
    assert [r.id for r in back.all_structures()] == [r.id for r in refs.all_structures()]
    assert [v.id for v in back.vehicles] == [v.id for v in refs.vehicles]
    truss = truth_model.structure("syn_truss")
    ref = next(r for r in back.structures if r.family == "OH-TRUSS")
    assert np.hypot(ref.xy[0] - truss.placement.x, ref.xy[1] - truss.placement.y) < 0.01
    assert ref.span_m == pytest.approx(30.0)
    assert back.vehicles[0].strip == refs.vehicles[0].strip


def test_d012_bad_family_rejected(tmp_path):
    (tmp_path / "structures.yaml").write_text(STRUCTURES.replace("UNK-OH", "UFO"))
    with pytest.raises(ValueError):
        load_references(tmp_path)
