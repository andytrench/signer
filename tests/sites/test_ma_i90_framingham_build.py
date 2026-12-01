"""Milestones 1 and 2 on the real pilot site ma_i90_framingham (D-016, D-018): the gates the site
achieves without its reviewed references (AC-H1, AC-H3 to AC-H6, AC-H8, AC-A1, AC-A11), the toll
gantry's family and fitted parameters, and the bookkeeping of what stage 8 left out.

AC-H2 and AC-H9 wait for the maintainer's reviewed lists (D-012) and must fail only for that.
Skips when the gitignored fixture is absent (run scripts/fetch_fixtures.py).
"""

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "units" / "ma_i90_framingham.toml"
LIDAR = ROOT / "data" / "fixtures" / "ma_i90_framingham" / "lidar.laz"
TOLL_NODES = ("osm:node/6040835538", "osm:node/6040835539")

pytestmark = pytest.mark.skipif(not LIDAR.is_file(), reason="ma_i90_framingham fixture not fetched")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from signer.build import build_unit

    t = time.perf_counter()
    r = build_unit(CONFIG, tmp_path_factory.mktemp("rs"), rerun=True)
    return r, (time.perf_counter() - t) / 2


@pytest.fixture(scope="module")
def gantry(built):
    r, _ = built
    tolls = [s for s in r.model.structures if s.family == "OH-TOLL"]
    assert len(tolls) == 1
    return tolls[0]


@pytest.mark.parametrize("gate", ["AC-H1", "AC-H3", "AC-H4", "AC-H5", "AC-H6", "AC-H8"])
def test_hard_gates_pass(built, gate):
    g = built[0].gates.get(gate)
    assert g.passed and not g.skipped, (g.summary, g.violations[:10])


def test_AC_H2_AC_H9_fail_only_for_the_unreviewed_reference(built):
    gates = built[0].gates
    assert gates.get("AC-H2").violations in (["AC-H2:no reference"], ["AC-H2:reference not reviewed"])
    assert gates.get("AC-H9").violations == ["AC-H9:no reviewed vehicle reference"]


def test_AC_A1_AC_A11_targets(built):
    gates = built[0].gates
    assert gates.get("AC-A1").passed and gates.get("AC-A1").values["rms"] <= 0.15
    assert gates.get("AC-A11").passed


def test_AC_A10_reported_on_independent_cells(built):
    g = built[0].gates.get("AC-A10")
    assert not g.skipped and g.values["cells"] >= 10 and g.values["min_heldout"] >= 2


def test_D_018_toll_gantry_templated_by_its_truss(gantry):
    st = gantry
    assert set(TOLL_NODES) <= set(st.hint_ids)
    assert "FR-CL-1:toll_hint" in st.flags and st.second_family == "OH-TRUSS"
    assert not st.panels and not st.attachments  # D-018: equipment is waterfall detail
    sp = st.spans[0]
    assert sp.kind == "truss"
    assert abs(sp.length - 44.16) <= 0.5
    assert abs(sp.top_z - 64.29) <= 0.15
    assert 1.3 <= sp.depth <= 1.7  # top chord 64.2, continuous lower level 62.8; equipment hangs to 62.0
    assert 1.4 <= sp.width <= 1.9
    assert len(st.supports) == 2 and all(su.legs == 2 for su in st.supports)


def test_D_018_FR_WF_5_equipment_children_attach(gantry):
    kids = gantry.waterfall
    assert len(kids) >= 50 and all(o.parent_id == gantry.id for o in kids)
    cells = [c for o in kids for c in o.cells]
    assert sum("FR-WF-5:attached" in c.flags for c in cells) >= 20
    lows = [c.top for c in cells if c.top < gantry.spans[0].top_z - gantry.spans[0].depth]
    tops = [c.top for c in cells if c.top > gantry.spans[0].top_z + 0.5]
    assert lows and tops  # the reader row under the truss and the fittings above it


def test_FR_PL_2_AC_H8_left_out_returns_are_logged(built):
    r, _ = built
    flags = Counter(f for e in r.model.exclusions for f in e.flags)
    assert flags["FR-PL-2:seam"] > 0
    h8 = r.gates.get("AC-H8").values
    assert h8["unexplained"] == 0 and h8["clusters_unaccounted"] == 0
    assert all(e.reason == "out_of_scope" for e in r.model.exclusions if "FR-PL-2:seam" in e.flags)


def test_FR_EV_3_unknowns_are_few(built):
    fam = Counter(s.family for s in built[0].model.structures)
    assert fam["UNK-RS"] + fam["UNK-OH"] <= 110  # 173 before the leaf-off canopy rule


def test_FR_SV_8_every_structure_inside_the_aoi(built):
    assert not [v for v in built[0].gates.get("AC-H1").violations if v.startswith("FR-SV-8")]


def test_runtime_per_pass(built):
    assert built[1] < 120.0


def test_detached_objects_name_their_neighbour(built, gantry):
    det = [s for s in built[0].model.structures if any(f.startswith("FR-WF-5:detached:") for f in s.flags)]
    assert all(s.family in ("UNK-OH", "UNK-RS") and not s.cluster_ids for s in det)
    assert all(f"FR-WF-5:detached:{gantry.id}" in s.flags for s in det)
    assert np.all([o.parent_id is None for s in det for o in s.waterfall])
