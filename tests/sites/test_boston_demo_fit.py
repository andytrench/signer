"""Boston demo units (D-027): no false templated structures (FR-CL-1, FR-CL-3, FR-EV-4, FR-FT-1,
FR-FT-2, FR-SG-9, AC-H1, AC-H3, D-022).

Downtown viaducts, deck and parapet edges, ramps, roofs and garages were templated as sign
bridges before the FR-CL-1 rejections. Each such candidate is now `UNK-OH` with its rejection
reasons and its would-be family as the second family; the sign bridges that remain are
templated, clear the floor, stand off the carriageway and have valid footings.

Evidence and fit only (stages 2 to 7); the full gates run in the unit builds. Structure ids are
content-derived from cluster ids (D-003), so an evidence change that regroups the returns
changes them. Each unit skips when its gitignored fixture is absent (scripts/fetch_fixtures.py).
"""

from pathlib import Path

import pytest

from signer import evidence, fit, io
from signer.complete import overlaps
from signer.model import parts as P
from signer.rules.book import default_book
from signer.validate.gates import gate_h3
from signer.validate.geometry import structure_parts

ROOT = Path(__file__).resolve().parents[2]

# unit -> structure id -> (family, second family or None, rejection reasons that must be present)
EXPECTED = {
    # 95 m chain of roofs and a wall line beside a road
    "w23680_n18847": {"sgst_1039278ba170": ("UNK-OH", "OH-TRUSS", {"no_continuous_top"})},
    "w23680_n18848": {
        "sgst_b849d6aade43": ("UNK-OH", "OH-TUBE", {"no_column", "along_road"}),  # sloping line up a ramp
        "sgst_c7c56848ebb6": ("UNK-OH", "OH-TRUSS", {"along_road", "no_continuous_top"}),  # 124 m over house roofs
    },
    "w23681_n18846": {"sgst_4401a0850f21": ("UNK-OH", "OH-TUBE", {"no_column", "along_road"})},
    "w23683_n18843": {"sgst_b96444e2cbcb": ("UNK-OH", "OH-TUBE", {"no_column", "along_road"})},
    "w23683_n18845": {"sgst_b90240d5ee5e": ("UNK-OH", "OH-TRUSS", {"no_column", "along_road"})},
    # stacked sheets beside an elevated deck, 3 m over the upper road
    "w23685_n18818": {"sgst_6808022cd66f": ("UNK-OH", "OH-TRUSS", {"below_floor"})},
    # one line of returns, no support seen
    "w23687_n18819": {"sgst_ee7faa6b8685": ("UNK-OH", "OH-TUBE", {"no_column"})},
    "w23687_n18820": {
        "sgst_bb2dedc2d9f3": ("OH-TUBE", "OH-TRUSS", set()),  # monotube with panels, post seen
        "sgst_d0c267b556d5": ("OH-TRUSS", "OH-TUBE", set()),  # truss with hanging panels, post seen
    },
    "w23688_n18820": {
        "sgst_59c8f0d8363a": ("UNK-OH", "OH-TUBE", {"along_road"}),  # parapet of an elevated road
        "sgst_f45abecf2e78": ("UNK-OH", "OH-TUBE", {"no_column", "along_road"}),  # garage floors
    },
    # elevated viaduct deck slabs
    "w23689_n18831": {"sgst_330ef02f88ee": ("UNK-OH", "OH-TRUSS", {"deck"})},
    # small two-chord span over a street, one post seen
    "w23691_n18836": {"sgst_2477f3f674fa": ("OH-TRUSS", "OH-TUBE", set())},
}


def _config(unit: str) -> Path:
    return ROOT / "configs" / "units" / f"boston_demo_{unit}.toml"


def _lidar(unit: str) -> Path:
    return ROOT / "data" / "fixtures" / f"boston_demo_{unit}" / "lidar.laz"


@pytest.fixture(scope="module", params=sorted(EXPECTED))
def fitted(request):
    unit = request.param
    if not _lidar(unit).is_file():
        pytest.skip(f"boston_demo_{unit} fixture not fetched")
    book = default_book()
    inputs = io.load_unit(_config(unit))
    ev = evidence.run(inputs.points, inputs.roads, book)
    structures, _ = fit.run(inputs.points, ev, inputs.roads, inputs.hints, book, inputs.record)
    return unit, inputs, ev, {st.id: st for st in structures}


def test_FR_CL_1_no_false_sign_bridges(fitted):
    unit, _, _, by_id = fitted
    for sid, (family, second, reasons) in EXPECTED[unit].items():
        assert sid in by_id, f"{unit}: {sid} not found"
        st = by_id[sid]
        assert st.family == family, (sid, st.family, st.flags)
        assert st.second_family == second
        rejected = {f.split(":", 2)[2] for f in st.flags if f.startswith("FR-CL-1:rejected:")}
        assert reasons <= rejected, (sid, rejected)
        if family == "UNK-OH":
            assert st.review and "FR-CL-3:unknown" in st.flags
            assert not (st.spans or st.supports or st.panels or st.attachments or st.footings)
        else:
            assert not rejected and st.spans and len(st.supports) == 2


def test_no_other_templated_structures(fitted):
    """No other sign bridges; the arm and face families (D-031) are checked in test_boston_demo_families."""
    unit, _, _, by_id = fitted
    templated = {sid for sid, st in by_id.items() if st.spans and st.spans[0].kind in ("truss", "tube")}
    assert templated == {sid for sid, (fam, _, _) in EXPECTED[unit].items() if fam != "UNK-OH"}


def test_AC_H3_AC_H1_remaining_templates_clear_the_road_with_valid_footings(fitted):
    _, inputs, ev, by_id = fitted
    for st in by_id.values():
        if not st.spans:
            continue
        res = gate_h3(structure_parts(st, waterfall=False), ev.context, inputs.roads)
        assert res.passed, res.violations
        assert overlaps(st) == [] and "FR-SV-7:overlap" not in st.flags
        assert all(ft.top_z - ft.bottom_z > 0 for ft in st.footings)
        assert all(su.top_z > su.base_z for su in st.supports)
        assert P.structure_prisms(st)
