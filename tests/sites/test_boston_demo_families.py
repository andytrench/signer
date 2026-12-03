"""Boston demo units (D-027): the arm and face families on real returns (D-031, FR-CL-1, FR-FT-1 to
FR-FT-5, AC-H1, AC-H3).

The structures below were templated from the 2021 QL1 returns and checked by eye on their plan
and elevation figures (lane families report): three mast-arm signal poles whose arms reach over
the road, and one face on two posts under a viaduct whose two horizontal edges may be a sign or a
rail pair (unconfirmed). Every other candidate in these units stays a sign bridge or UNK-*.
Evidence and fit only (stages 2 to 7). Each unit skips when its gitignored fixture is absent.
"""

from pathlib import Path

import pytest

from signer import evidence, fit, io, solids
from signer.complete import overlaps
from signer.model import parts as P
from signer.model.schema import ARM_FAMILIES, FACE_FAMILIES
from signer.rules.book import default_book
from signer.validate.gates import gate_h3
from signer.validate.geometry import structure_parts
from signer.validate.solid import check_solid

ROOT = Path(__file__).resolve().parents[2]
NEW = ARM_FAMILIES + FACE_FAMILIES

# unit -> structure id -> (family, mesh parts it must have)
EXPECTED = {
    "w23679_n18817": {"sgst_f51fc01d0dac": ("POLE-ARM", {"pole", "node", "arm", "footing"})},  # 10.6 m arm by a tree
    "w23683_n18846": {"sgst_3d536b2e34c0": ("POLE-ARM", {"pole", "node", "arm", "footing"})},  # bare 8 m arm
    "w23693_n18821": {"sgst_917533a48c13": ("POLE-ARM", {"pole", "node", "arm", "footing"})},  # rising arm
    "w23678_n18817": {"sgst_c1e40a7bd99e": ("GM-LARGE", {"face", "support_leg", "footing"})},  # unconfirmed
    "w23680_n18817": {},  # shelters, parked trailers, light poles: no family template
}


@pytest.fixture(scope="module", params=sorted(EXPECTED))
def fitted(request):
    unit = request.param
    cfg = ROOT / "configs" / "units" / f"boston_demo_{unit}.toml"
    if not (ROOT / "data" / "fixtures" / f"boston_demo_{unit}" / "lidar.laz").is_file():
        pytest.skip(f"boston_demo_{unit} fixture not fetched")
    book = default_book()
    inputs = io.load_unit(cfg)
    ev = evidence.run(inputs.points, inputs.roads, book)
    structures, _ = fit.run(inputs.points, ev, inputs.roads, inputs.hints, book, inputs.record)
    return unit, inputs, ev, {st.id: st for st in structures}


def test_D_031_family_templates_on_real_returns(fitted):
    unit, _, _, by_id = fitted
    found = {sid: st.family for sid, st in by_id.items() if st.family in NEW}
    assert found == {sid: fam for sid, (fam, _) in EXPECTED[unit].items()}
    for sid, (_, parts) in EXPECTED[unit].items():
        st = by_id[sid]
        assert parts <= {pr.part for pr in P.structure_prisms(st)}
        assert not [f for f in st.flags if f.startswith("FR-CL-1:rejected")]
        assert any(f.startswith("FR-FT-7:template_share=") for f in st.flags)


def test_AC_H1_AC_H3_family_templates_are_valid_and_clear_the_road(fitted):
    _, inputs, ev, by_id = fitted
    for st in by_id.values():
        if st.family not in NEW:
            continue
        for m in solids.structure_meshes(st):
            assert check_solid(m) == [], m.id
        assert overlaps(st) == []
        res = gate_h3(structure_parts(st, waterfall=False), ev.context, inputs.roads)
        assert res.passed, res.violations
        assert all(su.top_z > su.base_z for su in st.supports)
