"""AC-H3 on Boston demo units whose waterfall columns went below the clearance floor (D-027):
boston_demo_w23683_n18818 had both causes, columns crossing the envelope edge between their
corners (2.3 m deep) and a thin column whose minimum thickness reached 2 cm below the floor;
boston_demo_w23687_n18819 had thin columns over a floor off the 0.05 m quantum.

Every waterfall column over the envelope ends at or above the floor its whole footprint sees,
unless it is measured geometry flagged FR-SG-8:below_floor (FR-SG-8 to FR-SG-10), and no
static return is left unlogged (AC-H8). Skips when the gitignored fixtures are absent.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UNITS = ("boston_demo_w23683_n18818", "boston_demo_w23687_n18819")


def _lidar(unit: str) -> Path:
    return ROOT / "data" / "fixtures" / unit / "lidar.laz"


@pytest.fixture(scope="module", params=UNITS)
def built(request):
    if not _lidar(request.param).is_file():
        pytest.skip(f"{request.param} fixture not fetched")
    from signer import io, validate
    from signer.build import run_stages
    from signer.rules.book import default_book

    inputs = io.load_unit(ROOT / "configs" / "units" / f"{request.param}.toml")
    out = run_stages(inputs, default_book())
    gates = validate.run_gates(out.model, out.meshes, inputs.points, out.evidence,
                               validate.load_references(inputs.site_dir), val3dity=False)
    return out, gates


def test_AC_H3_no_waterfall_column_below_the_floor(built):
    _, gates = built
    g = gates.get("AC-H3")
    assert not [v for v in g.violations if ":waterfall:" in v], g.violations[:10]


def test_FR_SG_8_cells_respect_their_floor(built):
    out, _ = built
    raised = 0
    for st in out.model.structures:
        for obj in st.waterfall:
            for c in obj.cells:
                assert c.top > c.bottom
                if "FR-SG-8:below_floor" in c.flags:
                    assert c.bottom == c.bottom_measured and c.extension == 0.0
                else:
                    assert c.bottom >= c.floor - 1e-6
                raised += "FR-SG-8:raised" in c.flags
    assert raised > 0


def test_AC_H8_nothing_static_dropped(built):
    _, gates = built
    g = gates.get("AC-H8")
    assert g.passed, (g.summary, g.violations[:10])
