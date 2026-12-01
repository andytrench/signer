"""Evidence on the real pilot site ma_i90_framingham (D-016; FR-EV-1, FR-EV-3, AC-H8, AC-H9).

Skips when the gitignored fixture is absent (run scripts/fetch_fixtures.py).
The gantry is located by geometry: a corridor around its plan axis in the unit
frame (from its returns; D-016 notes they are vendor class 5).
"""

import time
from pathlib import Path

import numpy as np
import pytest

import signer.evidence as ev
from signer.evidence.types import Label
from signer.rules.book import default_book

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "units" / "ma_i90_framingham.toml"
LIDAR = ROOT / "data" / "fixtures" / "ma_i90_framingham" / "lidar.laz"

GANTRY_A = np.array([2.7, -12.8])  # plan ends of the toll gantry span, unit frame (m)
GANTRY_B = np.array([-20.3, 25.46])
GANTRY_HALF = 3.0  # m either side of the axis
GANTRY_HAS = (5.0, 9.5)

pytestmark = pytest.mark.skipif(not LIDAR.is_file(), reason="ma_i90_framingham fixture not fetched")


@pytest.fixture(scope="module")
def site():
    from signer.io import load_unit

    u = load_unit(CONFIG)
    t = time.perf_counter()
    e = ev.run(u.points, u.roads, default_book())
    return u, e, time.perf_counter() - t


def _corridor(x, y) -> np.ndarray:
    d = GANTRY_B - GANTRY_A
    L = float(np.hypot(*d))
    d = d / L
    q = np.column_stack([x, y]) - GANTRY_A
    t = q @ d
    off = np.abs(q @ np.array([-d[1], d[0]]))
    return (t >= -1.0) & (t <= L + 1.0) & (off <= GANTRY_HALF)


def test_FR_EV_3_forest_is_not_static(site):
    _, e, _ = site
    assert (e.label == Label.STATIC).sum() < 15_000
    for c in e.static:
        big = c.features["hull_area"] > 600.0 and c.has_max > 15.0
        assert not big or c.features["structured"], c.id
    veg = (e.label == Label.VEGETATION).sum()
    assert veg > 300_000


def test_AC_H8_gantry_stays_static(site):
    u, e, _ = site
    p = u.points
    m = _corridor(p.x, p.y) & (e.has >= GANTRY_HAS[0]) & (e.has <= GANTRY_HAS[1])
    assert m.sum() > 1000
    assert (e.label[m] == Label.STATIC).mean() >= 0.95
    assert np.all(p.classification[m] == 5)  # the vendor called the steel high vegetation (D-016)


def test_FR_EV_3_overhanging_crowns_are_vegetation(site):
    u, e, _ = site
    p = u.points
    gantry = _corridor(p.x, p.y)
    over = [c for c in e.static if c.envelope_share >= 0.5]
    stray = sum(int((~gantry[c.index]).sum()) for c in over)
    assert stray <= 200
    crowns = [c for c in e.excluded if c.label == Label.VEGETATION and c.envelope_share >= 0.5 and c.has_max > 4.5]
    assert crowns


def test_AC_H9_FR_EV_1_vehicles_single_strip(site):
    _, e, _ = site
    assert "FR-EV-1a:single_strip" in e.flags
    cars = [c for c in e.excluded if c.label == Label.VEHICLE]
    assert len(cars) >= 30
    book = default_book()
    for c in e.static:
        f = c.features
        vehicle_like = (c.envelope_share >= 0.5 and c.has_max <= book.value("vehicle.height_max")
                        and 1.2 <= f["footprint_width"] <= 3.0 and 2.5 <= f["footprint_length"] <= 25.0
                        and len(c.index) >= 20)
        assert not vehicle_like, c.id


def test_runtime(site):
    _, _, seconds = site
    assert seconds < 90.0
