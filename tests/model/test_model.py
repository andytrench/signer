"""Model contract: serialization, ids, frame (AC-H5, FR-DM-4, FR-DM-5)."""

import numpy as np
import pytest

from signer.model import dumps, loads, model_hash, stable_id
from signer.model.frame import Frame
from signer.model.schema import Grid, Structure
from signer.model.synthetic import make_scene


def test_ac_h5_roundtrip_is_byte_identical():
    truth = make_scene().truth
    data = dumps(truth)
    again = loads(data)
    assert dumps(again) == data
    assert model_hash(again) == model_hash(truth)


def test_fr_dm_5_stable_id_prefix_and_content():
    a = stable_id("st", "OH-TRUSS", 12.3456, [1.0, 2.0])
    b = stable_id("st", "OH-TRUSS", 12.3459, [1.0, 2.0])
    assert a.startswith("sgst_") and len(a) == len("sgst_") + 12
    assert a == b  # rounded to 1 mm
    with pytest.raises(ValueError):
        stable_id("zz", 1)


def test_fr_dm_4_frame_roundtrip():
    f = Frame(-71.5, 42.4)
    x, y = f.to_unit([-71.5, -71.49], [42.4, 42.401])
    assert abs(x[0]) < 1e-6 and abs(y[0]) < 1e-6
    lon, lat = f.to_lonlat(x, y)
    assert np.allclose(lon, [-71.5, -71.49], atol=1e-9) and np.allclose(lat, [42.4, 42.401], atol=1e-9)
    assert f.extras()["anchor_lon"] == -71.5


def test_grid_roundtrip_and_sample():
    a = np.arange(12, dtype=float).reshape(3, 4)
    a[1, 1] = np.nan
    g = Grid.from_array(0.0, 0.0, 1.0, a)
    assert np.array_equal(np.isnan(g.array()), np.isnan(a))
    assert g.sample([2.5], [0.5])[0] == 2.0
    assert np.isnan(g.sample([10.0], [0.5])[0])


def test_unknown_family_rejected():
    truth = make_scene().truth
    with pytest.raises(ValueError):
        Structure("x", "NOPE", truth.structures[0].placement)
