"""Unit configs and optional Roader input (FR-IN-2, FR-IN-5, FR-IN-7)."""

import hashlib
import json
from pathlib import Path

import laspy
import numpy as np
import pytest
from pyproj import CRS, Transformer

from signer.io import UnitInputs, load_unit, read_roader_unit
from signer.io.unit import find_root
from signer.model.frame import Frame

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "configs" / "units" / "synthetic.example.toml"


def test_fr_in_5_synthetic_unit_loads():
    u = load_unit(EXAMPLE)
    assert isinstance(u, UnitInputs)
    assert u.record.site_id == "synthetic"
    assert u.record.point_count == len(u.points) > 0
    assert u.record.density_overhead is None
    assert u.record.lidar_year == 2021 and u.record.quality_level == "QL1"
    assert u.frame == Frame(-71.5, 42.4)
    assert len(u.roads) == 1 and [h.id for h in u.hints] == ["osm:node/2001", "osm:node/2002"]
    assert u.roader is None
    assert u.site_dir == REPO / "tests" / "sites" / "synthetic"
    assert find_root(EXAMPLE.parent) == REPO


def _fixture(root: Path, aoi):
    d = root / "data" / "fixtures" / "t"
    d.mkdir(parents=True)
    frame = Frame.from_aoi(aoi)
    ax, ay = Transformer.from_crs("EPSG:4326", "EPSG:26919", always_xy=True).transform(frame.anchor_lon,
                                                                                       frame.anchor_lat)
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.add_crs(CRS("EPSG:26919+5703"))
    h.offsets = [float(np.floor(ax)) - 100, float(np.floor(ay)) - 100, 0.0]
    h.scales = [0.001] * 3
    las = laspy.LasData(h)
    las.x = ax + np.array([0.0, 10.0, 5000.0])
    las.y = ay + np.array([0.0, 10.0, 0.0])
    las.z = np.array([30.0, 31.0, 32.0])
    las.classification = np.array([2, 1, 2], np.uint8)
    las.write(d / "lidar.laz")
    lon, lat = frame.anchor_lon, frame.anchor_lat
    osm = {"elements": [
        {"type": "node", "id": 1, "lon": lon - 0.001, "lat": lat},
        {"type": "node", "id": 2, "lon": lon + 0.001, "lat": lat},
        {"type": "node", "id": 3, "lon": lon, "lat": lat, "tags": {"man_made": "gantry"}},
        {"type": "way", "id": 9, "nodes": [1, 2], "tags": {"highway": "motorway"}},
    ]}
    (d / "osm.json").write_text(json.dumps(osm))
    return d


def _config(path: Path, aoi, lidar_sha="", osm_sha="", roader=""):
    path.write_text(f"""
[unit]
site_id = "t"
aoi_lonlat = {aoi!r}
[lidar]
path = "data/fixtures/t/lidar.laz"
name = "TEST_2021"
year = 2021
quality_level = "QL2"
sha256 = "{lidar_sha}"
[vectors.osm]
path = "data/fixtures/t/osm.json"
sha256 = "{osm_sha}"
[roader]
enabled = {"true" if roader else "false"}
model = "{roader}"
""")
    return path


AOI = [-71.502, 42.398, -71.498, 42.402]


def test_fr_in_2_relative_paths_resolve_and_pins_verify(tmp_path):
    d = _fixture(tmp_path, AOI)
    sha = hashlib.sha256((d / "lidar.laz").read_bytes()).hexdigest()
    osha = hashlib.sha256((d / "osm.json").read_bytes()).hexdigest()
    cfg = tmp_path / "configs" / "units"
    cfg.mkdir(parents=True)
    u = load_unit(_config(cfg / "t.toml", AOI, sha, osha), root=tmp_path)
    assert u.record.inputs == {"lidar": sha, "osm": osha}
    assert u.record.lidar_crs == "EPSG:26919+5703"
    assert u.record.lidar_name == "TEST_2021" and u.record.quality_level == "QL2"
    assert u.record.point_count == 2  # the third point is 5 km outside the AOI
    assert u.frame == Frame.from_aoi(AOI)
    assert np.allclose(u.points.z, [30.0, 31.0])
    assert len(u.roads) == 1 and u.hints[0].id == "osm:node/3"
    assert u.site_dir == tmp_path / "tests" / "sites" / "t"


def test_fr_in_2_default_root_is_the_pyproject_dir(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    _fixture(tmp_path, AOI)
    cfg = tmp_path / "configs" / "units"
    cfg.mkdir(parents=True)
    u = load_unit(_config(cfg / "t.toml", AOI))
    assert u.record.point_count == 2


def test_fr_in_2_sha_mismatch_raises(tmp_path):
    _fixture(tmp_path, AOI)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_unit(_config(tmp_path / "t.toml", AOI, lidar_sha="0" * 64), root=tmp_path)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_unit(_config(tmp_path / "t.toml", AOI, osm_sha="f" * 64), root=tmp_path)


def test_fr_in_5_roader_optional(tmp_path):
    d = _fixture(tmp_path, AOI)
    (d / "roader").mkdir()
    (d / "roader" / "model.json").write_text(json.dumps({"unit": "x", "roads": []}))
    u = load_unit(_config(tmp_path / "t.toml", AOI, roader="data/fixtures/t/roader"), root=tmp_path)
    assert u.roader == {"unit": "x", "roads": []}
    assert read_roader_unit(tmp_path / "missing.json") is None
    assert read_roader_unit(None) is None
    assert read_roader_unit(d / "roader" / "model.json") == {"unit": "x", "roads": []}
