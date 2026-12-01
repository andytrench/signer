"""LAS/LAZ reading into the unit frame (FR-IN-1, FR-IN-2, FR-PN-1)."""

import laspy
import numpy as np
import pytest
from pyproj import CRS, Transformer

from signer.io import read_points
from signer.io.points import INTERNATIONAL_FOOT, US_SURVEY_FOOT, aoi_unit_bbox, vertical_scale
from signer.model.frame import Frame

FRAME = Frame(-71.5, 42.4)
FT = US_SURVEY_FOOT


def _write(path, crs, x, y, z, cls, withheld=None, scales=0.001):
    h = laspy.LasHeader(point_format=6, version="1.4")
    if crs is not None:
        h.add_crs(CRS(crs))
    h.offsets = [float(np.floor(x.min())), float(np.floor(y.min())), 0.0]
    h.scales = [scales] * 3
    las = laspy.LasData(h)
    las.x, las.y, las.z = x, y, z
    n = len(x)
    las.classification = cls.astype(np.uint8)
    las.intensity = np.arange(n, dtype=np.uint16) + 100
    las.return_number = np.ones(n, np.uint8)
    las.number_of_returns = np.ones(n, np.uint8)
    las.scan_angle = np.full(n, 1000, np.int16)  # 6 degrees
    las.gps_time = np.arange(n, dtype=float) + 0.5
    las.point_source_id = np.full(n, 7, np.uint16)
    if withheld is not None:
        las.withheld = withheld.astype(np.uint8)
    las.write(path)


def _grid_in(crs, scale):
    """A 9x9 grid of points within 150 m of the anchor, in `crs` native units."""
    t = Transformer.from_crs("EPSG:4326", CRS(crs).sub_crs_list[0] if CRS(crs).is_compound else crs, always_xy=True)
    ax, ay = t.transform(FRAME.anchor_lon, FRAME.anchor_lat)
    g = np.linspace(-150.0, 150.0, 9) / scale
    gx, gy = np.meshgrid(g, g)
    return ax + gx.ravel(), ay + gy.ravel()


def _expected(crs, x, y):
    src = CRS(crs)
    if src.is_compound:
        src = src.sub_crs_list[0]
    ex, ey = Transformer.from_crs(src, FRAME.proj, always_xy=True).transform(x, y)
    return np.asarray(ex), np.asarray(ey)


def test_fr_in_1_utm_compound_navd88_laz_round_trip(tmp_path):
    crs = "EPSG:26919+5703"
    x, y = _grid_in(crs, 1.0)
    z = np.linspace(40.0, 60.0, len(x))
    cls = np.full(len(x), 2)
    cls[3], cls[10] = 7, 18
    withheld = np.zeros(len(x), bool)
    withheld[20] = True
    p = tmp_path / "utm.laz"
    _write(p, crs, x, y, z, cls, withheld)

    pts, crs_str = read_points(p, FRAME)
    assert crs_str == "EPSG:26919+5703"
    keep = np.ones(len(x), bool)
    keep[[3, 10, 20]] = False
    assert len(pts) == keep.sum()
    ex, ey = _expected(crs, x[keep], y[keep])
    assert np.max(np.abs(pts.x - ex)) < 1e-3
    assert np.max(np.abs(pts.y - ey)) < 1e-3
    assert np.max(np.abs(pts.z - z[keep])) < 1e-3
    assert not np.isin(pts.classification, (7, 18)).any()
    assert np.allclose(pts.scan_angle, 6.0)
    assert np.all(pts.point_source_id == 7)
    assert np.allclose(pts.gps_time, np.arange(len(x))[keep] + 0.5)
    assert np.array_equal(pts.intensity, (np.arange(len(x)) + 100)[keep])


def test_fr_in_2_state_plane_us_feet_z_to_metres(tmp_path):
    crs = "EPSG:2249"
    x, y = _grid_in(crs, FT)
    z_ft = np.linspace(100.0, 200.0, len(x))
    p = tmp_path / "spc.las"
    _write(p, crs, x, y, z_ft, np.full(len(x), 1))

    pts, crs_str = read_points(p, FRAME)
    assert crs_str == "EPSG:2249"
    ex, ey = _expected(crs, x, y)
    assert np.max(np.abs(pts.x - ex)) < 1e-3
    assert np.max(np.abs(pts.y - ey)) < 1e-3
    assert np.max(np.abs(pts.z - z_ft * FT)) < 1e-3
    # positions span about 300 m in the unit frame, so the feet were converted
    assert 299.0 < pts.x.max() - pts.x.min() < 301.0


def test_fr_in_2_vertical_unit_detection():
    assert vertical_scale(CRS("EPSG:26919+5703")) == 1.0
    assert vertical_scale(CRS("EPSG:2249")) == FT
    assert vertical_scale(CRS("EPSG:6348+6360")) == FT  # UTM metres + NAVD88 height (ftUS)
    assert vertical_scale(CRS("EPSG:2272")) in (FT, INTERNATIONAL_FOOT)
    assert vertical_scale(CRS("EPSG:4326")) == 1.0


def test_fr_in_1_aoi_crop(tmp_path):
    crs = "EPSG:26919+5703"
    x, y = _grid_in(crs, 1.0)
    p = tmp_path / "utm.laz"
    _write(p, crs, x, y, np.zeros(len(x)), np.full(len(x), 2))
    lon, lat = FRAME.to_lonlat(np.array([-60.0, 60.0]), np.array([-60.0, 60.0]))
    aoi = [float(lon[0]), float(lat[0]), float(lon[1]), float(lat[1])]
    pts, _ = read_points(p, FRAME, aoi)
    x0, y0, x1, y1 = aoi_unit_bbox(FRAME, aoi)
    assert len(pts) > 0
    assert np.all((pts.x >= x0) & (pts.x <= x1) & (pts.y >= y0) & (pts.y <= y1))
    ex, ey = _expected(crs, x, y)
    inside = (ex >= x0) & (ex <= x1) & (ey >= y0) & (ey <= y1)
    assert len(pts) == inside.sum() == 9  # grid spacing 37.5 m: offsets -37.5, 0, 37.5


def test_fr_in_2_no_crs_raises(tmp_path):
    p = tmp_path / "nocrs.las"
    _write(p, None, np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.zeros(2), np.full(2, 2))
    with pytest.raises(ValueError, match="no CRS"):
        read_points(p, FRAME)


def test_fr_pn_1_legacy_point_format_fields(tmp_path):
    h = laspy.LasHeader(point_format=1, version="1.2")
    h.add_crs(CRS("EPSG:26919"))
    x, y = _grid_in("EPSG:26919", 1.0)
    h.offsets = [float(np.floor(x.min())), float(np.floor(y.min())), 0.0]
    h.scales = [0.001] * 3
    las = laspy.LasData(h)
    las.x, las.y, las.z = x, y, np.zeros(len(x))
    las.scan_angle_rank = np.full(len(x), -5, np.int8)
    las.classification = np.full(len(x), 2, np.uint8)
    p = tmp_path / "pf1.las"
    las.write(p)
    pts, crs_str = read_points(p, FRAME)
    assert crs_str == "EPSG:26919"
    assert len(pts) == len(x)
    assert np.allclose(pts.scan_angle, -5.0)
