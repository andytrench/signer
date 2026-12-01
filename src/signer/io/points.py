"""LAS/LAZ point reading into the unit frame (FR-IN-1, FR-IN-2, FR-PN-1).

Horizontal coordinates go through `Frame.from_crs`; heights are scaled from
the file's vertical unit to metres (no vertical datum shift: the unit frame
takes NAVD88 heights as delivered, D-002). Noise (classes 7 and 18) and
withheld points are dropped. Class codes are otherwise kept as untrusted
evidence (FR-IN-3).
"""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
from pyproj import CRS

from signer.model.frame import Frame
from signer.model.points import PointSet

NOISE_CLASSES = (7, 18)
US_SURVEY_FOOT = 1200.0 / 3937.0
INTERNATIONAL_FOOT = 0.3048
CHUNK = 2_000_000
SCAN_ANGLE_SCALE = 0.006  # degrees per count, LAS 1.4 point formats 6 to 10


def unit_to_metres(name: str, factor: float) -> float:
    """Length unit to metres with exact foot definitions."""
    n = name.lower()
    if "us survey foot" in n or "ftus" in n or "us foot" in n:
        return US_SURVEY_FOOT
    if "foot" in n or "feet" in n:
        return INTERNATIONAL_FOOT
    return float(factor)


def vertical_scale(crs: CRS) -> float:
    """Metres per z unit: the compound CRS's vertical axis, else the projected
    CRS's horizontal unit (feet systems store z in feet), else metres."""
    if crs.is_compound:
        for sub in crs.sub_crs_list:
            if sub.is_vertical:
                ax = sub.axis_info[0]
                return unit_to_metres(ax.unit_name, ax.unit_conversion_factor)
    if crs.is_projected and crs.axis_info:
        ax = crs.axis_info[0]
        return unit_to_metres(ax.unit_name, ax.unit_conversion_factor)
    return 1.0


def crs_string(crs: CRS) -> str:
    """A short authority code where one exists (EPSG:26919+5703), else WKT."""
    auth = crs.to_authority(min_confidence=90)
    if auth:
        return f"{auth[0]}:{auth[1]}"
    if crs.is_compound:
        subs = [s.to_authority(min_confidence=90) for s in crs.sub_crs_list]
        if all(subs) and len({a[0] for a in subs}) == 1:
            return f"{subs[0][0]}:" + "+".join(a[1] for a in subs)
    return crs.to_wkt()


def aoi_unit_bbox(frame: Frame, aoi_lonlat, samples: int = 16) -> tuple[float, float, float, float]:
    """Lon/lat bbox (W, S, E, N) as a unit-frame bbox: corners and edge samples."""
    w, s, e, n = (float(v) for v in aoi_lonlat)
    t = np.linspace(0.0, 1.0, samples + 1)
    lon = np.concatenate([w + (e - w) * t, np.full_like(t, e), e - (e - w) * t, np.full_like(t, w)])
    lat = np.concatenate([np.full_like(t, s), s + (n - s) * t, np.full_like(t, n), n - (n - s) * t])
    x, y = frame.to_unit(lon, lat)
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def _field(chunk, names: list[str], name: str, n: int, dtype) -> np.ndarray:
    if name in names:
        return np.asarray(chunk[name]).astype(dtype)
    return np.zeros(n, dtype=dtype)


def _chunk_points(chunk, names: list[str], frame: Frame, crs: CRS, zscale: float) -> PointSet:
    n = len(chunk)
    x, y = frame.from_crs(crs, np.asarray(chunk.x, float), np.asarray(chunk.y, float))
    z = np.asarray(chunk.z, float) * zscale
    if "scan_angle" in names:
        scan = np.asarray(chunk["scan_angle"], float) * SCAN_ANGLE_SCALE
    elif "scan_angle_rank" in names:
        scan = np.asarray(chunk["scan_angle_rank"], float)
    else:
        scan = np.zeros(n)
    return PointSet(
        x, y, z,
        _field(chunk, names, "intensity", n, np.uint16),
        _field(chunk, names, "return_number", n, np.uint8),
        _field(chunk, names, "number_of_returns", n, np.uint8),
        _field(chunk, names, "classification", n, np.uint8),
        scan,
        _field(chunk, names, "gps_time", n, np.float64),
        _field(chunk, names, "point_source_id", n, np.uint16),
    )


def read_points(path, frame: Frame, aoi_lonlat=None) -> tuple[PointSet, str]:
    """Read a LAS/LAZ file into the unit frame (FR-IN-1, FR-PN-1).

    Returns the points and the source CRS string. Raises ValueError when the
    file carries no CRS."""
    path = Path(path)
    sets: list[PointSet] = []
    with laspy.open(path) as f:
        crs = f.header.parse_crs()
        if crs is None:
            raise ValueError(f"{path}: no CRS in the LAS header (FR-IN-2); reproject or assign one first")
        zscale = vertical_scale(crs)
        bbox = aoi_unit_bbox(frame, aoi_lonlat) if aoi_lonlat is not None else None
        names = list(f.header.point_format.dimension_names)
        for chunk in f.chunk_iterator(CHUNK):
            keep = ~np.isin(np.asarray(chunk.classification), NOISE_CLASSES)
            if "withheld" in names:
                keep &= ~np.asarray(chunk.withheld, bool)
            ps = _chunk_points(chunk, names, frame, crs, zscale).take(keep)
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                ps = ps.take((ps.x >= x0) & (ps.x <= x1) & (ps.y >= y0) & (ps.y <= y1))
            sets.append(ps)
    points = PointSet.concat(sets) if sets else PointSet.empty()
    return points, crs_string(crs)
