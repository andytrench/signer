"""Unit working frame (FR-DM-4, D-002).

Transverse Mercator on GRS80 centred on the unit anchor, scale 1, no false
origin; heights NAVD88 orthometric. x east, y north, z up, metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pyproj import CRS, Transformer


@dataclass(frozen=True)
class Frame:
    anchor_lon: float
    anchor_lat: float
    vertical_datum: str = "NAVD88"
    geoid: str = "GEOID18"

    @property
    def proj(self) -> str:
        return (
            f"+proj=tmerc +lat_0={self.anchor_lat!r} +lon_0={self.anchor_lon!r} "
            "+k=1 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs"
        )

    @classmethod
    def from_aoi(cls, aoi_lonlat: list[float] | tuple[float, ...]) -> Frame:
        west, south, east, north = aoi_lonlat
        return cls(round((west + east) / 2.0, 7), round((south + north) / 2.0, 7))

    def to_unit(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        x, y = _transformer("EPSG:4326", self.proj).transform(np.asarray(lon, float), np.asarray(lat, float))
        return np.asarray(x), np.asarray(y)

    def to_lonlat(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = _transformer(self.proj, "EPSG:4326").transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(lon), np.asarray(lat)

    def from_crs(self, crs: str | CRS, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Horizontal coordinates in another CRS into the unit frame."""
        key = crs.to_wkt() if isinstance(crs, CRS) else str(crs)
        tx, ty = _transformer(key, self.proj).transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(tx), np.asarray(ty)

    def extras(self) -> dict:
        """The frame record written into exports (FR-EX-6)."""
        return {
            "anchor_lon": self.anchor_lon,
            "anchor_lat": self.anchor_lat,
            "proj": self.proj,
            "vertical_datum": self.vertical_datum,
            "geoid": self.geoid,
            "units": "m",
        }


@lru_cache(maxsize=32)
def _transformer(src: str, dst: str) -> Transformer:
    src_crs = CRS.from_user_input(src)
    if src_crs.is_compound:
        src_crs = CRS(src_crs.sub_crs_list[0])
    return Transformer.from_crs(src_crs, CRS.from_user_input(dst), always_xy=True)
