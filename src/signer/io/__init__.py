"""Stage 1 and 2 inputs: points, vectors, unit configs (lane io).

Contract (implemented by lane io):

    read_points(path, frame, aoi_lonlat=None) -> tuple[PointSet, str]
        LAS/LAZ into the unit frame; returns the points and the source CRS string.
        Drops noise (classes 7, 18) and withheld points; heights converted to metres.
    read_osm(osm: dict, frame, book) -> tuple[list[Road], list[Hint]]
        Overpass JSON into roads (highway ways) and hints (sign tags, FR-CF-1).
    load_unit(config_path, root=None) -> UnitInputs
        A unit TOML (configs/units/*.toml) with its inputs read and sha256-checked.
    read_roader_unit(path) -> dict | None
        Optional Roader published model.json (file contract only).
"""

from __future__ import annotations


def read_points(path, frame, aoi_lonlat=None):  # pragma: no cover - replaced by lane io
    raise NotImplementedError


def read_osm(osm, frame, book):  # pragma: no cover
    raise NotImplementedError


def load_unit(config_path, root=None):  # pragma: no cover
    raise NotImplementedError


def read_roader_unit(path):  # pragma: no cover
    raise NotImplementedError
