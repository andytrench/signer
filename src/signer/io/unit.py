"""Unit configs: one TOML per site with its inputs read and sha256-checked (FR-IN-2, FR-IN-7, FR-PL-3).

    [unit]
    site_id = "ma_example"
    aoi_lonlat = [W, S, E, N]
    tile_lonlat = [W, S, E, N] # optional: the owned tile of an overlapping grid unit (FR-PL-2)
    synthetic = false          # true: inputs come from signer.model.synthetic.make_scene()
    [lidar]
    path = "data/fixtures/ma_example/lidar.laz"
    name = "MA_CentralEastern_1_2021"
    year = 2021
    quality_level = "QL1"
    sha256 = ""                # verified when non-empty
    [vectors.osm]
    path = "data/fixtures/ma_example/osm.json"
    sha256 = ""
    [roader]
    enabled = false
    model = ""                 # path to a Roader model.json or unit directory

Paths are relative to `root`, by default the repository root (the nearest
parent of the config holding pyproject.toml).
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from signer.io.points import read_points
from signer.io.roader import read_roader_unit
from signer.io.vectors import load_osm, read_osm
from signer.model.frame import Frame
from signer.model.points import PointSet
from signer.model.schema import Hint, Road, UnitRecord
from signer.rules.book import default_book


@dataclass
class UnitInputs:
    record: UnitRecord
    frame: Frame
    points: PointSet
    roads: list[Road]
    hints: list[Hint]
    osm: dict
    roader: dict | None
    site_dir: Path
    config: dict


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_root(start) -> Path:
    """The nearest directory at or above `start` holding pyproject.toml."""
    p = Path(start).resolve()
    for d in [p, *p.parents]:
        if (d / "pyproject.toml").is_file():
            return d
    raise FileNotFoundError(f"no pyproject.toml above {start}; pass root explicitly")


def _checked(root: Path, section: dict, name: str) -> tuple[Path, str]:
    if not section.get("path"):
        raise ValueError(f"unit config: [{name}] path is required")
    path = root / section["path"]
    if not path.is_file():
        raise FileNotFoundError(f"{name} input {path} not found (run scripts/fetch_fixtures.py)")
    digest = sha256_file(path)
    pin = str(section.get("sha256", "")).strip().lower()
    if pin and pin != digest:
        raise ValueError(f"{name} sha256 mismatch for {section['path']}: pinned {pin}, file {digest}")
    return path, digest


def load_unit(config_path, root=None) -> UnitInputs:
    config_path = Path(config_path)
    config = tomllib.loads(config_path.read_text())
    root = Path(root) if root is not None else find_root(config_path.parent)
    unit = config.get("unit", {})
    site_id = unit.get("site_id")
    if not site_id:
        raise ValueError(f"{config_path}: [unit] site_id is required")
    lidar = config.get("lidar", {})
    osm_cfg = config.get("vectors", {}).get("osm", {})
    roader_cfg = config.get("roader", {})
    inputs: dict[str, str] = {}

    if unit.get("synthetic", False):
        from signer.model.synthetic import make_scene

        scene = make_scene()
        frame, aoi, points, osm = scene.frame, list(scene.aoi_lonlat), scene.points, scene.osm
        crs = "unit"
    else:
        aoi = [float(v) for v in unit.get("aoi_lonlat", [])]
        if len(aoi) != 4:
            raise ValueError(f"{config_path}: [unit] aoi_lonlat must be [W, S, E, N]")
        frame = Frame.from_aoi(aoi)
        lidar_path, inputs["lidar"] = _checked(root, lidar, "lidar")
        osm_path, inputs["osm"] = _checked(root, osm_cfg, "vectors.osm")
        points, crs = read_points(lidar_path, frame, aoi)
        osm = load_osm(osm_path)

    tile = [float(v) for v in unit["tile_lonlat"]] if unit.get("tile_lonlat") else None
    if tile is not None and len(tile) != 4:
        raise ValueError(f"{config_path}: [unit] tile_lonlat must be [W, S, E, N]")
    roads, hints = read_osm(osm, frame, default_book())
    roader = None
    if roader_cfg.get("enabled", False):
        roader = read_roader_unit(root / roader_cfg["model"]) if roader_cfg.get("model") else None

    record = UnitRecord(
        site_id=site_id,
        aoi_lonlat=aoi,
        lidar_name=str(lidar.get("name", "synthetic" if unit.get("synthetic") else "")),
        lidar_year=lidar.get("year"),
        quality_level=str(lidar.get("quality_level", "")),
        lidar_crs=crs,
        point_count=len(points),
        density_overhead=None,
        inputs=dict(sorted(inputs.items())),
        tile_lonlat=tile,
    )
    return UnitInputs(record, frame, points, roads, hints, osm, roader, root / "tests" / "sites" / site_id, config)
