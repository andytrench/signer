"""Hand-reviewed site references for AC-H2, AC-H9 and accuracy gates (D-012).

`tests/sites/<site>/structures.yaml`:

    site: <id>
    reviewed: false
    reviewed_by: null
    structures:
      - {id, family, lonlat: [lon, lat], supports: [[lon, lat], ...], span_m, top_z, clearance_m, note}
    unknowns:
      - {id, family, lonlat: [lon, lat], note}

`tests/sites/<site>/vehicles.yaml`:

    site: <id>
    reviewed: false
    reviewed_by: null
    vehicles:
      - {id, lonlat: [lon, lat], strip: <point_source_id or null>, note}

Only `id`, `family` and `lonlat` are required per structure. Positions are
lon/lat (WGS84); `in_frame` adds unit-frame x, y (`Frame.to_unit`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from signer.model.schema import FAMILIES

STRUCTURES_FILE = "structures.yaml"
VEHICLES_FILE = "vehicles.yaml"


@dataclass
class RefStructure:
    id: str
    family: str
    lonlat: tuple[float, float]
    supports: list[tuple[float, float]] = field(default_factory=list)
    span_m: float | None = None
    top_z: float | None = None
    clearance_m: float | None = None
    note: str = ""
    unknown: bool = False  # listed under `unknowns`
    xy: tuple[float, float] | None = None
    supports_xy: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class RefVehicle:
    id: str
    lonlat: tuple[float, float]
    strip: int | None = None
    note: str = ""
    xy: tuple[float, float] | None = None


@dataclass
class SiteReferences:
    site: str = ""
    structures_reviewed: bool = False
    structures_reviewed_by: str | None = None
    structures: list[RefStructure] = field(default_factory=list)
    unknowns: list[RefStructure] = field(default_factory=list)
    vehicles_reviewed: bool = False
    vehicles_reviewed_by: str | None = None
    vehicles: list[RefVehicle] = field(default_factory=list)
    has_structures: bool = False  # structures.yaml was present
    has_vehicles: bool = False  # vehicles.yaml was present

    def all_structures(self) -> list[RefStructure]:
        return list(self.structures) + list(self.unknowns)

    def in_frame(self, frame) -> SiteReferences:
        """A copy with unit-frame xy filled for every position (Frame.to_unit)."""

        def xy(lonlat):
            x, y = frame.to_unit(lonlat[0], lonlat[1])
            return float(np.asarray(x)), float(np.asarray(y))

        def st(r: RefStructure) -> RefStructure:
            return dataclasses.replace(r, xy=xy(r.lonlat), supports_xy=[xy(s) for s in r.supports])

        return dataclasses.replace(
            self,
            structures=[st(r) for r in self.structures],
            unknowns=[st(r) for r in self.unknowns],
            vehicles=[dataclasses.replace(v, xy=xy(v.lonlat)) for v in self.vehicles],
        )


def load_references(site_dir, frame=None) -> SiteReferences | None:
    """Read structures.yaml and vehicles.yaml from a site folder; None when neither exists.
    A missing file leaves its list empty and unreviewed. With a frame, xy are filled."""
    d = Path(site_dir)
    sf, vf = d / STRUCTURES_FILE, d / VEHICLES_FILE
    if not sf.is_file() and not vf.is_file():
        return None
    refs = SiteReferences(site=d.name)
    if sf.is_file():
        data = _load(sf)
        refs.has_structures = True
        refs.site = str(data.get("site") or refs.site)
        refs.structures_reviewed = data.get("reviewed") is True
        refs.structures_reviewed_by = data.get("reviewed_by")
        refs.structures = [_structure(r, sf, False) for r in data.get("structures") or []]
        refs.unknowns = [_structure(r, sf, True) for r in data.get("unknowns") or []]
    if vf.is_file():
        data = _load(vf)
        refs.has_vehicles = True
        refs.site = str(data.get("site") or refs.site)
        refs.vehicles_reviewed = data.get("reviewed") is True
        refs.vehicles_reviewed_by = data.get("reviewed_by")
        refs.vehicles = [_vehicle(r, vf) for r in data.get("vehicles") or []]
    ids = [r.id for r in refs.all_structures()] + [v.id for v in refs.vehicles]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{d}: duplicate reference ids")
    return refs.in_frame(frame) if frame is not None else refs


def dump_references(refs: SiteReferences, site_dir) -> None:
    """Write structures.yaml and vehicles.yaml (inverse of load_references)."""
    d = Path(site_dir)
    d.mkdir(parents=True, exist_ok=True)

    def st(r: RefStructure) -> dict:
        out = {"id": r.id, "family": r.family, "lonlat": [float(r.lonlat[0]), float(r.lonlat[1])]}
        if not r.unknown:
            if r.supports:
                out["supports"] = [[float(a), float(b)] for a, b in r.supports]
            for k in ("span_m", "top_z", "clearance_m"):
                if getattr(r, k) is not None:
                    out[k] = float(getattr(r, k))
        out["note"] = r.note
        return out

    doc = {"site": refs.site, "reviewed": refs.structures_reviewed, "reviewed_by": refs.structures_reviewed_by,
           "structures": [st(r) for r in refs.structures], "unknowns": [st(r) for r in refs.unknowns]}
    (d / STRUCTURES_FILE).write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    vdoc = {"site": refs.site, "reviewed": refs.vehicles_reviewed, "reviewed_by": refs.vehicles_reviewed_by,
            "vehicles": [{"id": v.id, "lonlat": [float(v.lonlat[0]), float(v.lonlat[1])], "strip": v.strip,
                          "note": v.note} for v in refs.vehicles]}
    (d / VEHICLES_FILE).write_text(yaml.safe_dump(vdoc, sort_keys=False), encoding="utf-8")


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a mapping")
    return data


def _pair(value, path: Path, what: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{path}: {what} must be [lon, lat]")
    return float(value[0]), float(value[1])


def _opt(value) -> float | None:
    return None if value is None else float(value)


def _structure(raw: dict, path: Path, unknown: bool) -> RefStructure:
    for k in ("id", "family", "lonlat"):
        if k not in raw:
            raise ValueError(f"{path}: reference structure missing {k}")
    fam = str(raw["family"])
    if fam not in FAMILIES:
        raise ValueError(f"{path}: {raw['id']} has unknown family {fam}")
    return RefStructure(
        str(raw["id"]), fam, _pair(raw["lonlat"], path, f"{raw['id']} lonlat"),
        [_pair(s, path, f"{raw['id']} support") for s in raw.get("supports") or []],
        _opt(raw.get("span_m")), _opt(raw.get("top_z")), _opt(raw.get("clearance_m")),
        str(raw.get("note") or ""), unknown,
    )


def _vehicle(raw: dict, path: Path) -> RefVehicle:
    for k in ("id", "lonlat"):
        if k not in raw:
            raise ValueError(f"{path}: reference vehicle missing {k}")
    strip = raw.get("strip")
    return RefVehicle(str(raw["id"]), _pair(raw["lonlat"], path, f"{raw['id']} lonlat"),
                      None if strip is None else int(strip), str(raw.get("note") or ""))
