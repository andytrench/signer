"""Material slots and RF classes (FR-AS-5, FR-AS-6), from rules/data/rf_materials.toml.

`materials()` holds every slot with its analytic flat colour and its real-time
PBR (`Material.realtime`). `surface_slots` splits a real-time mesh into front
and body slots by the file's `[[surface]]` rules, and `default_slot` gives the
slot of a part for templates that do not choose one.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "rules" / "data" / "rf_materials.toml"
KEEP = "="  # a surface rule's "keep the mesh's own slot"

PROVENANCE_COLORS = {
    "measured": (0.15, 0.65, 0.25),
    "inventory": (0.2, 0.4, 0.85),
    "vector": (0.85, 0.75, 0.15),
    "rule": (0.85, 0.2, 0.2),
}


@dataclass(frozen=True)
class Pbr:
    """Real-time metallic-roughness PBR of one slot (FR-AS-5). Colours are linear."""

    base_color: tuple[float, float, float]
    metallic: float
    roughness: float
    base_color_texture: str = ""
    normal_texture: str = ""
    normal_scale: float = 1.0
    orm_texture: str = ""


@dataclass(frozen=True)
class Material:
    slot: str
    rf_class: str
    base_color: tuple[float, float, float]
    metallic: float
    roughness: float
    placeholder: bool
    realtime: Pbr | None = None


@dataclass(frozen=True)
class SurfaceRule:
    part: str
    material: str  # "*" matches any
    front: str  # slot or KEEP
    body: str


@lru_cache(maxsize=1)
def _data() -> dict:
    return tomllib.loads(DATA.read_text())


@lru_cache(maxsize=1)
def materials() -> dict[str, Material]:
    out = {}
    for m in _data()["material"]:
        rt = m.get("realtime")
        pbr = None
        if rt is not None:
            pbr = Pbr(tuple(float(c) for c in rt["base_color"]), float(rt["metallic"]), float(rt["roughness"]),
                      rt.get("base_color_texture", ""), rt.get("normal_texture", ""),
                      float(rt.get("normal_scale", 1.0)), rt.get("orm_texture", ""))
        out[m["slot"]] = Material(m["slot"], m["rf_class"], tuple(m["base_color"]), float(m["metallic"]),
                                  float(m["roughness"]), bool(m["placeholder"]), pbr)
    return out


def rf_class(slot: str) -> str:
    return materials()[slot].rf_class


@lru_cache(maxsize=1)
def surface_rules() -> tuple[SurfaceRule, ...]:
    return tuple(SurfaceRule(r["part"], r["material"], r["front"], r["body"]) for r in _data().get("surface", []))


def surface_slots(part: str, material: str) -> tuple[str, str] | None:
    """(front slot, body slot) for a real-time mesh of this part and analytic material, or None when the
    mesh keeps one slot (FR-AS-5)."""
    for r in surface_rules():
        if r.part == part and r.material in ("*", material):
            return (material if r.front == KEEP else r.front), (material if r.body == KEEP else r.body)
    return None


@lru_cache(maxsize=1)
def part_slots() -> dict[str, str]:
    return {r["part"]: r["slot"] for r in _data().get("part", [])}


def default_slot(part: str) -> str:
    """The material slot of a mesh part when its template does not choose one (FR-AS-5)."""
    return part_slots().get(part, "unknown_rigid")
