"""Material slots and RF classes (FR-AS-5, FR-AS-6), from rules/data/rf_materials.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "rules" / "data" / "rf_materials.toml"

PROVENANCE_COLORS = {
    "measured": (0.15, 0.65, 0.25),
    "inventory": (0.2, 0.4, 0.85),
    "vector": (0.85, 0.75, 0.15),
    "rule": (0.85, 0.2, 0.2),
}


@dataclass(frozen=True)
class Material:
    slot: str
    rf_class: str
    base_color: tuple[float, float, float]
    metallic: float
    roughness: float
    placeholder: bool


@lru_cache(maxsize=1)
def materials() -> dict[str, Material]:
    data = tomllib.loads(DATA.read_text())
    out = {}
    for m in data["material"]:
        out[m["slot"]] = Material(m["slot"], m["rf_class"], tuple(m["base_color"]), float(m["metallic"]),
                                  float(m["roughness"]), bool(m["placeholder"]))
    return out


def rf_class(slot: str) -> str:
    return materials()[slot].rf_class
