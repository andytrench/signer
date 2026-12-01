"""Optional Roader published unit, read through its file contract only (FR-IN-5, spec section 2)."""

from __future__ import annotations

import json
from pathlib import Path


def read_roader_unit(path) -> dict | None:
    """A Roader `model.json` (or a unit directory holding one); None when absent."""
    if not path:
        return None
    p = Path(path)
    if p.is_dir():
        p = p / "model.json"
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{p}: Roader model.json is not a JSON object")
    return data
