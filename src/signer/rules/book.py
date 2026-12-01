"""Design-convention rule library (FR-RL-1 to FR-RL-3, D-007).

Rules live in `data/*.toml` as `[[rule]]` tables, keyed by family, era and
jurisdiction (`*` matches anything). A query takes the most specific matching
row: an exact family beats `*`, then jurisdiction, then era. Measured values
outside a rule's range are kept and flagged by the caller, never clamped.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from signer.model.provenance import Provenance, Source

DATA = Path(__file__).parent / "data"
ERAS = ("*", "pre1980", "1980_2004", "2005_plus")
REQUIRED = {"id", "typical", "low", "high", "unit", "origin", "placeholder"}
OPTIONAL = {"family", "era", "jurisdiction", "confidence", "note"}
UNITS = {"m", "m2", "ratio", "pct", "deg", "count"}


@dataclass(frozen=True)
class Rule:
    id: str
    typical: float
    low: float
    high: float
    unit: str
    origin: str
    placeholder: bool
    family: str = "*"
    era: str = "*"
    jurisdiction: str = "*"
    confidence: float = 0.3
    note: str = ""


def era_of(year: int | None) -> str:
    if year is None:
        return "*"
    if year < 1980:
        return "pre1980"
    if year < 2005:
        return "1980_2004"
    return "2005_plus"


class RuleBook:
    def __init__(self, rules: list[Rule]):
        self._rules: dict[str, list[Rule]] = {}
        seen = set()
        for r in rules:
            key = (r.id, r.family, r.era, r.jurisdiction)
            if key in seen:
                raise ValueError(f"duplicate rule {key}")
            seen.add(key)
            self._rules.setdefault(r.id, []).append(r)
        for rid, rows in self._rules.items():
            if not any(r.family == r.era == r.jurisdiction == "*" for r in rows):
                raise ValueError(f"rule {rid} has no all-* row")

    @classmethod
    def load(cls, path: Path | None = None) -> RuleBook:
        path = Path(path) if path else DATA
        files = sorted(path.glob("*.toml")) if path.is_dir() else [path]
        rows: list[Rule] = []
        for f in files:
            data = tomllib.loads(f.read_text())
            for raw in data.get("rule", []):
                rows.append(_parse(raw, f.name))
        return cls(rows)

    def ids(self) -> list[str]:
        return sorted(self._rules)

    def rules(self) -> list[Rule]:
        return [r for rid in self.ids() for r in self._rules[rid]]

    def get(self, rule_id: str, family: str = "*", era: str = "*", jurisdiction: str = "*") -> Rule:
        rows = self._rules.get(rule_id)
        if rows is None:
            raise KeyError(rule_id)
        best, best_key = None, None
        for r in rows:
            if r.family not in ("*", family) or r.era not in ("*", era) or r.jurisdiction not in ("*", jurisdiction):
                continue
            key = (r.family != "*", r.jurisdiction != "*", r.era != "*")
            if best_key is None or key > best_key:
                best, best_key = r, key
        if best is None:
            raise KeyError(f"{rule_id} for {family}/{era}/{jurisdiction}")
        return best

    def value(self, rule_id: str, **keys) -> float:
        return self.get(rule_id, **keys).typical

    def evaluate(self, rule_id: str, value: float, **keys) -> tuple[bool, Rule]:
        r = self.get(rule_id, **keys)
        return r.low <= value <= r.high, r

    def penalty(self, rule_id: str, value: float, **keys) -> float:
        r = self.get(rule_id, **keys)
        if r.low <= value <= r.high:
            return 0.0
        scale = (r.high - r.low) or max(abs(r.typical), 1.0)
        d = (r.low - value) if value < r.low else (value - r.high)
        return (d / scale) ** 2

    def fill(self, rule_id: str, **keys) -> tuple[float, Provenance]:
        r = self.get(rule_id, **keys)
        flags = ["FR-RL-2:placeholder"] if r.placeholder else []
        return r.typical, Provenance(Source.RULE, r.confidence, rule_ids=[r.id], flags=flags)


def _parse(raw: dict, fname: str) -> Rule:
    keys = set(raw)
    if missing := REQUIRED - keys:
        raise ValueError(f"{fname}: rule {raw.get('id')} missing {sorted(missing)}")
    if extra := keys - REQUIRED - OPTIONAL:
        raise ValueError(f"{fname}: rule {raw['id']} has unknown fields {sorted(extra)}")
    for k in ("typical", "low", "high"):
        if isinstance(raw[k], bool) or not isinstance(raw[k], (int, float)) or not math.isfinite(raw[k]):
            raise ValueError(f"{fname}: rule {raw['id']} {k} is not a finite number")
    if not raw["low"] <= raw["typical"] <= raw["high"]:
        raise ValueError(f"{fname}: rule {raw['id']} typical outside [low, high]")
    if raw["unit"] not in UNITS:
        raise ValueError(f"{fname}: rule {raw['id']} unknown unit {raw['unit']}")
    era = raw.get("era", "*")
    if era not in ERAS:
        raise ValueError(f"{fname}: rule {raw['id']} unknown era {era}")
    if bool(raw["placeholder"]) != str(raw["origin"]).startswith("placeholder:"):
        raise ValueError(f"{fname}: rule {raw['id']} origin disagrees with placeholder")
    conf = raw.get("confidence", 0.3 if raw["placeholder"] else 0.5)
    return Rule(
        raw["id"], float(raw["typical"]), float(raw["low"]), float(raw["high"]), raw["unit"], raw["origin"],
        bool(raw["placeholder"]), raw.get("family", "*"), era, raw.get("jurisdiction", "*"), float(conf),
        raw.get("note", ""),
    )


@lru_cache(maxsize=1)
def default_book() -> RuleBook:
    return RuleBook.load()
