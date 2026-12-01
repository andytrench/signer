"""Provenance carried by every model element (S8, AC-H6, D-008)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Source(str, Enum):
    MEASURED = "measured"
    INVENTORY = "inventory"
    VECTOR = "vector"
    RULE = "rule"


@dataclass
class Provenance:
    source: Source
    confidence: float = 0.5
    point_count: int = 0
    residual_rms: float | None = None
    residual_p95: float | None = None
    rule_ids: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.source = Source(self.source)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence {self.confidence} outside [0, 1]")


def measured(points: int, confidence: float = 0.8, rms: float | None = None, p95: float | None = None) -> Provenance:
    return Provenance(Source.MEASURED, confidence, points, rms, p95)


def rule(rule_id: str, confidence: float = 0.3, placeholder: bool = True) -> Provenance:
    flags = ["FR-RL-2:placeholder"] if placeholder else []
    return Provenance(Source.RULE, confidence, rule_ids=[rule_id], flags=flags)
