"""Gate report contract between validate and export (FR-EX-1, D-006)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateResult:
    id: str  # e.g. "AC-H1", "AC-A10"
    hard: bool
    passed: bool
    summary: str = ""
    values: dict = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)  # first violations, sorted, at most 200
    proposed: bool = True  # thresholds are proposed until approved (D-006)
    skipped: bool = False  # not applicable in this run (for example AC-H8 with the waterfall step off)


@dataclass
class GateReport:
    gates: list[GateResult] = field(default_factory=list)

    @property
    def publishable(self) -> bool:
        return all(g.passed or g.skipped for g in self.gates if g.hard)

    def failed_hard(self) -> list[GateResult]:
        return [g for g in self.gates if g.hard and not g.passed and not g.skipped]

    def get(self, gate_id: str) -> GateResult:
        for g in self.gates:
            if g.id == gate_id:
                return g
        raise KeyError(gate_id)
