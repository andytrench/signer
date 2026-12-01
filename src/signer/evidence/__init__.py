"""Stages 2 and 3: reference surface, vehicle rejection, clustering (lane evidence).

Contract:

    run(points: PointSet, roads: list[Road], book: RuleBook, *, cell: float = 1.0) -> Evidence
"""

from __future__ import annotations

from signer.evidence.types import Cluster, Evidence, FacePatch, Label


def run(points, roads, book, *, cell: float = 1.0) -> Evidence:  # pragma: no cover - replaced by lane evidence
    raise NotImplementedError


__all__ = ["Cluster", "Evidence", "FacePatch", "Label", "run"]
