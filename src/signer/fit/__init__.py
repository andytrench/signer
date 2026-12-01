"""Stages 4 to 7: conflation, classification, template fit, rule completion (lane fit).

Contract:

    run(points, evidence, roads, hints, book, unit) -> tuple[list[Structure], list[Hint]]
        One Structure per static cluster group. OH-TRUSS and OH-TUBE are fitted
        from their templates; every other family and UNK-OH / UNK-RS come back
        with placement, family, confidence and cluster_ids but no template parts,
        for the waterfall step. Hints come back with structure_id or a reason.
"""

from __future__ import annotations


def run(points, evidence, roads, hints, book, unit):  # pragma: no cover - replaced by lane fit
    raise NotImplementedError
