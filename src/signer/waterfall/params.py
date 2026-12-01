"""Waterfall thresholds (FR-RL-1).

Values that already live in the rule library are read from it. The rest are
module-level defaults named after the rule id they are requested under; once
the integrator adds those rules, `value` reads them from the book instead.
"""

from __future__ import annotations

CELL = "waterfall.cell"
EXPLAIN = "waterfall.explain_dist"
MIN_POINTS = "waterfall.min_points"
SPARSE_POINTS = "waterfall.sparse_points"
SMALL_CELL = "waterfall.small_cell"
ATTACH_GAP = "waterfall.attach_gap"
COLUMN_TOL = "waterfall.column_tol"
LAYER_GAP = "waterfall.layer_gap"

# requested rules (waterfall lane report); placeholders until added to rules/data
DEFAULTS: dict[str, float] = {
    EXPLAIN: 0.3,  # m, a static return this close to a template part is explained by it (FR-WF-1, AC-H8)
    MIN_POINTS: 2.0,  # count, returns a cell needs (FR-WF-2)
    SPARSE_POINTS: 4.0,  # count, expected returns per cell below which density is sparse (FR-WF-2, FR-PN-3)
    SMALL_CELL: 10.0,  # count, below this a cell takes its max and min instead of p95 and p5 (FR-WF-3)
    ATTACH_GAP: 0.5,  # m, a child top this close below its parent's part is attached (FR-WF-5, D-010)
    COLUMN_TOL: 0.1,  # m, vertical tolerance of "inside a column" (AC-H8)
    LAYER_GAP: 2.0,  # m, a vertical gap this long between a cell's returns splits it in two layers (FR-WF-3);
    # the beam that returned from below crossed it. Twice waterfall.hang_max, so no hang reaches the split.
}


def value(book, rule_id: str, **keys) -> float:
    """The rule's typical value from the book (most specific row for `keys`), else the lane default."""
    if book is not None:
        try:
            return float(book.value(rule_id, **keys))
        except KeyError:
            pass
    return DEFAULTS[rule_id]
