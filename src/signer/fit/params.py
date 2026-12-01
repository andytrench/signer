"""Thresholds for stages 4 to 7 (FR-RL-1).

Values that already live in the rule library are read from it. The rest are
module-level defaults named after the rule id they are requested under; once
the integrator adds those rules, `value` reads them from the book instead.
"""

from __future__ import annotations

# requested rules (fit lane report); placeholders until added to rules/data
DEFAULTS: dict[str, float] = {
    "conflate.link_plan": 3.0,  # m, clusters this close in plan join one candidate (FR-CF-1)
    "conflate.axis_lateral": 1.5,  # m, a cluster within this of an overhead cluster's crossing axis joins it
    "conflate.axis_reach": 8.0,  # m, how far beyond the overhead cluster's end the axis reaches
    "conflate.axis_length": 6.0,  # m, overhead clusters at least this long define a crossing axis
    "conflate.split_gap": 6.0,  # m, a gap this long along the road splits a candidate in two
    "conflate.hint_support": 20.0,  # m, a hint this close supports a family (FR-CF-1)
    "conflate.hint_match": 15.0,  # m, a hint this close is matched to a structure
    "conflate.hint_cover": 5.0,  # m, lidar returns this close mean the hint location was observed (FR-CF-2)
    "classify.span_share": 60.0,  # pct of the envelope width a sign bridge spans (FR-CL-1)
    "classify.rule_support_share": 90.0,  # pct: a span this complete with one seen support gets the other by rule
    "classify.box_depth_min": 1.0,  # m, a truss cross-section is at least this deep
    "classify.tube_max": 1.0,  # m, a monotube cross-section is at most this wide
    "classify.review_confidence": 0.6,  # below this the structure goes to review (FR-CL-2)
    "fit.lower_level_share": 60.0,  # pct of the best lower level's span coverage a lower-chord level needs (D-018)
    "fit.min_points": 20.0,  # kept points needed to fit a template
    "fit.heading_search": 3.0,  # deg, half-width of the heading refinement (FR-FT-2)
    "fit.top_coverage": 50.0,  # pct of the span length a member level must cover to be the span top
    "fit.top_band": 0.45,  # m, below the top: top-chord or tube-top returns
    "fit.panel_gap": 2.5,  # m, a gap this long between panel top returns separates two panels
    "fit.panel_min_width": 1.0,  # m, narrower panel evidence is left to waterfall
    "fit.panel_reach": 0.5,  # m, panel top returns lie within this outside the span face
    "fit.catwalk_min_length": 3.0,  # m
    "fit.catwalk_min_width": 0.3,  # m
    "fit.near": 0.3,  # m, a return within this of a part is explained by it (FR-WF-1)
    "complete.free_space_margin": 0.05,  # m, clearance kept from a return inside a rule-filled part (FR-OC-2)
    "complete.catwalk_gap": 1.0,  # m, a rule panel bottom this close above a catwalk extends down to it
}


def value(book, rule_id: str, **keys) -> float:
    """The rule's typical value from the book, else the lane default."""
    if book is not None:
        try:
            return float(book.value(rule_id, **keys))
        except KeyError:
            pass
    return DEFAULTS[rule_id]
