"""Evidence thresholds (FR-RL-1).

Values that already live in the rule library are read from it. The rest are
module-level defaults named after the rule id they are requested under; once
the integrator adds those rules, `value` reads them from the book instead.
"""

from __future__ import annotations

# requested rules (evidence lane report); placeholders until added to rules/data
DEFAULTS: dict[str, float] = {
    "evidence.surface_percentile": 10.0,  # low percentile of vendor ground per cell (FR-PN-2)
    "evidence.surface_spike": 0.5,  # reject seed cells this far above the median neighbourhood
    "evidence.surface_fallback_percentile": 5.0,  # all-points seed when there is no class 2
    "evidence.candidate_has": 0.3,  # lowest HAS of an object candidate
    "evidence.ground_has": 0.5,  # class 2 points above this HAS are candidates anyway (FR-IN-3)
    "evidence.link": 1.0,  # 3D link radius for connected components (FR-EV-2)
    "evidence.column_xy": 0.75,  # plan radius for sparse vertical supports beside the road
    "evidence.column_dz": 6.0,  # vertical reach of that link
    "evidence.noise_points": 5.0,  # fewer points than this is noise
    "evidence.absorb_radius": 2.0,  # a fragment joins the nearest larger cluster within this
    "evidence.cover_radius": 1.5,  # plan radius: another strip saw this place (FR-EV-1a)
    "evidence.persist_radius": 1.0,  # 3D radius: another strip saw this object
    "evidence.transient_cover": 0.5,  # covered share for the transient test
    "evidence.transient_share": 0.7,  # non-persistent share of covered points
    "wire.length_min": 30.0,  # FR-EV-5
    "wire.linearity_min": 0.9,
    "wire.cross_max": 0.5,
    "wire.chain_link": 5.0,  # link radius when chaining wire fragments
    "vegetation.multi_return_min": 0.5,  # FR-EV-3
    "vegetation.scatter_min": 0.15,
    "bridge.along_min": 8.0,  # FR-EV-4
    "bridge.area_min": 150.0,
    "building.area_min": 40.0,
    "building.height_min": 2.5,
    "building.roof_share_min": 0.7,
    "face.vertical_tol": 10.0,  # deg, FR-EV-6
    "face.width_min": 1.0,
    "face.height_min": 0.5,
    "face.inlier_dist": 0.1,
    "face.points_min": 8.0,
    "holdout.block": 3.0,  # D-011
    "holdout.share": 0.2,
}


def value(book, rule_id: str) -> float:
    """The rule's typical value from the book, else the lane default."""
    if book is not None:
        try:
            return float(book.value(rule_id))
        except KeyError:
            pass
    return DEFAULTS[rule_id]
