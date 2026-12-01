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
    "veg.k": 16.0,  # neighbours for point features (FR-EV-3)
    "veg.k_min": 8.0,  # widen past the radius to at least this many
    "veg.radius": 1.0,  # m
    "veg.smooth_radius": 2.0,  # m, scatter averaged over this
    "veg.scatter_min": 0.05,  # ratio, smoothed l3/l1 of a vegetation seed
    "veg.class_prior": 0.01,  # ratio, added for vendor classes 3 to 5 (weak prior, FR-IN-3)
    "veg.column_spread": 4.0,  # m, HAS range of the 3x3 m plan neighbourhood of a seed
    "veg.smooth_count": 16.0,  # count, candidates within the smoothing radius of a seed
    "veg.seed_cluster_min": 50.0,  # count, smaller connected seed groups are judged as clusters instead
    "veg.cluster_scatter": 0.06,  # ratio, mean smoothed scatter of a vegetation cluster
    "veg.cluster_points": 30.0,  # count, smaller clusters are not judged by mean scatter
    "veg.structured_width": 5.0,  # m, widest footprint of a linear structure
    "veg.post_width": 1.5,  # m, widest footprint of an upright linear structure (a post or pole)
    "veg.crown_scatter": 0.07,  # ratio, cluster l3/l1 of a multi-return crown
    "veg.structured_plane_rms": 0.2,  # m, plane fit residual of a planar structure
    "veg.contact_radius": 1.5,  # m
    "veg.contact_share": 0.5,  # ratio: cluster share touching seeds to be vegetation
    "veg.canopy_gap": 1.0,  # m, a seed this far above a point puts it under canopy
    "veg.under_share": 0.5,  # ratio: cluster share under canopy to be vegetation
    "veg.structured_scatter_local": 0.08,  # ratio, highest mean smoothed scatter of a structure
    "veg.canopy_area": 600.0,  # m2: an unstructured cluster this large in plan is vegetation
    "veg.structured_points": 20.0,  # count
    "veg.structured_linearity": 0.9,  # ratio
    "veg.structured_scatter": 0.05,  # ratio
    "veg.forest_radius": 5.0,  # m, half-width of the plan window around a cluster judged for canopy (FR-EV-3)
    "veg.forest_share": 0.5,  # ratio: mean share of that window's 1 m cells holding vegetation
    "veg.forest_height": 4.0,  # m HAS: an unstructured roadside cluster reaching this high in canopy is a tree
    "vehicle.underside_max": 4.0,  # m, lowest return of a single-strip vehicle seen from above (a trailer roof)
    "vehicle.width_min": 1.0,  # m, narrower road-level clusters are barriers or kerbs, not vehicles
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
