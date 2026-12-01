"""Cluster features and labels (FR-EV-1, FR-EV-1a, FR-EV-1b, FR-EV-3 to FR-EV-5).

Labels are decided in a fixed order: noise, vehicle or transient, below band,
wire, vegetation, bridge, building, and otherwise static (AC-H8).
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from signer.evidence import params
from signer.evidence.clusters import (
    hull_area,
    is_wire,
    min_rect,
    plane_rms,
    roof_share,
    shape_features,
    top_plane,
)
from signer.evidence.persistence import transient
from signer.evidence.types import Cluster, Label
from signer.model.schema import Road
from signer.model.serialize import stable_id

TOP_PLANE_NZ = 0.95  # a horizontal top: plane normal within ~18 deg of vertical (FR-EV-4)
TOP_PLANE_RMS = 0.3  # m
UPRIGHT = 0.7  # |z| of the main axis above which a linear cluster counts as upright


def road_heading(roads: list[Road], x: float, y: float) -> float | None:
    """Heading of the nearest road centreline at (x, y), radians CCW from east."""
    best = None
    p = shapely.Point(x, y)
    for r in roads:
        if len(r.coords) < 2:
            continue
        line = shapely.LineString(r.coords)
        d = line.distance(p)
        if best is None or d < best[0]:
            s = line.project(p)
            a = line.interpolate(max(s - 0.5, 0.0))
            b = line.interpolate(min(s + 0.5, line.length))
            best = (d, math.atan2(b.y - a.y, b.x - a.x))
    return None if best is None else best[1]


def _along_extent(xy: np.ndarray, heading: float | None) -> float:
    if heading is None or len(xy) == 0:
        return 0.0
    return float(np.ptp(xy @ np.array([math.cos(heading), math.sin(heading)])))


def make_cluster(index: np.ndarray, xyz: np.ndarray, has: np.ndarray, env: np.ndarray, multi: np.ndarray,
                 covered: np.ndarray, persistent: np.ndarray, roads: list[Road], book,
                 wire_chained: bool = False, veg: dict[str, np.ndarray] | None = None,
                 seeds: bool = False) -> Cluster:
    """One cluster with its features and label. Arrays are the cluster's own rows.

    `veg` holds per-row vegetation evidence (FR-EV-3): `contact` (a seed within
    reach), `under` (a seed canopy above) and `scatter` (smoothed neighbourhood
    scatter). `seeds` says the cluster is made of vegetation seeds and is
    vegetation unless noise."""
    veg = veg or {}

    def share(key: str, default: float) -> float:
        a = veg.get(key)
        return float(a.mean()) if a is not None and len(a) else default

    n = len(index)
    c = xyz.mean(0)
    lo, hi = xyz.min(0), xyz.max(0)
    width, length, rect_heading = min_rect(xyz[:, :2])
    heading = road_heading(roads, float(c[0]), float(c[1]))
    is_t, cov_share, gone = transient(covered, persistent, book)
    f: dict[str, float] = {"points": float(n)}
    f.update(shape_features(xyz))
    wire_ok, lf = is_wire(xyz, book)
    f.update(lf)
    f.update({
        "multi_return": float(multi.mean()) if n else 0.0,
        "footprint_width": width,
        "footprint_length": length,
        "footprint_heading": rect_heading,
        "footprint_area": width * length,
        "hull_area": hull_area(xyz[:, :2]),
        "along_road": _along_extent(xyz[:, :2], heading),
        "covered_share": cov_share,
        "nonpersistent_share": gone,
        "transient": float(is_t),
        "height": float(hi[2] - lo[2]),
        "veg_seed": 1.0 if seeds else 0.0,
        "veg_contact": share("contact", 1.0 if seeds else 0.0),
        "veg_under": share("under", 0.0),
        "scatter_local": share("scatter", 0.0),
        "has_p95": float(np.percentile(has, 95)) if n else 0.0,
        "plane_rms": plane_rms(xyz),
    })
    f["structured"] = float(structured(f, book))
    v = f["multi_return"] * min(1.0, f["scatter"] / params.value(book, "vegetation.scatter_min"))
    v = max(v, max(f["veg_contact"], f["veg_under"], f["veg_seed"]) * (1.0 - f["structured"]))
    manmade = float(np.clip((1.0 - v) * (0.5 + 0.5 * max(f["linearity"], f["planarity"])), 0.0, 1.0))
    env_share = float(env.mean()) if n else 0.0
    cl = Cluster(
        id=stable_id("cl", [round(float(v), 2) for v in c], n),
        index=np.asarray(index, dtype=np.int64),
        label=Label.STATIC,
        band="overhead" if env_share >= 0.5 else "roadside",
        centroid=(float(c[0]), float(c[1]), float(c[2])),
        bbox=(float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])),
        has_min=float(has.min()),
        has_max=float(has.max()),
        envelope_share=env_share,
        manmade=manmade,
        features=f,
    )
    cl.label = label_cluster(cl, xyz, wire_ok or wire_chained, book)
    return cl


def structured(f: dict[str, float], book) -> bool:
    """Thin and linear, or on one plane, and not scattered: steel, panels, posts (FR-EV-3)."""
    # an upright line must be post-thin in plan: a narrow conifer is upright and linear too
    width = params.value(book, "veg.post_width" if f["upright"] >= UPRIGHT else "veg.structured_width")
    linear = f["linearity"] >= params.value(book, "veg.structured_linearity") and f["footprint_width"] <= width
    planar = f["plane_rms"] <= params.value(book, "veg.structured_plane_rms")
    return (f["points"] >= params.value(book, "veg.structured_points") and (linear or planar)
            and f["scatter"] <= params.value(book, "veg.structured_scatter")
            and f["scatter_local"] <= params.value(book, "veg.structured_scatter_local"))


def label_cluster(cl: Cluster, xyz: np.ndarray, wire_ok: bool, book) -> Label:
    f = cl.features
    n = len(cl.index)
    if n < params.value(book, "evidence.noise_points") or cl.has_min > book.value("band.roadside_high"):
        return Label.NOISE
    if f["veg_seed"]:
        return Label.VEGETATION
    # FR-EV-1, FR-EV-1a: vehicles touch the road, are vehicle-sized and lie on the road
    single = f["covered_share"] < params.value(book, "evidence.transient_cover")
    is_t = bool(f["transient"])
    if is_t or single:
        # one strip sees a roof but not the road under it: a low underside counts as touching, and
        # nothing static hangs below vehicle height over the lanes (clearance)
        touch = params.value(book, "vehicle.underside_max") if single else book.value("vehicle.touch")
        sized = (
            cl.has_min <= touch
            and cl.has_max <= book.value("vehicle.height_max")
            and params.value(book, "vehicle.width_min") <= f["footprint_width"] <= book.value("vehicle.width_max")
            and f["footprint_length"] <= book.value("vehicle.length_max")
            and cl.envelope_share >= 0.5
        )
        if sized:
            return Label.VEHICLE
        if is_t:
            return Label.TRANSIENT
    # robust top: a few stray returns above a hedge do not lift it into the band
    if cl.has_max < book.value("band.roadside_low") or f["has_p95"] < book.value("band.roadside_low"):
        return Label.BELOW_BAND
    if wire_ok:
        return Label.WIRE
    if (f["multi_return"] >= params.value(book, "vegetation.multi_return_min")
            and f["scatter"] >= params.value(book, "vegetation.scatter_min")):
        return Label.VEGETATION
    if cl.envelope_share >= 0.5 and f["along_road"] > params.value(book, "bridge.along_min") \
            and f["hull_area"] > params.value(book, "bridge.area_min"):
        nz, rms = top_plane(xyz)
        if nz >= TOP_PLANE_NZ and rms <= TOP_PLANE_RMS:
            return Label.BRIDGE
    if (cl.envelope_share < 0.5 and f["hull_area"] > params.value(book, "building.area_min")
            and cl.has_max >= params.value(book, "building.height_min")
            and roof_share(xyz) >= params.value(book, "building.roof_share_min")):
        return Label.BUILDING
    if not f["structured"] and (
            f["veg_contact"] >= params.value(book, "veg.contact_share")
            or f["veg_under"] >= params.value(book, "veg.under_share")
            or (n >= params.value(book, "veg.cluster_points") and (
                f["scatter_local"] >= params.value(book, "veg.cluster_scatter")
                or (f["scatter"] >= params.value(book, "veg.crown_scatter")
                    and f["multi_return"] >= params.value(book, "vegetation.multi_return_min"))))
            or f["hull_area"] > params.value(book, "veg.canopy_area")):
        return Label.VEGETATION
    # leaf-off stems and bare crowns: tall, not structured, standing inside a stand of canopy
    if (not f["structured"] and cl.envelope_share < 0.5 and cl.has_max >= params.value(book, "veg.forest_height")
            and f.get("veg_canopy", 0.0) >= params.value(book, "veg.forest_share")):
        return Label.VEGETATION
    return Label.STATIC
