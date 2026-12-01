"""Model-level solid checks: FR-SV-7 (no interior overlap between solids) and
FR-SV-8 (structures stay inside the unit AOI)."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon

from signer.model import parts as P
from signer.model.schema import SignerModel
from signer.validate.geometry import Part, box_pairs, model_parts

OVERLAP_TOL = 1e-6  # m: penetration deeper than this is an interior overlap (D-009 allows touching)


def overlap_violations(parts: list[Part], tol: float = OVERLAP_TOL) -> list[str]:
    """FR-SV-7 in the analytic profile: interiors of different solids never overlap,
    across all structures, template prisms and waterfall columns alike."""
    out = []
    for i, j in box_pairs(parts, pad=-tol):
        d = P.overlap_depth(parts[i].prism, parts[j].prism)
        if d > tol:
            a, b = sorted((parts[i].id, parts[j].id))
            out.append(f"FR-SV-7:overlap:{a}|{b}:{d:.4f}")
    return sorted(out)


def model_overlaps(model: SignerModel) -> list[str]:
    return overlap_violations(model_parts(model))


def aoi_polygon(model: SignerModel, densify: int = 32) -> Polygon:
    """The unit AOI (lon/lat box) as a polygon in the unit frame, edges densified."""
    return aoi_polygon_of(model.unit.aoi_lonlat, model.frame, densify)


def aoi_polygon_of(aoi_lonlat, frame, densify: int = 32) -> Polygon:
    w, s, e, n = aoi_lonlat
    t = np.linspace(0.0, 1.0, densify, endpoint=False)
    lon = np.concatenate([w + (e - w) * t, np.full_like(t, e), e - (e - w) * t, np.full_like(t, w)])
    lat = np.concatenate([np.full_like(t, s), s + (n - s) * t, np.full_like(t, n), n - (n - s) * t])
    x, y = frame.to_unit(lon, lat)
    return Polygon(np.column_stack([x, y]))


def aoi_violations(model: SignerModel, meshes) -> list[str]:
    """FR-SV-8: every mesh vertex of a structure lies inside the unit AOI (structures are atomic)."""
    if not model.unit.aoi_lonlat or len(model.unit.aoi_lonlat) != 4:
        return ["FR-SV-8:no_aoi"]
    poly = aoi_polygon(model)
    by_structure: dict[str, list] = {}
    for m in meshes:
        by_structure.setdefault(m.structure_id, []).append(m)
    out = []
    for sid in sorted(by_structure):
        v = np.vstack([np.asarray(m.vertices, float).reshape(-1, 3) for m in by_structure[sid]])
        inside = shapely.contains_xy(poly, v[:, 0], v[:, 1]) | shapely.intersects_xy(poly.boundary, v[:, 0], v[:, 1])
        if not inside.all():
            out.append(f"FR-SV-8:outside_aoi:{sid}:{int((~inside).sum())}")
    return out
