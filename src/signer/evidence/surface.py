"""Reference surface, travel envelope and clearance floor (FR-PN-2, FR-SG-9, S7)."""

from __future__ import annotations

import math

import numpy as np
import shapely
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.spatial import QhullError

from signer.evidence import params
from signer.model.points import PointSet
from signer.model.schema import Context, Grid, Road

PAD = 2.0  # grid margin beyond the point bbox, m
GROUND_CLASS = 2
SPIKE_WINDOW = 5  # cells, median neighbourhood for spike rejection
OPENING_WINDOWS = (3, 5, 9, 17)  # cells, progressive opening when there is no class 2
OPENING_SLOPE = 0.15  # allowed rise per metre of window half-width during the opening


def grid_frame(points: PointSet, cell: float) -> tuple[float, float, int, int]:
    x0 = math.floor((float(points.x.min()) - PAD) / cell) * cell
    y0 = math.floor((float(points.y.min()) - PAD) / cell) * cell
    nx = math.ceil((float(points.x.max()) + PAD - x0) / cell)
    ny = math.ceil((float(points.y.max()) + PAD - y0) / cell)
    return x0, y0, nx, ny


def cell_percentile(i: np.ndarray, j: np.ndarray, z: np.ndarray, nx: int, ny: int, q: float) -> np.ndarray:
    """Per-cell q-th percentile (nearest rank) of z; NaN where a cell is empty."""
    out = np.full(nx * ny, np.nan)
    if len(z) == 0:
        return out.reshape(ny, nx)
    flat = j * nx + i
    order = np.lexsort((z, flat))
    f = flat[order]
    starts = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    counts = np.diff(np.r_[starts, len(f)])
    pick = starts + np.floor(q / 100.0 * (counts - 1)).astype(int)
    out[f[starts]] = z[order][pick]
    return out.reshape(ny, nx)


def _nearest_fill(a: np.ndarray) -> np.ndarray:
    bad = ~np.isfinite(a)
    if not bad.any() or bad.all():
        return a.copy()
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def fill_holes(a: np.ndarray) -> np.ndarray:
    """Linear interpolation over empty cells, then nearest beyond the data hull."""
    ok = np.isfinite(a)
    if ok.all() or not ok.any():
        return a.copy()
    jj, ii = np.nonzero(ok)
    hj, hi = np.nonzero(~ok)
    out = a.copy()
    if ok.sum() >= 3 and np.ptp(ii) > 0 and np.ptp(jj) > 0:
        try:
            out[hj, hi] = griddata((ii, jj), a[jj, ii], (hi, hj), method="linear")
        except QhullError:  # collinear seeds: nearest only
            out[hj, hi] = np.nan
    return _nearest_fill(out)


def _reject_spikes(a: np.ndarray, limit: float) -> np.ndarray:
    filled = _nearest_fill(a)
    med = ndimage.median_filter(filled, size=SPIKE_WINDOW, mode="nearest")
    out = a.copy()
    out[np.isfinite(a) & (a - med > limit)] = np.nan
    return out


def _opening_filter(a: np.ndarray, cell: float, limit: float) -> np.ndarray:
    out = a.copy()
    for w in OPENING_WINDOWS:
        filled = _nearest_fill(out)
        opened = ndimage.grey_opening(filled, size=(w, w), mode="nearest")
        tol = limit + OPENING_SLOPE * (w // 2) * cell
        out[np.isfinite(out) & (filled - opened > tol)] = np.nan
    return out


def reference_surface(points: PointSet, cell: float, book=None) -> tuple[Grid, list[str]]:
    """FR-PN-2: road surface or bare earth under every point, as a filled grid."""
    flags: list[str] = []
    x0, y0, nx, ny = grid_frame(points, cell)
    i = np.floor((points.x - x0) / cell).astype(int)
    j = np.floor((points.y - y0) / cell).astype(int)
    limit = params.value(book, "evidence.surface_spike")
    g = points.classification == GROUND_CLASS
    if g.any():
        seed = cell_percentile(i[g], j[g], points.z[g], nx, ny, params.value(book, "evidence.surface_percentile"))
        seed = _reject_spikes(seed, limit)
    else:
        flags.append("FR-PN-2:no_ground_class")
        seed = cell_percentile(i, j, points.z, nx, ny, params.value(book, "evidence.surface_fallback_percentile"))
        seed = _opening_filter(seed, cell, limit)
    surf = fill_holes(seed)
    return Grid.from_array(x0, y0, cell, surf), flags


def cell_centres(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    xs = grid.x0 + (np.arange(grid.nx) + 0.5) * grid.cell
    ys = grid.y0 + (np.arange(grid.ny) + 0.5) * grid.cell
    return np.meshgrid(xs, ys)


def envelope_polygon(roads: list[Road], margin: float):
    """Plan area within width/2 + margin of any road centreline (travel envelope)."""
    polys = [shapely.LineString(r.coords).buffer(r.width / 2 + margin) for r in roads if len(r.coords) >= 2]
    if not polys:
        return None
    return shapely.union_all(polys)


def in_envelope(poly, x, y) -> np.ndarray:
    if poly is None:
        return np.zeros(np.shape(x), dtype=bool)
    return shapely.contains_xy(poly, np.asarray(x, float), np.asarray(y, float))


def build_context(surface: Grid, roads: list[Road], book) -> tuple[Context, object]:
    """S7: surface, envelope (cell centre in the travel envelope) and floor (FR-SG-9)."""
    margin = book.value("waterfall.envelope_margin")
    poly = envelope_polygon(roads, margin)
    cx, cy = cell_centres(surface)
    env = in_envelope(poly, cx, cy)
    s = surface.array()
    floor_env = book.value("waterfall.floor")
    floor_rs = book.value("waterfall.floor_roadside")
    floor = np.where(env, s + floor_env, s + floor_rs)
    rule_ids = ["waterfall.envelope_margin", "waterfall.floor_roadside"]
    if env.any():
        rule_ids.insert(1, "waterfall.floor")
    envelope = Grid.from_array(surface.x0, surface.y0, surface.cell, env.astype(float))
    ctx = Context(surface, envelope, Grid.from_array(surface.x0, surface.y0, surface.cell, floor), sorted(rule_ids))
    return ctx, poly
