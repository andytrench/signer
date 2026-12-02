"""Clearance floor and the height-based diminishing hang (FR-SG-8, FR-SG-9).

Heights are quantized to 0.05 m (FR-WF-3), rounding half away from zero. A
bottom held at the floor is rounded up so it never drops below the floor, and
a bottom held by the minimum thickness is rounded down so the column keeps at
least that thickness. The minimum thickness never takes a bottom below the
floor, or below a measured bottom that is under it (AC-H3): the top is raised
instead.
"""

from __future__ import annotations

import math

import numpy as np

from signer.model.schema import Context, Grid
from signer.rules.book import RuleBook, default_book

PER_M = 20  # quantization steps per metre: 0.05 m
EPS = 1e-9

HANG_MAX = "waterfall.hang_max"  # E
HANG_FADE = "waterfall.hang_fade"  # D
MIN_THICKNESS = "waterfall.min_thickness"  # t

BELOW_FLOOR = "FR-SG-8:below_floor"
THIN = "FR-SG-8:thin"
THIN_AT_FLOOR = "FR-SG-8:thin_at_floor"
RAISED = "FR-SG-8:raised"


def quantize(x):
    """Nearest 0.05 m, halves away from zero."""
    x = np.asarray(x, float)
    n = np.floor(np.abs(x) * PER_M + 0.5 + EPS)
    return np.where(n == 0, 0.0, np.sign(x) * n / PER_M)


def quantize_up(x):
    return np.ceil(np.asarray(x, float) * PER_M - EPS) / PER_M + 0.0


def quantize_down(x):
    return np.floor(np.asarray(x, float) * PER_M + EPS) / PER_M + 0.0


def hang(bottom_measured, top, floor, book: RuleBook | None = None, **keys):
    """FR-SG-8 for one cell or arrays of cells: (extension, bottom, top, flags).

        extension = E * clamp((B - F) / D, 0, 1)
        bottom    = max(F, B - extension)
        bottom    = min(bottom, top - t)

    B below F keeps B, with no extension (`FR-SG-8:below_floor`). The minimum
    thickness lowers the bottom no further than F (or B when B is below F); a
    column still thinner than t gets its top raised to bottom + t
    (`FR-SG-8:raised`), so only measured returns lie below the floor (AC-H3).
    `FR-SG-8:thin` marks a bottom lowered by the minimum thickness, and
    `FR-SG-8:thin_at_floor` a cell whose `top - t` is below F. `keys` select the
    rule row (family, era, jurisdiction). Scalars give floats and a list of
    flags; arrays give arrays and one list of flags per element in C order.
    """
    book = book or default_book()
    E, D, t = (book.value(r, **keys) for r in (HANG_MAX, HANG_FADE, MIN_THICKNESS))
    scalar = all(np.ndim(a) == 0 for a in (bottom_measured, top, floor))
    B, T, F = np.broadcast_arrays(*(np.asarray(a, float) for a in (bottom_measured, top, floor)))

    below = B < F
    ext = np.where(below, 0.0, quantize(E * np.clip((B - F) / D, 0.0, 1.0)))
    lowest = np.where(below, B, np.minimum(quantize_up(F), B))
    hung = np.minimum(np.maximum(quantize_up(F), quantize(B - ext)), B)
    hung = np.where(below, B, hung)
    limit = T - t
    bottom = np.where(hung > limit + EPS, np.maximum(quantize_down(limit), lowest), hung)
    thin = bottom < hung - EPS
    raised = bottom > limit + EPS
    new_top = np.where(raised, quantize_up(bottom + t), T)
    at_floor = limit < F - EPS

    flags = []
    for b, th, af, r in zip(below.ravel(), thin.ravel(), at_floor.ravel(), raised.ravel(), strict=True):
        fl = []
        if b:
            fl.append(BELOW_FLOOR)
        if th:
            fl.append(THIN)
        if af:
            fl.append(THIN_AT_FLOOR)
        if r:
            fl.append(RAISED)
        flags.append(fl)
    if scalar:
        return float(ext), float(bottom), float(new_top), flags[0]
    return ext, bottom, new_top, flags


def square_max(grid: Grid, x, y, size: float, heading: float) -> np.ndarray:
    """Highest value of the grid cells a plan square (side `size`, centred at (x, y), turned by
    `heading`) overlaps or touches, by separating axes; NaN where none has data. AC-H3 samples
    the whole column footprint, so a grid cell reached only by an edge counts."""
    a = grid.array()
    c, s = abs(math.cos(heading)), abs(math.sin(heading))
    cu, su = math.cos(heading), math.sin(heading)
    h = size / 2
    ex = h * (c + s)  # half extent of the square's plan bounds
    reach = h + grid.cell / 2 * (c + s) + 1e-9  # centre distance along a square axis at contact
    x, y = (np.atleast_1d(np.asarray(v, float)) for v in np.broadcast_arrays(x, y))
    i0 = np.floor((x - ex - grid.x0) / grid.cell).astype(int)
    i1 = np.floor((x + ex - grid.x0) / grid.cell).astype(int)
    j0 = np.floor((y - ex - grid.y0) / grid.cell).astype(int)
    j1 = np.floor((y + ex - grid.y0) / grid.cell).astype(int)
    best = np.full(x.shape, -np.inf)
    for di in range(int((i1 - i0).max(initial=0)) + 1):
        for dj in range(int((j1 - j0).max(initial=0)) + 1):
            i, j = i0 + di, j0 + dj
            ok = (i <= i1) & (j <= j1) & (i >= 0) & (i < grid.nx) & (j >= 0) & (j < grid.ny)
            gx = grid.x0 + (i + 0.5) * grid.cell - x
            gy = grid.y0 + (j + 0.5) * grid.cell - y
            ok &= (np.abs(gx * cu + gy * su) < reach) & (np.abs(-gx * su + gy * cu) < reach)
            v = a[np.clip(j, 0, grid.ny - 1), np.clip(i, 0, grid.nx - 1)]
            ok &= np.isfinite(v)
            best = np.where(ok, np.maximum(best, v), best)
    return np.where(np.isfinite(best), best, np.nan)


def cell_floor(context: Context, x, y, size: float, heading: float):
    """FR-SG-9: (floor, over_envelope) of a plan cell centred at (x, y).

    The floor is the highest floor-grid value under any part of the cell, and the
    cell is over the envelope when any part of it is, so a cell straddling the
    envelope edge takes the higher floor. NaN where no grid cell under it has data.
    Scalars in, scalars out; arrays broadcast.
    """
    scalar = np.ndim(x) == 0 and np.ndim(y) == 0
    floor = square_max(context.floor, x, y, size, heading)
    over = np.nan_to_num(square_max(context.envelope, x, y, size, heading), nan=0.0) > 0.5
    if scalar:
        return float(floor[0]), bool(over[0])
    return floor, over
