"""Clearance floor and the height-based diminishing hang (FR-SG-8, FR-SG-9).

Heights are quantized to 0.05 m (FR-WF-3), rounding half away from zero. A
bottom held at the floor is rounded up so it never drops below the floor, and
a bottom held by the minimum thickness is rounded down so the column keeps at
least that thickness.
"""

from __future__ import annotations

import math

import numpy as np

from signer.model.schema import Context
from signer.rules.book import RuleBook, default_book

PER_M = 20  # quantization steps per metre: 0.05 m
EPS = 1e-9

HANG_MAX = "waterfall.hang_max"  # E
HANG_FADE = "waterfall.hang_fade"  # D
MIN_THICKNESS = "waterfall.min_thickness"  # t

BELOW_FLOOR = "FR-SG-8:below_floor"
THIN = "FR-SG-8:thin"
THIN_AT_FLOOR = "FR-SG-8:thin_at_floor"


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
    """FR-SG-8 for one cell or arrays of cells: (extension, bottom, flags).

        extension = E * clamp((B - F) / D, 0, 1)
        bottom    = max(F, B - extension)
        bottom    = min(bottom, top - t)

    B below F keeps B, with no extension (`FR-SG-8:below_floor`). `FR-SG-8:thin`
    marks a bottom lowered by the minimum thickness, and `FR-SG-8:thin_at_floor`
    a cell whose `top - t` is below F. `keys` select the rule row (family, era,
    jurisdiction). Scalars give floats and a list of flags; arrays give arrays
    and one list of flags per element in C order.
    """
    book = book or default_book()
    E, D, t = (book.value(r, **keys) for r in (HANG_MAX, HANG_FADE, MIN_THICKNESS))
    scalar = all(np.ndim(a) == 0 for a in (bottom_measured, top, floor))
    B, T, F = np.broadcast_arrays(*(np.asarray(a, float) for a in (bottom_measured, top, floor)))

    below = B < F
    ext = np.where(below, 0.0, quantize(E * np.clip((B - F) / D, 0.0, 1.0)))
    hung = np.minimum(np.maximum(quantize_up(F), quantize(B - ext)), B)
    bottom = np.where(below, B, hung)
    limit = T - t
    thin = bottom > limit + EPS
    bottom = np.where(thin, quantize_down(limit), bottom)
    at_floor = limit < F - EPS

    flags = []
    for b, th, af in zip(below.ravel(), thin.ravel(), at_floor.ravel(), strict=True):
        fl = []
        if b:
            fl.append(BELOW_FLOOR)
        if th:
            fl.append(THIN)
        if af:
            fl.append(THIN_AT_FLOOR)
        flags.append(fl)
    if scalar:
        return float(ext), float(bottom), flags[0]
    return ext, bottom, flags


def cell_corners(x, y, size: float, heading: float) -> tuple[np.ndarray, np.ndarray]:
    """(5, ...) plan samples of a cell centred at (x, y): 4 corners nudged 1 um inward, then the centre."""
    c, s = math.cos(heading), math.sin(heading)
    h = size / 2 - 1e-6
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xs, ys = [], []
    for da, db in ((-h, -h), (h, -h), (h, h), (-h, h), (0.0, 0.0)):
        xs.append(x + da * c - db * s)
        ys.append(y + da * s + db * c)
    return np.stack(xs), np.stack(ys)


def cell_floor(context: Context, x, y, size: float, heading: float):
    """FR-SG-9: (floor, over_envelope) of a plan cell centred at (x, y).

    The floor is the highest floor-grid value at the cell's 4 corners and centre,
    so a cell straddling the envelope edge takes the higher floor. NaN where no
    sample has data. Scalars in, scalars out; arrays broadcast.
    """
    xs, ys = cell_corners(x, y, size, heading)
    fl = context.floor.sample(xs, ys)
    env = context.envelope.sample(xs, ys)
    has = np.isfinite(fl).any(axis=0)
    floor = np.where(has, np.nanmax(np.where(np.isfinite(fl), fl, -np.inf), axis=0), np.nan)
    over = (np.nan_to_num(env, nan=0.0) > 0.5).any(axis=0)
    if np.ndim(floor) == 0:
        return float(floor), bool(over)
    return floor, over
