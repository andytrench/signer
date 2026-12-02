"""Diminishing hang and per-cell floor (FR-SG-8, FR-SG-9)."""

import math

import numpy as np
import pytest

from signer.model.schema import Context, Grid
from signer.rules.book import default_book
from signer.solids import cell_floor, hang
from signer.solids.floor import quantize

F = 5.2
TOP = 12.0


@pytest.mark.parametrize(
    "B, top, ext, bottom, new_top, flags",
    [
        (F + 3.0, TOP, 1.0, F + 2.0, TOP, []),  # well above: full E
        (F + 0.5, TOP, 0.25, F + 0.25, TOP, []),  # E * 0.5 / 2
        (F, TOP, 0.0, F, TOP, []),  # at the floor: nothing
        (F - 0.4, TOP, 0.0, F - 0.4, TOP, ["FR-SG-8:below_floor"]),  # kept, never clamped
        (F + 3.0, F + 3.0, 1.0, F + 2.0, F + 3.0, []),  # zero-height measured cell still hangs E
        (F + 0.1, F + 0.1, 0.05, F, F + 0.1, ["FR-SG-8:thin"]),  # thickness lowers the bottom to the floor
        (F + 0.1, F + 0.35, 0.05, F + 0.05, F + 0.35, []),
        # AC-H3: top - t below the floor; the thickness goes above the floor, never below it
        (F + 0.05, F + 0.05, 0.05, F, F + 0.1, ["FR-SG-8:thin_at_floor", "FR-SG-8:raised"]),
        (F, F + 0.05, 0.0, F, F + 0.1, ["FR-SG-8:thin_at_floor", "FR-SG-8:raised"]),
        (F + 0.1, F + 0.15, 0.05, F + 0.05, F + 0.15, []),
        # measured below the floor: only the measured bottom lies below it, the thickness goes up
        (F - 0.4, F - 0.35, 0.0, F - 0.4, F - 0.3, ["FR-SG-8:below_floor", "FR-SG-8:thin_at_floor",
                                                   "FR-SG-8:raised"]),
    ],
)
def test_fr_sg_8_hang_table(B, top, ext, bottom, new_top, flags):
    e, b, t, fl = hang(B, top, F, default_book())
    assert e == pytest.approx(ext, abs=1e-12)
    assert b == pytest.approx(bottom, abs=1e-12)
    assert t == pytest.approx(new_top, abs=1e-12)
    assert fl == flags


def test_fr_sg_8_never_below_floor_unless_measured():
    """FR-SG-8, AC-H3: nothing inferred below the floor; every column keeps the minimum thickness."""
    rng = np.random.default_rng(3)
    B = quantize(F + rng.uniform(-1, 5, 500))
    top = quantize(B + rng.uniform(0, 2, 500))
    e, b, t, fl = hang(B, top, F, default_book())
    for Bi, ti, bi, ni, fi in zip(B, top, b, t, fl, strict=True):
        assert bi <= Bi + 1e-12
        assert ni >= ti - 1e-12
        assert ni - bi >= 0.1 - 1e-9
        assert ("FR-SG-8:raised" in fi) == (ni > ti + 1e-9)
        if "FR-SG-8:below_floor" in fi:
            assert bi == Bi
        else:
            assert bi >= F - 1e-12
    assert np.allclose(b * 20, np.round(b * 20))
    assert np.allclose(t * 20, np.round(t * 20))
    assert np.allclose(e * 20, np.round(e * 20))


def test_fr_sg_8_unquantized_floor_never_undercut():
    """AC-H3 shallow case (Boston w23683_n18818): floor 8.17, one return at 8.2, top 8.25."""
    _, b, t, fl = hang(8.2, 8.25, 8.17, default_book())
    assert b >= 8.17 and t - b >= 0.1 - 1e-9 and "FR-SG-8:raised" in fl


def test_fr_sg_8_vectorised_matches_scalar():
    B = np.array([F + 3.0, F + 0.5, F - 0.4, F + 0.05])
    T = np.array([TOP, TOP, TOP, F + 0.05])
    e, b, t, fl = hang(B, T, F, default_book())
    for k in range(4):
        es, bs, ts, fs = hang(float(B[k]), float(T[k]), F, default_book())
        assert (e[k], b[k], t[k], fl[k]) == (es, bs, ts, fs)


def test_fr_wf_3_quantize_half_away_from_zero():
    assert quantize(0.025) == 0.05
    assert quantize(-0.025) == -0.05
    assert quantize(50.075) == 50.1
    assert quantize(50.074) == 50.05
    assert quantize(0.01) == 0.0


def _context():
    a = np.zeros((10, 10))
    env = np.zeros((10, 10))
    env[:, 5:] = 1.0  # x >= 5 is over the envelope
    floor = np.where(env > 0, 5.2, 0.0) + 50.0
    return Context(Grid.from_array(0, 0, 1.0, a), Grid.from_array(0, 0, 1.0, env), Grid.from_array(0, 0, 1.0, floor))


def test_fr_sg_9_cell_floor_takes_higher_floor_across_envelope_edge():
    ctx = _context()
    assert cell_floor(ctx, 2.5, 2.5, 0.5, 0.0) == (50.0, False)
    assert cell_floor(ctx, 7.5, 2.5, 0.5, 0.0) == (55.2, True)
    assert cell_floor(ctx, 4.9, 2.5, 0.5, 0.0) == (55.2, True)  # straddles x = 5
    assert cell_floor(ctx, 4.74, 2.5, 0.5, 0.0) == (50.0, False)
    assert cell_floor(ctx, 4.8, 2.5, 0.5, math.pi / 4) == (55.2, True)  # rotated corner reaches x = 5.15
    f, o = cell_floor(ctx, np.array([2.5, 7.5]), np.array([2.5, 2.5]), 0.5, 0.0)
    assert f.tolist() == [50.0, 55.2] and o.tolist() == [False, True]


def _corner_context():
    """Envelope only on floor-grid cell (5, 5): x, y in [5, 6)."""
    env = np.zeros((10, 10))
    env[5, 5] = 1.0
    floor = np.where(env > 0, 5.2, 0.0) + 50.0
    a = np.zeros((10, 10))
    return Context(Grid.from_array(0, 0, 1.0, a), Grid.from_array(0, 0, 1.0, env), Grid.from_array(0, 0, 1.0, floor))


def test_fr_sg_9_rotated_cell_edge_into_envelope_takes_higher_floor():
    """AC-H3 deep case (Boston w23683_n18818): a 0.55 m cell at 45 degrees whose edge, not a corner
    and not its centre, crosses a floor-grid cell over the envelope."""
    ctx = _corner_context()
    h = 0.55 / math.sqrt(2)  # half diagonal: the cell is |x - cx| + |y - cy| <= h
    assert 0.36 < h  # the edge passes (5, 5) at 4.82
    assert cell_floor(ctx, 4.82, 4.82, 0.55, math.pi / 4) == (55.2, True)
    assert cell_floor(ctx, 4.78, 4.78, 0.55, math.pi / 4) == (50.0, False)


def test_fr_sg_9_cell_floor_covers_every_point_of_the_cell():
    """FR-SG-9, AC-H3: the cell floor is at least the floor anywhere under the cell, and the cell is
    over the envelope wherever any of it is, checked on a dense lattice inside random rotated cells."""
    rng = np.random.default_rng(7)
    floor = 50.0 + rng.uniform(0, 3, (12, 12))
    env = (rng.uniform(0, 1, (12, 12)) > 0.7).astype(float)
    ctx = Context(Grid.from_array(0, 0, 1.0, np.zeros((12, 12))), Grid.from_array(0, 0, 1.0, env),
                  Grid.from_array(0, 0, 1.0, floor))
    n = 300
    cx, cy = rng.uniform(2, 10, n), rng.uniform(2, 10, n)
    size = rng.choice([0.5, 0.55, 1.1], n)
    head = rng.uniform(-math.pi, math.pi, n)
    s = np.linspace(-0.5 + 1e-6, 0.5 - 1e-6, 41)
    a, b = (g.ravel() for g in np.meshgrid(s, s))
    for k in range(n):
        f, o = cell_floor(ctx, cx[k], cy[k], size[k], head[k])
        c, sn = math.cos(head[k]), math.sin(head[k])
        x = cx[k] + size[k] * (a * c - b * sn)
        y = cy[k] + size[k] * (a * sn + b * c)
        assert f >= np.nanmax(ctx.floor.sample(x, y)) - 1e-9
        assert o or not (ctx.envelope.sample(x, y) > 0.5).any()
