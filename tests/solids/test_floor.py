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
    "B, top, ext, bottom, flags",
    [
        (F + 3.0, TOP, 1.0, F + 2.0, []),  # well above: full E
        (F + 0.5, TOP, 0.25, F + 0.25, []),  # E * 0.5 / 2
        (F, TOP, 0.0, F, []),  # at the floor: nothing
        (F - 0.4, TOP, 0.0, F - 0.4, ["FR-SG-8:below_floor"]),  # kept, never clamped
        (F + 3.0, F + 3.0, 1.0, F + 2.0, []),  # zero-height measured cell still hangs E
        (F + 0.05, F + 0.05, 0.05, F - 0.05, ["FR-SG-8:thin", "FR-SG-8:thin_at_floor"]),  # thickness binds
        (F + 0.1, F + 0.1, 0.05, F, ["FR-SG-8:thin"]),
        (F + 0.1, F + 0.35, 0.05, F + 0.05, []),
    ],
)
def test_fr_sg_8_hang_table(B, top, ext, bottom, flags):
    e, b, fl = hang(B, top, F, default_book())
    assert e == pytest.approx(ext, abs=1e-12)
    assert b == pytest.approx(bottom, abs=1e-12)
    assert fl == flags


def test_fr_sg_8_never_below_floor_unless_measured():
    rng = np.random.default_rng(3)
    B = quantize(F + rng.uniform(-1, 5, 500))
    top = quantize(B + rng.uniform(0, 2, 500))
    e, b, fl = hang(B, top, F, default_book())
    for Bi, ti, bi, fi in zip(B, top, b, fl, strict=True):
        assert bi <= Bi + 1e-12
        assert bi <= ti - 0.1 + 1e-9
        if "FR-SG-8:below_floor" not in fi and "FR-SG-8:thin" not in fi:
            assert bi >= F - 1e-12
    assert np.allclose(b * 20, np.round(b * 20))
    assert np.allclose(e * 20, np.round(e * 20))


def test_fr_sg_8_vectorised_matches_scalar():
    B = np.array([F + 3.0, F + 0.5, F - 0.4])
    e, b, fl = hang(B, TOP, F, default_book())
    for k in range(3):
        es, bs, fs = hang(float(B[k]), TOP, F, default_book())
        assert (e[k], b[k], fl[k]) == (es, bs, fs)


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
