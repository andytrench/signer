"""Waterfall solids: stepped closed 2-manifolds from cell columns (FR-SG-7, FR-SV-1..6)."""

import math

import numpy as np
import pytest
from _check import check_mesh, problems, signed_volume

from signer.assets.materials import rf_class
from signer.model import parts as P
from signer.model.provenance import Provenance, Source
from signer.model.schema import Placement, Structure, WaterfallCell, WaterfallObject
from signer.solids import waterfall_meshes

CELL = 0.5


def _obj(cells, x=10.0, y=-4.0, heading=0.3) -> WaterfallObject:
    wc = [WaterfallCell(i, j, top, bottom, 0.0, bottom, 0.0, False, 3) for i, j, bottom, top in cells]
    return WaterfallObject("sgwf_test", None, "other", x, y, heading, CELL, wc, Provenance(Source.MEASURED, 0.7))


def _structure() -> Structure:
    return Structure("sgst_test", "UNK-OH", Placement(0.0, 0.0, 0.0), prov=Provenance(Source.MEASURED, 0.9))


def _union_volume(obj) -> float:
    by_cell = {}
    for c in obj.cells:
        by_cell.setdefault((c.i, c.j), []).append((c.bottom, c.top))
    vol = 0.0
    for ivs in by_cell.values():
        ivs.sort()
        lo, hi = ivs[0]
        for a, b in ivs[1:]:
            if a > hi:
                vol += hi - lo
                lo, hi = a, b
            else:
                hi = max(hi, b)
        vol += hi - lo
    return vol * obj.cell ** 2


def _build(cells, **kw):
    obj = _obj(cells, **kw)
    fills = []
    ms = waterfall_meshes(obj, _structure(), fills)
    for m in ms:
        check_mesh(m)
        assert m.part == "waterfall" and m.layer == "S9" and m.material == "unknown_rigid"
        assert m.rf_class == rf_class("unknown_rigid")
        assert m.source == Source.MEASURED and m.confidence == 0.7
    vol = sum(signed_volume(m.vertices, m.faces) for m in ms)
    return obj, ms, fills, vol


def test_fr_sg_7_single_cell_is_the_column_box():
    obj, ms, fills, vol = _build([(0, 0, 5.0, 6.0)])
    assert len(ms) == 1 and ms[0].id == "sgwf_test:waterfall:0"
    assert ms[0].triangles == 12 and not fills
    assert vol == pytest.approx(0.25)
    col = P.waterfall_columns(obj, "sgst_test")[0]
    assert np.allclose(np.sort(ms[0].vertices, axis=0), np.sort(col.vertices(), axis=0))


def test_fr_sg_7_l_shape_one_solid_shared_walls_removed():
    obj, ms, fills, vol = _build([(0, 0, 5.0, 6.0), (1, 0, 5.0, 6.0), (0, 1, 5.0, 6.0)])
    assert len(ms) == 1 and not fills
    assert vol == pytest.approx(_union_volume(obj))
    assert ms[0].triangles == 2 * (3 + 3 + 8)  # top, bottom, 8 side quads


def test_fr_sg_7_edge_contact_filled_to_one_manifold():
    obj, ms, fills, vol = _build([(0, 0, 5.0, 6.0), (1, 1, 5.0, 6.0)])
    assert len(ms) == 1
    assert [(f.i, f.j, f.z0, f.z1) for f in fills] == [(1, 0, 5.0, 6.0)]
    assert vol == pytest.approx(_union_volume(obj) + 0.25)


def test_fr_sg_7_vertex_contact_filled():
    obj, ms, fills, vol = _build([(0, 0, 5.0, 6.0), (1, 1, 6.0, 7.0)])
    assert len(ms) == 1 and len(fills) == 2
    assert vol > _union_volume(obj)


def test_fr_sg_7_separate_objects_stay_separate():
    obj, ms, fills, vol = _build([(0, 0, 5.0, 6.0), (3, 0, 5.0, 6.0), (0, 0, 7.0, 8.0)])
    assert [m.id for m in ms] == ["sgwf_test:waterfall:0", "sgwf_test:waterfall:1", "sgwf_test:waterfall:2"]
    assert not fills
    assert vol == pytest.approx(_union_volume(obj))
    lows = [m.vertices[:, 2].min() for m in ms]
    assert lows == [5.0, 7.0, 5.0]  # ordered by first voxel (i, j, k)


def test_fr_sg_7_stepped_column():
    cells = [(0, 0, 5.0, 7.0), (1, 0, 5.5, 6.5), (2, 0, 6.0, 6.2), (0, 1, 4.0, 5.5)]
    obj, ms, fills, vol = _build(cells)
    assert len(ms) == 1 and not fills
    assert vol == pytest.approx(_union_volume(obj))


def test_fr_sg_7_enclosed_cavity_filled():
    cells = [(i, j, 5.0, 6.0) for i in range(3) for j in range(3)]
    cells = [c for c in cells if (c[0], c[1]) != (1, 1)] + [(1, 1, 5.0, 5.2), (1, 1, 5.8, 6.0)]
    _, ms, fills, vol = _build(cells)
    assert len(ms) == 1
    assert [f.reason for f in fills] == ["cavity"]
    assert vol == pytest.approx(9 * 0.25)


@pytest.mark.parametrize("seed", range(25))
def test_fr_sg_7_random_grids_closed_manifold(seed):
    rng = np.random.default_rng(seed)
    cells = []
    for i in range(6):
        for j in range(6):
            if rng.random() < 0.6:
                for _ in range(rng.integers(1, 3)):
                    lo = round(float(rng.integers(0, 12)) * 0.25, 2)
                    hi = lo + round(float(rng.integers(1, 6)) * 0.25, 2)
                    cells.append((i, j, 50.0 + lo, 50.0 + hi))
    if not cells:
        cells = [(0, 0, 50.0, 51.0)]
    obj, ms, fills, vol = _build(cells, heading=float(rng.uniform(-math.pi, math.pi)))
    assert ms
    assert vol >= _union_volume(obj) - 1e-9
    assert vol == pytest.approx(_union_volume(obj) + sum((f.z1 - f.z0) * CELL ** 2 for f in fills))


def test_fr_pl_3_waterfall_deterministic():
    cells = [(0, 0, 5.0, 6.0), (1, 1, 5.5, 6.5), (2, 1, 5.0, 5.5), (2, 2, 4.0, 7.0)]
    a = waterfall_meshes(_obj(cells), _structure())
    b = waterfall_meshes(_obj(list(cells)), _structure())
    assert [m.id for m in a] == [m.id for m in b]
    for x, y in zip(a, b, strict=True):
        for name in ("vertices", "faces", "normals", "uv0", "uv1"):
            assert getattr(x, name).tobytes() == getattr(y, name).tobytes()


def test_fr_as_4_waterfall_uv1_in_unit_square():
    cells = [(0, 0, 5.0, 7.0), (1, 0, 5.5, 6.5), (2, 0, 6.0, 6.2), (0, 1, 4.0, 5.5)]
    _, ms, _, _ = _build(cells)
    for m in ms:
        assert (m.uv1 >= 0).all() and (m.uv1 <= 1).all()


@pytest.mark.parametrize("offset, expect", [((1, 1, 0), "edge"), ((1, 1, 1), "single fan")])
def test_fr_sv_2_helper_rejects_edge_and_vertex_contact(offset, expect):
    a = P.box_prism("a", "s", "node", "S3", "concrete", -1, [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], .5, .5, .5)
    b = P.box_prism("a", "s", "node", "S3", "concrete", -1, offset, [1, 0, 0], [0, 1, 0], [0, 0, 1], .5, .5, .5)
    v, inv = np.unique(np.round(np.vstack([a.vertices(), b.vertices()]), 9), axis=0, return_inverse=True)
    f = inv.ravel()[np.vstack([a.faces(), b.faces() + 8])]
    assert any(expect in p for p in problems(v, f))


def test_fr_sg_7_empty_object():
    assert waterfall_meshes(_obj([]), _structure()) == []
