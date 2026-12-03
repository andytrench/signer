"""Real-time waterfall surfaces (D-031): closed, lidar-grounded, floor-safe (FR-SG-7 to FR-SG-9, FR-WF-7, FR-SV-1..6)."""

import math

import numpy as np
import pytest
from _check import check_mesh, signed_volume

from signer.model.provenance import Provenance, Source
from signer.model.schema import Placement, Structure, WaterfallCell, WaterfallObject
from signer.solids import surface as S
from signer.solids import waterfall_meshes, waterfall_surface
from signer.validate.solid import check_solid

CELL = 0.5
TOP_TOL = 0.10  # m: every measured top within this of the surface, vertically
INSET = 1e-4  # m: samples stay this far inside a cell square, off its walls


def _obj(cells, x=10.0, y=-4.0, heading=0.3) -> WaterfallObject:
    """cells: (i, j, bottom, top[, flags[, floor, over_envelope]])."""
    wc = []
    for c in cells:
        i, j, bottom, top = c[:4]
        flags = list(c[4]) if len(c) > 4 else []
        floor = c[5] if len(c) > 5 else bottom - 2.0
        over = c[6] if len(c) > 6 else False
        wc.append(WaterfallCell(i, j, top, bottom, 0.0, bottom, floor, over, 3, flags))
    return WaterfallObject("sgwf_test", None, "other", x, y, heading, CELL, wc, Provenance(Source.MEASURED, 0.7))


def _structure() -> Structure:
    return Structure("sgst_test", "UNK-OH", Placement(0.0, 0.0, 0.0), prov=Provenance(Source.MEASURED, 0.9))


def _world(obj, la, lb):
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    return obj.x + la * c - lb * s, obj.y + la * s + lb * c


def _hits(ms, x, y) -> np.ndarray:
    """Heights where the vertical line through (x, y) meets the meshes' non-vertical triangles."""
    out = []
    for m in ms:
        t = m.vertices[m.faces]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        ok = np.abs(det) > 1e-12
        det = np.where(ok, det, 1.0)
        u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / det
        v = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
        inside = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
        out += z[inside].tolist()
    return np.array(sorted(out))


def _samples(obj, cell, n=7):
    """World plan points over the inside of a cell square, its centre included."""
    s = np.linspace(INSET, CELL - INSET, n)
    pts = [(cell.i * CELL + a, cell.j * CELL + b) for a in s for b in s]
    pts.append(((cell.i + 0.5) * CELL, (cell.j + 0.5) * CELL))
    return [_world(obj, a, b) for a, b in pts]


def _volume(ms) -> float:
    return sum(signed_volume(m.vertices, m.faces) for m in ms)


def _build(cells, **kw):
    """The surface of one object, validated with the lane helper and the validate stage's checker."""
    obj = _obj(cells, **kw)
    st = _structure()
    ms = waterfall_surface(obj, st)
    for m in ms:
        check_mesh(m)
        assert check_solid(m) == [], m.id
    return obj, ms, waterfall_meshes(obj, st)


def _top_errors(obj, ms) -> list[float]:
    """D-031 fidelity: vertical distance from each cell's measured top centre to the highest surface hit there."""
    out = []
    for c in obj.cells:
        x, y = _world(obj, (c.i + 0.5) * CELL, (c.j + 0.5) * CELL)
        h = _hits(ms, x, y)
        h = h[(h >= c.bottom - S.DROP - 1e-6) & (h <= c.top + S.RISE + 1e-6)]
        out.append(abs(h.max() - c.top) if len(h) else math.inf)
    return out


# ----------------------------------------------------------------- shapes


def test_d031_single_column_is_the_stepped_box():
    _, ms, stepped = _build([(0, 0, 5.0, 6.0)])
    assert len(ms) == 1 and ms[0].triangles <= stepped[0].triangles
    assert _volume(ms) == pytest.approx(_volume(stepped))
    assert np.allclose(np.sort(ms[0].vertices, axis=0), np.sort(stepped[0].vertices, axis=0))


def test_d031_pole_thin_and_tall_keeps_its_section():
    """A one-cell pole neither vanishes nor balloons (thin objects)."""
    _, ms, stepped = _build([(0, 0, 0.0, 6.0)])
    assert _volume(ms) == pytest.approx(0.25 * 6.0)
    lo, hi = ms[0].vertices.min(axis=0), ms[0].vertices.max(axis=0)
    slo, shi = stepped[0].vertices.min(axis=0), stepped[0].vertices.max(axis=0)
    assert np.allclose(lo, slo) and np.allclose(hi, shi)


def test_d031_pole_on_a_low_base_keeps_a_crisp_full_height_top():
    """A post rising 3 m out of a low base keeps its whole square at full height (a crisp step)."""
    cells = [(0, 0, 4.0, 4.5), (1, 0, 4.0, 7.5), (2, 0, 4.0, 4.5)]
    obj, ms, stepped = _build(cells)
    post = obj.cells[1]
    for x, y in _samples(obj, post):
        assert _hits(ms, x, y).max() >= post.top - 0.05
    assert _volume(ms) == pytest.approx(_volume(stepped), rel=0.02)


def test_d031_flat_sign_face_stays_flat_and_thin():
    tops = [6.0, 6.05, 6.0, 6.0, 6.05, 6.05, 6.0, 6.0]
    cells = [(i, 0, 4.5, t) for i, t in enumerate(tops)]
    obj, ms, stepped = _build(cells)
    assert len(ms) == 1
    assert max(_top_errors(obj, ms)) <= S.PLANAR + 1e-9
    assert ms[0].triangles <= stepped[0].triangles
    assert _volume(ms) == pytest.approx(_volume(stepped), rel=0.02)
    # no ballooning: the plan footprint is the stepped one (heading turns both alike)
    for k in (0, 1):
        assert ms[0].vertices[:, k].min() == pytest.approx(stepped[0].vertices[:, k].min())
        assert ms[0].vertices[:, k].max() == pytest.approx(stepped[0].vertices[:, k].max())


def test_d031_one_cell_wide_rail():
    cells = [(i, 0, 1.0, 1.8 + 0.05 * (i % 3)) for i in range(12)]
    obj, ms, stepped = _build(cells)
    assert max(_top_errors(obj, ms)) <= S.PLANAR + 1e-9
    assert _volume(ms) == pytest.approx(_volume(stepped), rel=0.05)


def test_d031_l_shaped_wall_equals_stepped_volume_with_fewer_triangles():
    cells = [(i, 0, 0.0, 3.0) for i in range(5)] + [(0, j, 0.0, 3.0) for j in range(1, 5)]
    _, ms, stepped = _build(cells)
    assert len(ms) == 1
    assert _volume(ms) == pytest.approx(_volume(stepped))
    assert ms[0].triangles <= stepped[0].triangles


def test_d031_gentle_ramp_is_smooth():
    """Tops rising 0.1 m per cell: no visible step between cells, and every top centre on the surface."""
    cells = [(i, j, 3.0, 5.0 + 0.1 * i) for i in range(6) for j in range(2)]
    obj, ms, stepped = _build(cells)
    assert max(_top_errors(obj, ms)) <= S.PLANAR + 1e-9
    # between neighbouring cell centres the top never jumps by more than a few millimetres
    for j in range(2):
        line = [_hits(ms, *_world(obj, a, (j + 0.5) * CELL)).max() for a in np.linspace(0.3, 2.7, 97)]
        assert np.abs(np.diff(line)).max() < 0.02
    assert _volume(ms) == pytest.approx(_volume(stepped), rel=0.05)


def test_d031_stepped_cabinet_keeps_crisp_steps_and_flat_tops():
    """A 2x2 cabinet beside a 2x2 plinth 1 m lower: both tops flat, the step stays vertical."""
    cells = [(i, j, 2.0, 4.0) for i in range(2) for j in range(2)]
    cells += [(i, j, 2.0, 3.0) for i in range(2, 4) for j in range(2)]
    obj, ms, stepped = _build(cells)
    for c in obj.cells:
        for x, y in _samples(obj, c, 5):
            assert _hits(ms, x, y).max() == pytest.approx(c.top, abs=0.005)
    assert _volume(ms) == pytest.approx(_volume(stepped), rel=1e-6)


# ----------------------------------------------------------------- floor and parts


def test_g2b_ac_h3_never_below_the_floor_over_the_envelope():
    """Cells over the envelope hang to their floor; a roadside neighbour hangs lower. Smoothing the
    bottoms must not take any point of an envelope cell below its floor (G2b, AC-H3 intent)."""
    F = 5.2
    cells = [(i, 0, F, F + 0.6, [], F, True) for i in range(3)]
    cells += [(i, 1, F - 0.3, F + 0.6, [], F - 3.0, False) for i in range(3)]
    cells += [(i, 2, F - 0.8, F + 0.7, [], F - 3.0, False) for i in range(3)]
    obj, ms, _ = _build(cells)
    for c in obj.cells:
        lo = min(c.floor, c.bottom)
        for x, y in _samples(obj, c):
            h = _hits(ms, x, y)
            assert h.min() >= lo - 1e-9, (c.i, c.j, h.min(), lo)


def test_g2b_measured_below_floor_is_kept_not_lowered():
    F = 5.2
    cells = [(0, 0, F - 0.4, F + 0.5, ["FR-SG-8:below_floor"], F, True), (1, 0, F - 1.5, F + 0.5, [], F - 3.0, False)]
    obj, ms, _ = _build(cells)
    c = obj.cells[0]
    for x, y in _samples(obj, c):
        assert _hits(ms, x, y).min() >= c.bottom - 1e-9


@pytest.mark.parametrize("flag", ["FR-WF-7:cut", "FR-WF-5:attached"])
def test_fr_wf_7_never_into_the_part_above(flag):
    """A cell cut back to (or attached under) a template part keeps its top at or below the part
    underside everywhere in its square, though its neighbours are taller (FR-WF-7, D-010)."""
    cells = [(0, 0, 3.0, 4.1), (1, 0, 3.0, 4.0, [flag]), (2, 0, 3.0, 4.15), (1, 1, 3.0, 3.95)]
    obj, ms, _ = _build(cells)
    c = obj.cells[1]
    for x, y in _samples(obj, c):
        assert _hits(ms, x, y).max() <= c.top + 1e-9


def test_fr_wf_7_never_into_the_part_below():
    cells = [(0, 0, 2.6, 4.0), (1, 0, 3.0, 4.0, ["FR-WF-7:cut"]), (2, 0, 2.7, 4.0)]
    obj, ms, _ = _build(cells)
    c = obj.cells[1]
    for x, y in _samples(obj, c):
        assert _hits(ms, x, y).min() >= c.bottom - 1e-9


def test_d031_rise_and_drop_are_bounded():
    """Outside cut cells the surface leaves a cell's column by at most RISE above and DROP below."""
    cells = [(i, j, 3.0 - 0.07 * i * j, 4.0 + 0.09 * i + 0.06 * j) for i in range(4) for j in range(4)]
    obj, ms, _ = _build(cells)
    for c in obj.cells:
        for x, y in _samples(obj, c, 5):
            h = _hits(ms, x, y)
            assert h.max() <= c.top + S.RISE + 1e-9 and h.min() >= c.bottom - S.DROP - 1e-9


# ----------------------------------------------------------------- validity, fidelity, budget


def _random_cells(seed, layers=False):
    rng = np.random.default_rng(seed)
    cells = []
    for i in range(7):
        for j in range(7):
            if rng.random() < 0.65:
                for _ in range(rng.integers(1, 3) if layers else 1):
                    lo = round(float(rng.integers(0, 12)) * 0.25 + float(rng.integers(0, 5)) * 0.05, 2)
                    hi = lo + round(float(rng.integers(2, 30)) * 0.05, 2)
                    cells.append((i, j, 50.0 + lo, 50.0 + hi))
    return cells or [(0, 0, 50.0, 51.0)], float(rng.uniform(-math.pi, math.pi))


@pytest.mark.parametrize("seed", range(30))
def test_fr_sv_random_objects_closed_valid_and_grounded(seed):
    cells, heading = _random_cells(seed, layers=seed % 3 == 0)
    obj, ms, stepped = _build(cells, heading=heading)
    assert [m.id for m in ms] == [m.id for m in stepped]
    if seed % 3:  # one cell per plan square, as stage 8 builds them
        # a D-014 fill may cover a measured top in the stepped solid too; compare cell by cell
        mine, base = np.array(_top_errors(obj, ms)), np.array(_top_errors(obj, stepped))
        seen = np.isfinite(base)
        assert (mine[seen] - base[seen]).max() <= TOP_TOL
    assert sum(m.triangles for m in ms) <= sum(m.triangles for m in stepped)


def test_d031_smooth_terrain_fidelity_and_volume_band():
    xs = np.arange(10)
    cells = [(int(i), int(j), 2.0, float(np.round((4.0 + 0.6 * math.sin(i / 2.5) + 0.4 * math.cos(j / 2.0)) * 20) / 20))
             for i in xs for j in xs]
    obj, ms, stepped = _build(cells)
    err = _top_errors(obj, ms)
    assert max(err) <= S.PLANAR + 1e-9
    ratio = _volume(ms) / _volume(stepped)
    assert S.VOLUME_BAND[0] <= ratio <= S.VOLUME_BAND[1]
    assert sum(m.triangles for m in ms) <= sum(m.triangles for m in stepped)


# ----------------------------------------------------------------- identity and determinism


def test_d031_same_identity_as_the_stepped_solid():
    cells = [(0, 0, 5.0, 6.0), (1, 1, 5.5, 6.5), (4, 0, 5.0, 6.0), (0, 0, 7.0, 8.0)]
    obj = _obj(cells)
    st = _structure()
    a, b = waterfall_surface(obj, st), waterfall_meshes(obj, st)
    assert len(a) == len(b) == 3
    keys = ("id", "element_id", "structure_id", "family", "layer", "part", "material", "rf_class", "source",
            "confidence", "flags")
    for x, y in zip(a, b, strict=True):
        assert {k: getattr(x, k) for k in keys} == {k: getattr(y, k) for k in keys}
        check_mesh(x)
        assert x.uv1.min() >= 0 and x.uv1.max() <= 1


def test_ac_h5_surface_deterministic_and_order_independent():
    cells, heading = _random_cells(7)
    a = waterfall_surface(_obj(cells, heading=heading), _structure())
    b = waterfall_surface(_obj(list(reversed(cells)), heading=heading), _structure())
    assert [m.id for m in a] == [m.id for m in b]
    for x, y in zip(a, b, strict=True):
        for name in ("vertices", "faces", "normals", "uv0", "uv1"):
            assert getattr(x, name).tobytes() == getattr(y, name).tobytes()


def test_d031_smooth_normals_on_slopes_hard_on_box_edges():
    cells = [(i, 0, 3.0, 5.0 + 0.1 * i) for i in range(6)]
    _, ms, _ = _build(cells)
    m = ms[0]
    fn = np.cross(m.vertices[m.faces[:, 1]] - m.vertices[m.faces[:, 0]],
                  m.vertices[m.faces[:, 2]] - m.vertices[m.faces[:, 0]])
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    assert np.allclose(np.linalg.norm(m.normals, axis=2), 1.0)
    # every corner normal lies within the crease angle of its face normal: box edges stay hard
    cos = np.einsum("mk,mck->mc", fn, m.normals)
    assert cos.min() >= math.cos(math.radians(S.CREASE_DEG)) - 1e-9
    # on the sloped top, corners shared by two cells blend: some corner normal differs from its face normal
    up = fn[:, 2] > 0.9
    assert (cos[up] < 1 - 1e-6).any()


def test_d031_empty_object():
    assert waterfall_surface(_obj([]), _structure()) == []
