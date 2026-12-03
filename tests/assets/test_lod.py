"""Levels of detail 1 to 3 (FR-AS-1, AC-P3, FR-SG-8) and real-time embedding."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _geom import closed_problems, inner_samples, inside_union

from signer.assets import lod as L
from signer.solids import cell_floor, generate


@pytest.fixture(scope="module")
def levels(model):
    return {lvl: generate(model, profile="analytic", lod=lvl) for lvl in range(4)}


def _by_structure(meshes):
    out = {}
    for m in meshes:
        out.setdefault(m.structure_id, []).append(m)
    return out


def test_fr_as_1_every_level_watertight(levels):
    for lvl, meshes in levels.items():
        assert meshes, lvl
        for m in meshes:
            assert not closed_problems(m.vertices, m.faces), (lvl, m.id)
            assert m.normals.shape == (m.triangles, 3, 3) and m.uv0.shape == (m.triangles, 3, 2)


def test_fr_as_1_triangles_fall_with_level(levels):
    tris = [sum(m.triangles for m in levels[lvl]) for lvl in range(4)]
    assert tris[0] > tris[1] > tris[2] > tris[3]


@pytest.mark.parametrize("finer", [0, 1, 2])
def test_ac_p3_coarser_level_contains_finer(levels, finer):
    coarse = _by_structure(levels[finer + 1])
    for sid, meshes in _by_structure(levels[finer]).items():
        pts = np.vstack([inner_samples(m.vertices, m.faces) for m in meshes])
        ok = inside_union(pts, coarse[sid])
        assert ok.all(), (sid, finer, int((~ok).sum()))


def test_ac_p3_realtime_level0_inside_level1(model):
    rt = _by_structure(generate(model, profile="realtime", lod=0))
    coarse = _by_structure(generate(model, profile="realtime", lod=1))
    for sid, meshes in rt.items():
        pts = np.vstack([inner_samples(m.vertices, m.faces) for m in meshes])
        assert inside_union(pts, coarse[sid]).all(), sid


def test_fr_as_1_level1_truss_webs_become_chord_plane_slabs(model, levels):
    truss = next(st for st in model.structures if st.spans and st.spans[0].kind == "truss")
    sp = truss.spans[0]
    l0 = [m for m in levels[0] if m.element_id == sp.id]
    l1 = [m for m in levels[1] if m.element_id == sp.id]
    assert {m.part for m in l0} == {"node", "chord", "web", "strut"}
    assert {m.part for m in l1} == {"chord"} and len(l1) == 4
    assert all(m.triangles == 12 for m in l1)


def test_fr_as_1_level2_span_and_supports_are_boxes(model, levels):
    for st in model.structures:
        for el in [*st.spans, *st.supports]:
            ms = [m for m in levels[2] if m.element_id == el.id]
            assert len(ms) == 1 and ms[0].triangles == 12, el.id


def test_fr_as_1_panels_kept_and_top_preserved(model, levels):
    panels = {pn.id for st in model.structures for pn in st.panels}
    ref = {m.id: m for m in levels[0] if m.element_id in panels}
    assert ref
    for lvl in (1, 2):
        got = {m.id: m for m in levels[lvl] if m.element_id in panels}
        assert got.keys() == ref.keys()
        for k, m in got.items():
            assert np.array_equal(m.vertices, ref[k].vertices)
    for lvl in (1, 2, 3):
        for sid, meshes in _by_structure(levels[lvl]).items():
            top0 = max(m.vertices[:, 2].max() for m in levels[0] if m.structure_id == sid)
            assert max(m.vertices[:, 2].max() for m in meshes) == pytest.approx(top0, abs=1e-9), (sid, lvl)


def test_fr_as_1_template_bottoms_never_lowered(model, levels):
    """Coarse template parts reach no lower than the parts they replace (FR-SG-10 at every level)."""
    for lvl in (1, 2):
        for m in levels[lvl]:
            if m.part == "waterfall":
                continue
            fine = [f for f in levels[0] if f.element_id == m.element_id]
            assert m.vertices[:, 2].min() >= min(f.vertices[:, 2].min() for f in fine) - 1e-9, (lvl, m.id)


@pytest.mark.parametrize("level", [1, 2])
def test_fr_as_1_waterfall_regrid_cells(model, level):
    floor = lambda x, y, s, h: cell_floor(model.context, x, y, s, h)[0]
    floor1 = lambda x, y, s, h: float(cell_floor(model.context, float(x), float(y), s, h)[0])
    for st in model.structures:
        for obj in st.waterfall:
            coarse, fine = L.regrid(obj, L.LOD_CELL[level], floor)
            assert coarse.cell == pytest.approx(L.LOD_CELL[level])
            f = round(coarse.cell / obj.cell)
            kept = {(c.i, c.j, c.bottom, c.top) for c in (fine.cells if fine else [])}
            for c in obj.cells:
                if (c.i, c.j, c.bottom, c.top) in kept:
                    continue
                cover = [k for k in coarse.cells if (k.i, k.j) == (c.i // f, c.j // f)
                         and k.bottom <= c.bottom + 1e-12 and k.top >= c.top - 1e-12]
                assert cover, (obj.id, c)
            ca, sa = math.cos(obj.heading), math.sin(obj.heading)
            for k in coarse.cells:  # FR-SG-8 over the larger footprint
                a, b = (k.i + 0.5) * coarse.cell, (k.j + 0.5) * coarse.cell
                fl = floor1(obj.x + a * ca - b * sa, obj.y + a * sa + b * ca, coarse.cell, obj.heading)
                assert not math.isfinite(fl) or k.bottom >= fl - 1e-9, (obj.id, k)


def test_fr_sg_8_merge_that_would_undercut_floor_keeps_fine_cells(model):
    obj = next(o for st in model.structures for o in st.waterfall if o.kind == "cabinet")
    floor = lambda x, y, s, h: cell_floor(model.context, x, y, s, h)[0]
    _, fine = L.regrid(obj, 1.0, floor)
    assert fine is not None and fine.cell == obj.cell
    assert {(c.i, c.j) for c in fine.cells} == {(c.i, c.j) for c in obj.cells if c.bottom == 0.0}
    assert all(c.j >= 2 for c in obj.cells if c.bottom > 0.0)


def test_fr_as_1_levels_deterministic(model):
    for lvl in (1, 2, 3):
        a, b = generate(model, lod=lvl), generate(model, lod=lvl)
        assert [m.id for m in a] == [m.id for m in b]
        for x, y in zip(a, b, strict=True):
            assert x.vertices.tobytes() == y.vertices.tobytes() and x.faces.tobytes() == y.faces.tobytes()


def test_realtime_profile_embeds_span_members_only(model):
    ana = {m.id: m for m in generate(model)}
    rt = {m.id: m for m in generate(model, profile="realtime")}
    assert ana.keys() == rt.keys()
    for k, m in rt.items():
        a = ana[k]
        if m.part in L.EMBED_PARTS and m.layer == "S3":
            axis = _long_axis(a)
            grow = np.ptp(m.vertices @ axis) - np.ptp(a.vertices @ axis)
            assert 2 * L.EMBED - 1e-6 <= grow <= 4 * L.EMBED, k  # slanted diagonal caps reach further
            across = [d for d in np.eye(3) if abs(d @ axis) < 1e-6]
            for d in across:  # never thicker across the member
                assert np.ptp(m.vertices @ d) == pytest.approx(np.ptp(a.vertices @ d), abs=1e-9), k
        elif m.part != "waterfall":
            assert _vset(m) == _vset(a), k  # same body, boxes only turned so uv0 runs along them


def _vset(m):
    return {tuple(v) for v in np.round(m.vertices, 9)}


def _long_axis(m):
    """The member direction: the principal axis of its vertices with the largest spread."""
    v = m.vertices - m.vertices.mean(0)
    _, vec = np.linalg.eigh(v.T @ v)
    return vec[:, -1]


def test_fr_as_4_realtime_uv0_runs_along_members(model):
    for m in generate(model, profile="realtime"):
        if m.part not in ("chord", "strut", "web", "panel", "support_leg"):
            continue
        axis = _long_axis(m)
        side = np.abs(np.cross(m.vertices[m.faces[:, 1]] - m.vertices[m.faces[:, 0]],
                               m.vertices[m.faces[:, 2]] - m.vertices[m.faces[:, 0]]) @ axis) < 1e-9
        assert np.ptp(m.uv0[side][..., 0]) == pytest.approx(np.ptp(m.vertices @ axis), rel=1e-3), m.id


def test_fr_as_1_generate_levels_matches_generate(model):
    from signer.solids import generate_levels

    for profile in ("analytic", "realtime"):
        got = generate_levels(model, profile=profile)
        for lvl in (1, 2, 3):
            want = generate(model, profile=profile, lod=lvl)
            assert [m.id for m in got[lvl]] == [m.id for m in want]
            for a, b in zip(got[lvl], want, strict=True):
                assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
