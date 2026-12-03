"""Templates of the Boston families (D-031): POLE-ARM, OH-CANT, OH-BFLY, GM-LARGE, BB and DMS
enclosures (FR-CL-1, FR-CL-3, FR-FT-1 to FR-FT-5, FR-SG-1, FR-SG-2, FR-SG-6, AC-H1, AC-H3, AC-H4).

Hand-made scenes on a flat surface (z = 0) with a road along x: one static cluster per object,
no holdout. Each family is fitted from its returns; each rejection reason leaves the candidate
`UNK-*` waterfall with the would-be family as its second family (FR-CL-3).
"""

import math

import numpy as np
import pytest

from signer import fit, solids
from signer.evidence.surface import build_context
from signer.evidence.types import Cluster, Evidence, Label
from signer.model import parts as P
from signer.model.frame import Frame
from signer.model.points import PointSet
from signer.model.schema import TEMPLATED, Grid, Hint, Road, SignerModel, UnitRecord
from signer.rules.book import default_book
from signer.validate.gates import gate_h3, gate_h4
from signer.validate.geometry import FastGrid, structure_parts
from signer.validate.solid import check_solid

BOOK = default_book()
ROAD = Road("sgrd_a", [1], "primary", [(-60.0, 0.0), (60.0, 0.0)], 14.0, lanes=4)  # carriageway |y| < 7


def _points(xyz) -> PointSet:
    xyz = np.asarray(xyz, float)
    n = len(xyz)
    z = np.zeros(n)
    i = np.ones(n, dtype=np.int32)
    return PointSet(xyz[:, 0], xyz[:, 1], xyz[:, 2], i, i, i, i, z, z, i)


def _scene(objects, roads):
    xyz = np.vstack(objects)
    pts = _points(xyz)
    ctx, _ = build_context(Grid.from_array(-70.0, -70.0, 1.0, np.zeros((140, 140))), roads, BOOK)
    clusters, k = [], 0
    for obj in objects:
        idx = np.arange(k, k + len(obj))
        o = np.asarray(obj)
        clusters.append(Cluster(f"sgcl_{len(clusters):04d}", idx, Label.STATIC, "roadside", tuple(o.mean(0)),
                                (*o.min(0), *o.max(0)), float(o[:, 2].min()), float(o[:, 2].max()), 0.0, 0.9))
        k += len(obj)
    ev = Evidence(ctx, xyz[:, 2].copy(), np.full(len(xyz), int(Label.STATIC), np.int8), clusters, [])
    return pts, ev


def _run(objects, roads=(ROAD,), hints=()):
    pts, ev = _scene(objects, list(roads))
    structures, _ = fit.run(pts, ev, list(roads), list(hints), BOOK, None)
    assert len(structures) == 1
    return structures[0], pts, ev


# ----------------------------------------------------------------- returns of each kind of object


def _column(x, y, top, base=0.3):
    return [(x + dx, y + dy, z) for z in np.arange(base, top, 0.25) for dx, dy in ((-0.1, 0), (0.1, 0), (0, 0.1))]


def _line(p0, p1, step=0.25, jitter=0.05):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.linalg.norm(p1 - p0) / step) + 1)
    t = np.linspace(0.0, 1.0, n)
    pts = p0[None] + t[:, None] * (p1 - p0)[None]
    return [tuple(p + d) for p in pts for d in ((0, 0, 0), (jitter, 0, -jitter), (-jitter, 0, -jitter))]


def _box(x0, x1, y0, y1, z0, z1, step=0.1):
    """Returns over the top and the four sides of a box (off-nadir faces)."""
    out = []
    for x in np.arange(x0, x1 + 1e-9, step):
        for y in np.arange(y0, y1 + 1e-9, step):
            out.append((x, y, z1))
    for z in np.arange(z0, z1, step):
        for x in np.arange(x0, x1 + 1e-9, step):
            out += [(x, y0, z), (x, y1, z)]
        for y in np.arange(y0, y1 + 1e-9, step):
            out += [(x0, y, z), (x1, y, z)]
    return out


def pole_arm(x=5.0, y=10.0, top=7.0, length=8.0, heads=(4.0, 7.0), pole_top=None, direction=-1, rise=0.0,
             arm_step=0.25):
    """A mast-arm signal pole beside the road, its arm over the lanes toward -y (or +y)."""
    pts = _column(x, y, pole_top if pole_top is not None else top)
    pts += _line((x, y + direction * 0.3, top), (x, y + direction * length, top + rise), step=arm_step)
    for h in heads:
        yy = y + direction * h
        pts += _box(x - 0.15, x + 0.15, yy - 0.15, yy + 0.15, top - 0.25 - 1.0, top - 0.3)
    return np.array(pts)


def _panel(x, y0, y1, z0, z1, step=0.15):
    """A sign face in the plane x = const, along y: off-nadir returns over its height."""
    return [(x, yy, zz) for yy in np.arange(y0, y1 + 1e-9, step) for zz in np.arange(z0, z1 + 1e-9, step)]


def cantilever(x=5.0, y=10.0, top=8.0, length=10.0, panel=(4.0, 7.5), pz=(6.2, 8.6)):
    pts = _column(x, y, top)
    pts += _line((x, y - 0.3, top), (x, y - length, top))
    pts += _panel(x + 0.3, y - panel[1], y - panel[0], *pz)
    return np.array(pts)


def butterfly(top=8.0, length=8.0):
    pts = _column(0.0, 0.0, top)
    for d in (-1, 1):
        pts += _line((0.0, d * 0.3, top), (0.0, d * length, top))
        a, b = sorted((d * 3.0, d * 6.5))
        pts += _panel(0.3, a, b, top - 2.0, top + 0.6)
    return np.array(pts)


def ground_sign(y0=10.0, y1=14.0, top=5.0, bottom=2.5, posts=(11.0, 13.0), x=20.0):
    """A guide sign beside the road, its face across the road (plane x = const)."""
    pts = _panel(x, y0, y1, bottom, top)
    for py in posts:
        pts += _column(x, py, bottom)
    return np.array(pts)


def billboard(y=25.0, half=6.0, top=15.0, height=3.5, depth=1.2, poles=(0.0,), angle=0.0, gap=None):
    """A back-to-back billboard off the road: two faces along x, a monopole under them."""
    pts = []
    for s in (-1, 1):
        a = math.radians(angle / 2) * s  # a V opens from its apex at x = -half
        for u in np.arange(0.0, 2 * half + 1e-9, 0.2):
            for zz in np.arange(top - height, top + 1e-9, 0.2):
                off = s * depth / 2 if angle == 0.0 else 0.0
                pts.append((-half + u * math.cos(a), y + off + u * math.sin(a), zz))
    for px in poles:
        pts += _column(px, y, top - height)
    return np.array(pts)


# ----------------------------------------------------------------- checks shared by every family


def _valid(st, ev, roads=(ROAD,)):
    """AC-H1 (native solid checks, no part overlaps), AC-H3 and AC-H4 on one structure."""
    from signer.complete import overlaps

    for m in solids.structure_meshes(st):
        assert check_solid(m) == [], m.id
    assert overlaps(st) == []
    parts = structure_parts(st, waterfall=False)
    h3 = gate_h3(parts, ev.context, list(roads))
    assert h3.passed, h3.violations
    model = SignerModel(UnitRecord("t", [0, 0, 0, 0]), Frame(-71.0, 42.0), structures=[st])
    h4 = gate_h4(model, {st.id: parts}, FastGrid(ev.context.surface))
    assert h4.passed, h4.violations


def _rejected(st, family, reason):
    assert st.family in ("UNK-OH", "UNK-RS"), st.family
    assert not (st.spans or st.supports or st.panels or st.attachments or st.footings)
    assert f"FR-CL-1:rejected:{reason}" in st.flags, st.flags
    assert st.second_family == family and st.review


def test_D_031_families_are_templated():
    for fam in ("POLE-ARM", "OH-CANT", "OH-BFLY", "GM-LARGE", "BB"):
        assert fam in TEMPLATED
    assert "OH-DMS" not in TEMPLATED  # an enclosure part of its carrier


# ----------------------------------------------------------------- POLE-ARM


def test_FR_FT_1_FR_FT_5_pole_arm_fitted_from_returns():
    st, _, ev = _run([pole_arm()])
    assert st.family == "POLE-ARM", st.flags
    assert [p.part for p in P.structure_prisms(st)].count("pole") == 1
    (su,) = st.supports
    x, y = st.placement.to_unit(su.u, 0.0)
    assert abs(float(x) - 5.0) < 0.2 and abs(float(y) - 10.0) < 0.2  # FR-FT-1: the pole where its returns stand
    (sp,) = st.spans
    assert sp.kind == "arm" and abs(sp.length - 8.0) < 0.4  # arm length from the returns
    assert abs(sp.top_z - 7.0) < 0.1
    heads = sorted(at.u for at in st.attachments if at.kind == "head")
    assert len(heads) == 2 and abs(heads[0] - 4.0) < 0.3 and abs(heads[1] - 7.0) < 0.3
    assert {pr.part for pr in P.structure_prisms(st)} >= {"pole", "node", "arm", "head", "footing"}
    assert sp.prov.source.value == "measured" and "arm.diameter" in sp.prov.rule_ids  # AC-H6
    _valid(st, ev)


def test_FR_SG_10_head_below_the_floor_goes_to_waterfall():
    """Heads hanging below the clearance floor are measured returns, kept as waterfall (AC-H3)."""
    st, _, ev = _run([pole_arm(top=6.2)])
    assert st.family == "POLE-ARM"
    assert not [a for a in st.attachments if a.kind == "head"]
    assert any(f.startswith("FR-SG-10:to_waterfall:") for f in st.flags)
    _valid(st, ev)


def test_FR_CL_1_light_pole_short_high_arm_is_not_a_pole_arm():
    """Light poles are no spec family (D-031): a short arm high up stays UNK-RS."""
    st, _, _ = _run([pole_arm(x=5.0, y=9.0, top=11.5, length=3.0, heads=())])
    _rejected(st, "POLE-ARM", "short_arm")
    assert "FR-CL-1:rejected:arm_height" in st.flags


def test_FR_CL_1_bare_arm_needs_a_head_or_a_signal_hint():
    """A short arm with nothing hanging from it may carry a light (not a spec family): it is a
    POLE-ARM only with a head seen under it, a signal or camera hint (FR-CF-1), or a length of at
    least arm.bare_min."""
    st, _, _ = _run([pole_arm(length=5.5, heads=())])
    _rejected(st, "POLE-ARM", "no_heads")
    hint = Hint("osm:node/1", "traffic_signals", 5.0, 8.0, {"highway": "traffic_signals"})
    st, _, ev = _run([pole_arm(length=5.5, heads=())], hints=[hint])
    assert st.family == "POLE-ARM" and not st.attachments
    assert st.family_confidence > 0.5
    _valid(st, ev)
    st, _, ev = _run([pole_arm(length=8.0, heads=())])
    assert st.family == "POLE-ARM" and not st.attachments


def test_FR_CL_1_arm_height_out_of_range_is_rejected():
    st, _, _ = _run([pole_arm(top=12.5, heads=())])
    _rejected(st, "POLE-ARM", "arm_height")


def test_FR_CL_1_arm_away_from_the_road_is_rejected():
    st, _, _ = _run([pole_arm(y=20.0, direction=1, heads=())])
    _rejected(st, "POLE-ARM", "arm_off_road")


def test_FR_FT_2_sloping_arm_is_rejected():
    st, _, _ = _run([pole_arm(rise=1.6, heads=())])
    _rejected(st, "POLE-ARM", "arm_not_level")


def test_FR_FT_2_sparse_arm_is_rejected():
    st, _, _ = _run([pole_arm(heads=(), arm_step=1.5)])
    _rejected(st, "POLE-ARM", "sparse_arm")


def test_FR_FT_1_upright_stopping_below_its_arm_is_rejected():
    st, _, _ = _run([pole_arm(pole_top=3.5, heads=())])
    _rejected(st, "POLE-ARM", "arm_detached")


def test_D_022_pole_on_a_carriageway_is_rejected():
    side = Road("sgrd_b", [2], "primary", [(-60.0, 10.0), (60.0, 10.0)], 4.0, lanes=1)
    st, _, _ = _run([pole_arm()], roads=(ROAD, side))
    _rejected(st, "POLE-ARM", "support_in_carriageway")


def test_FR_WF_1_template_explaining_too_little_is_rejected():
    """A pole and arm on a big blob of other returns (a building corner) is not a pole-arm."""
    blob = np.array(_box(6.0, 12.0, 12.0, 16.0, 0.5, 6.0, step=0.15))
    st, _, _ = _run([np.vstack([pole_arm(), blob])])
    _rejected(st, "POLE-ARM", "unexplained")


# ----------------------------------------------------------------- OH-CANT and OH-BFLY


def test_FR_FT_3_cantilever_panel_on_the_arm():
    st, _, ev = _run([cantilever()])
    assert st.family == "OH-CANT", st.flags
    (sp,) = st.spans
    assert abs(sp.length - 10.0) < 0.4 and abs(sp.top_z - 8.0) < 0.15
    (pn,) = st.panels
    assert abs(pn.width - 3.5) < 0.6 and abs(pn.top_z - 8.6) < 0.1 and abs(pn.top_z - pn.height - 6.2) < 0.1
    assert pn.side == 1
    _valid(st, ev)


def test_FR_CL_1_butterfly_two_panelled_arms():
    median = (Road("sgrd_n", [3], "motorway", [(-60.0, 9.0), (60.0, 9.0)], 10.0, lanes=2),
              Road("sgrd_s", [4], "motorway", [(-60.0, -9.0), (60.0, -9.0)], 10.0, lanes=2))
    st, _, ev = _run([butterfly()], roads=median)
    assert st.family == "OH-BFLY", st.flags
    (sp,) = st.spans
    assert sp.u_start < -7.0 and sp.u_end > 7.0
    assert sorted(pn.u_center > 0 for pn in st.panels) == [False, True]
    _valid(st, ev, median)


# ----------------------------------------------------------------- GM-LARGE


def test_FR_FT_4_ground_sign_face_and_posts():
    st, _, ev = _run([ground_sign()])
    assert st.family == "GM-LARGE", st.flags
    (pn,) = st.panels
    assert abs(pn.width - 4.0) < 0.3 and abs(pn.top_z - 5.0) < 0.15 and abs(pn.height - 2.5) < 0.3
    assert len(st.supports) == 2
    ys = sorted(float(st.placement.to_unit(su.u, 0.0)[1]) for su in st.supports)
    assert abs(ys[0] - 11.0) < 0.3 and abs(ys[1] - 13.0) < 0.3
    assert {pr.part for pr in P.structure_prisms(st)} >= {"face", "support_leg", "footing"}
    _valid(st, ev)


def test_FR_FT_1_ground_sign_one_post_seen_gets_its_mirror_by_rule():
    st, _, ev = _run([ground_sign(posts=(11.0,))])
    assert st.family == "GM-LARGE"
    assert len(st.supports) == 2
    assert sorted(su.prov.source.value for su in st.supports) == ["measured", "rule"]
    _valid(st, ev)


def test_FR_CL_1_face_with_nothing_under_it_is_not_a_ground_sign():
    st, _, _ = _run([ground_sign(posts=())])
    _rejected(st, "GM-LARGE", "no_post")


def test_FR_CL_1_face_too_wide_for_a_ground_sign():
    st, _, _ = _run([ground_sign(y0=10.0, y1=24.0, posts=(12.0, 20.0))])
    _rejected(st, "GM-LARGE", "face_width")


def test_FR_CL_1_face_too_low_for_a_ground_sign():
    st, _, _ = _run([ground_sign(top=1.8, bottom=0.6, posts=())])
    _rejected(st, "GM-LARGE", "face_height")


def test_FR_CL_1_plate_is_no_face():
    """A horizontal plate on posts (a shelter roof, a parked trailer) is no ground sign or billboard."""
    plate = [(x, y, 3.0) for x in np.arange(18.0, 24.0, 0.2) for y in np.arange(10.0, 13.0, 0.2)]
    plate += _column(18.2, 10.2, 3.0) + _column(23.8, 12.8, 3.0)
    st, _, _ = _run([np.array(plate)])
    assert st.family == "UNK-RS"
    assert not [f for f in st.flags if f.startswith("FR-CL-1:rejected")]


# ----------------------------------------------------------------- BB


def test_FR_FT_4_back_to_back_billboard():
    st, _, ev = _run([billboard()])
    assert st.family == "BB", st.flags
    assert len(st.panels) == 2 and {pn.side for pn in st.panels} == {-1, 1}
    for pn in st.panels:
        assert abs(pn.width - 12.0) < 0.3 and abs(pn.top_z - 15.0) < 0.15 and abs(pn.height - 3.5) < 0.3
        assert pn.kind == "billboard"
    (su,) = st.supports
    x, y = st.placement.to_unit(su.u, 0.0)
    assert abs(float(x)) < 0.3 and abs(float(y) - 25.0) < 0.3
    parts = {pr.part for pr in P.structure_prisms(st)}
    assert parts >= {"face", "frame", "pole", "catwalk", "footing"}  # FR-RD-1
    _valid(st, ev)


def test_FR_CL_1_billboard_over_the_road_is_rejected():
    st, _, _ = _run([billboard(y=4.0)])
    _rejected(st, "BB", "on_road")


def test_FR_CL_1_billboard_without_a_pole_is_rejected():
    st, _, _ = _run([billboard(poles=())])
    _rejected(st, "BB", "no_pole")


def test_FR_CL_1_wall_reaching_the_ground_is_no_billboard():
    st, _, _ = _run([billboard(height=14.0)])
    _rejected(st, "BB", "no_gap")


def test_FR_CL_1_v_billboard_is_not_templated_yet():
    st, _, _ = _run([billboard(angle=40.0)])
    _rejected(st, "BB", "v_faces")


def test_FR_CL_1_billboard_faces_too_far_apart():
    st, _, _ = _run([billboard(depth=4.0)])
    _rejected(st, "BB", "faces_apart")


# ----------------------------------------------------------------- OH-DMS


def _tube_with(extra, top=7.0, half=12.0):
    us = np.arange(-half, half + 1e-9, 0.25)
    pts = [(dv, u, top - abs(dv)) for u in us for dv in (-0.2, 0.0, 0.2)]
    for y in (-11.0, 11.0):
        pts += [(dx, y, z) for z in np.arange(0.3, top - 0.3, 0.25) for dx in (-0.1, 0.1)]
    return np.array(pts + extra)


def _truss_with(extra, top=7.5, bottom=6.0, half=12.0):
    us = np.arange(-half, half + 1e-9, 0.25)
    pts = [(c, u, z) for u in us for c in (-0.8, 0.8) for z in (top, bottom)]
    for y in (-11.0, 11.0):
        pts += [(c + dx, y, z) for c in (-0.8, 0.8) for z in np.arange(0.3, bottom, 0.25) for dx in (-0.1, 0.1)]
    return np.array(pts + extra)


def test_FR_FT_5_dms_enclosure_on_a_sign_bridge():
    """A deep box on the span is an enclosure part of its carrier, not a flat panel (OH-DMS)."""
    box = _box(-1.9, -0.9, 2.0, 6.0, 5.4, 7.0)
    st, _, ev = _run([_truss_with(box)])
    assert st.family == "OH-TRUSS", st.flags
    dms = [a for a in st.attachments if a.kind == "dms"]
    assert len(dms) == 1 and "FR-CL-1:dms_enclosure" in st.flags
    assert 0.6 <= dms[0].dv <= 1.2 and abs(dms[0].du - 4.0) < 0.6
    assert abs(dms[0].z + dms[0].dz / 2 - 7.0) < 0.1
    assert "enclosure" in {pr.part for pr in P.structure_prisms(st)}
    _valid(st, ev)


def test_FR_FT_5_catwalk_plank_is_no_enclosure():
    """A flat plank in front of the span (a catwalk) is deep but not tall: no DMS."""
    plank = [(x, y, 6.0) for x in np.arange(-1.9, -0.9, 0.1) for y in np.arange(-8.0, 8.0, 0.1)]
    st, _, _ = _run([_truss_with(plank)])
    assert st.family == "OH-TRUSS"
    assert not [a for a in st.attachments if a.kind == "dms"]


def test_FR_FT_3_flat_panel_stays_a_panel():
    flat = _panel(-0.3, 2.0, 6.0, 5.8, 7.6)
    st, _, _ = _run([_tube_with([(x, y, z) for x, y, z in flat])])
    assert st.family == "OH-TUBE"
    assert not [a for a in st.attachments if a.kind == "dms"]


# ----------------------------------------------------------------- determinism


@pytest.mark.parametrize("make", [pole_arm, cantilever, ground_sign, billboard])
def test_AC_H5_family_fit_is_deterministic(make):
    a, _, _ = _run([make()])
    b, _, _ = _run([make()])
    assert a == b
