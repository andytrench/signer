"""What is not a sign bridge is not templated (FR-CL-1, FR-CL-3, FR-EV-4, FR-FT-1, FR-FT-2, FR-SG-9,
FR-SG-10, AC-H3, D-022).

Hand-made scenes on a flat road along x: one static cluster per object, the travel envelope and
floor from `build_context`, no holdout. A rejected candidate comes back `UNK-OH` with no template
parts, flagged `FR-CL-1:rejected:<reason>`, for the waterfall step (FR-CL-3).
"""

import math

import numpy as np

from signer import fit
from signer.evidence.surface import build_context
from signer.evidence.types import Cluster, Evidence, Label
from signer.fit import checks
from signer.model import parts as P
from signer.model.points import PointSet
from signer.model.provenance import Provenance, measured
from signer.model.schema import Grid, Panel, Placement, Road, Span, Structure, Support
from signer.rules.book import default_book

BOOK = default_book()
FLOOR = BOOK.value("waterfall.floor")
ROAD = Road("sgrd_a", [1], "motorway", [(-60.0, 0.0), (60.0, 0.0)], 14.0, lanes=4)


def _points(xyz) -> PointSet:
    xyz = np.asarray(xyz, float)
    n = len(xyz)
    z = np.zeros(n)
    i = np.ones(n, dtype=np.int32)
    return PointSet(xyz[:, 0], xyz[:, 1], xyz[:, 2], i, i, i, i, z, z, i)


def _scene(objects, roads):
    """One static overhead cluster per object, flat surface at z = 0."""
    xyz = np.vstack(objects)
    pts = _points(xyz)
    surface = Grid.from_array(-70.0, -70.0, 1.0, np.zeros((140, 140)))
    ctx, _ = build_context(surface, roads, BOOK)
    clusters, k = [], 0
    for obj in objects:
        idx = np.arange(k, k + len(obj))
        o = np.asarray(obj)
        clusters.append(Cluster(f"sgcl_{len(clusters):04d}", idx, Label.STATIC, "overhead",
                                tuple(o.mean(0)), (*o.min(0), *o.max(0)), float(o[:, 2].min()),
                                float(o[:, 2].max()), 0.5, 0.9))
        k += len(obj)
    ev = Evidence(ctx, xyz[:, 2].copy(), np.full(len(xyz), int(Label.STATIC), np.int8), clusters, [])
    return pts, ev


def _column(x, y, top, legs=(0.0,)):
    return [(x + dx + lx, y, z) for lx in legs for z in np.arange(0.3, top - 0.3, 0.25) for dx in (-0.1, 0.1)]


def _tube(top=7.0, half=12.0, columns=(-11.0, 11.0), pieces=None, x0=0.0):
    """A level monotube along y over the road, columns at the given y."""
    us = np.arange(-half, half + 1e-9, 0.25)
    if pieces is not None:
        us = us[np.any([(us >= a) & (us <= b) for a, b in pieces], axis=0)]
    pts = [(x0 + dv, u, top - abs(dv)) for u in us for dv in (-0.2, 0.0, 0.2)]
    for y in columns:
        pts += _column(x0, y, top)
    return np.array(pts)


def _truss(top=7.5, bottom=6.0, half=12.0, deck=False):
    us = np.arange(-half, half + 1e-9, 0.25)
    pts = [(c, u, z) for u in us for c in (-0.8, 0.8) for z in (top, bottom)]
    for y in (-11.0, 11.0):
        pts += _column(0.0, y, bottom, legs=(-0.8, 0.8))
    if deck:  # a sheet 10 m along the road over part of the span, just under its top (FR-EV-4)
        pts += [(x, y, top - 0.2) for x in np.arange(-5.0, 5.0 + 1e-9, 0.5) for y in np.arange(-8.0, -2.0, 0.5)]
    return np.array(pts)


def _run(objects, roads=(ROAD,)):
    pts, ev = _scene(objects, list(roads))
    structures, _ = fit.run(pts, ev, list(roads), [], BOOK, None)
    assert len(structures) == 1
    return structures[0]


def _rejected(st, reason):
    assert st.family == "UNK-OH" and st.review
    assert not (st.spans or st.supports or st.panels or st.attachments or st.footings)
    assert f"FR-CL-1:rejected:{reason}" in st.flags, st.flags
    assert "FR-CL-3:unknown" in st.flags
    assert st.second_family in ("OH-TRUSS", "OH-TUBE")


# ----------------------------------------------------------------- controls


def test_FR_CL_1_control_tube_and_truss_are_templated():
    tube = _run([_tube()])
    assert tube.family == "OH-TUBE" and tube.spans and len(tube.supports) == 2
    assert not [f for f in tube.flags if f.startswith("FR-CL-1:rejected")]
    truss = _run([_truss()])
    assert truss.family == "OH-TRUSS" and truss.spans
    assert not [f for f in truss.flags if f.startswith("FR-CL-1:rejected")]


# ----------------------------------------------------------------- before the fit


def test_FR_FT_1_no_support_column_seen_is_not_templated():
    """Both ends only where the span visibly ends: no vertical support was seen."""
    _rejected(_run([_tube(columns=())]), "no_column")


def test_FR_FT_2_span_without_a_continuous_top_member_is_not_templated():
    """Separate pieces in line (roof edges, a row of trees) are not one span member."""
    st = _run([_tube(pieces=[(-12.0, -10.0), (-1.0, 1.0), (10.0, 12.0)])])
    _rejected(st, "no_continuous_top")


def test_FR_CL_1_span_along_its_road_is_not_templated():
    """A sign bridge crosses the road it serves (FR-CF-4); a long member beside and along a short
    road (a wall, a deck edge) is not one, however well it covers the envelope."""
    short = Road("sgrd_s", [2], "primary", [(-14.0, 0.0), (14.0, 0.0)], 10.0, lanes=2)
    xs = np.arange(-22.0, 22.0 + 1e-9, 0.25)
    pts = [(x, 3.0 + dv, 7.0 - abs(dv)) for x in xs for dv in (-0.2, 0.0, 0.2)]
    pts += [(x, 3.0, z) for x in (-23.0, 23.0) for z in np.arange(0.3, 6.7, 0.25)]
    st = _run([np.array(pts)], roads=(short,))
    _rejected(st, "along_road")
    assert st.second_family == "OH-TUBE"


def test_FR_EV_4_deck_sheet_is_not_templated():
    """Returns at the top level wider than classify.deck_width along the road over
    classify.deck_share of the span are a bridge or roof, not a sign bridge."""
    _rejected(_run([_truss(deck=True)]), "deck")


# ----------------------------------------------------------------- after the fit


def test_FR_SG_9_AC_H3_span_below_the_floor_is_not_templated():
    """A sign bridge clears the road: a measured span whose members over the envelope sit
    below the clearance floor is something else (a bridge, a parapet, a ramp)."""
    st = _run([_tube(top=FLOOR + 0.15)])
    _rejected(st, "below_floor")


def test_D_022_support_on_a_carriageway_is_not_templated():
    """A column standing on another road's pavement is not a sign bridge support."""
    side = Road("sgrd_b", [3], "primary", [(-60.0, 13.5), (60.0, 13.5)], 5.0, lanes=1)
    st = _run([_tube(columns=(-11.0, 11.2))], roads=(ROAD, side))
    _rejected(st, "support_in_carriageway")


def test_FR_SG_10_AC_H3_measured_panel_below_the_floor_goes_to_waterfall():
    """A measured panel bottom below the floor is kept as measured returns: the panel leaves
    the template (its returns become waterfall detail flagged FR-SG-8:below_floor), the span stays."""
    _, ev = _scene([_tube()], [ROAD])
    pl = Placement(0.0, 0.0, -math.pi / 2)
    top = 7.0
    sp = Span("sgsn_t", "tube", -12.0, 12.0, top, 0.4, 0.4, 1, 0.0, 0.0, 0.5, measured(50))
    st = Structure("sgst_t", "OH-TUBE", pl, spans=[sp])
    st.supports = [Support(f"sgsp_{k}", u, 0.0, 0.0, 0.5, 1, 0.0, measured(5)) for k, u in enumerate((-12, 12))]
    P.consistent_supports(st)
    low = Panel("sgpn_low", "sign", 0.0, 4.0, top, 3.0, 0.1, -1, 0.2, measured(4), measured(4))
    ok = Panel("sgpn_ok", "sign", 6.0, 3.0, top, 1.0, 0.1, 1, 0.2, measured(4), measured(4))
    st.panels = [low, ok]
    assert checks.reject_reasons(st, ev, [ROAD], BOOK) == []
    assert [pn.id for pn in st.panels] == ["sgpn_ok"]
    assert "FR-SG-10:to_waterfall:sgpn_low" in st.flags


def test_FR_FT_1_leg_shorter_than_the_rule_is_rejected():
    pl = Placement(0.0, 0.0, 0.0)
    sp = Span("sgsn_f", "tube", -10.0, 10.0, 8.0, 0.4, 0.4, 1, 0.0, 0.0, 0.5, measured(50))
    st = Structure("sgst_f", "OH-TUBE", pl, spans=[sp])
    st.supports = [Support(f"sgsp_{k}", u, 0.5, 0.0, 0.5, 1, 0.0, measured(5)) for k, u in enumerate((-10, 10))]
    P.consistent_supports(st)
    assert checks.leg_reasons(st, BOOK) == []
    st.supports[0].base_z = st.supports[0].top_z - 0.2
    assert checks.leg_reasons(st, BOOK) == ["leg_height"]


def test_rejection_is_deterministic():
    a = _run([_tube(columns=())])
    b = _run([_tube(columns=())])
    assert a == b
    assert isinstance(a.prov, Provenance)
