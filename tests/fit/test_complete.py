"""Stage 7 on a hand-made monotube (FR-OC-1, FR-OC-2, FR-SG-10, FR-SV-7)."""

import math
from types import SimpleNamespace

import numpy as np

from signer.complete import complete, overlaps
from signer.model import parts as P
from signer.model.points import PointSet
from signer.model.provenance import Provenance, Source, measured
from signer.model.schema import Attachment, Context, Grid, Panel, Placement, Span, Structure, Support
from signer.rules.book import default_book

ROAD_Z = 50.0
FLOOR = ROAD_Z + 5.2


def _evidence(holdout_n: int = 0):
    ones = np.ones((60, 60))
    ctx = Context(Grid.from_array(-30, -30, 1.0, ones * ROAD_Z), Grid.from_array(-30, -30, 1.0, ones),
                  Grid.from_array(-30, -30, 1.0, ones * FLOOR))
    return SimpleNamespace(context=ctx, holdout=None)


def _points(xyz):
    xyz = np.atleast_2d(np.asarray(xyz, float))
    n = len(xyz)
    z = np.zeros(n)
    i = np.zeros(n, dtype=np.int32)
    return PointSet(xyz[:, 0], xyz[:, 1], xyz[:, 2], i, i + 1, i + 1, i + 2, z, z, i + 1)


def _tube(panel_height: float, bottom_source=Source.RULE) -> Structure:
    pl = Placement(0.0, 0.0, -math.pi / 2)
    top = ROAD_Z + 7.0
    sp = Span("sgsn_t", "tube", -12.0, 12.0, top, 0.6, 0.6, 1, 0.0, 0.0, 0.7, measured(50))
    st = Structure("sgst_t", "OH-TUBE", pl, spans=[sp])
    st.supports = [Support(f"sgsp_{k}", u, ROAD_Z, 0.0, 0.5, 1, 0.0, measured(5)) for k, u in enumerate((-12, 12))]
    P.consistent_supports(st)
    bprov = Provenance(bottom_source, 0.3, rule_ids=["panel.height"]) if bottom_source == Source.RULE else measured(4)
    st.panels = [Panel("sgpn_p", "sign", 3.0, 5.0, top + 1.0, panel_height, 0.1, -1, 0.3, measured(4), bprov)]
    return st


def _panel_point(st, u, z):
    pn = st.panels[0]
    v = pn.side * (pn.v_back + pn.thickness / 2)
    x, y = st.placement.to_unit(u, v)
    return [float(x), float(y), z]


def test_FR_SG_10_rule_panel_bottom_clipped_to_the_floor():
    st = _tube(4.0)  # bottom at top + 1 - 4 = road + 4.0, below the floor
    complete(st, _points([[100, 100, 0]]), _evidence(), default_book(), np.zeros(1, bool))
    pn = st.panels[0]
    assert abs((pn.top_z - pn.height) - FLOOR) < 1e-9
    assert "FR-SG-10:floor" in pn.bottom_prov.flags


def test_FR_SG_10_measured_bottom_kept_and_flagged():
    st = _tube(4.0, Source.MEASURED)
    complete(st, _points([[100, 100, 0]]), _evidence(), default_book(), np.zeros(1, bool))
    pn = st.panels[0]
    assert pn.height == 4.0
    assert "FR-SG-10:below_floor" in pn.bottom_prov.flags


def test_FR_OC_2_free_space_shrinks_a_rule_panel():
    st = _tube(2.0)  # bottom at road + 6.0, above the floor
    pn = st.panels[0]
    seen_z = pn.top_z - 1.5
    pts = _points([_panel_point(st, 3.0, seen_z), _panel_point(st, 3.5, seen_z - 0.2)])
    complete(st, pts, _evidence(), default_book(), np.zeros(2, bool))
    assert abs((pn.top_z - pn.height) - (seen_z + 0.05)) < 1e-9
    assert "FR-RC:free_space" in pn.bottom_prov.flags


def test_FR_OC_2_own_returns_do_not_shrink():
    st = _tube(2.0)
    pn = st.panels[0]
    pts = _points([_panel_point(st, 3.0, pn.top_z - 1.5)])
    complete(st, pts, _evidence(), default_book(), np.ones(1, bool))
    assert pn.height == 2.0 and "FR-RC:free_space" not in pn.bottom_prov.flags


def test_FR_OC_1_rule_panel_reaches_a_catwalk_below_and_never_overlaps_it():
    st = _tube(1.6)  # bottom at top + 1 - 1.6 = road + 6.4
    pn = st.panels[0]
    cw_top = ROAD_Z + 5.8
    st.attachments = [Attachment("sgat_c", "catwalk", 3.0, -(0.3 + 0.45), cw_top - 0.075, 6.0, 0.9, 0.15,
                                 measured(30))]
    complete(st, _points([[100, 100, 0]]), _evidence(), default_book(), np.zeros(1, bool))
    assert abs((pn.top_z - pn.height) - cw_top) < 1e-9
    assert "FR-OC-1:panel_to_catwalk" in pn.bottom_prov.flags
    assert overlaps(st) == []
