"""The support template stays valid on sloped or crowded bases (FR-SG-6, FR-SV-3, FR-SV-7, AC-H1)."""

from types import SimpleNamespace

import numpy as np
import pytest

from signer.complete import overlaps
from signer.fit.template import _fit_footings
from signer.model import parts as P
from signer.model.provenance import Source, measured
from signer.model.schema import Grid, Placement, Span, Structure, Support
from signer.rules.book import default_book

BOOK = default_book()
KW = {"family": "OH-TRUSS", "era": "*"}


def _frame(legs, spacing, slope=0.0):
    """A 20 m truss with supports at u = +-10 on a surface sloping `slope` along v."""
    pl = Placement(0.0, 0.0, 0.0)  # u along x, v along y
    sp = Span("sgsn_f", "truss", -10.0, 10.0, 8.0, 1.5, spacing + 0.5, 12, 0.15, 0.08, 0.5, measured(50))
    st = Structure("sgst_f", "OH-TRUSS", pl, spans=[sp])
    st.supports = [Support(f"sgsp_{k}", u, 0.0, 0.0, 0.3, legs, spacing, measured(5)) for k, u in enumerate((-10, 10))]
    for su in st.supports:
        su.top_z = P.span_bottom(sp)
    surface = Grid.from_array(-20.0, -20.0, 0.25, np.fromfunction(lambda j, i: slope * (-20.0 + 0.25 * j + 0.125),
                                                                   (160, 160)))
    return st, SimpleNamespace(context=SimpleNamespace(surface=surface))


@pytest.mark.parametrize("seen", [None, 0.0])
def test_FR_SV_3_FR_SG_6_footings_have_volume_on_a_cross_slope(seen):
    """Two legs 0.7 m apart on a 1:1 cross slope: every footing top stays above its own ground
    (a seen base between the two grounds is not a footing top for both legs)."""
    st, ev = _frame(2, 0.7, slope=1.0)
    _fit_footings(st, [seen, seen], ev, BOOK, KW)
    heights = [ft.top_z - ft.bottom_z for ft in st.footings]
    assert all(h >= 0.05 for h in heights), heights
    for ft in st.footings:
        su = next(s for s in st.supports if s.id == ft.support_id)
        assert ft.top_z == su.base_z


def test_FR_SV_7_footings_of_close_legs_do_not_overlap():
    st, ev = _frame(2, 0.7)
    _fit_footings(st, [None, None], ev, BOOK, KW)
    assert st.footings and all(ft.dv <= 0.7 + 1e-9 for ft in st.footings)
    assert not [o for o in overlaps(st) if "footing" in o[0] and "footing" in o[1]]


def test_FR_SG_6_seen_base_far_above_ground_is_not_a_footing():
    """Base returns several metres above the ground under the leg are a deck or wall the
    leg passes, not a pedestal: the footing comes by rule."""
    st, ev = _frame(1, 0.0)
    _fit_footings(st, [5.0, 0.6], ev, BOOK, KW)
    a, b = st.footings
    assert a.prov.source == Source.RULE and "FR-SG-6:base_not_a_footing" in a.prov.flags
    assert abs(a.top_z - BOOK.value("footing.height")) < 1e-6
    assert b.prov.source == Source.MEASURED and abs(b.top_z - 0.6) < 1e-9
