"""Stage 8 returns and objects that are not children of a template: free layers, seams, detached
objects and empty structures, each left out with a logged reason (FR-WF-5, FR-WF-7, FR-PL-2, AC-H1,
AC-H4, AC-H8)."""

import numpy as np
import pytest
from _wf_input import inject
from shapely.geometry import Polygon

import signer.waterfall as wf
from signer.model import parts as P
from signer.waterfall.build import free_layers


def test_fr_wf_7_free_layers_split_at_parts():
    z = np.array([1.0, 1.2, 2.05, 2.5, 3.1, 3.3])
    layers, blocked = free_layers(z, [(2.0, 2.2, 0), (2.1, 2.6, 1), (5.0, 5.5, 2)])
    assert [(lo, hi) for lo, hi, _ in layers] == [(-np.inf, 2.0), (2.6, 5.0)]
    assert [m.nonzero()[0].tolist() for _, _, m in layers] == [[0, 1], [4, 5]]
    assert blocked.nonzero()[0].tolist() == [2, 3]
    layers, blocked = free_layers(z, [])
    assert len(layers) == 1 and layers[0][2].all() and not blocked.any()


def test_fr_wf_3_layer_split_at_an_observed_vertical_gap():
    """A return 5 m below equipment in the same cell: the beam crossed the gap, so two layers."""
    from signer.waterfall.build import split_gaps

    z = np.array([56.9, 62.0, 62.3, 62.8])
    out = split_gaps(z, (-np.inf, np.inf, np.ones(4, bool)), 2.0)
    assert [m.nonzero()[0].tolist() for _, _, m in out] == [[0], [1, 2, 3]]
    assert out[0][1] == out[1][0] == pytest.approx((56.9 + 62.0) / 2)
    assert len(split_gaps(z[1:], (-np.inf, np.inf, np.ones(3, bool)), 2.0)) == 1


def test_fr_pl_2_unknown_on_a_seam_is_logged_out_of_scope(result, scene, evidence, structures, book):
    st = next(s for s in result.structures if s.id == "syn_unk_rs")
    cols = [pr for o in st.waterfall for pr in P.waterfall_columns(o, st.id)]
    xs = np.concatenate([pr.vertices()[:, 0] for pr in cols])
    cut = float(xs.mean())
    x0, y0 = scene.points.x.min() - 10, scene.points.y.min() - 10
    x1, y1 = scene.points.x.max() + 10, scene.points.y.max() + 10
    aoi = Polygon([(x0, y0), (cut, y0), (cut, y1), (x0, y1)] if cut > 0 else [(cut, y0), (x1, y0), (x1, y1), (cut, y1)])
    r = wf.run(scene.points, evidence, structures, book, roads=scene.truth.roads, aoi=aoi)
    assert "syn_unk_rs" not in {s.id for s in r.structures}
    seam = [e for e in r.exclusions if wf.SEAM in e.flags]
    assert {e.id for e in seam} == set(st.cluster_ids)
    assert all(e.reason == "out_of_scope" for e in seam)
    assert {"syn_truss", "syn_tube"} <= {s.id for s in r.structures}  # templated structures never move
    assert r.coverage["unexplained_reasons"]["seam"] > 0 and r.coverage["unexplained_reasons"]["unlogged"] == 0


def test_fr_pl_2_structure_centred_in_a_neighbour_tile_is_logged_out_of_scope(scene, evidence, structures, book):
    """Units overlap (FR-PL-2): a structure is built only by the unit whose tile holds its placement."""
    tube = next(s for s in structures if s.id == "syn_tube")
    r = wf.run(scene.points, evidence, structures, book, roads=scene.truth.roads,
               owns=lambda x, y: np.asarray(x) != tube.placement.x)
    assert "syn_tube" not in {s.id for s in r.structures}
    mine = [e for e in r.exclusions if wf.NEIGHBOUR in e.flags]
    assert {e.id for e in mine} == set(tube.cluster_ids)
    assert all(e.reason == "out_of_scope" for e in mine)
    assert r.coverage["unexplained_reasons"]["neighbour"] > 0 and r.coverage["unexplained_reasons"]["unlogged"] == 0


def test_fr_wf_3_returns_trimmed_by_the_percentiles_are_logged(scene, evidence, structures, book):
    """A dense cell's top and bottom are its 95th and 5th percentiles: the returns beyond them are
    left out as noise with a logged reason (AC-H8), not dropped silently."""
    st = scene.truth.structure("syn_unk_rs")
    at = st.attachments[0]
    u, v = at.u, at.v
    x, y = st.placement.to_unit(np.full(30, u), np.full(30, v))
    p = scene.points
    top = float(p.z[np.hypot(p.x - x[0], p.y - y[0]) < 0.5].max())
    z = np.r_[np.linspace(top + 0.1, top + 0.3, 29), top + 1.0]  # one return 0.7 m over the rest
    pts, evd, sts = inject(scene, evidence, structures, "syn_unk_rs", np.column_stack([x, y, z]))
    r = wf.run(pts, evd, sts, book, roads=scene.truth.roads)
    trimmed = [e for e in r.exclusions if wf.TRIMMED in e.flags]
    assert trimmed and all(e.reason == "noise" and e.point_count == 1 for e in trimmed)
    assert r.coverage["unexplained_reasons"]["trimmed"] == len(trimmed)
    assert r.coverage["unexplained_reasons"]["unlogged"] == 0


def test_fr_pl_2_tile_ownership_is_half_open_in_lonlat():
    from signer.model.frame import Frame

    tile = [-71.06, 42.35, -71.05, 42.36]
    frame = Frame.from_aoi([-71.061, 42.349, -71.049, 42.361])
    owns = wf.tile_owner(frame, tile)
    e = 1e-7
    x, y = frame.to_unit([-71.06 + e, -71.05 + e, -71.055, -71.055, -71.06 - e], [42.355, 42.355, 42.35 + e, 42.36 + e, 42.355])
    assert owns(x, y).tolist() == [True, False, True, False, False]


def test_fr_wf_5_object_off_its_parent_is_its_own_unknown(scene, evidence, structures, book):
    """Residual returns 2.5 m beside the tube at its height touch no part: an UNK structure, not a child."""
    tube = scene.truth.structure("syn_tube")
    sp = tube.spans[0]
    loc = np.array([(u, v, z) for u in np.arange(-3.0, -1.9, 0.1) for v in np.arange(2.5, 3.0, 0.1)
                    for z in (sp.top_z - 0.1, sp.top_z - 0.4)])
    x, y = tube.placement.to_unit(loc[:, 0], loc[:, 1])
    pts, evd, sts = inject(scene, evidence, structures, "syn_tube", np.column_stack([x, y, loc[:, 2]]))
    r = wf.run(pts, evd, sts, book, roads=scene.truth.roads)
    new = [s for s in r.structures if f"{wf.DETACHED}:syn_tube" in s.flags]
    assert len(new) == 1 and new[0].family in ("UNK-OH", "UNK-RS")
    assert all(o.parent_id is None and o.kind == "unknown" for o in new[0].waterfall)
    tube_st = next(s for s in r.structures if s.id == "syn_tube")
    prisms = P.structure_prisms(tube_st)
    for o in tube_st.waterfall:  # every child that stays touches the tube within one cell (D-022)
        assert wf.touches(o, prisms, o.cell)


def test_ac_h1_structure_without_cells_is_logged(scene, evidence, structures, book):
    """An unknown whose returns qualify no cell has nothing to mesh: dropped, its clusters logged."""
    import dataclasses

    sid = "syn_unk_rs"
    st = next(s for s in structures if s.id == sid)
    keep = set(st.cluster_ids)
    one = [dataclasses.replace(c, index=c.index[:1]) if c.id in keep else c for c in evidence.static]
    evd = dataclasses.replace(evidence, static=one, density_overhead=1000.0)
    r = wf.run(scene.points, evd, structures, book, roads=scene.truth.roads)
    assert sid not in {s.id for s in r.structures}
    assert {e.id for e in r.exclusions if wf.NO_CELLS in e.flags} == keep


@pytest.mark.parametrize("flag", ["FR-PL-2:seam", "FR-PL-2:neighbour", "FR-WF-2:no_cells"])
def test_ac_h8_logged_cluster_flags_match_the_gate(flag):
    from signer.validate.gates import LOGGED_CLUSTER, LOGGED_POINT

    assert flag in LOGGED_CLUSTER and set(wf.LOGGED_CLUSTER) == set(LOGGED_CLUSTER)
    assert set(wf.LOGGED_POINT) == set(LOGGED_POINT)
