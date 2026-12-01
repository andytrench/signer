"""Stages 2 and 3 on the synthetic scene (FR-PN-2, FR-PN-3, FR-SG-9, FR-EV-1 to FR-EV-6, AC-H8, AC-H9, D-011)."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import signer.evidence as ev
from signer.evidence.faces import find_faces
from signer.evidence.types import Label
from signer.model.points import PointSet
from signer.model.schema import Exclusion
from signer.model.synthetic import HALF_WIDTH, ground_z_so, road_point
from signer.rules.book import default_book

STRUCTURES = ("syn_truss", "syn_tube", "syn_unk_oh", "syn_unk_rs")
VEHICLES = ("truck_s1", "car_s2", "truck_b")


def _open_samples(scene, n=20000, clear=3.0):
    rng = np.random.default_rng(1)
    s = rng.uniform(5.0, 445.0, n)
    o = rng.uniform(-55.0, 55.0, n)
    xy = road_point(s, o)
    p = scene.points
    obj = p.classification != 2
    d, _ = cKDTree(np.column_stack([p.x[obj], p.y[obj]])).query(xy)
    keep = d > clear
    return xy[keep], s[keep], o[keep]


def test_FR_PN_2_surface_matches_road_and_ground(scene, evidence_run):
    e, _ = evidence_run
    xy, s, o = _open_samples(scene)
    err = e.context.surface.bilinear(xy[:, 0], xy[:, 1]) - ground_z_so(s, o)
    assert math.sqrt(float(np.mean(err ** 2))) < 0.1
    road = np.abs(o) <= HALF_WIDTH
    assert math.sqrt(float(np.mean(err[road] ** 2))) < 0.1


def test_FR_PN_2_surface_without_vendor_ground(scene):
    p = scene.points
    q = PointSet(p.x, p.y, p.z, p.intensity, p.return_number, p.number_of_returns,
                 np.ones_like(p.classification), p.scan_angle, p.gps_time, p.point_source_id)
    from signer.evidence.surface import reference_surface

    grid, flags = reference_surface(q, 1.0)
    assert "FR-PN-2:no_ground_class" in flags
    xy, s, o = _open_samples(scene)
    err = grid.bilinear(xy[:, 0], xy[:, 1]) - ground_z_so(s, o)
    assert math.sqrt(float(np.mean(err ** 2))) < 0.1


def test_FR_SG_9_envelope_and_floor(scene, evidence_run):
    e, _ = evidence_run
    ctx = e.context
    book = default_book()
    env, surf, floor = ctx.envelope.array(), ctx.surface.array(), ctx.floor.array()
    assert np.all(np.isfinite(surf))
    margin = book.value("waterfall.envelope_margin")
    for o, want in ((0.0, 1.0), (HALF_WIDTH + margin - 1.0, 1.0), (HALF_WIDTH + margin + 1.0, 0.0), (40.0, 0.0)):
        x, y = road_point(np.array([200.0]), np.array([o]))[0]
        assert ctx.envelope.sample([x], [y])[0] == want, o
    on = env > 0.5
    assert np.allclose(floor[on] - surf[on], book.value("waterfall.floor"), atol=1e-3)
    assert np.allclose(floor[~on] - surf[~on], book.value("waterfall.floor_roadside"), atol=1e-3)
    assert "waterfall.floor" in ctx.floor_rule_ids and "waterfall.floor_roadside" in ctx.floor_rule_ids


def test_FR_PN_2_has_per_point(scene, evidence_run):
    e, _ = evidence_run
    p = scene.points
    assert e.has.shape == (len(p),) and np.all(np.isfinite(e.has))
    g = p.classification == 2
    assert abs(float(np.median(e.has[g]))) < 0.05


def test_AC_H9_FR_EV_1_vehicles_excluded(evidence_run, truth):
    e, _ = evidence_run
    for vid in VEHICLES:
        m = truth[vid]
        lab = e.label[m]
        cand = lab[(lab != Label.UNASSIGNED) & (lab != Label.GROUND)]
        assert len(cand) > 0.9 * m.sum(), vid
        assert np.all(np.isin(cand, [Label.VEHICLE, Label.TRANSIENT])), (vid, np.bincount(cand))
        assert not np.any(lab == Label.STATIC), vid


def test_FR_EV_1a_vehicles_transient_by_strip(evidence_run, truth):
    e, _ = evidence_run
    for c in e.excluded:
        if c.label in (Label.VEHICLE, Label.TRANSIENT) and len(c.index) > 40:
            assert c.features["transient"] == 1.0


@pytest.mark.parametrize("sid", STRUCTURES)
def test_AC_H8_FR_EV_1b_structures_static(evidence_run, truth, sid):
    e, _ = evidence_run
    m = truth[sid] & (e.has >= 0.3)
    assert (e.label[m] == Label.STATIC).mean() >= 0.98, (sid, np.bincount(e.label[m]))
    ids = {c.id for c in e.static}
    owners = {c.id for c in e.static + e.excluded if np.any(m[c.index])}
    assert owners <= ids, sid


def test_static_points_are_real_structures(evidence_run, truth):
    e, _ = evidence_run
    real = np.any([truth[s] for s in STRUCTURES], axis=0)
    st = e.label == Label.STATIC
    assert real[st].mean() >= 0.99


def test_FR_EV_3_tree_is_vegetation(evidence_run, truth):
    e, _ = evidence_run
    assert (e.label[truth["tree"]] == Label.VEGETATION).mean() >= 0.95


def test_FR_EV_5_wire_is_wire(evidence_run, truth):
    e, _ = evidence_run
    assert (e.label[truth["wire"]] == Label.WIRE).mean() >= 0.95
    wires = [c for c in e.excluded if c.label == Label.WIRE]
    assert wires and max(c.features["length"] for c in wires) > 30.0


def test_FR_EV_2_cluster_fields(scene, evidence_run):
    e, _ = evidence_run
    allc = e.static + e.excluded
    seen = np.zeros(len(scene.points), dtype=bool)
    for c in allc:
        assert c.id.startswith("sgcl_")
        assert np.all(np.diff(c.index) > 0)
        assert not seen[c.index].any()
        seen[c.index] = True
        assert c.band in ("overhead", "roadside")
        assert (c.band == "overhead") == (c.envelope_share >= 0.5)
        assert c.has_min <= c.has_max and 0.0 <= c.manmade <= 1.0
        assert np.all(e.label[c.index] == c.label)
        for k in ("linearity", "planarity", "scatter", "multi_return", "footprint_width", "footprint_length",
                  "covered_share", "nonpersistent_share"):
            assert k in c.features
    assert len({c.id for c in allc}) == len(allc)
    assert np.all(seen == ((e.label != Label.UNASSIGNED) & (e.label != Label.GROUND)))
    assert e.label.dtype == np.int8


def test_AC_H8_exclusions(evidence_run):
    e, _ = evidence_run
    ex = e.exclusions()
    assert len(ex) == len(e.excluded) and all(isinstance(x, Exclusion) for x in ex)
    reasons = {x.reason for x in ex}
    assert {"vehicle", "vegetation", "wire"} <= reasons


def test_D_011_holdout(evidence_run):
    e, _ = evidence_run
    assert e.holdout.dtype == bool and e.holdout.shape == e.label.shape
    assert not np.any(e.holdout[e.label != Label.STATIC])
    for c in e.static:
        assert e.holdout[c.index].mean() < 1.0, c.id  # a cluster always keeps training points
    big = [c for c in e.static if len(c.index) >= 100]
    assert big
    for c in big:
        assert 0.2 <= e.holdout[c.index].mean() <= 0.45, c.id


def test_FR_PN_3_density_overhead(evidence_run):
    e, _ = evidence_run
    assert e.density_overhead is not None and 0.5 < e.density_overhead < 50


def test_FR_EV_6_faces_on_a_vertical_plane():
    rng = np.random.default_rng(3)
    n = 300
    a = rng.uniform(0, 3.0, n)
    z = rng.uniform(10.0, 12.0, n)
    h = math.radians(30.0)
    face = np.column_stack([5 + a * math.cos(h), 7 + a * math.sin(h), z])
    face[:, :2] += rng.normal(0, 0.02, (n, 2))
    top = np.column_stack([rng.uniform(5, 7, 200), rng.uniform(7, 9, 200), np.full(200, 12.0)])
    patches = find_faces("sgcl_test", np.vstack([face, top]))
    assert len(patches) >= 1
    p = patches[0]
    assert p.points >= 250 and abs(p.width - 3.0) < 0.3 and p.z_max - p.z_min > 1.8
    d = (p.normal_heading - (h - math.pi / 2)) % math.pi
    assert min(d, math.pi - d) < math.radians(5)
    assert find_faces("sgcl_test", np.vstack([face, top])) == patches


def test_FR_EV_6_faces_reference_static_clusters(evidence_run):
    e, _ = evidence_run
    ids = {c.id for c in e.static}
    for f in e.faces:
        assert f.cluster_id in ids and f.width >= 1.0 and f.z_max - f.z_min >= 0.5


def test_AC_H5_deterministic(scene, evidence_run):
    e, _ = evidence_run
    f = ev.run(scene.points, scene.truth.roads, default_book())
    assert np.array_equal(e.label, f.label)
    assert np.array_equal(e.has, f.has)
    assert np.array_equal(e.holdout, f.holdout)
    assert [c.id for c in e.static] == [c.id for c in f.static]
    assert [c.id for c in e.excluded] == [c.id for c in f.excluded]
    assert e.context == f.context and e.faces == f.faces


def test_runtime(evidence_run):
    _, seconds = evidence_run
    assert seconds < 60.0


def test_FR_EV_1a_single_strip_flag(scene):
    p = scene.points
    one = p.take(p.point_source_id == 1)
    e = ev.run(one, scene.truth.roads, default_book())
    assert "FR-EV-1a:single_strip" in e.flags
