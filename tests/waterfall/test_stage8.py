"""Stage 8 waterfall detail on the synthetic scene (FR-WF-1 to FR-WF-8, FR-SG-7 to FR-SG-9, AC-H3, AC-H4, AC-H8,
AC-A10, AC-A11, D-008, D-010, D-011, D-014)."""

import math
from collections import Counter

import numpy as np
import pytest
from _wf_input import box_surface, inject

import signer.waterfall as wf
from signer.evidence.types import Label
from signer.model import parts as P
from signer.model.schema import SignerModel
from signer.model.serialize import dumps, stable_id
from signer.model.synthetic import bracket_truth, road_z_so, to_road
from signer.solids import hang, waterfall_meshes
from signer.solids.floor import BELOW_FLOOR
from signer.waterfall.geometry import in_columns

OVERLAP = 1e-6


def objects(result, sid):
    st = next(s for s in result.structures if s.id == sid)
    return st, st.waterfall


def all_columns(result):
    return [(st.id, pr) for st in result.structures for obj in st.waterfall for pr in P.waterfall_columns(obj, st.id)]


def plan_cover(obj, poly_uv, placement, n=40):
    """Share of a structure-frame plan rectangle (u0, u1, v0, v1) covered by the object's cells."""
    u0, u1, v0, v1 = poly_uv
    uu, vv = np.meshgrid(np.linspace(u0, u1, n + 2)[1:-1], np.linspace(v0, v1, n + 2)[1:-1])
    x, y = placement.to_unit(uu.ravel(), vv.ravel())
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    a, b = c * (x - obj.x) + s * (y - obj.y), -s * (x - obj.x) + c * (y - obj.y)
    cells = {(cl.i, cl.j) for cl in obj.cells}
    i, j = np.floor(a / obj.cell).astype(int), np.floor(b / obj.cell).astype(int)
    return np.array([(int(p), int(q)) in cells for p, q in zip(i, j, strict=True)])


def cell_v(obj, cell, placement) -> tuple[float, float]:
    """A cell's v range in the structure frame (the object's lattice may be offset from it)."""
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    a, b = (cell.i + 0.5) * obj.cell, (cell.j + 0.5) * obj.cell
    _, v = placement.to_local(obj.x + a * c - b * s, obj.y + a * s + b * c)
    return float(v) - obj.cell / 2, float(v) + obj.cell / 2


def test_fr_wf_2_templated_lattice_centred_on_span_axis(bracket_run):
    """FR-WF-2: a templated structure's cells line up with its span, centred on the span axis."""
    r, _, _ = bracket_run
    st, objs = objects(r, "syn_tube")
    for obj in objs:
        assert obj.heading == pytest.approx(st.placement.heading)
        for cell in obj.cells:
            v0, _ = cell_v(obj, cell, st.placement)
            assert (v0 / obj.cell + 0.5) == pytest.approx(round(v0 / obj.cell + 0.5), abs=1e-6)


def edge_problems(mesh) -> list[str]:
    """FR-SV-1, FR-SV-2: every directed edge once, its reverse once."""
    directed = Counter()
    for tri in mesh.faces:
        for k in range(3):
            directed[(int(tri[k]), int(tri[(k + 1) % 3]))] += 1
    bad = [e for e, n in directed.items() if n != 1 or directed.get((e[1], e[0]), 0) != 1]
    return [f"{mesh.id}: edge {bad[0]}"] if bad else []


# ----------------------------------------------------------------- bracket under the tube


@pytest.fixture(scope="session")
def bracket_run(scene, evidence, structures, book):
    tube, br = bracket_truth(scene)
    pts, evd, sts = inject(scene, evidence, structures, "syn_tube", box_surface(tube, br, faces=("top", "u", "v")))
    return wf.run(pts, evd, sts, book, roads=scene.truth.roads), tube, br


def test_fr_wf_5_bracket_children_cover_footprint(bracket_run):
    r, _tube, br = bracket_run
    st, objs = objects(r, "syn_tube")
    assert objs and all(o.parent_id == "syn_tube" and o.kind == "child" for o in objs)
    rect = (br.u - br.du / 2, br.u + br.du / 2, br.v - br.dv / 2, br.v + br.dv / 2)
    covered = np.any([plan_cover(o, rect, st.placement) for o in objs], axis=0)
    assert covered.mean() >= 0.9


def test_fr_wf_5_d010_bracket_attached_to_tube_underside(bracket_run):
    r, tube, _br = bracket_run
    st, objs = objects(r, "syn_tube")
    sp = tube.spans[0]
    under = sp.top_z - sp.depth
    assert st.placement == tube.placement
    from signer.waterfall.geometry import Obstacles

    tube_parts = Obstacles(P.structure_prisms(st))
    attached = central = 0
    for obj in objs:
        for cell in obj.cells:
            v0, v1 = cell_v(obj, cell, st.placement)
            if v0 < sp.depth / 2 and v1 > -sp.depth / 2:  # the cell lies right under the tube
                assert "FR-WF-5:attached" in cell.flags
                underside = tube_parts.over_cell(obj.x, obj.y, obj.heading, obj.cell, cell.i, cell.j)[0][0]
                assert cell.top == pytest.approx(underside, abs=1e-6)
                central += v0 <= 0.0 <= v1 and cell.top == pytest.approx(under, abs=1e-6)
                attached += 1
    assert attached >= 2 and central >= 1


def test_fr_wf_7_bracket_columns_clear_of_tube(bracket_run):
    r, _, _ = bracket_run
    st, objs = objects(r, "syn_tube")
    prisms = P.structure_prisms(st)
    for obj in objs:
        for col in P.waterfall_columns(obj, st.id):
            assert all(P.overlap_depth(col, pr) <= OVERLAP for pr in prisms), col.mesh_id


def test_fr_wf_7_column_through_tube_cut_into_layers(scene, evidence, structures, book):
    """A column with returns below and above the tube becomes two layers: the lower one attached at the
    tube underside, the upper one standing on the tube top. No measured side is dropped (AC-H8)."""
    tube = scene.truth.structure("syn_tube")
    sp = tube.spans[0]
    under = sp.top_z - sp.depth
    loc = [(u, v, z) for u in (-9.15, -8.85) for v in (-0.1, 0.1)
           for z in [*np.arange(under - 1.2, under - 0.35, 0.1), *np.arange(sp.top_z + 0.4, sp.top_z + 0.65, 0.1)]]
    loc = np.array(loc)
    x, y = tube.placement.to_unit(loc[:, 0], loc[:, 1])
    xyz = np.column_stack([x, y, loc[:, 2]])
    pts, evd, sts = inject(scene, evidence, structures, "syn_tube", xyz)
    r = wf.run(pts, evd, sts, book, roads=scene.truth.roads)
    st, objs = objects(r, "syn_tube")
    lu, lv = st.placement.to_local(xyz[:, 0], xyz[:, 1])

    def holds_injected(o, c):
        cu, cv = (c.i + 0.5) * o.cell, (c.j + 0.5) * o.cell
        x0, y0 = o.x + cu * math.cos(o.heading) - cv * math.sin(o.heading), \
            o.y + cu * math.sin(o.heading) + cv * math.cos(o.heading)
        u0, v0 = st.placement.to_local(x0, y0)
        return bool(np.any((np.abs(lu - u0) <= o.cell / 2) & (np.abs(lv - v0) <= o.cell / 2)))

    mine = [c for o in objs for c in o.cells if holds_injected(o, c)]
    lower = [c for c in mine if c.top <= under + 1e-6]
    upper = [c for c in mine if c.bottom >= sp.top_z - 1e-6]
    assert lower and upper and len(lower) == len(upper)
    for c in lower:
        assert "FR-WF-7:cut" in c.flags and "FR-WF-5:attached" in c.flags
        assert c.top == pytest.approx(under, abs=1e-6)
        assert c.bottom < under - 1.2
    for c in upper:
        assert "FR-WF-7:cut" in c.flags and c.bottom == pytest.approx(sp.top_z, abs=0.06)
    covered = np.any([in_columns(xyz, o, 0.1) for o in objs], axis=0)
    assert covered.all()
    assert r.coverage["structures"]["syn_tube"]["cut"] >= 4
    assert r.coverage["unexplained_reasons"]["unlogged"] == 0
    for o in objs:  # FR-WF-5: each object keeps one cell per plan square
        assert len({(c.i, c.j) for c in o.cells}) == len(o.cells)
    prisms = P.structure_prisms(st)
    for o in objs:
        for col in P.waterfall_columns(o, st.id):
            assert all(P.overlap_depth(col, pr) <= OVERLAP for pr in prisms)


# ----------------------------------------------------------------- unknown overhead box


def test_fr_wf_5_unk_oh_unknown_object_top(result, scene):
    _st, objs = objects(result, "syn_unk_oh")
    assert objs and all(o.parent_id is None and o.kind == "unknown" for o in objs)
    box = scene.truth.structure("syn_unk_oh").attachments[0]
    road = float(road_z_so(320.0, 3.0))
    assert road + 6.7 == pytest.approx(box.z - box.dz / 2)
    top = max(c.top for o in objs for c in o.cells)
    assert top == pytest.approx(road + 7.3, abs=0.15)


def test_fr_wf_4_fr_sg_8_unk_oh_cells_follow_hang(result, book):
    _, objs = objects(result, "syn_unk_oh")
    for c in (c for o in objs for c in o.cells):
        ext, bottom, top, _flags = hang(c.bottom_measured, c.top, c.floor, book)
        assert (c.extension, c.bottom, c.top) == pytest.approx((ext, bottom, top), abs=1e-6)
        assert c.over_envelope and c.bottom >= c.floor - 1e-6
        assert c.extension > 0 and "waterfall.hang_max" in c.flags and "waterfall.hang_fade" in c.flags


def test_fr_sg_8_unk_oh_observed_bottom_hangs_diminished(scene, evidence, structures, book):
    """Box bottom at HAS 6.7, floor 5.2: extension 1.0 * clamp(1.5 / 2) = 0.75, bottom about road + 5.95."""
    st = next(s for s in structures if s.id == "syn_unk_oh")
    box = scene.truth.structure("syn_unk_oh").attachments[0]
    pts, evd, sts = inject(scene, evidence, structures, st.id, box_surface(st, box, faces=("top", "u")))
    r = wf.run(pts, evd, sts, book, roads=scene.truth.roads)
    _, objs = objects(r, st.id)
    cells = [c for o in objs for c in o.cells]
    road = float(road_z_so(320.0, 3.0))
    low = min(cells, key=lambda c: c.bottom)
    assert low.bottom_measured == pytest.approx(road + 6.7, abs=0.06)
    assert low.extension == pytest.approx(0.75, abs=0.05)
    assert low.bottom == pytest.approx(road + 5.95, abs=0.1)
    assert max(c.top for c in cells) == pytest.approx(road + 7.3, abs=0.15)


def test_fr_sg_8_ac_h3_no_cell_below_floor_over_envelope(result):
    n = 0
    for st in result.structures:
        for obj in st.waterfall:
            for c in obj.cells:
                n += 1
                if c.over_envelope and c.bottom < c.floor - 1e-6:
                    assert BELOW_FLOOR in c.flags and c.bottom == c.bottom_measured
    assert n > 0


# ----------------------------------------------------------------- unknown roadside pole


def test_fr_wf_5_unk_rs_covers_pole(result, scene, evidence):
    st, objs = objects(result, "syn_unk_rs")
    assert objs and all(o.parent_id is None and o.kind == "unknown" for o in objs)
    pole = P.structure_prisms(scene.truth.structure("syn_unk_rs"))[0]
    assert pole.element_id == "syn_unk_rs_pole"
    static = np.flatnonzero(evidence.label == Label.STATIC)
    xyz = scene.points.xyz[static]
    on_pole = xyz[pole.signed_distance(xyz) < 0.1]
    assert len(on_pole) >= 1
    inside = np.any([in_columns(on_pole, o, 0.0) for o in objs], axis=0)
    assert inside.all()
    meshes = [m for o in objs for m in waterfall_meshes(o, st)]
    assert meshes and min(m.vertices[:, 2].min() for m in meshes) <= on_pole[:, 2].min()


def test_fr_sg_9_unk_rs_floor_is_ground(result, scene):
    _, objs = objects(result, "syn_unk_rs")
    for o in objs:
        c_, s_ = math.cos(o.heading), math.sin(o.heading)
        for c in o.cells:
            assert not c.over_envelope
            a, b = (c.i + 0.5) * o.cell, (c.j + 0.5) * o.cell
            gz = float(scene.ground_z(o.x + a * c_ - b * s_, o.y + a * s_ + b * c_))
            assert abs(c.floor - gz) < 0.3  # floor_roadside 0: the bare earth under the cell


# ----------------------------------------------------------------- solids and overlap


def test_fr_sg_7_waterfall_meshes_closed(result, bracket_run):
    n = 0
    for r in (result, bracket_run[0]):
        for st in r.structures:
            for obj in st.waterfall:
                for m in waterfall_meshes(obj, st):
                    assert not edge_problems(m)
                    n += 1
    assert n >= 3


def test_fr_wf_7_columns_clear_of_templates_and_other_columns(result, bracket_run):
    for r in (result, bracket_run[0]):
        prisms = [pr for st in r.structures for pr in P.structure_prisms(st)]
        cols = all_columns(r)
        for sid, col in cols:
            lo, hi = col.bounds()
            for pr in prisms:
                plo, phi = pr.bounds()
                if np.all(plo < hi) and np.all(phi > lo):
                    assert P.overlap_depth(col, pr) <= OVERLAP, (col.mesh_id, pr.mesh_id)
            for sid2, other in cols:
                if sid2 != sid:
                    assert P.overlap_depth(col, other) <= OVERLAP, (col.mesh_id, other.mesh_id)


# ----------------------------------------------------------------- coverage, vehicles, orphans


def test_fr_wf_8_ac_h8_ac_a11_coverage(result):
    cov = result.coverage
    t = cov["totals"]
    assert t["static_points"] == t["explained_template"] + t["explained_waterfall"] + t["unexplained"]
    assert t["share_explained"] >= 0.98
    assert t["overhead_share_explained"] >= 0.98
    keys = {"residual_points", "cells", "objects", "attached", "cut", "dropped", "below_floor", "thin", "no_training"}
    assert set(cov["structures"]) == {s.id for s in result.structures}
    assert all(set(v) == keys for v in cov["structures"].values())
    assert sum(cov["unexplained_reasons"].values()) == t["unexplained"]


def test_fr_ev_1_ac_h9_no_vehicle_inside_columns(result, scene, evidence):
    veh = np.isin(evidence.label, [Label.VEHICLE, Label.TRANSIENT])
    xyz = scene.points.xyz[veh]
    assert len(xyz)
    for st in result.structures:
        for obj in st.waterfall:
            assert not in_columns(xyz, obj, 0.0).any(), obj.id


def test_fr_wf_6_orphan_cluster_becomes_unknown(scene, evidence, structures, book):
    sts = [s for s in structures if s.id != "syn_unk_oh"]
    cid = next(s for s in structures if s.id == "syn_unk_oh").cluster_ids[0]
    r = wf.run(scene.points, evidence, sts, book, roads=scene.truth.roads)
    new = [s for s in r.structures if "FR-WF-6:orphan" in s.flags]
    assert len(new) == 1
    st = new[0]
    assert st.family == "UNK-OH" and st.cluster_ids == [cid] and st.id == stable_id("st", "UNK-OH", cid)
    (x0, y0), (x1, y1) = scene.truth.roads[0].coords[:2]
    assert st.placement.heading == pytest.approx(math.atan2(y1 - y0, x1 - x0) - math.pi / 2, abs=1e-6)
    assert st.waterfall and all(o.parent_id is None for o in st.waterfall)
    s, o = to_road(st.placement.x, st.placement.y)
    assert st.placement.station == pytest.approx(float(s), abs=0.01)
    assert st.placement.offset == pytest.approx(float(o), abs=0.01)


def test_d008_provenance(result):
    for st in result.structures:
        for obj in st.waterfall:
            assert obj.prov.source.value == "measured"
            assert obj.prov.point_count == sum(c.points for c in obj.cells) > 0
            assert obj.id.startswith("sgwf_")


# ----------------------------------------------------------------- determinism and holdout


def _model(scene, structures):
    return SignerModel(scene.truth.unit, scene.truth.frame, structures=structures)


def test_ac_h5_deterministic(result, scene, evidence, structures, book):
    again = wf.run(scene.points, evidence, structures, book, roads=scene.truth.roads)
    assert dumps(_model(scene, again.structures)) == dumps(_model(scene, result.structures))
    assert again.coverage == result.coverage
    assert all(not s.waterfall for s in structures)  # input untouched


def test_d011_ac_a10_holdout_does_not_change_cells(result, scene, evidence, structures, book):
    import dataclasses

    rng = np.random.default_rng(1)
    static = evidence.label == Label.STATIC
    other = static & (rng.random(len(static)) < 0.3)
    assert (other != evidence.holdout).any()
    r2 = wf.run(scene.points, dataclasses.replace(evidence, holdout=other), structures, book,
                roads=scene.truth.roads)

    def cells(r):
        return sorted((st.id, c.i, c.j) for st in r.structures for o in st.waterfall for c in o.cells)

    assert cells(r2) == cells(result)


def test_runtime_reported(result):
    assert result.runtime < 30.0
