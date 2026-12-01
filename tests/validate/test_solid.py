"""FR-SV-1 to FR-SV-6: the native solid checker."""

from __future__ import annotations

import time

import numpy as np
from vhelpers import BOX_F, BOX_V, mesh_of, prism_mesh

from signer.model import parts as P
from signer.model import synthetic as S
from signer.validate import check_solid
from signer.validate.solid import solid_violations


def test_fr_sv_1_to_6_template_prisms_are_valid():
    for st in (S.truss_structure(), S.tube_structure(), S.unknown_overhead(), S.unknown_roadside()):
        for pr in P.structure_prisms(st):
            assert check_solid(prism_mesh(pr)) == [], pr.mesh_id


def test_fr_sv_1_unit_box_is_valid():
    assert check_solid(mesh_of(BOX_V, BOX_F)) == []


def test_fr_sv_1_open_box():
    codes = check_solid(mesh_of(BOX_V, BOX_F[:-2]))
    assert "FR-SV-1:open_edge" in codes


def test_fr_sv_1_empty_mesh():
    assert check_solid(mesh_of(BOX_V, np.zeros((0, 3), int))) == ["FR-SV-1:empty"]


def test_fr_sv_3_flipped_face():
    f = BOX_F.copy()
    f[4] = f[4][::-1]
    assert "FR-SV-3:inconsistent_winding" in check_solid(mesh_of(BOX_V, f))


def test_fr_sv_3_inside_out_box_has_negative_volume():
    codes = check_solid(mesh_of(BOX_V, BOX_F[:, ::-1]))
    assert codes == ["FR-SV-3:negative_volume"]


def test_fr_sv_5_duplicate_vertex():
    v = np.vstack([BOX_V, BOX_V[6] + [0.0004, 0.0, 0.0]])
    f = BOX_F.copy()
    f[f == 6] = 8
    f[5, 1] = 6  # one face keeps the original vertex: the two copies sit 0.4 mm apart
    codes = check_solid(mesh_of(v, f))
    assert "FR-SV-5:duplicate_vertex" in codes


def test_fr_sv_5_t_junction():
    # split the top face's edge 5-6 at its midpoint without splitting the side face that shares it
    v = np.vstack([BOX_V, (BOX_V[5] + BOX_V[6]) / 2])
    f = [tuple(t) for t in BOX_F if tuple(t) not in ((4, 5, 6), (4, 6, 7))]
    f += [(4, 5, 8), (4, 8, 6), (4, 6, 7)]
    codes = check_solid(mesh_of(v, np.array(f)))
    assert "FR-SV-5:t_junction" in codes
    assert "FR-SV-1:open_edge" in codes


def test_fr_sv_5_degenerate_face_and_short_edge():
    v = np.vstack([BOX_V, BOX_V[1] + [0.0, 0.0, 1e-9]])
    f = np.vstack([BOX_F, [[1, 8, 2]]])
    codes = check_solid(mesh_of(v, f))
    assert "FR-SV-5:degenerate_face" in codes
    assert "FR-SV-5:short_edge" in codes


def test_fr_sv_6_two_disjoint_boxes():
    v = np.vstack([BOX_V, BOX_V + [3.0, 0.0, 0.0]])
    f = np.vstack([BOX_F, BOX_F + 8])
    assert check_solid(mesh_of(v, f)) == ["FR-SV-6:multiple_components"]


def test_fr_sv_4_self_intersecting_mesh():
    v = np.vstack([BOX_V, BOX_V + 0.5])
    f = np.vstack([BOX_F, BOX_F + 8])
    codes = check_solid(mesh_of(v, f))
    assert "FR-SV-4:self_intersection" in codes


def test_fr_sv_4_touching_boxes_do_not_intersect():
    # face-to-face contact inside one mesh: two components, but no self-intersection
    v = np.vstack([BOX_V, BOX_V + [1.0, 0.0, 0.0]])
    f = np.vstack([BOX_F, BOX_F + 8])
    codes = solid_violations(mesh_of(v, f))
    assert "FR-SV-4:self_intersection" not in codes


def test_fr_sv_2_pinched_vertex():
    tet_v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    tet_f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    v = np.vstack([tet_v, -tet_v[1:]])  # second tetrahedron mirrored through the shared vertex 0
    f2 = np.where(tet_f == 0, 0, tet_f + 3)[:, ::-1]
    codes = check_solid(mesh_of(v, np.vstack([tet_f, f2])))
    assert "FR-SV-2:nonmanifold_vertex" in codes


def _torus(nu: int, nv: int, R: float = 10.0, r: float = 3.0):
    u = np.arange(nu) * 2 * np.pi / nu
    w = np.arange(nv) * 2 * np.pi / nv
    uu, ww = np.meshgrid(u, w, indexing="ij")
    v = np.column_stack([((R + r * np.cos(ww)) * np.cos(uu)).ravel(), ((R + r * np.cos(ww)) * np.sin(uu)).ravel(),
                         (r * np.sin(ww)).ravel()])
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    c = ((i + 1) % nu) * nv + (j + 1) % nv
    d = i * nv + (j + 1) % nv
    f = np.vstack([np.column_stack([a.ravel(), b.ravel(), c.ravel()]), np.column_stack([a.ravel(), c.ravel(),
                                                                                         d.ravel()])])
    return v, f


def test_fr_sv_40k_triangles_fast():
    v, f = _torus(200, 100)
    assert len(f) == 40_000
    t = time.perf_counter()
    codes = check_solid(mesh_of(v, f))
    assert time.perf_counter() - t < 5.0
    assert codes == []
