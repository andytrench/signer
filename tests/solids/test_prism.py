"""Template prisms as meshes: closed, outward, normals and UVs (FR-SG-1, FR-SV-1..6, FR-AS-2..4)."""

import numpy as np
import pytest
from _check import check_mesh

from signer.model import parts as P
from signer.model.provenance import Source
from signer.model.synthetic import make_scene
from signer.solids import generate, prism_mesh


@pytest.fixture(scope="module")
def truth():
    return make_scene().truth


@pytest.fixture(scope="module")
def meshes(truth):
    return generate(truth)


def test_fr_sv_1_to_6_every_truth_mesh_closed_outward(meshes, truth):
    assert {m.structure_id for m in meshes} == {st.id for st in truth.structures}
    for m in meshes:
        check_mesh(m)


def test_fr_dm_2_metadata(meshes, truth):
    by_id = {st.id: st for st in truth.structures}
    for m in meshes:
        st = by_id[m.structure_id]
        assert m.family == st.family
        assert m.id.startswith(f"{m.element_id}:{m.part}")
        assert m.source == Source.MEASURED and m.confidence == 0.9
    rf = {m.material: m.rf_class for m in meshes}
    assert rf["galvanized_steel"] == "conductor"
    assert [m.id for m in meshes] == sorted(m.id for m in meshes)
    assert len({m.id for m in meshes}) == len(meshes)


def test_fr_as_2_triangle_budgets(meshes):
    tris = {}
    for m in meshes:
        tris[m.structure_id] = tris.get(m.structure_id, 0) + m.triangles
    assert tris["syn_truss"] < 40_000
    assert tris["syn_tube"] < 10_000


def _tri_overlap(a, b, eps=1e-9) -> bool:
    """2D triangles' interiors overlap (separating axis test)."""
    for tri in (a, b):
        for i in range(3):
            e = tri[(i + 1) % 3] - tri[i]
            n = np.array([-e[1], e[0]])
            pa, pb = a @ n, b @ n
            if pa.max() <= pb.min() + eps * np.linalg.norm(n) or pb.max() <= pa.min() + eps * np.linalg.norm(n):
                return False
    return True


def test_fr_as_4_uv1_inside_unit_square_and_non_overlapping(meshes):
    for m in meshes:
        if m.part == "waterfall":
            continue
        assert (m.uv1 >= 0).all() and (m.uv1 <= 1).all(), m.id
        n = len(m.uv1)
        for x in range(n):
            for y in range(x + 1, n):
                assert not _tri_overlap(m.uv1[x], m.uv1[y]), (m.id, x, y)


def test_fr_as_4_uv0_in_metres(truth):
    st = truth.structure("syn_tube")
    tube = next(pr for pr in P.structure_prisms(st) if pr.part == "tube")
    m = prism_mesh(tube, st)
    k = len(tube.profile)
    side = m.uv0[: 2 * k]
    length = np.ptp((tube.vertices() - tube.origin) @ tube.w)
    perimeter = np.linalg.norm(np.roll(tube.profile, -1, 0) - tube.profile, axis=1).sum()
    assert np.ptp(side[:, :, 0]) == pytest.approx(length)
    assert np.ptp(side[:, :, 1]) == pytest.approx(perimeter)


def test_fr_as_3_tube_normals_radial_caps_flat(truth):
    st = truth.structure("syn_tube")
    tube = next(pr for pr in P.structure_prisms(st) if pr.part == "tube")
    m = prism_mesh(tube, st)
    k = len(tube.profile)
    side = m.faces[: 2 * k]
    pos = m.vertices[side]
    rel = pos - tube.origin
    radial = rel - (rel @ tube.w)[..., None] * tube.w
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    assert np.allclose(m.normals[: 2 * k], radial, atol=1e-9)
    caps = m.normals[2 * k:]
    assert np.allclose(np.abs(caps @ tube.w), 1.0)
    assert np.allclose(np.linalg.norm(m.normals, axis=-1), 1.0)


def test_fr_as_3_box_normals_flat(meshes):
    m = next(m for m in meshes if m.part == "chord")
    tri = m.vertices[m.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    assert np.allclose(m.normals, fn[:, None, :])
