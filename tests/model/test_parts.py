"""Template decomposition: closed convex prisms that never overlap (FR-SG-1, FR-SG-2, FR-SV-7)."""

from collections import Counter

import numpy as np
import pytest

from signer.model import parts as P
from signer.model.synthetic import make_scene


def _signed_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


@pytest.fixture(scope="module")
def prisms():
    out = []
    for st in make_scene().truth.structures:
        out += P.structure_prisms(st)
    return out


def test_fr_sg_1_prisms_closed_and_outward(prisms):
    for pr in prisms:
        v, f = pr.vertices(), pr.faces()
        edges = Counter()
        for tri in f:
            for i in range(3):
                a, b = int(tri[i]), int(tri[(i + 1) % 3])
                edges[(a, b)] += 1
        for (a, b), n in edges.items():
            assert n == 1 and edges[(b, a)] == 1, pr.mesh_id
        assert _signed_volume(v, f) > 0, pr.mesh_id


def test_fr_sg_2_no_interior_overlap(prisms):
    by_structure = {}
    for pr in prisms:
        by_structure.setdefault(pr.structure_id, []).append(pr)
    for group in by_structure.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                d = P.overlap_depth(group[i], group[j])
                assert d <= 1e-6, (group[i].mesh_id, group[j].mesh_id, d)


def test_fr_sg_2_node_size_rule():
    s = P.truss_node_size(1.8, 30 / 14, 0.15, 0.08)
    assert 0.2 < s < 0.9
    with pytest.raises(ValueError):
        P.truss_node_size(0.3, 2.0, 0.15, 0.08)


def test_signed_distance_inside_outside(prisms):
    pr = next(p for p in prisms if p.part == "panel")
    lo, hi = pr.bounds()
    c = (lo + hi) / 2
    assert pr.signed_distance(c[None, :])[0] < 0
    assert pr.signed_distance((hi + 1.0)[None, :])[0] > 0.9
