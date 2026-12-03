"""Shared prototypes for repeated parts (FR-AS-7) and the per-structure uv1 atlas (FR-AS-4)."""

from __future__ import annotations

import itertools

import numpy as np

from signer.assets.instancing import find_prototypes
from signer.solids import generate
from signer.solids.atlas import mesh_side, structure_atlas


def test_fr_as_7_repeated_truss_parts_share_prototypes(model):
    meshes = generate(model, profile="realtime")
    protos, singles = find_prototypes(meshes)
    assert len({m.id for p in protos for m in p.instances} | {m.id for m in singles}) == len(meshes)
    parts = {p.mesh.part for p in protos}
    assert {"node", "chord", "web", "strut"} <= parts
    assert sum(len(p.instances) for p in protos) > len(protos) * 2
    for p in protos:
        assert p.instances[0] is p.mesh and len(p.instances) >= 2
        for m in p.instances:  # translation round trip reproduces the original vertices
            assert np.allclose(p.mesh.vertices + p.translation(m), m.vertices, atol=1e-6, rtol=0)
            assert np.array_equal(p.mesh.faces, m.faces)
            assert np.allclose(p.mesh.normals, m.normals, atol=1e-6)


def test_fr_as_7_prototypes_deterministic_and_keyed_by_slots(model):
    meshes = generate(model, profile="realtime")
    a, _ = find_prototypes(meshes)
    b, _ = find_prototypes(list(reversed(meshes)))
    assert [(p.key, [m.id for m in p.instances]) for p in a] == [(p.key, [m.id for m in p.instances]) for p in b]
    c, _ = find_prototypes(meshes, extra=lambda m: m.id.encode())
    assert c == []


def test_fr_as_4_structure_atlas_squares_do_not_overlap(model):
    meshes = [m for m in generate(model, profile="realtime") if m.structure_id == model.structures[0].id]
    sides = [mesh_side(m.uv1, m.vertices[m.faces]) for m in meshes]
    rects = structure_atlas(sides)
    boxes = []
    for m, (s, ou, ov) in zip(meshes, rects, strict=True):
        uv = m.uv1.reshape(-1, 2) * s + [ou, ov]
        assert uv.min() >= 0 and uv.max() <= 1
        boxes.append((uv.min(0), uv.max(0)))
    for (lo1, hi1), (lo2, hi2) in itertools.combinations(boxes, 2):
        assert np.any(hi1 <= lo2 + 1e-12) or np.any(hi2 <= lo1 + 1e-12)
    # one texel density: scale is proportional to each part's own atlas side
    ratio = [s / side for (s, _, _), side in zip(rects, sides, strict=True)]
    assert np.allclose(ratio, ratio[0])
