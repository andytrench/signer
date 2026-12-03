"""generate(): profiles, levels of detail and determinism (FR-AS-1, FR-PL-3)."""

import numpy as np
import pytest
from _check import check_mesh, signed_volume

from signer.model.synthetic import make_scene
from signer.solids import generate


@pytest.fixture(scope="module")
def truth():
    return make_scene().truth


def test_fr_pl_3_generate_deterministic(truth):
    a, b = generate(truth), generate(truth)
    assert [m.id for m in a] == [m.id for m in b]
    for x, y in zip(a, b, strict=True):
        for name in ("vertices", "faces", "normals", "uv0", "uv1"):
            assert getattr(x, name).tobytes() == getattr(y, name).tobytes(), (x.id, name)


def test_realtime_profile_same_geometry_for_now(truth):
    a, b = generate(truth), generate(truth, profile="realtime")
    assert [m.id for m in a] == [m.id for m in b]
    with pytest.raises(ValueError):
        generate(truth, profile="nope")


def test_fr_as_1_lod3_envelope_contains_lod0(truth):
    full = generate(truth)
    env = generate(truth, lod=3)
    assert [m.id for m in env] == sorted(f"{st.id}:envelope" for st in truth.structures)
    for m in env:
        check_mesh(m)
        st = truth.structure(m.structure_id)
        parts = [p for p in full if p.structure_id == st.id]
        v = np.vstack([p.vertices for p in parts])
        u, w = st.placement.to_local(v[:, 0], v[:, 1])
        eu, ew = st.placement.to_local(m.vertices[:, 0], m.vertices[:, 1])
        tol = 1e-9
        assert u.min() >= eu.min() - tol and u.max() <= eu.max() + tol
        assert w.min() >= ew.min() - tol and w.max() <= ew.max() + tol
        assert m.vertices[:, 2].min() == pytest.approx(v[:, 2].min())
        assert v[:, 2].max() <= m.vertices[:, 2].max() + tol
        assert signed_volume(m.vertices, m.faces) >= sum(signed_volume(p.vertices, p.faces) for p in parts)


def test_fr_as_1_levels_1_and_2_exist(truth):
    for lod in (1, 2):
        for m in generate(truth, lod=lod):
            check_mesh(m)
    with pytest.raises(ValueError):
        generate(truth, lod=4)
