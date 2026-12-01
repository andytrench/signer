"""The synthetic scene samples what airborne lidar would see (FR-EV-1a, FR-EV-6)."""

import numpy as np

from signer.model import parts as P
from signer.model.synthetic import make_scene


def test_vehicles_seen_in_one_strip_only():
    sc = make_scene()
    p = sc.points
    for v in sc.vehicles:
        d = np.hypot(p.x - v["x"], p.y - v["y"])
        near = (d < 1.0) & (p.z > v["z1"] - 0.3) & (p.z < v["z1"] + 0.3)
        strips = set(np.unique(p.point_source_id[near]).tolist())
        assert strips == {v["strip"] + 1}, (v["id"], strips)


def test_structures_have_returns_and_some_vertical_faces():
    sc = make_scene()
    xyz = sc.points.xyz
    for st in sc.truth.structures:
        prisms = P.structure_prisms(st)
        near = np.zeros(len(xyz), bool)
        for pr in prisms:
            lo, hi = pr.bounds()
            box = np.all((xyz >= lo - 0.05) & (xyz <= hi + 0.05), axis=1)
            idx = np.flatnonzero(box)
            if len(idx):
                near[idx[pr.signed_distance(xyz[idx]) < 0.05]] = True
        assert near.sum() > 20, st.id
    panel_pts = 0
    truss = sc.truth.structure("syn_truss")
    for pr in P.structure_prisms(truss):
        if pr.part == "panel":
            lo, hi = pr.bounds()
            box = np.all((xyz >= lo - 0.05) & (xyz <= hi + 0.05), axis=1)
            panel_pts += int(box.sum())
    assert panel_pts > 10


def test_deterministic():
    a = make_scene.__wrapped__(seed=0)
    b = make_scene()
    assert np.array_equal(a.points.z, b.points.z)
