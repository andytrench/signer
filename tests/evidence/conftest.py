"""One Evidence run on the synthetic scene per session, plus per-point truth."""

import time

import numpy as np
import pytest

import signer.evidence as ev
from signer.model import parts as P
from signer.model.synthetic import _vehicle_prism, bracket_truth, make_scene, road_point, to_road
from signer.rules.book import default_book

NEAR = 0.1  # m, a return belongs to a truth part within this distance


def _near_prisms(xyz: np.ndarray, prisms) -> np.ndarray:
    hit = np.zeros(len(xyz), dtype=bool)
    for pr in prisms:
        lo, hi = pr.bounds()
        box = np.flatnonzero(np.all((xyz >= lo - NEAR) & (xyz <= hi + NEAR), axis=1))
        if len(box):
            hit[box[pr.signed_distance(xyz[box]) < NEAR]] = True
    return hit


def scene_truth(sc) -> dict[str, np.ndarray]:
    """Boolean masks per truth object over the scene's points (non-ground returns only)."""
    p = sc.points
    xyz = p.xyz
    obj = p.classification != 2
    out = {}
    tube, bracket = bracket_truth(sc)
    for st in sc.truth.structures:
        prisms = P.structure_prisms(st)
        if st.id == tube.id:
            prisms += P.structure_prisms(type(st)(st.id, st.family, st.placement, attachments=[bracket]))
        out[st.id] = _near_prisms(xyz, prisms) & obj
    for v in sc.vehicles:
        out[v["id"]] = _near_prisms(xyz, [_vehicle_prism(v)]) & obj & (p.point_source_id == v["strip"] + 1)
    s, _ = to_road(p.x, p.y)
    tx, ty = road_point(180.0, 22.0)
    d_tree = np.hypot(p.x - tx, p.y - ty)
    out["tree"] = obj & (d_tree < 4.2) & ~np.any(list(out.values()), axis=0)
    out["wire"] = obj & (np.abs(s - 400.0) < 0.2) & (p.number_of_returns == 1) & (p.intensity == 50)
    return out


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def truth(scene):
    return scene_truth(scene)


@pytest.fixture(scope="session")
def evidence_run(scene):
    t = time.perf_counter()
    e = ev.run(scene.points, scene.truth.roads, default_book())
    return e, time.perf_counter() - t
