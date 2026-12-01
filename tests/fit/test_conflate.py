"""Stage 4 on hand-made clusters (FR-CF-1 to FR-CF-4, D-015)."""

from types import SimpleNamespace

import numpy as np
import pytest

from signer.conflate import group, project, resolve_hints, road_ref
from signer.evidence.types import Cluster, Label
from signer.model.points import PointSet
from signer.model.schema import Hint, Placement, Road, Structure
from signer.rules.book import default_book

ROAD = Road("r", [1], "motorway", [(-100.0, 0.0), (100.0, 0.0)], 20.0)


def _line(x0, y0, x1, y1, z, step=0.3):
    n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step) + 1)
    t = np.linspace(0, 1, n)
    return np.column_stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, np.full(n, z)])


def _scene(parts: dict[str, tuple[np.ndarray, str]], extra_ground: np.ndarray | None = None):
    xyz = [p for p, _ in parts.values()]
    if extra_ground is not None:
        xyz.append(extra_ground)
    allp = np.vstack(xyz)
    n = len(allp)
    z = np.zeros(n)
    i = np.zeros(n, dtype=np.int32)
    pts = PointSet(allp[:, 0], allp[:, 1], allp[:, 2], i, i + 1, i + 1, i, z, z, i + 1)
    clusters, k = [], 0
    for cid, (p, band) in sorted(parts.items()):
        idx = np.arange(k, k + len(p))
        k += len(p)
        c = tuple(p.mean(0))
        bbox = (*p.min(0), *p.max(0))
        clusters.append(Cluster(cid, idx, Label.STATIC, band, c, bbox, 1.0, 9.0, 1.0, 0.9))
    ev = SimpleNamespace(static=clusters, holdout=np.zeros(n, dtype=bool), excluded=[])
    return pts, ev


def _groups(cands):
    return sorted(tuple(c.cluster_ids) for c in cands)


def test_FR_CF_4_project_and_road_ref():
    s, o, h, _d = project(ROAD, np.array([10.0, -5.0]), np.array([3.0, -2.0]))
    assert np.allclose(s, [110.0, 95.0]) and np.allclose(o, [3.0, -2.0]) and np.allclose(h, 0.0)
    ref = road_ref([ROAD], 0.0, 4.0)
    assert ref.road_id == "r" and ref.offset == pytest.approx(4.0) and ref.distance == pytest.approx(4.0)


def test_FR_CF_1_plan_link_and_crossing_axis():
    pts, ev = _scene({
        "a_span": (_line(0, -10, 0, 10, 58), "overhead"),
        "b_leg_on_axis": (_line(0, 15, 0, 15.6, 53), "roadside"),  # 5 m past the span end, on its axis
        "c_near": (_line(2, 0, 2.5, 0, 57), "overhead"),  # 2 m from the span in plan
        "d_far": (_line(20, 0, 20.5, 0, 57), "overhead"),
        "e_axis_too_far": (_line(0, 30, 0, 30.6, 53), "roadside"),  # 20 m past the end
    })
    cands = group(pts, ev, [ROAD], [], default_book())
    assert _groups(cands) == [("a_span", "b_leg_on_axis", "c_near"), ("d_far",), ("e_axis_too_far",)]
    assert all(c.road is not None and c.road.road_id == "r" for c in cands)


def test_FR_CF_1_split_along_the_road():
    pts, ev = _scene({
        "a_long": (_line(-20, 5, 0, 5, 58), "overhead"),  # along the road: its axis runs along the road
        "b_axis_7m": (_line(7, 5, 8, 5, 58), "overhead"),  # joins by axis, 7 m gap along the road: split
        "c_axis_5m": (_line(-25, 5, -25.5, 5, 58), "overhead"),  # joins by axis, 4.5 m gap: kept
    })
    cands = group(pts, ev, [ROAD], [], default_book())
    assert _groups(cands) == [("a_long", "c_axis_5m"), ("b_axis_7m",)]


def test_FR_CF_1_holdout_points_are_not_read():
    pts, ev = _scene({"a": (_line(0, 0, 0, 5, 58), "overhead"), "b": (_line(0, 7.5, 0, 8, 58), "overhead")})
    # a's last point at y = 5 is 2.5 m from b; hold it and its neighbours out and the link must vanish
    a = ev.static[0]
    near = a.index[pts.y[a.index] > 4.4]
    ev.holdout[near] = True
    cands = group(pts, ev, [ROAD], [], default_book())
    assert _groups(cands) == [("a",), ("b",)]


def test_FR_CF_2_hint_reasons():
    ground = np.column_stack([np.linspace(40, 50, 30), np.zeros(30), np.full(30, 50.0)])
    pts, ev = _scene({"a": (_line(0, -10, 0, 10, 58), "overhead")}, extra_ground=ground)
    st = Structure("sgst_x", "UNK-OH", Placement(0.0, 0.0, 0.0), cluster_ids=["a"])
    hints = [
        Hint("osm:node/3", "gantry", 5.0, 0.0),  # 5 m from the cluster: matched
        Hint("osm:node/2", "gantry", 45.0, 0.0),  # ground seen there, nothing static: removed
        Hint("osm:node/1", "gantry", 500.0, 0.0),  # outside the lidar: unobserved
    ]
    out = {h.id: h for h in resolve_hints(hints, [st], pts, ev, default_book())}
    assert [h for h in out] == ["osm:node/1", "osm:node/2", "osm:node/3"]
    assert out["osm:node/3"].structure_id == "sgst_x" and st.hint_ids == ["osm:node/3"]
    assert out["osm:node/2"].reason == "removed" and out["osm:node/2"].structure_id is None
    assert out["osm:node/1"].reason == "unobserved"
