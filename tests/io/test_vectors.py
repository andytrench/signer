"""OSM roads and structure hints (FR-IN-5, FR-CF-1)."""

import json

import numpy as np
import pytest

from signer.io import read_osm
from signer.io.vectors import default_lanes, road_width
from signer.model.frame import Frame
from signer.model.serialize import stable_id
from signer.model.synthetic import ROAD_LENGTH, make_scene, road_point
from signer.rules.book import default_book

FRAME = Frame(-71.5, 42.4)


def test_fr_in_5_synthetic_osm_roads_and_gantry_hints():
    s = make_scene()
    roads, hints = read_osm(s.osm, s.frame, default_book())
    assert len(roads) == 1
    r = roads[0]
    assert r.id == stable_id("rd", 500) and r.osm_ids == [500]
    assert r.highway == "motorway" and r.lanes == 4
    assert r.oneway is False  # oneway=no overrides the motorway default
    assert r.width == pytest.approx(4 * 3.66 + 2 * 3.0)
    assert r.width == pytest.approx(s.truth.roads[0].width)
    assert r.prov.source.value == "vector" and r.prov.confidence == 0.7
    assert len(r.coords) == 12

    assert [h.id for h in hints] == ["osm:node/2001", "osm:node/2002"]
    assert all(h.kind == "gantry" for h in hints)
    truss = s.truth.structure("syn_truss").placement
    assert np.hypot(hints[0].x - (truss.x + 2.1), hints[0].y - (truss.y - 2.1)) < 0.05
    gone = road_point(420.0)
    assert np.hypot(hints[1].x - gone[0], hints[1].y - gone[1]) < 0.05
    assert hints[0].tags == {"man_made": "gantry"}


def test_fr_in_5_road_nodes_follow_the_synthetic_road():
    s = make_scene()
    (r,), _ = read_osm(s.osm, s.frame, None)
    xy = np.array(r.coords)
    start, end = road_point(-20.0), road_point(ROAD_LENGTH + 20.0)
    assert np.hypot(*(xy[0] - start)) < 5.0
    assert np.hypot(*(xy[-1] - end)) < 5.0


def _osm():
    lon0, lat0 = FRAME.anchor_lon, FRAME.anchor_lat
    els = [{"type": "node", "id": i, "lon": lon0 + 0.001 * i, "lat": lat0} for i in range(1, 5)]
    els += [
        {"type": "node", "id": 10, "lon": lon0, "lat": lat0 + 0.001, "tags": {"highway": "toll_gantry"}},
        {"type": "node", "id": 11, "lon": lon0, "lat": lat0 + 0.002, "tags": {"advertising": "billboard"}},
        {"type": "node", "id": 12, "lon": lon0, "lat": lat0 + 0.003, "tags": {"man_made": "surveillance"}},
        {"type": "node", "id": 13, "lon": lon0, "lat": lat0 + 0.004, "tags": {"highway": "street_lamp"}},
        {"type": "node", "id": 14, "lon": lon0, "lat": lat0 + 0.005, "tags": {"amenity": "bench"}},
        {"type": "way", "id": 300, "nodes": [3, 4], "tags": {"highway": "trunk", "oneway": "yes"}},
        {"type": "way", "id": 100, "nodes": [1, 2], "tags": {"highway": "motorway_link"}},
        {"type": "way", "id": 200, "nodes": [2, 3], "tags": {"highway": "primary", "lanes": "3", "width": "12.5 m"}},
        {"type": "way", "id": 400, "nodes": [1, 4], "tags": {"highway": "residential"}},
        {"type": "way", "id": 500, "nodes": [1, 2, 3, 1], "tags": {"man_made": "gantry"}},
        {"type": "way", "id": 600, "nodes": [1, 2], "tags": {"highway": "motorway"}},
    ]
    return {"elements": els}


def test_fr_in_5_widths_lanes_oneway_and_hint_kinds(tmp_path):
    p = tmp_path / "osm.json"
    p.write_text(json.dumps(_osm()))
    roads, hints = read_osm(p, FRAME, None)
    by = {r.osm_ids[0]: r for r in roads}
    assert sorted(by) == [100, 200, 300, 600]  # residential is not a road input
    assert [r.id for r in roads] == sorted(r.id for r in roads)
    assert by[100].lanes == 1 and by[100].width == pytest.approx(3.66 + 6.0)
    assert by[200].lanes == 3 and by[200].width == pytest.approx(12.5)
    assert by[300].oneway and by[300].lanes == 2 and by[300].width == pytest.approx(2 * 3.66 + 6.0)
    assert by[600].oneway and by[600].lanes == 2  # motorway implies oneway

    kinds = {h.id: h.kind for h in hints}
    assert kinds == {
        "osm:node/10": "toll_gantry",
        "osm:node/11": "billboard",
        "osm:node/12": "camera",
        "osm:node/13": "street_lamp",
        "osm:way/500": "gantry",
    }
    assert [h.id for h in hints] == sorted(kinds)
    way = next(h for h in hints if h.id == "osm:way/500")
    x, y = FRAME.to_unit([FRAME.anchor_lon + 0.001 * i for i in (1, 2, 3)], [FRAME.anchor_lat] * 3)
    assert way.x == pytest.approx(float(np.mean(x))) and way.y == pytest.approx(float(np.mean(y)))


def test_fr_in_5_default_lanes_and_width():
    assert default_lanes("motorway", True) == 2
    assert default_lanes("trunk", False) == 4
    assert default_lanes("primary_link", True) == 1
    assert default_lanes("tertiary", False) == 2
    assert road_width({"highway": "secondary"}, 2) == pytest.approx(2 * 3.66 + 1.2)


def test_fr_pl_3_read_osm_is_order_independent():
    a = _osm()
    b = {"elements": list(reversed(a["elements"]))}
    ra, ha = read_osm(a, FRAME, None)
    rb, hb = read_osm(b, FRAME, None)
    assert ra == rb and ha == hb


def test_fr_in_5_width_tag_capped_at_layout_width():
    tags = {"highway": "motorway", "width": "30.5"}
    assert road_width(tags, 3) == pytest.approx(3 * 3.66 + 2 * 3.0)
    assert road_width({"highway": "motorway", "width": "18"}, 3) == 18.0
