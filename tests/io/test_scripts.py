"""Offline parts of scripts/fetch_fixtures.py and scripts/find_sites.py (FR-IN-1, FR-IN-5, FR-PL-1)."""

import importlib.util
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml
from pyproj import Geod, Transformer

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"scripts_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


ff = _load("fetch_fixtures")
fs = _load("find_sites")

AOI = [-71.30, 42.30, -71.29, 42.31]
SITES = """\
# real sites
sites:
  ma_a:
    aoi_lonlat: [-71.30, 42.30, -71.29, 42.31]
    lidar:
      ept: https://example.invalid/a/ept.json
      name: MA_CentralEastern_1_2021
      year: 2021
      quality_level: QL1
    lidar_sha256: ''
    osm_sha256: 'abc'  # pinned
  ma_b:
    aoi_lonlat: [-71.10, 42.40, -71.09, 42.41]
    lidar: {ept: https://example.invalid/b/ept.json, name: X, year: 2019, quality_level: QL2}
    lidar_sha256: ''
    osm_sha256: ""
"""


# ----------------------------------------------------------------- fetch_fixtures


def test_fr_in_1_pdal_pipeline_crops_ept_in_3857(tmp_path):
    out = tmp_path / "lidar.laz"
    p = ff.pdal_pipeline("https://example.invalid/ept.json", AOI, out, "EPSG:3857+5703")
    reader, writer = p["pipeline"]
    assert reader["type"] == "readers.ept" and reader["filename"] == "https://example.invalid/ept.json"
    assert writer == {"type": "writers.las", "filename": str(out), "compression": "laszip", "minor_version": 4,
                      "dataformat_id": 6, "a_srs": "EPSG:3857+5703", "forward": "all"}
    nums = [float(v) for v in reader["bounds"].replace("(", "").replace(")", "").replace("[", "").replace("]", "")
            .split(",")]
    xmin, xmax, ymin, ymax = nums
    t = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    cx, cy = t.transform([AOI[0], AOI[2]], [AOI[1], AOI[3]])
    assert xmin == pytest.approx(cx[0], abs=1e-3) and xmax == pytest.approx(cx[1], abs=1e-3)
    assert ymin == pytest.approx(cy[0], abs=1e-3) and ymax == pytest.approx(cy[1], abs=1e-3)
    json.dumps(p)


def test_fr_in_1_ept_srs():
    assert ff.ept_srs({"srs": {"authority": "EPSG", "horizontal": "3857", "vertical": "5703"}}) == "EPSG:3857+5703"
    assert ff.ept_srs({"srs": {"authority": "EPSG", "horizontal": "3857"}}) == "EPSG:3857"
    assert ff.ept_srs({"srs": {"wkt": "PROJCS[...]"}}) == "PROJCS[...]"
    assert ff.ept_srs({}) == "EPSG:3857"


def test_fr_in_5_overpass_query_lists_roads_and_hints():
    q = ff.overpass_query(AOI)
    assert q.startswith("[out:json]")
    assert q.rstrip().endswith("out body;\n>;\nout skel qt;")
    bbox = "(42.3000000,-71.3000000,42.3100000,-71.2900000)"
    assert f'way["highway"~"^(motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|' \
           f'secondary_link|tertiary|tertiary_link)$"]{bbox};' in q
    for tag in ('"man_made"="gantry"', '"highway"="toll_gantry"', '"barrier"="toll_booth"',
                '"advertising"="billboard"', '"highway"="speed_camera"', '"man_made"="surveillance"',
                '"highway"="traffic_signals"', '"highway"="street_lamp"'):
        assert f"node[{tag}]{bbox};" in q and f"way[{tag}]{bbox};" in q


def test_fr_pl_3_set_pins_only_fills_empty_and_keeps_order():
    out = ff.set_pins(SITES, "ma_a", {"lidar_sha256": "1" * 64})
    out = ff.set_pins(out, "ma_b", {"lidar_sha256": "2" * 64, "osm_sha256": "3" * 64})
    data = yaml.safe_load(out)["sites"]
    assert list(data) == ["ma_a", "ma_b"]
    assert data["ma_a"]["lidar_sha256"] == "1" * 64 and data["ma_a"]["osm_sha256"] == "abc"
    assert data["ma_b"]["lidar_sha256"] == "2" * 64 and data["ma_b"]["osm_sha256"] == "3" * 64
    changed = [(a, b) for a, b in zip(SITES.splitlines(), out.splitlines(), strict=True) if a != b]
    assert len(changed) == 3
    assert out.splitlines()[0] == "# real sites"
    # a non-empty pin is never overwritten
    assert ff.set_pins(SITES, "ma_a", {"osm_sha256": "9" * 64}) == SITES
    with pytest.raises(KeyError):
        ff.set_pins(SITES, "nope", {"lidar_sha256": "x"})


def test_fr_in_2_unit_config_loads_as_toml(tmp_path):
    p = tmp_path / "sites.yaml"
    p.write_text(SITES)
    entry = ff.load_sites(p)["ma_a"]
    cfg = tomllib.loads(ff.unit_config("ma_a", entry))
    assert cfg["unit"] == {"site_id": "ma_a", "aoi_lonlat": AOI}
    assert cfg["lidar"] == {"path": "data/fixtures/ma_a/lidar.laz", "name": "MA_CentralEastern_1_2021", "year": 2021,
                            "quality_level": "QL1", "sha256": ""}
    assert cfg["vectors"]["osm"] == {"path": "data/fixtures/ma_a/osm.json", "sha256": "abc"}
    assert cfg["roader"] == {"enabled": False, "model": ""}


def test_fr_pl_2_unit_config_carries_the_owned_tile():
    entry = {"aoi_lonlat": [-71.0005, 42.3496, -70.9965, 42.3526], "tile_lonlat": [-71.0, 42.35, -70.997, 42.35225],
             "lidar": {"name": "X", "year": 2021, "quality_level": "QL1"}}
    cfg = tomllib.loads(ff.unit_config("bos_1", entry, source="tests/sites_boston_demo.yaml"))
    assert cfg["unit"]["tile_lonlat"] == entry["tile_lonlat"]
    assert cfg["unit"]["aoi_lonlat"] == entry["aoi_lonlat"]


def test_fr_in_5_osm_crop_keeps_ways_touching_the_aoi_with_all_their_nodes():
    region = {"elements": [
        {"type": "node", "id": 1, "lon": -71.296, "lat": 42.305},
        {"type": "node", "id": 2, "lon": -71.25, "lat": 42.305},
        {"type": "node", "id": 3, "lon": -71.20, "lat": 42.20},
        {"type": "node", "id": 4, "lon": -71.21, "lat": 42.21},
        {"type": "node", "id": 5, "lon": -71.295, "lat": 42.302, "tags": {"man_made": "gantry"}},
        {"type": "node", "id": 6, "lon": -71.20, "lat": 42.20, "tags": {"man_made": "gantry"}},
        {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "motorway"}},
        {"type": "way", "id": 11, "nodes": [3, 4], "tags": {"highway": "primary"}},
    ]}
    out = ff.crop_osm(region, AOI)
    ids = [(e["type"], e["id"]) for e in out["elements"]]
    assert ids == [("node", 1), ("node", 2), ("node", 5), ("way", 10)]
    assert ff.crop_osm(region, AOI) == out


def test_fr_pl_3_main_reads_another_sites_file(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "sites_x.yaml").write_text(SITES)
    monkeypatch.setattr(ff, "fetch_lidar", lambda entry, out: out.write_bytes(b"laz"))
    monkeypatch.setattr(ff, "fetch_osm", lambda entry, out: out.write_text('{"elements": []}'))
    assert ff.main(["--sites", "tests/sites_x.yaml", "--site", "ma_b", "--root", str(tmp_path)]) == 0
    assert yaml.safe_load((tmp_path / "tests" / "sites_x.yaml").read_text())["sites"]["ma_b"]["osm_sha256"]
    assert not (tmp_path / "tests" / "sites.yaml").exists()


def test_fr_pl_3_main_pins_and_writes_config_offline(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "sites.yaml").write_text(SITES)

    def fake_lidar(entry, out):
        out.write_bytes(b"laz")

    def fake_osm(entry, out):
        out.write_text('{"elements": []}')

    monkeypatch.setattr(ff, "fetch_lidar", fake_lidar)
    monkeypatch.setattr(ff, "fetch_osm", fake_osm)
    assert ff.main(["--site", "ma_b", "--root", str(tmp_path)]) == 0
    sites = yaml.safe_load((tmp_path / "tests" / "sites.yaml").read_text())["sites"]
    assert sites["ma_b"]["lidar_sha256"] == ff.sha256_file(tmp_path / "data/fixtures/ma_b/lidar.laz")
    assert sites["ma_a"]["lidar_sha256"] == ""
    cfg = tomllib.loads((tmp_path / "configs/units/ma_b.toml").read_text())
    assert cfg["lidar"]["sha256"] == sites["ma_b"]["lidar_sha256"]
    assert ff.main(["--site", "zz", "--root", str(tmp_path)]) == 2


# ----------------------------------------------------------------- find_sites


def test_fr_pl_1_suggest_aoi_is_300_m_square():
    aoi = fs.suggest_aoi(-71.25, 42.35)
    geod = Geod(ellps="GRS80")
    mid = (aoi[1] + aoi[3]) / 2
    _, _, width = geod.inv(aoi[0], mid, aoi[2], mid)
    _, _, height = geod.inv(-71.25, aoi[1], -71.25, aoi[3])
    assert width == pytest.approx(300.0, abs=0.5)
    assert height == pytest.approx(300.0, abs=0.5)
    assert fs.in_bbox(-71.25, 42.35, aoi)


def _osm_scene():
    """A motorway along lat 42.35 and gantries: a pair 100 m apart, a lone one, one far from the road."""
    lat0 = 42.35
    dlon = 1.0 / (111320 * math.cos(math.radians(lat0)))  # degrees per metre east
    dlat = 1.0 / 111132
    road = list(range(1, 42))  # a node every 0.005 deg so the polyline follows the parallel
    els = [{"type": "node", "id": i, "lon": -71.40 + 0.005 * (i - 1), "lat": lat0} for i in road]
    els += [
        {"type": "way", "id": 10, "nodes": road, "tags": {"highway": "motorway", "ref": "I-90", "name": "Pike"}},
        {"type": "node", "id": 100, "lon": -71.30, "lat": lat0 + 5 * dlat, "tags": {"man_made": "gantry"}},
        {"type": "node", "id": 101, "lon": -71.30 + 100 * dlon, "lat": lat0, "tags": {"highway": "toll_gantry"}},
        {"type": "node", "id": 200, "lon": -71.25, "lat": lat0 + 2 * dlat, "tags": {"man_made": "gantry"}},
        {"type": "node", "id": 300, "lon": -71.22, "lat": lat0 + 500 * dlat, "tags": {"man_made": "gantry"}},
        {"type": "node", "id": 1020, "lon": -71.35, "lat": lat0 + 10 * dlat},
        {"type": "node", "id": 1021, "lon": -71.35 + 10 * dlon, "lat": lat0 + 10 * dlat},
        {"type": "node", "id": 1022, "lon": -71.35 + 10 * dlon, "lat": lat0 + 12 * dlat},
        {"type": "way", "id": 400, "nodes": [1020, 1021, 1022, 1020], "tags": {"man_made": "gantry"}},
        {"type": "node", "id": 500, "lon": -71.0, "lat": lat0, "tags": {"man_made": "gantry"}},
    ]
    return {"elements": els}


def test_fr_pl_1_ranking_pairs_first_and_folds_neighbours():
    ept = (-71.5, 42.2, -71.1, 42.5)
    ranked = fs.shortlist(_osm_scene(), ept)
    ids = [c.id for c in ranked]
    # the pair (node 100 + toll gantry 101) ranks first and is folded into one entry
    assert ids[0] in ("osm:node/100", "osm:node/101")
    assert ranked[0].features == 2 and ranked[0].merged == [("osm:node/101" if ids[0] == "osm:node/100"
                                                              else "osm:node/100")]
    assert ranked[0].road_ref == "I-90" and ranked[0].road_dist < 6.0
    # then single gantries near the road by distance, then the one 500 m off, then outside the EPT
    assert ids[1:] == ["osm:node/200", "osm:way/400", "osm:node/300", "osm:node/500"]
    way = ranked[2]
    assert way.road_dist == pytest.approx(10.6, abs=0.5)
    assert ranked[3].road_dist > 400
    assert ranked[4].in_ept is False and all(c.in_ept for c in ranked[:4])
    for c in ranked:
        assert len(c.aoi_lonlat) == 4 and fs.in_bbox(c.lon, c.lat, c.aoi_lonlat)


def test_fr_pl_3_ranking_is_order_independent():
    a = _osm_scene()
    b = {"elements": list(reversed(a["elements"]))}
    ept = (-71.5, 42.2, -71.1, 42.5)
    assert [c.id for c in fs.shortlist(a, ept)] == [c.id for c in fs.shortlist(b, ept)]


def test_fr_pl_1_ept_bounds_and_query():
    t = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    (x0, x1), (y0, y1) = t.transform([-71.6, -70.9], [42.2, 42.6])
    lon0, lat0, lon1, lat1 = fs.ept_bounds_lonlat({"bounds": [x0, y0, -10, x1, y1, 500]})
    assert np.allclose([lon0, lat0, lon1, lat1], [-71.6, 42.2, -70.9, 42.6], atol=1e-9)
    q = fs.overpass_query(fs.DEFAULT_BBOX)
    assert 'node["man_made"="gantry"](42.2000000,-71.6000000,42.6000000,-70.9000000);' in q
    assert 'way["highway"~"^(motorway|motorway_link|trunk|trunk_link)$"]' in q
    assert q.endswith("out skel qt;")
    assert "inf" in fs.table([fs.Candidate("osm:node/1", "gantry", -71.0, 42.0)])


# ----------------------------------------------------------------- plan_area

pa = _load("plan_area")

AREA = {
    "area": "demo_x",
    "lidar": {"ept": "https://example.invalid/ept.json", "name": "X", "year": 2021, "quality_level": "QL1"},
    "grid": {"lon_step": 0.003, "lat_step": 0.00225, "pad_m": 40.0},
    "corridors": [
        {"id": "p", "a": [-71.0295, 42.3396], "z": [-71.0450, 42.3420], "half_width_m": 120.0},
        {"id": "q", "a": [-71.0400, 42.3410], "z": [-71.0400, 42.3480], "half_width_m": 120.0},
    ],
}


def test_fr_pl_1_tiles_abut_on_a_fixed_lonlat_grid_and_cover_each_corridor():
    import shapely
    from shapely.geometry import box

    tiles = pa.plan(AREA)
    ids = [t["id"] for t in tiles]
    assert ids == sorted(set(ids))
    for t in tiles:
        w, s, e, n = t["tile_lonlat"]
        assert e - w == pytest.approx(0.003) and n - s == pytest.approx(0.00225)
        assert w / 0.003 == pytest.approx(round(w / 0.003)) and s / 0.00225 == pytest.approx(round(s / 0.00225))
    frame, polys = pa.corridor_polygons(AREA)
    union = shapely.union_all([box(*pa.tile_xy(frame, t["tile_lonlat"]).bounds) for t in tiles])
    for poly in polys.values():  # every corridor lies inside the union of its tiles
        assert union.buffer(1.0).contains(poly)
    shared = [t for t in tiles if t["corridors"] == ["p", "q"]]
    assert shared and all(set(t["corridors"]) <= {"p", "q"} for t in tiles)


def test_fr_pl_2_units_overlap_by_the_pad():
    geod = Geod(ellps="GRS80")
    for t in pa.plan(AREA):
        tw, ts, te, tn = t["tile_lonlat"]
        w, s, e, n = t["aoi_lonlat"]
        _, _, dw = geod.inv(w, (s + n) / 2, tw, (s + n) / 2)
        _, _, ds = geod.inv(tw, s, tw, ts)
        assert dw == pytest.approx(40.0, abs=0.5) and ds == pytest.approx(40.0, abs=0.5)
        assert w < tw < te < e and s < ts < tn < n


def test_fr_pl_3_sites_yaml_is_deterministic_and_fetchable(tmp_path):
    text = pa.sites_yaml(AREA, pa.plan(AREA))
    assert text == pa.sites_yaml(AREA, pa.plan(AREA))
    p = tmp_path / "sites.yaml"
    p.write_text(text)
    sites = ff.load_sites(p)
    first = next(iter(sites.values()))
    assert first["lidar_sha256"] == "" and first["osm_sha256"] == ""
    assert first["lidar"]["ept"] == AREA["lidar"]["ept"]
    tomllib.loads(ff.unit_config(next(iter(sites)), first))


# ----------------------------------------------------------------- area_progress

ap_ = _load("area_progress")


def test_d_027_progress_row_reads_a_held_unit(tmp_path):
    unit = tmp_path / "held" / "u1"
    unit.mkdir(parents=True)
    (unit / "meshes.glb").write_bytes(b"x" * 2_000_000)
    (unit / "report.json").write_text(json.dumps({
        "gates": [{"id": "AC-H1", "hard": True, "passed": True, "skipped": False, "violations": []},
                  {"id": "AC-H2", "hard": True, "passed": False, "skipped": False, "violations": ["a"], "summary": "s"},
                  {"id": "AC-A10", "hard": False, "passed": False, "skipped": False, "violations": [], "summary": "t"},
                  {"id": "AC-H7", "hard": True, "passed": False, "skipped": True, "violations": []}],
        "structures": [{"family": "UNK-RS"}, {"family": "OH-TUBE"}, {"family": "UNK-RS"}], "triangles_total": 12}))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "u1.log").write_text("held\nreal 61.4\nuser 3\n")
    row = ap_.unit_row("u1", {"corridors": ["p"], "tile_lonlat": [0, 0, 1, 1]}, tmp_path, logs)
    assert row["state"] == "held" and row["geometry_ok"] is True
    assert [g["gate"] for g in row["hard"]] == ["AC-H2"] and [g["gate"] for g in row["targets"]] == ["AC-A10"]
    assert row["families"] == {"OH-TUBE": 1, "UNK-RS": 2} and row["glb_mb"] == 2.0 and row["seconds"] == 61
    assert row["path"] == "out/held/u1"
    assert ap_.unit_row("u2", {"aoi_lonlat": [0, 0, 1, 1]}, tmp_path, None)["state"] == "not built"


# ----------------------------------------------------------------------- gallery

gl_ = _load("gallery")


def test_gallery_lists_held_units_and_links_them(tmp_path):
    unit = tmp_path / "out" / "held" / "u1"
    (unit / "figures").mkdir(parents=True)
    (unit / "figures" / "plan.png").write_bytes(b"png")
    (unit / "meshes.glb").write_bytes(b"x" * 1_000_000)
    (unit / "report.json").write_text(json.dumps({
        "gates": [{"id": "AC-H2", "hard": True, "passed": False, "skipped": False, "violations": ["a"], "summary": "s"},
                  {"id": "AC-H3", "hard": True, "passed": True, "skipped": False, "violations": []}],
        "structures": [{"family": "OH-TRUSS"}, {"family": "UNK-OH"}]}))
    cfg = tmp_path / "gallery.yaml"
    cfg.write_text(yaml.safe_dump({"real": [{"id": "u1", "name": "One", "build": "out"}],
                                   "synthetic": [{"id": "u2", "build": "out"}]}))
    site = tmp_path / "site"
    assert gl_.main(["--config", str(cfg), "--site", str(site), "--root", str(tmp_path)]) == 0
    cards = json.loads((site / "gallery" / "status.json").read_text())["cards"]
    one, two = cards
    assert (one["section"], one["state"], one["geometry_ok"], one["figure"]) == ("real", "held", True, "plan.png")
    assert one["families"] == {"OH-TRUSS": 1, "UNK-OH": 1} and one["glb_mb"] == 1.0
    assert one["path"] == "gallery/units/u1" and (site / "gallery" / "units" / "u1" / "meshes.glb").is_file()
    assert (two["section"], two["state"], two.get("path")) == ("synthetic", "not built", None)


def test_gallery_reads_the_milestone_table(tmp_path):
    md = tmp_path / "RND_PILOT.md"
    md.write_text("# M\n\n| Milestone | Scope | Status |\n|---|---|---|\n| 1. One | a | Done 2026-12-01 |\n"
                  "| 2. Two | b | Not started |\n\nAfter.\n\n| Gate | Result |\n|---|---|\n| x | y |\n")
    assert gl_.milestones(md) == [{"milestone": "1. One", "scope": "a", "status": "Done 2026-12-01"},
                                  {"milestone": "2. Two", "scope": "b", "status": "Not started"}]
    assert gl_.milestones(tmp_path / "missing.md") == []


# -------------------------------------------------------------------- run_units

ru_ = _load("run_units")


def test_d_027_runner_reads_available_memory_from_vm_stat():
    text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  10.\n"
            "Pages active:  99.\nPages inactive:  20.\nPages speculative:  5.\nPages purgeable:  1.\n")
    assert ru_.parse_vm_stat(text) == 36 * 16384


def test_d_027_runner_sums_the_whole_process_tree():
    table = [(1, 0, 100), (10, 1, 1), (11, 10, 2), (12, 11, 4), (20, 1, 8)]
    assert ru_.tree_rss(10, table) == 7 * 1024


def test_d_027_runner_admits_within_memory_and_always_runs_one():
    gb = ru_.GB
    assert ru_.admit(4 * gb, 16 * gb, 8 * gb, 0, 0, 4)
    assert not ru_.admit(30 * gb, 16 * gb, 8 * gb, 7 * gb, 1, 4)
    assert ru_.admit(40 * gb, 16 * gb, 8 * gb, 7 * gb, 1, 4)
    assert not ru_.admit(400 * gb, 16 * gb, 8 * gb, 0, 4, 4)
    assert ru_.expected_peak("a", {"a": 2 * gb}, 8 * gb, 1.5) == 3 * gb
    assert ru_.expected_peak("b", {"a": 2 * gb, "c": 4 * gb}, 8 * gb, 1.0) == 4 * gb
    assert ru_.expected_peak("b", {}, 8 * gb, 1.0) == 8 * gb
