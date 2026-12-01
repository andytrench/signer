#!/usr/bin/env python
"""Fetch and pin real-site fixtures (FR-IN-1, FR-IN-2, FR-IN-5, FR-PL-3).

Reads `tests/sites.yaml`:

    sites:
      <site_id>:
        aoi_lonlat: [W, S, E, N]          # degrees, EPSG:4326
        lidar:
          ept: <url of an ept.json>       # e.g. USGS 3DEP public EPT
          name: MA_CentralEastern_1_2021
          year: 2021
          quality_level: QL1
        lidar_sha256: ''                  # pinned by the first fetch
        osm_sha256: ''

For each site it writes, under the repository root:

- `data/fixtures/<site>/lidar.laz`: the EPT cropped to the AOI with the PDAL
  CLI (`readers.ept` with bounds in the EPT's EPSG:3857, `writers.las` with
  laszip compression and the EPT's spatial reference);
- `data/fixtures/<site>/osm.json`: Overpass JSON of the road ways and hint
  features inside the AOI;
- `configs/units/<site>.toml`: the unit config read by `signer.io.load_unit`.

It prints both sha256s and writes them into sites.yaml only where the pins
are empty (the rest of the file is left as is). Existing files are reused
unless --force.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
import yaml
from pyproj import Transformer

OVERPASS_URL = os.environ.get("SIGNER_OVERPASS_URL", "https://overpass-api.de/api/interpreter")
HEADERS = {"User-Agent": "signer-fetch-fixtures/0.1 (research; Overpass etiquette)"}
ROAD_HIGHWAYS = (
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link",
)
HINT_TAGS = (
    ("man_made", "gantry"),
    ("highway", "toll_gantry"),
    ("barrier", "toll_booth"),
    ("advertising", "billboard"),
    ("highway", "speed_camera"),
    ("man_made", "surveillance"),
    ("highway", "traffic_signals"),
    ("highway", "street_lamp"),
)
PIN_KEYS = ("lidar_sha256", "osm_sha256")
ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- pure parts


def load_sites(path: Path) -> dict:
    data = yaml.safe_load(Path(path).read_text()) or {}
    sites = data.get("sites") or {}
    if not isinstance(sites, dict):
        raise TypeError(f"{path}: 'sites' must be a mapping of site id to site")
    return sites


def bounds_3857(aoi_lonlat, samples: int = 8) -> tuple[float, float, float, float]:
    """AOI (W, S, E, N) as an EPSG:3857 bbox (xmin, ymin, xmax, ymax) over corners and edge samples."""
    w, s, e, n = (float(v) for v in aoi_lonlat)
    t = np.linspace(0.0, 1.0, samples + 1)
    lon = np.concatenate([w + (e - w) * t, np.full_like(t, e), e - (e - w) * t, np.full_like(t, w)])
    lat = np.concatenate([np.full_like(t, s), s + (n - s) * t, np.full_like(t, n), n - (n - s) * t])
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat)
    return float(np.min(x)), float(np.min(y)), float(np.max(x)), float(np.max(y))


def ept_srs(ept: dict) -> str:
    """The EPT's spatial reference as a PDAL `a_srs` value."""
    srs = ept.get("srs") or {}
    if srs.get("authority") and srs.get("horizontal"):
        code = f"{srs['authority']}:{srs['horizontal']}"
        return f"{code}+{srs['vertical']}" if srs.get("vertical") else code
    if srs.get("wkt"):
        return srs["wkt"]
    return "EPSG:3857"


def pdal_pipeline(ept_url: str, aoi_lonlat, out_path, a_srs: str = "EPSG:3857") -> dict:
    xmin, ymin, xmax, ymax = bounds_3857(aoi_lonlat)
    return {
        "pipeline": [
            {"type": "readers.ept", "filename": ept_url,
             "bounds": f"([{xmin:.3f}, {xmax:.3f}], [{ymin:.3f}, {ymax:.3f}])"},
            {"type": "writers.las", "filename": str(out_path), "compression": "laszip", "minor_version": 4,
             "dataformat_id": 6, "a_srs": a_srs, "forward": "all"},
        ]
    }


def overpass_query(aoi_lonlat, timeout: int = 180) -> str:
    w, s, e, n = (float(v) for v in aoi_lonlat)
    bbox = f"({s:.7f},{w:.7f},{n:.7f},{e:.7f})"
    lines = [f"[out:json][timeout:{timeout}];", "("]
    lines.append(f'  way["highway"~"^({"|".join(ROAD_HIGHWAYS)})$"]{bbox};')
    for key, value in HINT_TAGS:
        lines.append(f'  node["{key}"="{value}"]{bbox};')
        lines.append(f'  way["{key}"="{value}"]{bbox};')
    lines += [");", "out body;", ">;", "out skel qt;"]
    return "\n".join(lines)


def crop_osm(region: dict, aoi_lonlat) -> dict:
    """An Overpass JSON of a larger region cut to one AOI: tagged nodes inside it, and ways with a
    node inside it together with all their nodes. Elements in (type, id) order."""
    w, s, e, n = (float(v) for v in aoi_lonlat)
    nodes = {el["id"]: el for el in region.get("elements", []) if el.get("type") == "node"}

    def inside(el) -> bool:
        return w <= el["lon"] <= e and s <= el["lat"] <= n

    ways = [el for el in region.get("elements", []) if el.get("type") == "way"
            and any(k in nodes and inside(nodes[k]) for k in el.get("nodes", []))]
    keep = {k for way in ways for k in way["nodes"] if k in nodes}
    keep |= {k for k, el in nodes.items() if el.get("tags") and inside(el)}
    out = [nodes[k] for k in sorted(keep)] + sorted(ways, key=lambda el: el["id"])
    return {"elements": out}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def set_pins(text: str, site: str, pins: dict[str, str]) -> str:
    """Write empty sha256 pins of one site in sites.yaml text; other lines are untouched."""
    lines = text.splitlines(keepends=True)
    start, indent = None, 0
    for i, line in enumerate(lines):
        m = re.match(rf"^(\s*){re.escape(site)}\s*:\s*(#.*)?$", line)
        if m:
            start, indent = i, len(m.group(1))
            break
    if start is None:
        raise KeyError(f"site {site} not found in sites.yaml")
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.strip() and not line.lstrip().startswith("#") and len(line) - len(line.lstrip()) <= indent:
            break
        m = re.match(r"^(\s*)(\w+)\s*:\s*(''|\"\")?\s*(#.*)?$", line.rstrip("\n"))
        if m and m.group(2) in pins:
            comment = f"  {m.group(4)}" if m.group(4) else ""
            eol = "\n" if line.endswith("\n") else ""
            lines[i] = f"{m.group(1)}{m.group(2)}: '{pins[m.group(2)]}'{comment}{eol}"
    return "".join(lines)


def unit_config(site: str, entry: dict, source: str = "tests/sites.yaml") -> str:
    """The configs/units/<site>.toml text for `signer.io.load_unit` (paths relative to the repo root).
    A grid unit's `tile_lonlat` is the tile it owns inside the overlapping AOI (FR-PL-2)."""
    lidar = entry.get("lidar") or {}
    aoi = ", ".join(repr(float(v)) for v in entry["aoi_lonlat"])
    tile = [f"tile_lonlat = [{', '.join(repr(float(v)) for v in entry['tile_lonlat'])}]"] \
        if entry.get("tile_lonlat") else []
    return "\n".join([
        f"# Generated by scripts/fetch_fixtures.py from {source} ({site}).",
        "",
        "[unit]",
        f'site_id = "{site}"',
        f"aoi_lonlat = [{aoi}]",
        *tile,
        "",
        "[lidar]",
        f'path = "data/fixtures/{site}/lidar.laz"',
        f'name = "{lidar.get("name", "")}"',
        f"year = {int(lidar['year'])}" if lidar.get("year") else "# year unknown",
        f'quality_level = "{lidar.get("quality_level", "")}"',
        f'sha256 = "{entry.get("lidar_sha256") or ""}"',
        "",
        "[vectors.osm]",
        f'path = "data/fixtures/{site}/osm.json"',
        f'sha256 = "{entry.get("osm_sha256") or ""}"',
        "",
        "[roader]",
        "enabled = false",
        'model = ""',
        "",
    ])


# ----------------------------------------------------------------- network and subprocess


def pdal_binary() -> str:
    for cand in (shutil.which("pdal"), "/opt/homebrew/bin/pdal"):
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("PDAL CLI not found; install pdal (BSD) and put it on PATH")


def fetch_lidar(entry: dict, out: Path) -> None:
    url = entry["lidar"]["ept"]
    ept = requests.get(url, headers=HEADERS, timeout=60).json()
    pipe = pdal_pipeline(url, entry["aoi_lonlat"], out, ept_srs(ept))
    pfile = out.with_suffix(".pipeline.json")
    pfile.write_text(json.dumps(pipe, indent=2))
    subprocess.run([pdal_binary(), "pipeline", str(pfile)], check=True)


def fetch_osm(entry: dict, out: Path, tries: int = 5) -> None:
    for k in range(tries):  # Overpass answers 429 and 5xx under load
        r = requests.post(OVERPASS_URL, data={"data": overpass_query(entry["aoi_lonlat"])}, headers=HEADERS,
                          timeout=300)
        if r.status_code not in (429, 502, 503, 504) or k == tries - 1:
            break
        time.sleep(15 * (k + 1))
    r.raise_for_status()
    out.write_text(json.dumps(r.json(), indent=1, sort_keys=True) + "\n")


def fetch_site(site: str, entry: dict, root: Path, force: bool, region: dict | None = None) -> dict[str, str]:
    d = root / "data" / "fixtures" / site
    d.mkdir(parents=True, exist_ok=True)
    lidar, osm = d / "lidar.laz", d / "osm.json"
    if force or not lidar.exists():
        print(f"[{site}] cropping EPT into {lidar.relative_to(root)}")
        fetch_lidar(entry, lidar)
    if force or not osm.exists():
        if region is not None:
            print(f"[{site}] cropping the region's Overpass JSON into {osm.relative_to(root)}")
            osm.write_text(json.dumps(crop_osm(region, entry["aoi_lonlat"]), indent=1, sort_keys=True) + "\n")
        else:
            print(f"[{site}] fetching Overpass into {osm.relative_to(root)}")
            fetch_osm(entry, osm)
    return {"lidar_sha256": sha256_file(lidar), "osm_sha256": sha256_file(osm)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", action="append", default=[], help="site id (repeatable; default all)")
    ap.add_argument("--force", action="store_true", help="refetch even when files exist")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root")
    ap.add_argument("--sites", default="tests/sites.yaml", help="sites file relative to the root")
    ap.add_argument("--osm-region", action="store_true",
                    help="one Overpass query for the chosen sites' union, cropped per site")
    args = ap.parse_args(argv)

    sites_path = args.root / args.sites
    sites = load_sites(sites_path)
    chosen = args.site or list(sites)
    missing = [s for s in chosen if s not in sites]
    if missing:
        print(f"unknown site(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    region = None
    if args.osm_region:
        aois = np.array([sites[s]["aoi_lonlat"] for s in chosen], float)
        union = [aois[:, 0].min(), aois[:, 1].min(), aois[:, 2].max(), aois[:, 3].max()]
        path = args.root / "data" / "fixtures" / f"_region_{Path(args.sites).stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.force or not path.exists():
            print(f"fetching Overpass for {union} into {path.relative_to(args.root)}")
            fetch_osm({"aoi_lonlat": union}, path)
        region = json.loads(path.read_text())
    for site in chosen:
        entry = sites[site]
        shas = fetch_site(site, entry, args.root, args.force, region)
        for key, value in shas.items():
            pinned = entry.get(key) or ""
            state = "pinned" if not pinned else ("ok" if pinned == value else "MISMATCH")
            print(f"[{site}] {key} {value} ({state})")
        empty = {k: v for k, v in shas.items() if not entry.get(k)}
        if empty:
            write_pins(sites_path, site, empty)
            entry.update(empty)
        cfg = args.root / "configs" / "units" / f"{site}.toml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(unit_config(site, entry, args.sites))
        print(f"[{site}] wrote {cfg.relative_to(args.root)}")
    return 0


def write_pins(sites_path: Path, site: str, pins: dict[str, str]) -> None:
    """Fill one site's empty pins in place, under a lock so parallel fetchers of one file don't race."""
    import fcntl

    with open(sites_path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = sites_path.read_text()
        new = set_pins(text, site, pins)
        if new != text:
            sites_path.write_text(new)


if __name__ == "__main__":
    raise SystemExit(main())
