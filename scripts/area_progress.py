#!/usr/bin/env python
"""Progress page data for an area build (D-027).

Reads the area's units (`tests/sites_<area>.yaml`), one build round's output root
(the `--out` of `signer build`: published/ and held/ per unit) and the per-unit build
logs, and writes `<site>/<area>/status.json` for `tools/progress/index.html`. The page
and the viewer are linked into `<site>/`, and the build root as `<site>/<area>/out`, so
one static server shows the page and opens every unit's GLB:

    python scripts/area_progress.py boston_demo --build data/out/boston_demo
    python -m http.server 8780 --bind 127.0.0.1 -d data/site
    open http://127.0.0.1:8780/?area=boston_demo

Rerun after each build round (or each rebuilt unit); the page polls status.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_GATES = ("AC-H2", "AC-H9")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _seconds(log: Path) -> float | None:
    if not log.exists():
        return None
    m = re.findall(r"^real\s+([\d.]+)", log.read_text(errors="replace"), flags=re.MULTILINE)
    return round(float(m[-1])) if m else None


def unit_row(sid: str, site: dict, build: Path, logs: Path | None) -> dict:
    row = {"id": sid, "corridors": site.get("corridors", []), "tile": site.get("tile_lonlat") or site["aoi_lonlat"],
           "state": "not built", "hard": [], "targets": [], "families": {}}
    if logs is not None:
        row["seconds"] = _seconds(logs / f"{sid}.log")
    for state in ("published", "held"):
        unit = build / state / sid
        if not (unit / "report.json").exists():
            continue
        report = json.loads((unit / "report.json").read_text())
        row["state"] = state
        for g in report["gates"]:
            if g.get("passed") or g.get("skipped"):
                continue
            (row["hard"] if g.get("hard") else row["targets"]).append(
                {"gate": g["id"], "n": len(g.get("violations", [])), "summary": g.get("summary", "")})
        row["geometry_ok"] = all(g["gate"] in REFERENCE_GATES for g in row["hard"])
        row["families"] = dict(sorted(Counter(s["family"] for s in report.get("structures", [])).items()))
        glb = unit / "meshes.glb"
        row["glb_mb"] = round(glb.stat().st_size / 1e6, 1) if glb.exists() else None
        row["glb"] = "meshes_realtime.glb" if (unit / "meshes_realtime.glb").exists() else "meshes.glb"
        row["triangles"] = report.get("triangles_total")
        row["path"] = f"out/{state}/{sid}"
        break
    return row


def status(area: str, sites: dict, build: Path, logs: Path | None, steps: list) -> dict:
    return {
        "area": area,
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "branch": _git("branch", "--show-current"),
        "head": _git("rev-parse", "--short", "HEAD"),
        "build_round": build.name,
        "steps": steps,
        "units": [unit_row(sid, s, build, logs) for sid, s in sorted(sites.items())],
    }


def _link(link: Path, target: Path) -> None:
    rel = os.path.relpath(target.resolve(), link.parent.resolve())
    if link.is_symlink() and os.readlink(link) != rel:
        link.unlink()
    if not link.exists() and not link.is_symlink():
        link.symlink_to(rel)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("area", help="area name, e.g. boston_demo")
    ap.add_argument("--build", type=Path, required=True, help="output root of one build round")
    ap.add_argument("--logs", type=Path, default=ROOT / "data" / "logs" / "build", help="per-unit build logs")
    ap.add_argument("--steps", type=Path, help="YAML list of {text, state} for the page's progress list")
    ap.add_argument("--site", type=Path, default=ROOT / "data" / "site", help="folder the static server serves")
    args = ap.parse_args(argv)

    sites = yaml.safe_load((ROOT / "tests" / f"sites_{args.area}.yaml").read_text())["sites"]
    steps = yaml.safe_load(args.steps.read_text()) if args.steps else []
    doc = status(args.area, sites, args.build, args.logs if args.logs.exists() else None, steps)
    dest = args.site / args.area
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "status.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(dest / "status.json")
    _link(dest / "out", args.build)
    _link(args.site / "index.html", ROOT / "tools" / "progress" / "index.html")
    _link(args.site / "viewer.html", ROOT / "tools" / "viewer" / "index.html")
    n = Counter(u["state"] for u in doc["units"])
    print(f"{len(doc['units'])} units {dict(n)} -> {dest / 'status.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
