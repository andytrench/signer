#!/usr/bin/env python
"""Gallery data for the Signer demo page.

Reads `configs/gallery.yaml` (real-site and synthetic cards, each a unit id and the
build root it lives in) and writes `<site>/gallery/status.json` for the Gallery tab of
`tools/progress/index.html`. Each built unit is linked as `<site>/gallery/units/<id>`,
so the page shows its plan figure and opens its GLB in the viewer. Held units are
shown too, marked held, so the gallery shows work in progress as it builds. The
milestone table in `docs/RND_PILOT.md` is copied in as well, so the page shows
milestone status from the one record:

    python scripts/gallery.py
    python -m http.server 8780 --bind 127.0.0.1 -d data/site
    open http://127.0.0.1:8780/#gallery

Rerun after a build; the page polls status.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_GATES = ("AC-H2", "AC-H9")


def card(entry: dict, section: str, root: Path) -> dict:
    row = {"id": entry["id"], "name": entry.get("name", entry["id"]), "section": section,
           "state": "not built", "hard": [], "families": {}}
    build = root / entry["build"]
    for state in ("published", "held"):
        unit = build / state / entry["id"]
        if not (unit / "report.json").exists():
            continue
        report = json.loads((unit / "report.json").read_text())
        row["state"] = state
        row["hard"] = [{"gate": g["id"], "n": len(g.get("violations", [])), "summary": g.get("summary", "")}
                       for g in report["gates"] if g.get("hard") and not (g.get("passed") or g.get("skipped"))]
        row["geometry_ok"] = all(g["gate"] in REFERENCE_GATES for g in row["hard"])
        row["families"] = dict(sorted(Counter(s["family"] for s in report.get("structures", [])).items()))
        glb = unit / "meshes.glb"
        row["glb_mb"] = round(glb.stat().st_size / 1e6, 1) if glb.exists() else None
        row["glb"] = "meshes_realtime.glb" if (unit / "meshes_realtime.glb").exists() else "meshes.glb"
        row["built"] = datetime.datetime.fromtimestamp((unit / "report.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        row["figure"] = "plan.png" if (unit / "figures" / "plan.png").exists() else None
        row["unit_dir"] = unit
        break
    return row


def milestones(md: Path) -> list[dict]:
    """Rows of the first table in `md` whose header starts with "Milestone"."""
    rows, inside = [], False
    for line in md.read_text().splitlines() if md.exists() else []:
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else None
        if cells and cells[0] == "Milestone":
            inside = True
        elif inside and cells is None:
            break
        elif inside and not set(cells[0]) <= set("-: "):
            rows.append(dict(zip(("milestone", "scope", "status"), cells, strict=False)))
    return rows


def _link(link: Path, target: Path) -> None:
    rel = os.path.relpath(target.resolve(), link.parent.resolve())
    if link.is_symlink() and os.readlink(link) != rel:
        link.unlink()
    if not link.exists() and not link.is_symlink():
        link.symlink_to(rel)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "gallery.yaml")
    ap.add_argument("--site", type=Path, default=ROOT / "data" / "site", help="folder the static server serves")
    ap.add_argument("--root", type=Path, default=ROOT, help="what the config's build paths are relative to")
    ap.add_argument("--milestones", type=Path, default=ROOT / "docs" / "RND_PILOT.md")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text()) or {}
    cards = [card(e, section, args.root) for section in ("real", "synthetic") for e in cfg.get(section) or []]
    dest = args.site / "gallery"
    (dest / "units").mkdir(parents=True, exist_ok=True)
    for c in cards:
        unit = c.pop("unit_dir", None)
        if unit is not None:
            _link(dest / "units" / c["id"], unit)
            c["path"] = f"gallery/units/{c['id']}"
    doc = {"generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "cards": cards,
           "milestones": milestones(args.milestones)}
    tmp = dest / "status.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(dest / "status.json")
    _link(args.site / "index.html", ROOT / "tools" / "progress" / "index.html")
    _link(args.site / "viewer.html", ROOT / "tools" / "viewer" / "index.html")
    n = Counter(c["state"] for c in cards)
    print(f"{len(cards)} cards {dict(n)} -> {dest / 'status.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
