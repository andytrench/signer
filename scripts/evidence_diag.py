#!/usr/bin/env python
"""Evidence diagnostics for one unit (FR-EV-1 to FR-EV-6, AC-H8).

Runs stages 2 and 3, prints label counts and every static cluster (id, band,
points, HAS range, extents, lon/lat), and saves plan and elevation PNGs of
static against vegetation points.

    PYTHONPATH=src python scripts/evidence_diag.py configs/units/ma_i90_framingham.toml --out /tmp
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import signer.evidence as ev
from signer.evidence.types import Label
from signer.io import load_unit
from signer.rules.book import default_book

COLOURS = {Label.STATIC: "red", Label.VEGETATION: "green", Label.VEHICLE: "blue", Label.TRANSIENT: "cyan",
           Label.WIRE: "magenta", Label.NOISE: "orange", Label.BELOW_BAND: "tan"}


def road_axis(roads) -> float:
    pts = np.array([c for r in roads for c in r.coords])
    if len(pts) < 2:
        return 0.0
    d = pts - pts.mean(0)
    _, v = np.linalg.eigh(d.T @ d)
    return float(math.atan2(v[1, 1], v[0, 1]))


def plot(points, e, roads, out: Path, site: str, window=None) -> list[Path]:
    x, y, has = points.x, points.y, e.has
    keep = np.ones(len(x), bool)
    if window is not None:
        cx, cy, half = window
        keep = (np.abs(x - cx) <= half) & (np.abs(y - cy) <= half)
    tag = "" if window is None else "_zoom"
    h = road_axis(roads)
    along = x * math.cos(h) + y * math.sin(h)
    across = -x * math.sin(h) + y * math.cos(h)
    files = []
    fig, ax = plt.subplots(figsize=(12, 12))
    g = keep & (e.label == Label.GROUND)
    ax.scatter(x[g][::7], y[g][::7], s=0.2, c="lightgrey", lw=0)
    for lab, col in COLOURS.items():
        m = keep & (e.label == lab)
        if m.any():
            ax.scatter(x[m], y[m], s=0.6 if lab != Label.STATIC else 1.5, c=col, lw=0, label=f"{lab.name} {m.sum()}")
    for r in roads:
        c = np.array(r.coords)
        ax.plot(c[:, 0], c[:, 1], "k-", lw=0.6)
    for c in e.static:
        if window is None or keep[c.index].any():
            ax.annotate(c.id[-6:], c.centroid[:2], fontsize=6)
    ax.set_xlim(x[keep].min(), x[keep].max())
    ax.set_ylim(y[keep].min(), y[keep].max())
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=8, fontsize=8)
    ax.set_title(f"{site} plan: static (red) vs vegetation (green)")
    f = out / f"evidence_{site}_plan{tag}.png"
    fig.savefig(f, dpi=110, bbox_inches="tight")
    plt.close(fig)
    files.append(f)
    for name, horiz in (("along", along), ("across", across)):
        fig, ax = plt.subplots(figsize=(16, 6))
        for lab, col in COLOURS.items():
            m = keep & (e.label == lab)
            if m.any():
                ax.scatter(horiz[m], has[m], s=0.5 if lab != Label.STATIC else 1.5, c=col, lw=0, label=lab.name)
        ax.set_xlabel(f"{name} road (m)")
        ax.set_ylabel("HAS (m)")
        ax.legend(loc="upper right", markerscale=8, fontsize=8)
        ax.set_title(f"{site} elevation ({name} road)")
        f = out / f"evidence_{site}_elev_{name}{tag}.png"
        fig.savefig(f, dpi=110, bbox_inches="tight")
        plt.close(fig)
        files.append(f)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--out", default="/tmp")
    ap.add_argument("--zoom", type=float, nargs=3, metavar=("X", "Y", "HALF"), help="extra zoomed plots")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    u = load_unit(args.config)
    t = time.perf_counter()
    e = ev.run(u.points, u.roads, default_book())
    dt = time.perf_counter() - t
    site = u.record.site_id
    print(f"{site}: {len(u.points)} points, evidence {dt:.1f} s, flags {e.flags}, "
          f"density_overhead {e.density_overhead}")
    counts = np.bincount(e.label, minlength=len(Label))
    print("labels:", {Label(i).name: int(c) for i, c in enumerate(counts) if c})
    per = {}
    for c in e.excluded:
        per.setdefault(c.label.name, [0, 0])
        per[c.label.name][0] += 1
        per[c.label.name][1] += len(c.index)
    print("excluded clusters:", per)
    print(f"static clusters: {len(e.static)}")
    print(f"{'id':18s} {'band':8s} {'pts':>6s} {'has':>11s} {'dx':>6s} {'dy':>6s} {'len':>6s} {'wid':>5s} "
          f"{'lin':>4s} {'mm':>4s} {'lon':>11s} {'lat':>10s}")
    for c in sorted(e.static, key=lambda c: -len(c.index)):
        b = c.bbox
        lon, lat = u.frame.to_lonlat(c.centroid[0], c.centroid[1])
        f = c.features
        print(f"{c.id:18s} {c.band:8s} {len(c.index):6d} {c.has_min:5.1f}-{c.has_max:5.1f} {b[3] - b[0]:6.1f} "
              f"{b[4] - b[1]:6.1f} {f['footprint_length']:6.1f} {f['footprint_width']:5.1f} {f['linearity']:4.2f} "
              f"{c.manmade:4.2f} {float(lon):11.6f} {float(lat):10.6f}")
    files = plot(u.points, e, u.roads, out, site)
    if args.zoom:
        files += plot(u.points, e, u.roads, out, site, tuple(args.zoom))
    for f in files:
        print("wrote", f)


if __name__ == "__main__":
    main()
