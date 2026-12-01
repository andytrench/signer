#!/usr/bin/env python
"""Draft site references and review figures from a built unit, for the maintainer (D-012, AC-H2, AC-H9).

Writes `tests/sites/<site>/structures.yaml` and `vehicles.yaml` as DRAFTS (`reviewed: false`,
`reviewed_by: null`; this script never marks a reference reviewed) and `tests/sites/<site>/review/`:

- `plan_overview.png`: the unit in plan, every drafted item numbered (S templated, U unknown, V vehicle);
- `structure_<n>_along.png`, `structure_<n>_across.png`: each templated structure in its own frame,
  template parts outlined and waterfall children shaded, over the returns around it;
- `unknowns_<page>.png`: a numbered contact sheet of unknowns, plan and elevation thumbnails.

Templated structures come from the model (family, span midpoint, span length, top, supports);
unknowns from its UNK-OH and UNK-RS structures; vehicles from the evidence VEHICLE clusters.

    PYTHONPATH=src python scripts/review_sheet.py out/held/ma_i90_framingham \\
        --config configs/units/ma_i90_framingham.toml
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import signer.evidence as ev
from signer.evidence.types import Label
from signer.io import load_unit
from signer.model import loads, model_hash
from signer.model import parts as P
from signer.model.schema import TEMPLATED, UNKNOWN
from signer.rules.book import default_book
from signer.validate.gates import structure_xy
from signer.validate.geometry import model_parts
from signer.validate.model_checks import aoi_polygon
from signer.validate.references import RefStructure, RefVehicle, SiteReferences, dump_references

COLOURS = {Label.GROUND: "#d0d0d0", Label.VEGETATION: "#5fa35f", Label.STATIC: "#d62728", Label.VEHICLE: "#1f5fd6",
           Label.BUILDING: "#8c5fbf", Label.BELOW_BAND: "#c8b27a", Label.WIRE: "#e377c2", Label.NOISE: "#ff9f1c"}
DPI = 110
SHEET_ROWS, SHEET_COLS = 6, 3  # unknowns per contact sheet page: rows x items per row
WINDOW = 6.0  # m around a structure in its elevations
THUMB_PAD = 3.0  # m around an unknown in its thumbnails


def _ll(frame, x, y) -> tuple[float, float]:
    lon, lat = frame.to_lonlat(x, y)
    return round(float(np.asarray(lon)), 7), round(float(np.asarray(lat)), 7)


def draft(model, evidence, points) -> tuple[SiteReferences, list[tuple[str, object]]]:
    """Draft references in a fixed order, and (entry id, model structure or vehicle cluster) per entry."""
    fr = model.frame
    site = model.unit.site_id
    refs = SiteReferences(site=site, structures_reviewed=False, structures_reviewed_by=None,
                          vehicles_reviewed=False, vehicles_reviewed_by=None)
    parts = model_parts(model)
    by_st: dict[str, list] = {}
    for p in parts:
        by_st.setdefault(p.structure.id, []).append(p)
    items: list[tuple[str, object]] = []
    templated = [s for s in model.structures if s.family in TEMPLATED]
    unknown = [s for s in model.structures if s.family in UNKNOWN]
    other = [s for s in model.structures if s.family not in TEMPLATED and s.family not in UNKNOWN]
    for n, st in enumerate(sorted(templated, key=lambda s: s.id), 1):
        rid = f"S{n:02d}"
        ref = RefStructure(rid, st.family, _ll(fr, st.placement.x, st.placement.y))
        if st.spans:
            sp = st.spans[0]
            ref.span_m = round(sp.length, 2)
            ref.top_z = round(sp.top_z, 2)
        for su in st.supports:
            ref.supports.append(_ll(fr, *st.placement.to_unit(su.u, 0.0)))
        ref.note = (f"DRAFT from {st.id}: confidence {st.family_confidence}, second {st.second_family}, "
                    f"hints {', '.join(st.hint_ids) or 'none'}; check family, supports, span and top")
        refs.structures.append(ref)
        items.append((rid, st))
    for n, st in enumerate(sorted(unknown + other, key=lambda s: _key(s, by_st)), 1):
        rid = f"U{n:03d}"
        x, y = structure_xy(st, by_st.get(st.id, []))
        ref = RefStructure(rid, st.family, _ll(fr, x, y), unknown=True)
        lo, hi = _bounds(by_st.get(st.id, []))
        extra = [f for f in st.flags if f.startswith("FR-WF-5:detached:")]
        ref.note = (f"DRAFT from {st.id}: top {hi[2]:.2f} m, {hi[0] - lo[0]:.1f} x {hi[1] - lo[1]:.1f} m plan box, "
                    f"second {st.second_family}{'; ' + extra[0] if extra else ''}; "
                    "keep if a rigid static object, else say what it is")
        refs.unknowns.append(ref)
        items.append((rid, st))
    cars = sorted((c for c in evidence.excluded if c.label == Label.VEHICLE), key=lambda c: c.centroid[:2])
    for n, c in enumerate(cars, 1):
        rid = f"V{n:03d}"
        strip = Counter(points.point_source_id[c.index].tolist()).most_common(1)[0][0]
        refs.vehicles.append(RefVehicle(rid, _ll(fr, c.centroid[0], c.centroid[1]), int(strip),
                                        f"DRAFT from evidence cluster {c.id}: {len(c.index)} returns, "
                                        f"HAS {c.has_min:.1f} to {c.has_max:.1f} m"))
        items.append((rid, c))
    return refs, items


def _key(st, by_st):
    x, y = structure_xy(st, by_st.get(st.id, []))
    return round(-y, 1), round(x, 1), st.id


def _bounds(parts) -> tuple[np.ndarray, np.ndarray]:
    if not parts:
        return np.zeros(3), np.zeros(3)
    return np.min([p.lo for p in parts], axis=0), np.max([p.hi for p in parts], axis=0)


# ----------------------------------------------------------------- figures


def plan_overview(model, evidence, points, items, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 13))
    lab = evidence.label
    for k, col in COLOURS.items():
        m = lab == k
        step = 9 if k in (Label.GROUND, Label.VEGETATION) else 1
        ax.scatter(points.x[m][::step], points.y[m][::step], s=0.15 if step > 1 else 1.2, c=col, lw=0,
                   label=f"{k.name.lower()}")
    aoi = aoi_polygon(model)
    ax.plot(*aoi.exterior.xy, "k--", lw=0.8)
    for rd in model.roads:
        c = np.asarray(rd.coords)
        ax.plot(c[:, 0], c[:, 1], "k-", lw=0.5)
    parts = model_parts(model)
    by_st: dict[str, list] = {}
    for p in parts:
        by_st.setdefault(p.structure.id, []).append(p)
    for rid, obj in items:
        if hasattr(obj, "placement"):
            x, y = structure_xy(obj, by_st.get(obj.id, []))
            colour = "black" if rid.startswith("S") else "#b00000"
        else:
            x, y = obj.centroid[:2]
            colour = "#1f3fa0"
        ax.annotate(rid, (x, y), fontsize=7 if rid.startswith("S") else 5, color=colour, weight="bold",
                    ha="center", va="center")
    lo = np.array(aoi.bounds[:2]) - 5
    hi = np.array(aoi.bounds[2:]) + 5
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=10, fontsize=7)
    ax.set_title(f"{model.unit.site_id}: draft review items (S templated, U unknown, V vehicle); unit frame m")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _outline(ax, h, z, colour, lw=0.4, fill=False, alpha=0.3):
    xs = [h.min(), h.max(), h.max(), h.min(), h.min()]
    zs = [z.min(), z.min(), z.max(), z.max(), z.min()]
    if fill:
        ax.fill(xs[:4], zs[:4], color=colour, alpha=alpha, lw=0)
    else:
        ax.plot(xs, zs, "-", color=colour, lw=lw)


def structure_elevations(st, evidence, points, stem: Path) -> list[Path]:
    pl = st.placement
    a, b = pl.to_local(points.x, points.y)
    sp = st.spans[0]
    m = (a > sp.u_start - WINDOW) & (a < sp.u_end + WINDOW) & (np.abs(b) < WINDOW)
    prisms = P.structure_prisms(st)
    cols = [pr for o in st.waterfall for pr in P.waterfall_columns(o, st.id)]
    out = []
    for name, horiz in (("along", 0), ("across", 1)):
        fig, ax = plt.subplots(figsize=(18, 6) if name == "along" else (8, 7))
        hh = a if horiz == 0 else b
        for k, col in COLOURS.items():
            mm = m & (evidence.label == k)
            ax.scatter(hh[mm], points.z[mm], s=0.8 if k != Label.STATIC else 2.0, c=col, lw=0, label=k.name.lower())
        for group, colour, fill in ((cols, "purple", True), (prisms, "black", False)):
            for pr in group:
                v = pr.vertices()
                la, lb = pl.to_local(v[:, 0], v[:, 1])
                _outline(ax, la if horiz == 0 else lb, v[:, 2], colour, fill=fill)
        ax.set_aspect("equal")
        ax.set_xlabel("u along the span (m)" if horiz == 0 else "v across the span, along the road (m)")
        ax.set_ylabel("z NAVD88 (m)")
        ax.legend(loc="upper right", markerscale=6, fontsize=7)
        ax.set_title(f"{stem.name}: {st.family} {st.id}, span {sp.length:.2f} m, top {sp.top_z:.2f} m, "
                     f"depth {sp.depth:.2f} m, width {sp.width:.2f} m; template black, waterfall purple ({name})")
        f = stem.with_name(f"{stem.name}_{name}.png")
        fig.savefig(f, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        out.append(f)
    return out


def unknown_sheets(model, evidence, points, items, review: Path) -> list[Path]:
    unk = [(rid, st) for rid, st in items if rid.startswith("U")]
    per = SHEET_ROWS * SHEET_COLS
    parts = model_parts(model)
    by_st: dict[str, list] = {}
    for p in parts:
        by_st.setdefault(p.structure.id, []).append(p)
    out = []
    for page in range(math.ceil(len(unk) / per)):
        chunk = unk[page * per:(page + 1) * per]
        fig, axes = plt.subplots(SHEET_ROWS, 2 * SHEET_COLS, figsize=(4.2 * SHEET_COLS, 2.3 * SHEET_ROWS),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.set_axis_off()
        for k, (rid, st) in enumerate(chunk):
            r, c = divmod(k, SHEET_COLS)
            axp, axe = axes[r, 2 * c], axes[r, 2 * c + 1]
            lo, hi = _bounds(by_st.get(st.id, []))
            lo, hi = lo - THUMB_PAD, hi + THUMB_PAD
            m = (points.x >= lo[0]) & (points.x <= hi[0]) & (points.y >= lo[1]) & (points.y <= hi[1])
            for lab_, col in COLOURS.items():
                mm = m & (evidence.label == lab_)
                s = 0.5 if lab_ != Label.STATIC else 2.0
                axp.scatter(points.x[mm], points.y[mm], s=s, c=col, lw=0)
                axe.scatter(points.x[mm], points.z[mm], s=s, c=col, lw=0)
            for p in by_st.get(st.id, []):
                _outline(axp, p.verts[:, 0], p.verts[:, 1], "purple", fill=True, alpha=0.35)
                _outline(axe, p.verts[:, 0], p.verts[:, 2], "purple", fill=True, alpha=0.35)
            for ax in (axp, axe):
                ax.set_axis_on()
                ax.tick_params(labelsize=5)
                ax.set_aspect("equal")
            axp.set_title(f"{rid} {st.family} plan", fontsize=7)
            axe.set_title(f"{rid} elevation (x, z), top {hi[2] - THUMB_PAD:.1f} m", fontsize=7)
        fig.suptitle(f"{model.unit.site_id}: unknowns {chunk[0][0]} to {chunk[-1][0]} (static red, vegetation "
                     "green, vehicle blue, Signer solids purple)", fontsize=9)
        plt.tight_layout()
        f = review / f"unknowns_{page + 1:02d}.png"
        fig.savefig(f, dpi=DPI)
        plt.close(fig)
        out.append(f)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("unit_dir", type=Path, help="a built unit: <out>/held/<site> or <out>/published/<site>")
    ap.add_argument("--config", type=Path, required=True, help="the unit config it was built from")
    args = ap.parse_args()
    model = loads((args.unit_dir / "model.json").read_bytes())
    inputs = load_unit(args.config)
    if inputs.record.site_id != model.unit.site_id:
        raise SystemExit(f"{args.config} is site {inputs.record.site_id}, the unit is {model.unit.site_id}")
    evidence = ev.run(inputs.points, inputs.roads, default_book())
    refs, items = draft(model, evidence, inputs.points)
    for r in refs.all_structures() + refs.vehicles:
        r.note = f"{r.note} (model {model_hash(model)[:12]})"
    site_dir = inputs.site_dir
    dump_references(refs, site_dir)
    review = site_dir / "review"
    review.mkdir(parents=True, exist_ok=True)
    for old in review.glob("*.png"):
        old.unlink()
    written = [site_dir / "structures.yaml", site_dir / "vehicles.yaml"]
    plan_overview(model, evidence, inputs.points, items, review / "plan_overview.png")
    written.append(review / "plan_overview.png")
    for rid, st in items:
        if rid.startswith("S") and st.spans:
            written += structure_elevations(st, evidence, inputs.points, review / f"structure_{rid}")
    written += unknown_sheets(model, evidence, inputs.points, items, review)
    print(f"{len(refs.structures)} templated, {len(refs.unknowns)} unknowns, {len(refs.vehicles)} vehicles "
          "(DRAFT, reviewed: false)")
    for f in written:
        print("wrote", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
