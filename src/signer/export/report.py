"""Per-unit report: report.json, report.md and figures (FR-EX-4, FR-AS-2, D-006).

report.json is canonical JSON in the D-003 style (sorted keys, no whitespace,
floats rounded to 1e-6). Figures are drawn with matplotlib's Agg canvas in a
fixed order at a fixed dpi with no Software stamp, so reruns give the same
bytes (AC-H5).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from signer.export.glb import signer_version
from signer.model.mesh import Mesh
from signer.model.points import PointSet
from signer.model.schema import TEMPLATED, SignerModel, Structure
from signer.model.serialize import model_hash, to_plain
from signer.validate.report import GateReport

BUDGETS = {"OH-TRUSS": 40000, "OH-TUBE": 10000}  # FR-AS-2 level 0; other families are recorded only
DEFECT_FACTOR = 3
DPI = 100
PLAN_MAX_POINTS = 60000
ELEVATION_HALF_WIDTH = 3.0  # m either side of the span plane


# ----------------------------------------------------------------- report.json


def _structure_row(st: Structure, meshes: list[Mesh]) -> dict:
    top = max((float(m.vertices[:, 2].max()) for m in meshes), default=None)
    if top is None and st.spans:
        top = max(sp.top_z for sp in st.spans)
    return {
        "id": st.id,
        "family": st.family,
        "confidence": st.family_confidence,
        "review": st.review,
        "span_length": st.spans[0].length if st.spans else None,
        "top_z": top,
        "parts": len(meshes),
        "triangles": sum(m.triangles for m in meshes),
        "flags": sorted(st.flags),
    }


def build_report(model: SignerModel, meshes: Iterable[Mesh], gates: GateReport, *,
                 report_extra: dict | None = None) -> dict:
    meshes = sorted(meshes, key=lambda m: m.id)
    by_structure: dict[str, list[Mesh]] = {}
    for m in meshes:
        by_structure.setdefault(m.structure_id, []).append(m)
    structures = [_structure_row(st, by_structure.get(st.id, [])) for st in sorted(model.structures, key=lambda s: s.id)]
    exclusions: dict[str, dict] = {}
    for ex in model.exclusions:
        row = exclusions.setdefault(ex.reason, {"clusters": 0, "points": 0})
        row["clusters"] += 1
        row["points"] += ex.point_count
    budgets = []
    for row in structures:
        budget = BUDGETS.get(row["family"])
        budgets.append({
            "id": row["id"],
            "family": row["family"],
            "triangles": row["triangles"],
            "budget": budget,
            "within": None if budget is None else row["triangles"] < budget,
            "defect": None if budget is None else row["triangles"] > DEFECT_FACTOR * budget,
        })
    return to_plain({
        "generator": f"signer {signer_version()}",
        "schema_version": model.schema_version,
        "model_hash": model_hash(model),
        "unit": model.unit,
        "frame": model.frame.extras(),
        "flags": sorted(model.flags),
        "structures": structures,
        "families": {f: sum(1 for s in structures if s["family"] == f) for f in sorted({s["family"] for s in structures})},
        "hints_unmatched": [{"id": h.id, "kind": h.kind, "reason": h.reason}
                            for h in sorted(model.hints, key=lambda h: h.id) if h.structure_id is None],
        "exclusions": {k: exclusions[k] for k in sorted(exclusions)},
        "gates": [{"id": g.id, "hard": g.hard, "passed": g.passed, "skipped": g.skipped, "proposed": g.proposed,
                   "summary": g.summary, "values": g.values, "violations": list(g.violations)} for g in gates.gates],
        "publishable": gates.publishable,
        "failed_hard": [g.id for g in gates.failed_hard()],
        "meshes": [{"id": m.id, "structure_id": m.structure_id, "part": m.part, "source": m.source.value,
                    "triangles": m.triangles} for m in meshes],
        "triangles_total": sum(m.triangles for m in meshes),
        "budgets": budgets,
        "extra": report_extra or {},
    })


def report_json_bytes(report: dict) -> bytes:
    return (json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


# ----------------------------------------------------------------- report.md


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v) if v else "-"
    return str(v).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return out


def report_markdown(report: dict, figures: Iterable[str] = ()) -> str:
    u = report["unit"]
    status = "publishable" if report["publishable"] else "held"
    lines = [f"# Signer unit report: {u['site_id']}", "",
             f"Status: **{status}**. Generator: {report['generator']}. Schema {report['schema_version']}.",
             f"Model hash: `{report['model_hash']}`.", "",
             "Thresholds are proposed until the maintainer approves them (D-006).", "", "## Unit", ""]
    lines += _table(["Field", "Value"], [
        ["AOI (lon/lat)", u["aoi_lonlat"]], ["Lidar", u["lidar_name"]], ["Lidar year", u["lidar_year"]],
        ["Quality level", u["quality_level"]], ["Lidar CRS", u["lidar_crs"]], ["Points", u["point_count"]],
        ["Overhead density", u["density_overhead"]],
        ["Frame anchor", f"{report['frame']['anchor_lon']}, {report['frame']['anchor_lat']}"],
        ["Vertical datum", f"{report['frame']['vertical_datum']} ({report['frame']['geoid']})"],
    ])
    lines += ["", "## Inputs", ""]
    lines += _table(["Input", "sha256"], [[k, v] for k, v in sorted(u["inputs"].items())]) if u["inputs"] else ["None recorded."]
    lines += ["", "## Structures", ""]
    lines += _table(["ID", "Family", "Confidence", "Review", "Span length (m)", "Top z (m)", "Parts", "Triangles", "Flags"],
                    [[s["id"], s["family"], s["confidence"], s["review"], s["span_length"], s["top_z"], s["parts"],
                      s["triangles"], s["flags"]] for s in report["structures"]])
    lines += ["", "## Hints not matched", ""]
    lines += (_table(["Hint", "Kind", "Reason"], [[h["id"], h["kind"], h["reason"]] for h in report["hints_unmatched"]])
              if report["hints_unmatched"] else ["None."])
    lines += ["", "## Exclusions", ""]
    lines += (_table(["Reason", "Clusters", "Points"], [[k, v["clusters"], v["points"]] for k, v in report["exclusions"].items()])
              if report["exclusions"] else ["None."])
    lines += ["", "## Gates", ""]
    lines += _table(["Gate", "Hard", "Passed", "Skipped", "Proposed", "Summary"],
                    [[g["id"], g["hard"], g["passed"], g["skipped"], g["proposed"], g["summary"]] for g in report["gates"]])
    if report["failed_hard"]:
        lines += ["", "Failed hard gates: " + ", ".join(report["failed_hard"]) + "."]
    lines += ["", "## Triangle budgets (FR-AS-2, level 0)", ""]
    lines += _table(["Structure", "Family", "Triangles", "Budget", "Within", "Defect (>3x)"],
                    [[b["id"], b["family"], b["triangles"], b["budget"], b["within"], b["defect"]] for b in report["budgets"]])
    lines += ["", f"## Meshes ({len(report['meshes'])}, {report['triangles_total']} triangles)", ""]
    lines += _table(["Mesh", "Structure", "Part", "Source", "Triangles"],
                    [[m["id"], m["structure_id"], m["part"], m["source"], m["triangles"]] for m in report["meshes"]])
    figures = list(figures)
    if figures:
        lines += ["", "## Figures", ""]
        lines += [f"![{Path(f).stem}]({f})" for f in figures]
    if report["extra"]:
        lines += ["", "## Extra", "", "```json",
                  json.dumps(report["extra"], sort_keys=True, indent=2, allow_nan=False), "```"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------- figures


def _figure(w: float, h: float):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), dpi=DPI)
    FigureCanvasAgg(fig)
    return fig


def _save(fig, path: Path) -> None:
    fig.savefig(path, format="png", dpi=DPI, metadata={"Software": None})


def _hull(pts: np.ndarray) -> np.ndarray:
    """2D convex hull, counter-clockwise (monotone chain)."""
    p = np.unique(np.round(np.asarray(pts, float), 6), axis=0)
    if len(p) < 3:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _subsample(n: int, limit: int) -> np.ndarray:
    return np.arange(n) if n <= limit else np.arange(0, n, int(np.ceil(n / limit)))


def plan_figure(model: SignerModel, meshes: list[Mesh], path: Path, points: PointSet | None = None) -> None:
    fig = _figure(10, 8)
    ax = fig.add_subplot(1, 1, 1)
    if points is not None and len(points):
        idx = _subsample(len(points), PLAN_MAX_POINTS)
        cls = np.asarray(points.classification)[idx]
        x, y = np.asarray(points.x)[idx], np.asarray(points.y)[idx]
        for label in sorted(set(cls.tolist())):
            m = cls == label
            ax.scatter(x[m], y[m], s=0.3, linewidths=0, label=f"class {label}", rasterized=True)
    for road in sorted(model.roads, key=lambda r: r.id):
        c = np.asarray(road.coords, float)
        if len(c):
            ax.plot(c[:, 0], c[:, 1], color="0.3", lw=1.0, ls="--")
    by_structure: dict[str, list[Mesh]] = {}
    for m in meshes:
        by_structure.setdefault(m.structure_id, []).append(m)
    for st in sorted(model.structures, key=lambda s: s.id):
        ms = by_structure.get(st.id, [])
        if not ms:
            ax.plot([st.placement.x], [st.placement.y], "kx")
        else:
            h = _hull(np.vstack([m.vertices[:, :2] for m in ms]))
            ring = np.vstack([h, h[:1]])
            ax.plot(ring[:, 0], ring[:, 1], color="tab:red", lw=1.0)
        ax.annotate(f"{st.id} {st.family}", (st.placement.x, st.placement.y), fontsize=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")
    ax.set_title(f"{model.unit.site_id}: plan")
    if points is not None and len(points):
        ax.legend(loc="upper right", fontsize=6, markerscale=10)
    _save(fig, path)


def elevation_figure(st: Structure, meshes: list[Mesh], path: Path, points: PointSet | None = None) -> None:
    pl = st.placement
    fig = _figure(10, 4)
    ax = fig.add_subplot(1, 1, 1)
    if points is not None and len(points):
        u, v = pl.to_local(points.x, points.y)
        m = np.abs(v) <= ELEVATION_HALF_WIDTH
        if st.spans:
            lo = min(sp.u_start for sp in st.spans) - 5.0
            hi = max(sp.u_end for sp in st.spans) + 5.0
            m &= (u >= lo) & (u <= hi)
        idx = np.flatnonzero(m)
        ax.scatter(u[idx], np.asarray(points.z)[idx], s=0.5, linewidths=0, color="0.4", rasterized=True)
    for mesh in sorted(meshes, key=lambda m: m.id):
        mu, _ = pl.to_local(mesh.vertices[:, 0], mesh.vertices[:, 1])
        h = _hull(np.column_stack([mu, mesh.vertices[:, 2]]))
        if len(h) >= 3:
            ring = np.vstack([h, h[:1]])
            ax.plot(ring[:, 0], ring[:, 1], color="tab:blue", lw=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("u along span (m)")
    ax.set_ylabel("z NAVD88 (m)")
    ax.set_title(f"{st.id} {st.family}: elevation, points within {ELEVATION_HALF_WIDTH:g} m of the span plane")
    _save(fig, path)


def write_figures(model: SignerModel, meshes: Iterable[Mesh], fig_dir: Path, points: PointSet | None = None) -> list[str]:
    """Write figures/*.png; returns their paths relative to the unit folder, sorted."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    meshes = sorted(meshes, key=lambda m: m.id)
    plan_figure(model, meshes, fig_dir / "plan.png", points)
    names = ["plan.png"]
    for st in sorted(model.structures, key=lambda s: s.id):
        if st.family in TEMPLATED:
            name = f"elevation_{st.id}.png"
            elevation_figure(st, [m for m in meshes if m.structure_id == st.id], fig_dir / name, points)
            names.append(name)
    return [f"{fig_dir.name}/{n}" for n in sorted(names)]
