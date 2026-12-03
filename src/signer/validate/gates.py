"""Section 9 gates: hard gates AC-H1 to AC-H9 and accuracy targets AC-A1 to AC-A11.

Thresholds are the spec's, all proposed until approved (D-006). Every GateResult
carries a `values` dict (with `violation_count`) and at most CAP sorted violations.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Point

from signer.evidence.types import Label
from signer.model import parts as P
from signer.model.provenance import Source
from signer.model.schema import TEMPLATED, UNKNOWN, Panel, SignerModel, Structure, WaterfallObject
from signer.rules.book import default_book
from signer.validate import val3dity as v3
from signer.validate.geometry import FastGrid, Part, box_pairs, model_parts
from signer.validate.model_checks import aoi_violations, overlap_violations
from signer.validate.references import SiteReferences, load_references
from signer.validate.report import GateReport, GateResult
from signer.validate.solid import solid_violations
from signer.waterfall.geometry import separation

CAP = 200

MATCH_RADIUS = 5.0  # m, AC-H2
FLOOR_TOL = 1e-3  # m, AC-H3
CONTACT = 0.005  # m, AC-H4 part adjacency and child-to-parent contact (D-010)
GROUND_TOL = 0.05  # m, AC-H4 support base to surface
EXPLAIN_TEMPLATE = 0.3  # m, AC-H8 distance to a template prism
EXPLAIN_COLUMN_Z = 0.1  # m, AC-H8 vertical slack on waterfall columns
VEHICLE_PLAN = 1.5  # m, AC-H9 plan distance to a listed vehicle
NEAR_TOP = 0.5  # m, AC-A1 held-out point within this of the span top
A10_MIN_HELDOUT = 2  # held-out returns a waterfall cell needs to count in AC-A10 (one return is not a top)
A10_ABOVE = 1.0  # m, AC-A10 held-out returns up to this far above a cell top count as its returns
TOP_CELL = 0.5  # m, AC-A1 plan cell keeping its highest return
BELOW_FLOOR = "FR-SG-8:below_floor"
# AC-H8: returns and static clusters left out by stage 8 with a logged reason
LOGGED_POINT = ("FR-WF-2:sparse_point", "FR-WF-7:part_band", "FR-WF-3:trimmed")
LOGGED_CLUSTER = ("FR-PL-2:seam", "FR-PL-2:neighbour", "FR-WF-2:no_cells")
LEG_PARTS = ("support_leg", "pole")  # supports standing on footings (POLE-ARM, OH-CANT, OH-BFLY and BB poles, D-031)
SUPPORT_PARTS = (*LEG_PARTS, "footing")
OVERHEAD = ("OH-TRUSS", "OH-TUBE", "OH-CANT", "OH-BFLY", "OH-BRDG", "OH-TOLL", "OH-DMS", "TP-CANOPY", "BB", "UNK-OH")

TARGETS = {
    "AC-A1": 0.15,  # m RMS
    "AC-A2": 0.5,  # m RMS
    "AC-A3": 0.5,  # m
    "AC-A4": 0.25,  # m
    "AC-A7": 0.98,  # recall and precision
    "AC-A10": 0.15,  # m RMS
    "AC-A11": 0.98,  # share
}


def _result(gid, hard, passed, summary, values=None, violations=None, *, skipped=False) -> GateResult:
    viol = sorted(violations or [])
    vals = dict(values or {})
    vals["violation_count"] = len(viol)
    return GateResult(gid, hard, bool(passed), summary, vals, viol[:CAP], True, skipped)


def _skip(gid, hard, summary, values=None) -> GateResult:
    return _result(gid, hard, hard, summary, values, skipped=True)


def _rms(a) -> float:
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a * a))) if len(a) else float("nan")


# ----------------------------------------------------------------- entry point


def run_gates(model: SignerModel, meshes, points, evidence, references=None, *, waterfall=True, val3dity=None,
              rerun_hashes=None) -> GateReport:
    """All section 9 gates. val3dity: None auto-detects the binary, False skips it (AC-H1
    then fails, D-004), a path names the binary. references: SiteReferences, a site folder,
    or None. rerun_hashes: model or mesh hashes from repeated runs (AC-H5)."""
    meshes = list(meshes or [])
    if isinstance(references, (str, Path)):
        references = load_references(references)
    refs = references.in_frame(model.frame) if references is not None else None
    parts = model_parts(model)
    by_st: dict[str, list[Part]] = {}
    for p in parts:
        by_st.setdefault(p.structure.id, []).append(p)
    ctx = model.context or (evidence.context if evidence is not None else None)
    surface_grid = evidence.context.surface if evidence is not None else (ctx.surface if ctx else None)
    surface = FastGrid(surface_grid) if surface_grid is not None else None
    envelope = FastGrid(ctx.envelope) if ctx is not None else None
    explain = _explain(model, parts, points, evidence)
    matches = _match(model, by_st, refs) if refs is not None else None

    gates = [
        gate_h1(model, meshes, parts, val3dity),
        gate_h2(model, refs, matches),
        gate_h3(parts, ctx, model.roads),
        gate_h4(model, by_st, surface),
        gate_h5(rerun_hashes),
        gate_h6(model, meshes),
        gate_h7(model),
        gate_h8(model, evidence, explain) if waterfall else _skip("AC-H8", True, "waterfall step off"),
        gate_h9(parts, points, evidence, refs, surface, envelope),
        gate_a1(model, by_st, points, evidence),
        gate_a2(model, refs, matches),
        gate_a3(model, refs, matches),
        gate_a4(model, by_st, refs, matches, surface, envelope),
        _skip("AC-A5", False, "milestone 3+"),
        _skip("AC-A6", False, "milestone 3+"),
        gate_a7(model, refs, matches),
        _skip("AC-A8", False, "milestone 3+"),
        _skip("AC-A9", False, "milestone 3+"),
        gate_a10(model, points, evidence) if waterfall else _skip("AC-A10", False, "waterfall step off"),
        gate_a11(explain) if waterfall else _skip("AC-A11", False, "waterfall step off"),
    ]
    return GateReport(gates)


# ----------------------------------------------------------------- AC-H1


def gate_h1(model: SignerModel, meshes, parts: list[Part], val3dity=None) -> GateResult:
    """Every solid passes FR-SV-1 to FR-SV-8 (native) and val3dity (D-004)."""
    viol: list[str] = []
    tris = 0
    for m in meshes:
        tris += len(m.faces)
        viol += [f"{code}:{m.id}" for code in solid_violations(m)]
    covered = {m.structure_id for m in meshes}
    viol += [f"AC-H1:no_meshes:{st.id}" for st in model.structures if st.id not in covered]
    viol += overlap_violations(parts)
    viol += aoi_violations(model, meshes)
    native = len(viol)
    values = {"meshes": len(meshes), "triangles": tris, "native_violations": native}
    if not meshes and not model.structures:
        return _result("AC-H1", True, True, "no solids", values)
    if val3dity is False:
        res = v3.Val3dityResult(False, message="val3dity disabled")
    else:
        res = v3.run(meshes, None if val3dity in (None, True) else val3dity)
    values.update(val3dity_ran=res.ran, val3dity_version=res.version, val3dity_binary=Path(res.binary).name
                  if res.binary else "", val3dity_message=res.message)
    if not res.ran:
        viol.append("AC-H1:val3dity not run")
        summary = "val3dity not run" + (f"; {native} native violations" if native else "; native checks pass")
        return _result("AC-H1", True, False, summary, values, viol)
    bad = res.invalid()
    values["val3dity_invalid"] = len(bad)
    viol += [f"val3dity:{mid}:{','.join(map(str, res.errors.get(mid, [])))}" for mid in bad]
    viol += [f"val3dity:dataset:{c}" for c in res.dataset_errors]
    if viol:
        return _result("AC-H1", True, False, f"{native} native violations, {len(bad)} val3dity-invalid solids",
                       values, viol)
    return _result("AC-H1", True, True, f"{len(meshes)} solids valid (native and val3dity {res.version})", values)


# ----------------------------------------------------------------- AC-H2 and reference matching


def compatible(ref_family: str, model_family: str) -> bool:
    """Templated families must match; UNK-* matches UNK-*; other reference families match
    themselves or an unknown (they fall through to waterfall, D-001)."""
    if ref_family == model_family:
        return True
    if ref_family in TEMPLATED:
        return False
    if ref_family in UNKNOWN:
        return model_family in UNKNOWN
    return model_family in UNKNOWN


def structure_xy(st: Structure, parts: list[Part]) -> tuple[float, float]:
    """Plan position for matching: the span midpoint for templated families, else the centre
    of the parts' plan bounds (unknown structures have no meaningful frame origin)."""
    if st.family in TEMPLATED or not parts:
        return st.placement.x, st.placement.y
    lo = np.min([p.lo for p in parts], axis=0)
    hi = np.max([p.hi for p in parts], axis=0)
    return float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)


def _match(model: SignerModel, by_st, refs: SiteReferences) -> dict[str, tuple[str, float]]:
    """Greedy one-to-one by plan distance within MATCH_RADIUS: ref id -> (structure id, distance)."""
    cands = []
    for st in model.structures:
        sx, sy = structure_xy(st, by_st.get(st.id, []))
        for r in refs.all_structures():
            if r.xy is None or not compatible(r.family, st.family):
                continue
            d = math.hypot(r.xy[0] - sx, r.xy[1] - sy)
            if d <= MATCH_RADIUS:
                cands.append((d, r.id, st.id))
    out: dict[str, tuple[str, float]] = {}
    used = set()
    for d, rid, sid in sorted(cands):
        if rid in out or sid in used:
            continue
        out[rid] = (sid, d)
        used.add(sid)
    return out


def gate_h2(model: SignerModel, refs: SiteReferences | None, matches) -> GateResult:
    """Every reviewed reference structure is modelled or flagged with a reason; no extras (D-012).
    A reference is flagged by a model flag `AC-H2:<ref id>:<reason>`."""
    if refs is None or not refs.has_structures or not refs.structures_reviewed:
        why = "no reference" if refs is None or not refs.has_structures else "reference not reviewed"
        return _result("AC-H2", True, False, "no reviewed reference", {"reason": why}, [f"AC-H2:{why}"])
    flagged = {}
    for f in model.flags:
        bits = f.split(":", 2)
        if len(bits) == 3 and bits[0] == "AC-H2" and bits[2].strip():
            flagged[bits[1]] = bits[2]
    viol = []
    n_flag = 0
    for r in refs.all_structures():
        if r.id in matches:
            continue
        if r.id in flagged:
            n_flag += 1
            continue
        viol.append(f"AC-H2:missing:{r.id}:{r.family}")
    matched = {sid for sid, _ in matches.values()}
    viol += [f"AC-H2:extra:{st.id}:{st.family}" for st in model.structures if st.id not in matched]
    values = {"reference": len(refs.all_structures()), "matched": len(matches), "flagged": n_flag,
              "model_structures": len(model.structures), "reviewed_by": refs.structures_reviewed_by,
              "max_match_distance_m": round(max((d for _, d in matches.values()), default=0.0), 3)}
    passed = not viol
    return _result("AC-H2", True, passed, f"{len(matches)} matched, {n_flag} flagged, {len(viol)} violations",
                   values, viol)


# ----------------------------------------------------------------- AC-H3


def _measured_below_floor(p: Part) -> bool:
    if p.cell is not None:
        return BELOW_FLOOR in p.cell.flags
    el = p.element
    prov = getattr(el, "prov", None)
    if isinstance(el, Panel) and el.bottom_prov is not None:
        prov = el.bottom_prov
    return prov is not None and prov.source == Source.MEASURED and BELOW_FLOOR in prov.flags


def _carriageway(x: np.ndarray, y: np.ndarray, roads) -> np.ndarray:
    """Per sample: inside some road's paved width (centreline distance < width / 2)."""
    from shapely import contains_xy as contains
    from shapely.geometry import LineString

    inside = np.zeros(len(x), dtype=bool)
    for rd in roads or []:
        if len(rd.coords) >= 2:
            inside |= contains(LineString(rd.coords).buffer(rd.width / 2, cap_style=2), x, y)
    return inside


def gate_h3(parts: list[Part], ctx, roads=None) -> GateResult:
    """No part bottom below the floor over the travel envelope, except measured geometry
    flagged FR-SG-8:below_floor (FR-SG-8 to FR-SG-10). Supports and footings stand on the
    ground and are not floor-limited (D-020); they must stay off the paved carriageway (D-022)."""
    if ctx is None:
        return _result("AC-H3", True, False, "no context", {}, ["AC-H3:no context"])
    floor, env = FastGrid(ctx.floor), FastGrid(ctx.envelope)
    viol = []
    checked = exempt = 0
    worst = 0.0
    for p in parts:
        x, y = p.footprint_samples()
        if p.kind in SUPPORT_PARTS:
            if _carriageway(x, y, roads).any():
                checked += 1
                viol.append(f"AC-H3:support_in_carriageway:{p.id}")
            continue
        over = env.sample(x, y) >= 0.5
        if not over.any():
            continue
        zlo, _ = p.vertical(x[over], y[over])
        f = floor.sample(x[over], y[over])
        depth = np.where(np.isfinite(f) & np.isfinite(zlo), f - zlo, -np.inf)
        d = float(depth.max())
        if d <= FLOOR_TOL:
            checked += 1
            continue
        if _measured_below_floor(p):
            exempt += 1
            continue
        checked += 1
        worst = max(worst, d)
        viol.append(f"AC-H3:below_floor:{p.id}:{d:.3f}")
    values = {"parts_over_envelope": checked + exempt, "exempt_measured": exempt, "worst_m": round(worst, 4)}
    return _result("AC-H3", True, not viol, f"{len(viol)} parts below the floor" if viol else "envelope clear",
                   values, viol)


# ----------------------------------------------------------------- AC-H4


def _components(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=int)
    e = np.array(edges, dtype=int).reshape(-1, 2)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def waterfall_connected(obj: WaterfallObject) -> bool:
    """One solid: cells joined across shared walls (4-neighbours whose z ranges overlap)."""
    if len(obj.cells) <= 1:
        return True
    idx = {(c.i, c.j): k for k, c in enumerate(obj.cells)}
    edges = []
    for k, c in enumerate(obj.cells):
        for di, dj in ((1, 0), (0, 1)):
            m = idx.get((c.i + di, c.j + dj))
            if m is not None:
                o = obj.cells[m]
                if min(c.top, o.top) - max(c.bottom, o.bottom) > 1e-6:
                    edges.append((k, m))
    return len(np.unique(_components(len(obj.cells), edges))) == 1


def _grounded(st: Structure, legs: list[Part], footings: list[Part], surface: FastGrid) -> list[str]:
    out = []
    for leg in legs:
        c = leg.verts.mean(axis=0)
        base, where = leg.lo[2], "leg"
        for ft in footings:
            if getattr(ft.element, "support_id", None) != leg.prism.element_id:
                continue
            if ft.lo[0] <= c[0] <= ft.hi[0] and ft.lo[1] <= c[1] <= ft.hi[1]:
                base, where = ft.lo[2], "footing"
                break
        s = float(surface.bilinear([c[0]], [c[1]])[0])
        if not np.isfinite(s):
            out.append(f"AC-H4:no_surface:{leg.id}")
        elif abs(base - s) > GROUND_TOL:
            out.append(f"AC-H4:not_grounded:{leg.id}:{where}:{base - s:+.3f}")
    return out


def gate_h4(model: SignerModel, by_st, surface: FastGrid | None) -> GateResult:
    """Grounded and connected (D-010)."""
    viol = []
    all_parts = [p for ps in by_st.values() for p in ps]
    templ_by_owner: dict[str, list[Part]] = {}
    for p in all_parts:
        if not p.waterfall:
            templ_by_owner.setdefault(p.structure.id, []).append(p)
            templ_by_owner.setdefault(p.prism.element_id, []).append(p)
    n_children = 0
    for st in model.structures:
        sparts = by_st.get(st.id, [])
        tmpl = [p for p in sparts if not p.waterfall]
        if st.family in TEMPLATED:
            if not tmpl:
                viol.append(f"AC-H4:no_parts:{st.id}")
            else:
                edges = [(i, j) for i, j in box_pairs(tmpl, pad=CONTACT)
                         if P.overlap_depth(tmpl[i].prism, tmpl[j].prism) > -CONTACT]
                lab = _components(len(tmpl), edges)
                groups = np.unique(lab)
                if len(groups) > 1:
                    sizes = np.bincount(lab)
                    small = int(np.argmin(sizes))
                    first = min(tmpl[k].id for k in np.flatnonzero(lab == small))
                    viol.append(f"AC-H4:disconnected:{st.id}:{len(groups)} groups, e.g. {first}")
                legs = [p for p in tmpl if p.kind in LEG_PARTS]
                foots = [p for p in tmpl if p.kind == "footing"]
                if not legs:
                    viol.append(f"AC-H4:no_support:{st.id}")
                elif surface is None:
                    viol.append(f"AC-H4:no_surface:{st.id}")
                else:
                    viol += _grounded(st, legs, foots, surface)
        for obj in st.waterfall:
            if not waterfall_connected(obj):
                viol.append(f"AC-H4:waterfall_not_one_solid:{obj.id}")
            if obj.parent_id is None:
                continue
            n_children += 1
            parents = templ_by_owner.get(obj.parent_id, [])
            if not parents:
                viol.append(f"AC-H4:parent_not_found:{obj.id}:{obj.parent_id}")
                continue
            cols = [p for p in sparts if p.waterfall and p.element is obj]
            pool = cols + parents
            reach = max(CONTACT, obj.cell)  # D-022: lateral contact is resolved to one cell
            touch = any(separation(pool[i].prism, pool[j].prism) <= reach
                        for i, j in box_pairs(pool, pad=reach) if i < len(cols) <= j)
            if not touch:
                viol.append(f"AC-H4:child_detached:{obj.id}:{obj.parent_id}")
    values = {"structures": len(model.structures), "waterfall_children": n_children}
    return _result("AC-H4", True, not viol, f"{len(viol)} violations" if viol else "grounded and connected",
                   values, viol)


# ----------------------------------------------------------------- AC-H5


def gate_h5(rerun_hashes) -> GateResult:
    if rerun_hashes is None:
        return _result("AC-H5", True, False, "not rerun", {"runs": 0}, ["AC-H5:not rerun"])
    hs = [str(h) for h in rerun_hashes]
    uniq = sorted(set(hs))
    values = {"runs": len(hs), "distinct": len(uniq)}
    if len(hs) < 2:
        return _result("AC-H5", True, False, "fewer than two runs", values, ["AC-H5:fewer than two runs"])
    if len(uniq) > 1:
        return _result("AC-H5", True, False, f"{len(uniq)} distinct hashes over {len(hs)} runs", values,
                       [f"AC-H5:hash:{h}" for h in uniq])
    return _result("AC-H5", True, True, f"{len(hs)} runs identical", values)


# ----------------------------------------------------------------- AC-H6


def _elements(st: Structure):
    yield "structure", st.id, st.prov
    yield "placement", st.id, st.placement.prov
    for group in (st.supports, st.spans, st.panels, st.attachments, st.footings, st.waterfall):
        for el in group:
            yield type(el).__name__.lower(), el.id, el.prov
            if isinstance(el, Panel) and el.bottom_prov is not None:
                yield "panel_bottom", el.id, el.bottom_prov


def gate_h6(model: SignerModel, meshes) -> GateResult:
    """Every element has provenance, rule-sourced ones name their rules; every mesh has a
    source and a confidence in [0, 1] (S8, D-008)."""
    viol = []
    n = 0
    for st in model.structures:
        for kind, eid, prov in _elements(st):
            n += 1
            if prov is None:
                viol.append(f"AC-H6:no_prov:{st.id}/{kind}:{eid}")
            elif prov.source == Source.RULE and not prov.rule_ids:
                viol.append(f"AC-H6:rule_without_id:{st.id}/{kind}:{eid}")
    for m in meshes:
        if not isinstance(m.source, Source):
            viol.append(f"AC-H6:mesh_no_source:{m.id}")
        c = m.confidence
        if c is None or not isinstance(c, (int, float)) or not math.isfinite(c) or not 0.0 <= c <= 1.0:
            viol.append(f"AC-H6:mesh_confidence:{m.id}")
    values = {"elements": n, "meshes": len(meshes)}
    return _result("AC-H6", True, not viol, f"{len(viol)} gaps" if viol else "provenance complete", values, viol)


# ----------------------------------------------------------------- AC-H7


def gate_h7(model: SignerModel) -> GateResult:
    roader = sorted(k for k in model.unit.inputs if "roader" in k.lower())
    if not roader:
        return _skip("AC-H7", True, "no Roader unit used")
    # TODO(AC-H7): test Signer solids against Roader solids once the Roader unit reader exists
    return _skip("AC-H7", True, "Roader conflict check not implemented yet", {"roader_inputs": roader})


# ----------------------------------------------------------------- AC-H8 and AC-A11


def _cell_lookup(obj: WaterfallObject, xyz: np.ndarray) -> np.ndarray:
    """Index into obj.cells of the cell under each point (plan only), -1 outside."""
    if not obj.cells or len(xyz) == 0:
        return np.full(len(xyz), -1)
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    dx, dy = xyz[:, 0] - obj.x, xyz[:, 1] - obj.y
    i = np.floor((c * dx + s * dy) / obj.cell).astype(np.int64)
    j = np.floor((-s * dx + c * dy) / obj.cell).astype(np.int64)
    ci = np.array([cl.i for cl in obj.cells], dtype=np.int64)
    cj = np.array([cl.j for cl in obj.cells], dtype=np.int64)
    off = min(ci.min(), cj.min(), i.min(), j.min())
    big = max(ci.max(), cj.max(), i.max(), j.max()) - off + 1
    keys = (ci - off) * big + (cj - off)
    order = np.argsort(keys)
    q = (i - off) * big + (j - off)
    pos = np.clip(np.searchsorted(keys[order], q), 0, len(keys) - 1)
    return np.where(keys[order][pos] == q, order[pos], -1)


def _explain(model: SignerModel, parts: list[Part], points, evidence) -> dict | None:
    """Which static evidence points are explained by a template prism (within 0.3 m) or a
    waterfall column (in its footprint, z within 0.1 m of its range)."""
    if evidence is None or points is None:
        return None
    idx, cid, band = [], [], []
    for c in evidence.static:
        ix = np.asarray(c.index, dtype=np.int64)
        idx.append(ix)
        cid += [c.id] * len(ix)
        band += [c.band] * len(ix)
    idx = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
    xyz = points.xyz[idx] if len(idx) else np.zeros((0, 3))
    ok = np.zeros(len(idx), dtype=bool)
    for p in parts:
        if p.waterfall or not len(xyz):
            continue
        m = np.flatnonzero(~ok & np.all((xyz >= p.lo - EXPLAIN_TEMPLATE) & (xyz <= p.hi + EXPLAIN_TEMPLATE), axis=1))
        if len(m):
            ok[m[p.signed_distance(xyz[m]) <= EXPLAIN_TEMPLATE]] = True
    for st in model.structures:
        for obj in st.waterfall:
            rest = np.flatnonzero(~ok)
            if not len(rest):
                break
            k = _cell_lookup(obj, xyz[rest])
            hit = k >= 0
            if not hit.any():
                continue
            top = np.array([c.top for c in obj.cells])[k[hit]]
            bot = np.array([c.bottom for c in obj.cells])[k[hit]]
            z = xyz[rest[hit], 2]
            ok[rest[hit][(z >= bot - EXPLAIN_COLUMN_Z) & (z <= top + EXPLAIN_COLUMN_Z)]] = True
    logged = np.array([e.centroid for e in model.exclusions if set(LOGGED_POINT) & set(e.flags)],
                      dtype=float).reshape(-1, 3)
    if len(logged) and len(xyz):
        rest = np.flatnonzero(~ok)
        d, _ = cKDTree(logged).query(xyz[rest])
        ok[rest[d <= 1e-3]] = True
    left = {e.id for e in model.exclusions if set(LOGGED_CLUSTER) & set(e.flags)}
    if left and len(xyz):
        ok |= np.array([c in left for c in cid], dtype=bool)
    return {"index": idx, "xyz": xyz, "cluster": np.array(cid, dtype=object), "band": np.array(band, dtype=object),
            "explained": ok}


def gate_h8(model: SignerModel, evidence, explain) -> GateResult:
    """Nothing static is dropped: every static return is explained, and every cluster is
    either in a structure or logged as an exclusion."""
    if evidence is None or explain is None:
        return _result("AC-H8", True, False, "no evidence", {}, ["AC-H8:no evidence"])
    ok = explain["explained"]
    n = len(ok)
    bad = np.flatnonzero(~ok)
    viol = []
    for k in bad[:CAP]:
        x, y, z = explain["xyz"][k]
        viol.append(f"AC-H8:unexplained:{explain['cluster'][k]}:{x:.2f},{y:.2f},{z:.2f}")
    known = {c for st in model.structures for c in st.cluster_ids} | {e.id for e in model.exclusions}
    clusters = sorted({c.id for c in evidence.static} | {c.id for c in evidence.excluded})
    missing = [c for c in clusters if c not in known]
    viol += [f"AC-H8:cluster_unaccounted:{c}" for c in missing]
    share = float(ok.mean()) if n else 1.0
    values = {"static_points": n, "explained": int(ok.sum()), "unexplained": len(bad),
              "explained_share": round(share, 6), "clusters": len(clusters), "clusters_unaccounted": len(missing)}
    passed = len(bad) == 0 and not missing
    res = _result("AC-H8", True, passed, f"{share:.2%} of static points explained, {len(missing)} clusters "
                                         "unaccounted", values, viol)
    res.values["violation_count"] = len(bad) + len(missing)
    return res


def gate_a11(explain) -> GateResult:
    if explain is None:
        return _skip("AC-A11", False, "no evidence")
    m = explain["band"] == "overhead"
    if not m.any():
        return _skip("AC-A11", False, "no overhead-band static points")
    share = float(explain["explained"][m].mean())
    t = TARGETS["AC-A11"]
    return _result("AC-A11", False, share >= t, f"{share:.2%} of overhead static points explained (target {t:.0%})",
                   {"overhead_points": int(m.sum()), "explained_share": round(share, 6), "target": t})


# ----------------------------------------------------------------- AC-H9


def gate_h9(parts: list[Part], points, evidence, refs: SiteReferences | None, surface: FastGrid | None,
            envelope: FastGrid | None) -> GateResult:
    """No vehicles rendered: nothing near a listed vehicle below the vehicle height, no
    vehicle-like part on the road, no vehicle or transient return inside a solid."""
    book = default_book()
    hmax = book.value("vehicle.height_max")
    touch = book.value("vehicle.touch")
    viol = []
    reviewed = refs is not None and refs.has_vehicles and refs.vehicles_reviewed
    if not reviewed:
        viol.append("AC-H9:no reviewed vehicle reference")
    if surface is None or envelope is None:
        viol.append("AC-H9:no context")
        return _result("AC-H9", True, False, "no context", {"reviewed": reviewed}, viol)

    samples = {}
    for p in parts:
        x, y = p.footprint_samples()
        over = envelope.sample(x, y) >= 0.5
        samples[p.id] = (x, y, over)

    def roadside_support(p: Part) -> bool:
        return p.kind in SUPPORT_PARTS and not samples[p.id][2].any()

    # listed vehicles
    for v in (refs.vehicles if refs is not None else []):
        if v.xy is None:
            continue
        s = float(surface.sample([v.xy[0]], [v.xy[1]])[0])
        pt = Point(v.xy)
        for p in parts:
            if roadside_support(p):
                continue
            if (p.lo[0] - VEHICLE_PLAN > v.xy[0] or p.hi[0] + VEHICLE_PLAN < v.xy[0]
                    or p.lo[1] - VEHICLE_PLAN > v.xy[1] or p.hi[1] + VEHICLE_PLAN < v.xy[1]):
                continue
            if MultiPoint(p.verts[:, :2]).convex_hull.distance(pt) > VEHICLE_PLAN:
                continue
            if np.isfinite(s) and p.lo[2] - s < hmax:
                viol.append(f"AC-H9:near_vehicle:{v.id}:{p.id}:{p.lo[2] - s:.2f}")

    # vehicle-like parts on the road
    n_road = 0
    for p in parts:
        if p.kind in SUPPORT_PARTS:
            continue
        x, y, over = samples[p.id]
        if not over.any():
            continue
        zlo, zhi = p.vertical(x[over], y[over])
        s = surface.sample(x[over], y[over])
        ok = np.isfinite(s) & np.isfinite(zlo)
        if not ok.any():
            continue
        bottom = float(np.min(zlo[ok] - s[ok]))
        top = float(np.max(zhi[ok] - s[ok]))
        if bottom < touch and top <= hmax:
            n_road += 1
            viol.append(f"AC-H9:on_road:{p.id}:{bottom:.2f}..{top:.2f}")

    # vehicle or transient returns inside a solid
    n_inside = 0
    if evidence is not None and points is not None and evidence.label is not None:
        lab = np.asarray(evidence.label)
        mask = (lab == int(Label.VEHICLE)) | (lab == int(Label.TRANSIENT))
        xyz = points.xyz[mask]
        if len(xyz):
            inside = np.zeros(len(xyz), dtype=bool)
            for p in parts:
                m = np.flatnonzero(np.all((xyz >= p.lo) & (xyz <= p.hi), axis=1))
                if not len(m):
                    continue
                hit = m[p.signed_distance(xyz[m]) < -1e-3]
                if len(hit):
                    inside[hit] = True
                    viol.append(f"AC-H9:vehicle_point_inside:{p.id}:{len(hit)}")
            n_inside = int(inside.sum())
    values = {"reviewed": reviewed, "vehicles": len(refs.vehicles) if refs is not None else 0,
              "on_road_parts": n_road, "vehicle_points_inside": n_inside, "height_max": hmax, "touch": touch}
    return _result("AC-H9", True, not viol, f"{len(viol)} violations" if viol else "no vehicles rendered",
                   values, viol)


# ----------------------------------------------------------------- accuracy


def _holdout(points, evidence) -> np.ndarray | None:
    if evidence is None or points is None or evidence.holdout is None:
        return None
    h = np.asarray(evidence.holdout, dtype=bool)
    if len(h) != len(points):
        return None
    if evidence.label is not None and len(evidence.label) == len(h):
        h = h & (np.asarray(evidence.label) == int(Label.STATIC))
    return h if h.any() else None


def _highest_per_cell(xyz: np.ndarray, cell: float = TOP_CELL) -> np.ndarray:
    """Index of the highest point in each plan cell: the top-face return there."""
    if not len(xyz):
        return np.zeros(0, dtype=np.int64)
    i = np.floor(xyz[:, 0] / cell).astype(np.int64)
    j = np.floor(xyz[:, 1] / cell).astype(np.int64)
    order = np.lexsort((-xyz[:, 2], j, i))
    key = np.column_stack([i, j])[order]
    first = np.r_[True, np.any(key[1:] != key[:-1], axis=1)]
    return order[first]


def gate_a1(model: SignerModel, by_st, points, evidence) -> GateResult:
    """Top elevation RMS of each span against held-out returns near its top face (D-011):
    the highest held-out return per 0.5 m plan cell within 0.5 m of the template top."""
    h = _holdout(points, evidence)
    if h is None:
        return _skip("AC-A1", False, "no held-out points")
    xyz = points.xyz[h]
    res_all, per = [], {}
    for st in model.structures:
        if st.family not in TEMPLATED:
            continue
        for sp in st.spans:
            sparts = [p for p in by_st.get(st.id, []) if not p.waterfall and p.prism.element_id == sp.id]
            if not sparts:
                continue
            lo = np.min([p.lo for p in sparts], axis=0)
            hi = np.max([p.hi for p in sparts], axis=0)
            m = np.all((xyz[:, :2] >= lo[:2]) & (xyz[:, :2] <= hi[:2]), axis=1) & \
                (xyz[:, 2] >= hi[2] - NEAR_TOP - sp.depth) & (xyz[:, 2] <= hi[2] + NEAR_TOP)
            q = xyz[m]
            if not len(q):
                continue
            top = np.full(len(q), -np.inf)
            for p in sparts:
                _, zhi = p.vertical(q[:, 0], q[:, 1])
                top = np.fmax(top, np.where(np.isfinite(zhi), zhi, -np.inf))
            near = np.flatnonzero(np.isfinite(top) & (np.abs(q[:, 2] - top) <= NEAR_TOP))
            near = near[_highest_per_cell(q[near])]
            r = q[near, 2] - top[near]
            if len(r):
                per[sp.id] = {"points": len(r), "rms": round(_rms(r), 4), "bias": round(float(r.mean()), 4)}
                res_all.append(r)
    if not res_all:
        return _skip("AC-A1", False, "no held-out points near a span top")
    rms = _rms(np.concatenate(res_all))
    t = TARGETS["AC-A1"]
    return _result("AC-A1", False, rms <= t, f"top RMS {rms:.3f} m (target {t} m)",
                   {"rms": round(rms, 4), "target": t, "spans": per})


def _matched(model, refs, matches, attr):
    if refs is None or matches is None:
        return []
    out = []
    for r in refs.structures:
        if r.id in matches and getattr(r, attr):
            out.append((r, model.structure(matches[r.id][0])))
    return out


def gate_a2(model, refs, matches) -> GateResult:
    pairs = _matched(model, refs, matches, "supports_xy")
    if not pairs:
        return _skip("AC-A2", False, "no reference supports")
    d, per = [], {}
    for r, st in pairs:
        ms = [st.placement.to_unit(su.u, 0.0) for su in st.supports]
        if not ms:
            continue
        xy = np.array([[float(a), float(b)] for a, b in ms])
        dd = [float(np.min(np.hypot(xy[:, 0] - sx, xy[:, 1] - sy))) for sx, sy in r.supports_xy]
        per[r.id] = [round(x, 3) for x in dd]
        d += dd
    if not d:
        return _skip("AC-A2", False, "matched structures have no supports")
    rms = _rms(d)
    t = TARGETS["AC-A2"]
    return _result("AC-A2", False, rms <= t, f"support plan RMS {rms:.3f} m (target {t} m)",
                   {"rms": round(rms, 4), "target": t, "structures": per, "reviewed": refs.structures_reviewed})


def gate_a3(model, refs, matches) -> GateResult:
    pairs = _matched(model, refs, matches, "span_m")
    pairs = [(r, st) for r, st in pairs if st.spans]
    if not pairs:
        return _skip("AC-A3", False, "no reference span lengths")
    per = {}
    for r, st in pairs:
        length = max(sp.u_end for sp in st.spans) - min(sp.u_start for sp in st.spans)
        per[r.id] = round(length - r.span_m, 4)
    worst = max(abs(v) for v in per.values())
    t = TARGETS["AC-A3"]
    return _result("AC-A3", False, worst <= t, f"worst span error {worst:.3f} m (target {t} m)",
                   {"worst": worst, "target": t, "errors": per, "reviewed": refs.structures_reviewed})


def gate_a4(model, by_st, refs, matches, surface, envelope) -> GateResult:
    pairs = _matched(model, refs, matches, "clearance_m")
    if not pairs or surface is None or envelope is None:
        return _skip("AC-A4", False, "no reference clearances" if not pairs else "no context")
    per = {}
    for r, st in pairs:
        low = np.inf
        for p in by_st.get(st.id, []):
            x, y = p.footprint_samples()
            over = envelope.sample(x, y) >= 0.5
            if not over.any():
                continue
            zlo, _ = p.vertical(x[over], y[over])
            c = zlo - surface.sample(x[over], y[over])
            c = c[np.isfinite(c)]
            if len(c):
                low = min(low, float(c.min()))
        if np.isfinite(low):
            per[r.id] = round(low - r.clearance_m, 4)
    if not per:
        return _skip("AC-A4", False, "matched structures are not over the envelope")
    worst = max(abs(v) for v in per.values())
    t = TARGETS["AC-A4"]
    return _result("AC-A4", False, worst <= t, f"worst clearance error {worst:.3f} m (target {t} m)",
                   {"worst": worst, "target": t, "errors": per, "reviewed": refs.structures_reviewed})


def gate_a7(model, refs, matches) -> GateResult:
    if refs is None or matches is None or not refs.has_structures:
        return _skip("AC-A7", False, "no reference")
    ref_oh = [r for r in refs.all_structures() if r.family in OVERHEAD]
    mod_oh = [st for st in model.structures if st.family in OVERHEAD]
    if not ref_oh:
        return _skip("AC-A7", False, "no overhead reference structures")
    matched_refs = [r for r in ref_oh if r.id in matches]
    matched_st = {matches[r.id][0] for r in matched_refs}
    recall = len(matched_refs) / len(ref_oh)
    precision = (sum(1 for st in mod_oh if st.id in matched_st) / len(mod_oh)) if mod_oh else 0.0
    t = TARGETS["AC-A7"]
    return _result("AC-A7", False, recall >= t and precision >= t,
                   f"recall {recall:.2%}, precision {precision:.2%} (target {t:.0%})",
                   {"recall": round(recall, 4), "precision": round(precision, 4), "target": t,
                    "reference": len(ref_oh), "model": len(mod_oh), "reviewed": refs.structures_reviewed})


def _wf_top(z: np.ndarray, small: float) -> float:
    """FR-WF-3 top of a cell's returns: the maximum below `small` returns, else the 95th percentile."""
    return float(z.max()) if len(z) < small else float(np.percentile(z, 95))


def gate_a10(model: SignerModel, points, evidence) -> GateResult:
    """Waterfall tops against held-out returns in the same cells (D-011). Published cell levels use
    every return, so per cell the top is re-derived from its kept returns by FR-WF-3 (quantized up)
    and compared with the FR-WF-3 top of its held-out returns, both from the returns in the cell's
    column (z from bottom - 0.1 m to top + A10_ABOVE). Only cells with at least one kept and
    A10_MIN_HELDOUT held-out returns count; attached cells are skipped (their top is a part's
    underside, D-010) and a cut top bounds the training top."""
    from signer.solids.floor import quantize_up
    from signer.waterfall import params as wfp

    h = _holdout(points, evidence)
    if h is None:
        return _skip("AC-A10", False, "no held-out points")
    lab = np.asarray(evidence.label)
    held = points.xyz[h]
    kept = points.xyz[~np.asarray(evidence.holdout, dtype=bool) & (lab == int(Label.STATIC))]
    small = wfp.value(None, wfp.SMALL_CELL)
    r, skipped_sparse, attached = [], 0, 0
    for st in model.structures:
        for obj in st.waterfall:
            kh, kk = _cell_lookup(obj, held), _cell_lookup(obj, kept)
            for n, c in enumerate(obj.cells):
                zh = held[kh == n, 2]
                if not len(zh):
                    continue
                if "FR-WF-5:attached" in c.flags:
                    attached += 1
                    continue
                zk = kept[kk == n, 2]
                zh = zh[(zh >= c.bottom - EXPLAIN_COLUMN_Z) & (zh <= c.top + A10_ABOVE)]
                zk = zk[(zk >= c.bottom - EXPLAIN_COLUMN_Z) & (zk <= c.top + EXPLAIN_COLUMN_Z)]
                if not len(zk) or len(zh) < A10_MIN_HELDOUT:
                    skipped_sparse += 1
                    continue
                top = float(quantize_up(_wf_top(zk, small)))
                if "FR-WF-7:cut" in c.flags:
                    top = min(top, c.top)
                r.append(_wf_top(zh, small) - top)
    values = {"cells": len(r), "skipped_without_kept_or_sparse": skipped_sparse, "skipped_attached": attached,
              "min_heldout": A10_MIN_HELDOUT, "target": TARGETS["AC-A10"]}
    if not r:
        return _skip("AC-A10", False, "no waterfall cell holds both kept and held-out returns", values)
    rms = _rms(r)
    t = TARGETS["AC-A10"]
    values.update(rms=round(rms, 4), median_abs=round(float(np.median(np.abs(r))), 4))
    return _result("AC-A10", False, rms <= t, f"waterfall top RMS {rms:.3f} m over {len(r)} cells (target {t} m)",
                   values)
