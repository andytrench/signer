"""Stage 7: completing what was not observed (FR-OC-1, FR-OC-2, FR-SG-10).

Rule-filled values (panel bottoms, truss depth) are checked against what the
lidar saw. A filled part may not contain returns of other objects or ground
returns (the lidar saw through that space), and over the travel envelope it
may not reach below the clearance floor. Where it would, it is shrunk and
flagged `FR-RC:free_space` or `FR-SG-10:floor`; measured parts are never moved,
only flagged (`FR-SG-10:below_floor`). Finally no two parts of a structure may
share interior volume (FR-SV-7, D-009).
"""

from __future__ import annotations

import numpy as np

from signer.fit.params import value
from signer.model import parts as P
from signer.model.provenance import Source
from signer.model.schema import Structure

MIN_PANEL_HEIGHT = 0.1  # m, a shrunk panel keeps at least this much plate below its measured top


def complete(st: Structure, points, evidence, book, own: np.ndarray) -> None:
    """Rule completion of one fitted structure, in place. `own` is a boolean mask of
    the structure's kept static returns over the unit's points."""
    if not st.spans:
        return
    keep = np.ones(len(points), dtype=bool) if evidence.holdout is None else ~evidence.holdout
    other = keep & ~own
    lo, hi = _bounds(st)
    near = (other & (points.x >= lo[0]) & (points.x <= hi[0]) & (points.y >= lo[1]) & (points.y <= hi[1])
            & (points.z >= lo[2]) & (points.z <= hi[2]))
    seen = points.xyz[near]
    margin = value(book, "complete.free_space_margin")
    _panels_to_catwalk(st, book)
    for pn in st.panels:
        if pn.bottom_prov is None or pn.bottom_prov.source != Source.RULE:
            _flag_measured_floor(st, pn, evidence)
            continue
        _panel_free_space(st, pn, seen, margin)
        _panel_floor(st, pn, evidence)
    _span_checks(st, seen, margin, evidence)
    resolve_overlaps(st)


def _bounds(st: Structure) -> tuple[np.ndarray, np.ndarray]:
    vs = np.vstack([pr.vertices() for pr in P.structure_prisms(st)])
    return vs.min(0) - 0.5, vs.max(0) + 0.5


def _panel_box(st: Structure, pn):
    return next(pr for pr in P.structure_prisms(Structure(st.id, st.family, st.placement, panels=[pn])))


def _add(prov, flag: str) -> None:
    if flag not in prov.flags:
        prov.flags = sorted(prov.flags + [flag])


def _panels_to_catwalk(st: Structure, book) -> None:
    """A rule panel bottom just above a catwalk on the same side reaches down to it (FR-OC-1);
    one that would pass through the catwalk stops on it."""
    gap = value(book, "complete.catwalk_gap")
    for pn in st.panels:
        if pn.bottom_prov is None or pn.bottom_prov.source != Source.RULE:
            continue
        bottom = pn.top_z - pn.height
        for at in st.attachments:
            if at.kind != "catwalk" or at.v * pn.side <= 0:
                continue
            if at.u + at.du / 2 <= pn.u_center - pn.width / 2 or at.u - at.du / 2 >= pn.u_center + pn.width / 2:
                continue
            cw_top = at.z + at.dz / 2
            if cw_top >= pn.top_z - MIN_PANEL_HEIGHT:
                continue
            if 0.0 <= bottom - cw_top <= gap or bottom < cw_top:
                pn.height = pn.top_z - cw_top
                pn.bottom_prov.rule_ids = sorted(set(pn.bottom_prov.rule_ids + ["complete.catwalk_gap"]))
                _add(pn.bottom_prov, "FR-OC-1:panel_to_catwalk")
                bottom = cw_top


def _panel_free_space(st: Structure, pn, seen: np.ndarray, margin: float) -> None:
    if not len(seen):
        return
    pr = _panel_box(st, pn)
    inside = pr.signed_distance(seen) < 0
    if not inside.any():
        return
    zmax = float(seen[inside, 2].max())
    new_bottom = min(zmax + margin, pn.top_z - MIN_PANEL_HEIGHT)
    pn.height = pn.top_z - new_bottom
    _add(pn.bottom_prov, "FR-RC:free_space")


def _floor_under(st: Structure, evidence, u0: float, u1: float, v0: float, v1: float) -> float | None:
    """Highest clearance floor under a plan rectangle, over the travel envelope only (FR-SG-9)."""
    us = np.linspace(u0, u1, max(2, int(np.ceil((u1 - u0) / 0.5)) + 1))
    vs = np.linspace(v0, v1, max(2, int(np.ceil((v1 - v0) / 0.5)) + 1))
    uu, vv = np.meshgrid(us, vs)
    x, y = st.placement.to_unit(uu.ravel(), vv.ravel())
    env = np.nan_to_num(evidence.context.envelope.sample(x, y), nan=0.0) > 0.5
    if not env.any():
        return None
    f = evidence.context.floor.sample(x[env], y[env])
    f = f[np.isfinite(f)]
    return float(f.max()) if len(f) else None


def _panel_floor(st: Structure, pn, evidence) -> None:
    v0, v1 = sorted((pn.side * pn.v_back, pn.side * (pn.v_back + pn.thickness)))
    f = _floor_under(st, evidence, pn.u_center - pn.width / 2, pn.u_center + pn.width / 2, v0, v1)
    if f is None or pn.top_z - pn.height >= f:
        return
    if pn.top_z - MIN_PANEL_HEIGHT < f:
        pn.height = MIN_PANEL_HEIGHT
        _add(pn.bottom_prov, "FR-SG-10:below_floor")
        return
    pn.height = pn.top_z - f
    _add(pn.bottom_prov, "FR-SG-10:floor")


def _flag_measured_floor(st: Structure, pn, evidence) -> None:
    v0, v1 = sorted((pn.side * pn.v_back, pn.side * (pn.v_back + pn.thickness)))
    f = _floor_under(st, evidence, pn.u_center - pn.width / 2, pn.u_center + pn.width / 2, v0, v1)
    if f is not None and pn.top_z - pn.height < f:
        prov = pn.bottom_prov or pn.prov
        _add(prov, "FR-SG-10:below_floor")


def _span_checks(st: Structure, seen: np.ndarray, margin: float, evidence) -> None:
    """A rule-filled truss depth may not pass through other returns or the floor; a measured
    span below the floor is kept and flagged."""
    sp = st.spans[0]
    half = sp.width / 2 if sp.kind == "truss" else sp.node / 2
    bottom = P.span_bottom(sp)
    f = _floor_under(st, evidence, sp.u_start, sp.u_end, -half, half)
    if sp.kind != "truss" or "truss.depth" not in sp.prov.rule_ids:
        if f is not None and bottom < f:
            _add(sp.prov, "FR-SG-10:below_floor")
        return
    limit = bottom
    if len(seen):
        u, v = st.placement.to_local(seen[:, 0], seen[:, 1])
        m = (u >= sp.u_start) & (u <= sp.u_end) & (np.abs(v) <= half) & (seen[:, 2] >= bottom) & (
            seen[:, 2] < sp.top_z - sp.node)
        if m.any():
            limit = max(limit, float(seen[m, 2].max()) + margin)
            _add(sp.prov, "FR-RC:free_space")
    if f is not None and limit < f:
        limit = f
        _add(sp.prov, "FR-SG-10:floor")
    if limit > bottom:
        from signer.fit.template import footing_dv

        depth = sp.top_z - limit
        n = sp.n_panels
        try:
            node = P.truss_node_size(depth, sp.length / n, sp.chord, sp.web)
        except ValueError:
            _add(sp.prov, "FR-RC:depth_unresolved")
            return
        sp.depth, sp.node = depth, node
        P.consistent_supports(st)
        for ft in st.footings:
            su = next(s for s in st.supports if s.id == ft.support_id)
            ft.u = su.u
            ft.v = ft.v if su.legs == 1 else (abs(su.leg_spacing) / 2) * (1 if ft.v > 0 else -1)
            ft.dv = footing_dv(su, ft.du)


def overlaps(st: Structure, tol: float = 1e-6) -> list[tuple[str, str, float]]:
    """Pairs of a structure's parts whose interiors overlap; span members against each other
    are disjoint by construction (D-009) and skipped."""
    prisms = P.structure_prisms(st)
    span_ids = {sp.id for sp in st.spans}
    out = []
    for i, a in enumerate(prisms):
        for b in prisms[i + 1:]:
            if a.element_id in span_ids and b.element_id in span_ids:
                continue
            if a.element_id == b.element_id and a.part in ("support_leg", "pole"):
                continue
            d = P.overlap_depth(a, b)
            if d > tol:
                out.append((a.mesh_id, b.mesh_id, d))
    return out


def resolve_overlaps(st: Structure) -> None:
    """Shrink rule-filled extents that overlap another part; flag anything left."""
    for _ in range(3):
        bad = overlaps(st)
        if not bad:
            return
        changed = False
        ids = {m.split(":")[0] for pair in bad for m in pair[:2]}
        for pn in st.panels:
            if pn.id not in ids:
                continue
            for at in st.attachments:
                if at.id in ids and at.v * pn.side > 0:
                    top = at.z + at.dz / 2
                    if pn.top_z - pn.height < top < pn.top_z - MIN_PANEL_HEIGHT:
                        pn.height = pn.top_z - top
                        _add(pn.bottom_prov or pn.prov, "FR-SV-7:shrunk")
                        changed = True
        if not changed:
            break
    if overlaps(st):
        st.flags = sorted(set(st.flags + ["FR-SV-7:overlap"]))
