"""Stage 6: template fit of OH-TRUSS and OH-TUBE (FR-FT-1 to FR-FT-7, D-001).

Lidar measures the template's parameters; it never invents shapes. Each
element records where its parameters came from (D-008): measured elements carry
point counts and residuals, rule-filled values carry their rule ids, and a
measured value outside its rule's range is kept and flagged (FR-RL-3).
"""

from __future__ import annotations

import math

import numpy as np

from signer.classify import Assessment, lower_chord, lower_chord_bottom
from signer.conflate import Candidate, road_ref
from signer.fit.params import value
from signer.fit.section import Section
from signer.model import parts as P
from signer.model.provenance import Provenance, Source
from signer.model.schema import TEMPLATE_OF, Attachment, Footing, Panel, Placement, Span, Structure, Support
from signer.model.serialize import stable_id


def _rule(book, rule_id: str, family: str, era: str) -> tuple[float, Provenance]:
    return book.fill(rule_id, family=family, era=era)


def _range_flag(book, rule_id: str, v: float, family: str, era: str) -> list[str]:
    ok, _ = book.evaluate(rule_id, v, family=family, era=era)
    return [] if ok else [f"FR-RL-3:out_of_range:{rule_id}"]


def _measured(n: int, flags: list[str] | None = None, rule_ids: list[str] | None = None) -> Provenance:
    conf = round(min(0.95, 0.4 + 0.1 * math.log2(1 + max(n, 0))), 3)
    return Provenance(Source.MEASURED, conf, int(n), rule_ids=sorted(rule_ids or []), flags=sorted(flags or []))


def surface_z(evidence, x: float, y: float) -> float:
    s = evidence.context.surface
    z = float(s.bilinear(np.array([x]), np.array([y]))[0])
    if not math.isfinite(z):
        z = float(s.sample(np.array([x]), np.array([y]))[0])
    return z


def fit_bridge(points, cand: Candidate, asm: Assessment, evidence, roads, book, era: str, sid: str) -> Structure:
    sec: Section = asm.section
    fam = TEMPLATE_OF[asm.family]  # template and rule family (D-018)
    kw = {"family": fam, "era": era}
    flags: list[str] = []

    # supports along u (FR-FT-1); section.measure placed every end, by rule where unseen
    sa, sb = sorted(sec.supports, key=lambda s: s.side)
    ua, ub = sa.u, sb.u
    length = ub - ua
    umid = (ua + ub) / 2
    ox, oy = sec.to_xy(umid, sec.vc)
    U = sec.u - umid
    V = sec.v - sec.vc
    Z = sec.z

    ref = road_ref(roads, float(ox), float(oy))
    rh = ref.heading if ref is not None else None
    skew = 0.0 if rh is None else (sec.heading + math.pi / 2 - rh + math.pi / 2) % math.pi - math.pi / 2
    pl = Placement(float(ox), float(oy), sec.heading, [ref.road_id] if ref else [], rh, float(skew),
                   ref.station if ref else None, ref.offset if ref else None, _measured(len(sec.idx)))
    st = Structure(sid, asm.family, pl, cluster_ids=list(cand.cluster_ids), family_confidence=asm.confidence,
                   second_family=asm.second, review=asm.review, era=era, flags=list(asm.flags))
    span = _fit_span(st, sec, asm, U, V, Z, length, book, kw, era)
    st.spans = [span]
    st.supports = _fit_supports(st, (sa, sb), book, kw)
    P.consistent_supports(st)
    _fit_footings(st, [sa.base_z, sb.base_z], evidence, book, kw)
    if asm.family == "OH-TOLL":
        # D-018: readers, cameras, antennas and walkways are waterfall children until milestone 3
        flags.append("D-018:equipment_as_waterfall")
    else:
        used = _support_mask(st, U, V, Z)
        st.attachments = _fit_catwalk(st, U, V, Z, used, book, kw)
        st.panels = _fit_panels(st, sec, cand, evidence, U, V, Z, book, kw)
    st.flags = sorted(set(st.flags + flags))
    return st


# ----------------------------------------------------------------- span (S3)


def _fit_span(st, sec: Section, asm: Assessment, U, V, Z, length, book, kw, era) -> Span:
    fam = kw["family"]
    top = float(sec.top_z)
    sid = stable_id("sn", st.id, "span", 0)
    top_n = int(sec.top_mask.sum())
    if fam == "OH-TUBE":
        rule_ids: list[str] = []
        fl: list[str] = []
        if top_n >= 10:
            d = round(sec.core / 0.96, 3)  # p2..p98 of a uniform plan spread covers 96% of the diameter
            fl += _range_flag(book, "tube.diameter", d, fam, era)
        else:
            d, _ = _rule(book, "tube.diameter", fam, era)
            rule_ids.append("tube.diameter")
        node = round(d + book.value("tube.node_margin", **kw), 3)
        rule_ids.append("tube.node_margin")
        fl += _range_flag(book, "tube.span", length, fam, era)
        return Span(sid, "tube", -length / 2, length / 2, top, d, d, 1, 0.0, 0.0, node,
                    _measured(top_n, fl, rule_ids))

    rule_ids = ["truss.panel_spacing", "truss.chord", "truss.web"]
    fl = []
    spacing = book.value("truss.panel_spacing", **kw)
    chord = book.value("truss.chord", **kw)
    web = book.value("truss.web", **kw)
    lower = asm.lower if asm.lower is not None else lower_chord(sec, book, fam)
    if lower is not None:
        depth = round(top - lower_chord_bottom(sec, lower, book), 3)
        fl += _range_flag(book, "truss.depth", depth, fam, era)
    else:
        depth = book.value("truss.depth", **kw)
        rule_ids.append("truss.depth")
    try:
        n, node = truss_panels(depth, length, book, kw)
    except ValueError:
        depth = book.value("truss.depth", **kw)
        rule_ids.append("truss.depth")
        fl.append("FR-FT-2:depth_unresolved")
        n, node = truss_panels(depth, length, book, kw)
    if n != max(1, round(length / spacing)):
        fl.append("FR-SG-2:panel_count_adjusted")
    if sec.box:
        width = round(sec.core + node, 3)
        fl += _range_flag(book, "truss.width", width, fam, era)
    else:
        width = book.value("truss.width", **kw)
        rule_ids.append("truss.width")
    fl += _range_flag(book, "truss.span", length, fam, era)
    return Span(sid, "truss", -length / 2, length / 2, top, depth, width, n, chord, web, node,
                _measured(top_n, fl, rule_ids))


def truss_panels(depth: float, length: float, book, kw) -> tuple[int, float]:
    """Panel count and node size (FR-SG-2): the rule spacing's count, or where its node blocks
    cannot keep the diagonals on one face, the count within the spacing rule's range with the
    smallest node block (ties to the count nearest the rule's)."""
    rule = book.get("truss.panel_spacing", **kw)
    chord, web = book.value("truss.chord", **kw), book.value("truss.web", **kw)
    n0 = max(1, round(length / rule.typical))
    try:
        return n0, P.truss_node_size(depth, length / n0, chord, web)
    except ValueError:
        pass
    best = None
    for n in range(max(1, math.ceil(length / rule.high)), max(1, math.floor(length / rule.low)) + 1):
        try:
            node = P.truss_node_size(depth, length / n, chord, web)
        except ValueError:
            continue
        if best is None or (node, abs(n - n0)) < (best[1], abs(best[0] - n0)):
            best = (n, node)
    if best is None:
        raise ValueError(f"no truss panel count fits depth {depth} over {length} m (FR-SG-2)")
    return best


# ----------------------------------------------------------------- supports and footings (S2, S6)


def _fit_supports(st, ev, book, kw) -> list[Support]:
    fam = kw["family"]
    out = []
    sp = st.spans[0]
    for k, s in enumerate(ev):
        u = sp.u_start if s.side < 0 else sp.u_end
        legs = s.legs if s.legs is not None else int(book.value("support.legs", **kw))
        seen_legs = s.legs is not None
        extra = []
        if sp.kind == "truss" and legs != 2:  # a truss end frame stands under both node rows (D-009)
            legs, seen_legs = 2, False
            extra = ["FR-FT-1:truss_end_frame"]
        size_rule = "support.leg" if legs == 2 else "support.post"
        size = book.value(size_rule, **kw)
        if s.source == "column":
            prov = _measured(s.points, extra, [size_rule] + ([] if seen_legs else ["support.legs"]))
        elif s.source == "span_end":
            prov = _measured(s.points, ["FR-FT-1:span_end"] + extra, [size_rule, "support.legs"])
        else:
            _, prov = _rule(book, "support.offset_from_edge", fam, st.era)
            prov.rule_ids = sorted(set(prov.rule_ids + [size_rule, "support.legs"]))
            prov.flags = sorted(set(prov.flags + extra))
        out.append(Support(stable_id("sp", st.id, "support", k), u, 0.0, 0.0, size, legs, s.spacing or 0.0, prov))
    return out


def leg_vs(su: Support) -> list[float]:
    return [0.0] if su.legs == 1 else [-su.leg_spacing / 2, su.leg_spacing / 2]


def footing_dv(su: Support, side: float) -> float:
    """FR-SV-7: the pedestals of a two-leg frame meet at most between the legs, never overlap."""
    return side if su.legs == 1 else min(side, abs(su.leg_spacing))


def _fit_footings(st: Structure, seen: list[float | None], evidence, book, kw) -> None:
    """One pedestal per leg; its top from footing-level returns where seen, else footing.height.
    The top is shared by the legs of a support, so it stands above the highest leg ground
    (FR-SV-3), and seen base returns more than footing.height's range above the lowest are
    not a pedestal (FR-SG-6, flag FR-SG-6:base_not_a_footing)."""
    fam, era = kw["family"], kw["era"]
    h_rule, h_prov = _rule(book, "footing.height", fam, era)
    h_hi = book.get("footing.height", **kw).high
    margin = book.value("footing.margin", **kw)
    st.footings = []
    for su, base in zip(st.supports, seen):
        grounds = []
        for v in leg_vs(su):
            x, y = st.placement.to_unit(su.u, v)
            grounds.append(surface_z(evidence, float(x), float(y)))
        lo, hi = min(grounds), max(grounds)
        if base is not None and base - hi >= 0.05 and base - lo <= h_hi:
            su.base_z = float(base)
            fprov = _measured(1, rule_ids=["footing.margin"])
        else:
            su.base_z = hi + h_rule
            flags = list(h_prov.flags) + (["FR-SG-6:base_not_a_footing"] if base is not None and base - lo > h_hi
                                          else [])
            fprov = Provenance(Source.RULE, h_prov.confidence, rule_ids=["footing.height", "footing.margin"],
                               flags=sorted(flags))
        for k, (v, gz) in enumerate(zip(leg_vs(su), grounds)):
            side = su.size + 2 * margin
            st.footings.append(Footing(stable_id("ft", st.id, su.id, k), su.id, su.u, v, side, footing_dv(su, side),
                                       su.base_z, gz, Provenance(fprov.source, fprov.confidence, fprov.point_count,
                                                                 rule_ids=list(fprov.rule_ids),
                                                                 flags=list(fprov.flags))))


def _support_mask(st: Structure, U, V, Z) -> np.ndarray:
    m = np.zeros(len(U), dtype=bool)
    for su in st.supports:
        for v in leg_vs(su):
            m |= (np.abs(U - su.u) <= su.size / 2 + 0.6) & (np.abs(V - v) <= su.size / 2 + 0.6) & (Z <= su.top_z)
    return m


# ----------------------------------------------------------------- catwalk (S5)


def _fit_catwalk(st: Structure, U, V, Z, used, book, kw) -> list[Attachment]:
    """A horizontal plank of returns beside the span face, below its top (FR-FT-5)."""
    sp = st.spans[0]
    face = P.front_face(sp)
    band = value(book, "fit.top_band")
    a, b = sp.u_start + sp.node / 2, sp.u_end - sp.node / 2
    m = ~used & (U > a) & (U < b) & (np.abs(V) > face + 0.05) & (Z < sp.top_z - band) & (np.abs(V) < face + 2.0)
    if m.sum() < 5:
        return []
    zb = np.round(Z[m] / 0.1).astype(np.int64)
    levels = np.arange(zb.min(), zb.max() + 1)
    cnt = np.array([int(((zb >= lv - 1) & (zb <= lv + 1)).sum()) for lv in levels])
    lev = float(levels[int(np.argmax(cnt))]) * 0.1
    plank = m & (np.abs(Z - lev) <= 0.15)
    if plank.sum() < 5:
        return []
    side = 1 if np.median(V[plank]) > 0 else -1
    plank &= np.sign(V) == side
    pu = np.sort(U[plank])
    if len(pu) < 5 or pu[-1] - pu[0] < value(book, "fit.catwalk_min_length"):
        return []
    half_gap = (pu[-1] - pu[0]) / (len(pu) - 1) / 2
    u0, u1 = max(a, pu[0] - half_gap), min(b, pu[-1] + half_gap)
    outer = float(np.percentile(np.abs(V[plank]), 98))
    fam, era = kw["family"], kw["era"]
    rule_ids = ["catwalk.thickness"]
    if outer - face >= value(book, "fit.catwalk_min_width"):
        dv = outer - face
    else:
        dv = book.value("catwalk.width", **kw)
        rule_ids.append("catwalk.width")
    th = book.value("catwalk.thickness", **kw)
    top = float(np.median(Z[plank]))
    prov = _measured(int(plank.sum()), _range_flag(book, "catwalk.width", dv, fam, era), rule_ids)
    return [Attachment(stable_id("at", st.id, "catwalk", 0), "catwalk", (u0 + u1) / 2, side * (face + dv / 2),
                       top - th / 2, u1 - u0, dv, th, prov)]


# ----------------------------------------------------------------- panels (S4)


def _fit_panels(st: Structure, sec: Section, cand: Candidate, evidence, U, V, Z, book, kw) -> list[Panel]:
    """Sign panels from their top-edge returns just outside the span face (FR-FT-3)."""
    sp = st.spans[0]
    face = P.front_face(sp)
    reach = value(book, "fit.panel_reach")
    a, b = sp.u_start + sp.node / 2, sp.u_end - sp.node / 2
    x, y = st.placement.to_unit(U, V)
    pts = np.column_stack([x, y, Z])
    d = np.full(len(U), np.inf)
    for pr in P.structure_prisms(Structure(st.id, st.family, st.placement, spans=[sp])):
        lo, hi = pr.bounds()
        box = np.flatnonzero(np.all((pts >= lo - 0.2) & (pts <= hi + 0.2), axis=1))
        if len(box):
            d[box] = np.minimum(d[box], pr.signed_distance(pts[box]))
    cand_m = ((d > 0.03) & (U > a - 0.5) & (U < b + 0.5) & (np.abs(V) >= face - 0.05)
              & (np.abs(V) <= face + reach) & (Z >= sp.top_z - 0.3))
    out = []
    fam, era = kw["family"], kw["era"]
    th, th_prov = _rule(book, "panel.thickness", fam, era)
    h_rule = book.value("panel.height", **kw)
    gap = value(book, "fit.panel_gap")
    k = 0
    for side in (-1, 1):
        m = cand_m & (np.sign(V) == side)
        if m.sum() < 3:
            continue
        order = np.argsort(U[m], kind="stable")
        uu, zz = U[m][order], Z[m][order]
        runs = np.split(np.arange(len(uu)), np.flatnonzero(np.diff(uu) > gap) + 1)
        for r in runs:
            if len(r) < 3:
                continue
            ru, rz = uu[r], zz[r]
            half_gap = (ru[-1] - ru[0]) / (len(ru) - 1) / 2
            u0, u1 = max(a, ru[0] - half_gap), min(b, ru[-1] + half_gap)
            if u1 - u0 < value(book, "fit.panel_min_width"):
                continue
            top = float(np.median(rz[rz >= rz.max() - 0.15]))
            prov = _measured(len(r), ["FR-FT-3:top_and_extent"], ["panel.thickness"])
            bottom, bprov = _panel_bottom(evidence, cand, st, side, face, u0, u1, top)
            if bottom is None:
                height = h_rule
                bprov = Provenance(Source.RULE, th_prov.confidence, rule_ids=["panel.height"],
                                   flags=list(th_prov.flags))
            else:
                height = top - bottom
            pid = stable_id("pn", st.id, "panel", side, round((u0 + u1) / 2, 1))
            out.append(Panel(pid, "sign", (u0 + u1) / 2, u1 - u0, top, height, th, side, face, prov, bprov))
            k += 1
    out.sort(key=lambda p: (p.side, p.u_center))
    return out


def _panel_bottom(evidence, cand: Candidate, st: Structure, side: int, face: float, u0: float, u1: float,
                  top: float) -> tuple[float | None, Provenance | None]:
    """Bottom edge from a vertical face patch on the panel's plane, where one was seen (FR-EV-6)."""
    ids = set(cand.cluster_ids)
    best = None
    for f in evidence.faces:
        if f.cluster_id not in ids:
            continue
        fu, fv = st.placement.to_local(f.center[0], f.center[1])
        fu, fv = float(fu), float(fv)
        nrm = abs(math.sin(f.normal_heading - st.placement.heading))  # |normal . V|
        on_plane = u0 - 0.5 <= fu <= u1 + 0.5 and face - 0.2 <= fv * side <= face + 0.6 and nrm >= 0.94
        if on_plane and f.z_min < top - 0.3 and (best is None or f.z_min < best.z_min):
            best = f
    if best is None:
        return None, None
    return float(best.z_min), _measured(best.points, ["FR-FT-3:bottom_from_face"])
