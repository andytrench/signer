"""Stage 5 and 6 for the families after milestone 2 (D-031): POLE-ARM, OH-CANT, OH-BFLY,
GM-LARGE, BB, and DMS enclosures on any overhead family (FR-CL-1, FR-FT-1 to FR-FT-7).

A candidate that is no sign bridge is tried against the arm families (one upright,
arms over the road) and then the face families (faces on posts or poles). Lidar
measures every placed parameter: the upright's position, the arm's heading, length
and top, head positions along the arm, panel and face extents and tops. Rules
(`rules/data/families.toml`) fill only what is unseen: pole, arm and post sections,
head and face heights where no face returns show them, footings and catwalks, each
tagged with its rule ids (AC-H6).

A family template is rejected, and the candidate stays `UNK-*` waterfall with its would-be
family as second family and `FR-CL-1:rejected:<reason>`, when the evidence does not fit it:

- arm families: `short_arm` and `arm_height` (outside the family's `arm.length` and
  `arm.height` ranges: light poles carry short or high arms), `arm_not_level`
  (`arm.rise_max`), `sparse_arm` (`arm.coverage`), `arm_off_road` (an arm that does not
  reach over the travel envelope), `arm_detached` (the upright stops well below its arm),
  `no_heads` (a POLE-ARM arm shorter than `arm.bare_min` with no head seen under it and no
  signal or camera hint);
- face families, once most returns lie on one vertical plane or two parallel ones (plates,
  roofs and blobs are never faces): `face_width`, `face_height` (top outside `gm.top` /
  `bb.top`), `no_post` / `no_pole`
  (nothing seen standing under the face), `no_gap` (a billboard face reaching the ground:
  a wall), `on_road` (a billboard over the travel envelope), `v_faces` (V arrangements are
  not templated yet), `faces_apart` (back-to-back faces further apart than `bb.frame_depth`);
- after the fit, for every family: `unexplained` (the template explains less than
  `family.explained_min` of the returns), and AC-H3's own `below_floor`,
  `support_in_carriageway` and `leg_height` (`signer.fit.checks`).
"""

from __future__ import annotations

import math

import numpy as np

from signer.classify import Assessment
from signer.conflate import Candidate, road_ref
from signer.fit import upright as UP
from signer.fit.params import value
from signer.fit.template import _fit_footings, _measured, _range_flag, surface_z
from signer.model import parts as P
from signer.model.provenance import Provenance, Source
from signer.model.schema import ARM_FAMILIES, Attachment, Panel, Placement, Span, Structure, Support
from signer.model.serialize import stable_id

SECOND = {"POLE-ARM": "OH-CANT", "OH-CANT": "POLE-ARM", "OH-BFLY": "OH-CANT", "GM-LARGE": "BB", "BB": "GM-LARGE"}
HINTS = {"POLE-ARM": ("traffic_signals", "camera", "speed_camera"), "OH-CANT": ("gantry",), "OH-BFLY": ("gantry",),
         "BB": ("billboard",), "GM-LARGE": ()}
FACE_LOW = 0.5  # m HAS: face and post returns start above the low clutter
FACE_SHARE = 0.6  # share of a candidate's returns on its face planes for it to be a face at all
ROW = 0.5  # m, face rows
FACE_BIN = 1.0  # m, largest gap between returns along one face row
FACE_FILL = 0.6  # share of a face's width one run of returns covers in a face row
MAX_COLUMNS = 3  # tallest columns of a candidate tried as the upright of an arm
FACE_ROW_GAP = 1.0  # m, empty rows a face may show between rows of returns


class Rejected(Exception):
    def __init__(self, family: str, reasons: list[str]):
        super().__init__(f"{family}: {reasons}")
        self.family = family
        self.reasons = sorted(set(reasons))


# ----------------------------------------------------------------- entry point


def fit_family(points, cand: Candidate, asm: Assessment, evidence, roads, book, era: str, sid: str):
    """(structure, assessment): a fitted family structure, or None and the assessment the unknown
    keeps, with `FR-CL-1:rejected:<reason>` and the would-be family as second family when a
    family's evidence was found but did not fit."""
    idx = cand.index
    if len(idx) < value(book, "fit.min_points"):
        return None, asm
    x, y, z, has = points.x[idx], points.y[idx], points.z[idx], evidence.has[idx]
    tried: list[Rejected] = []
    cols = UP.columns(x, y, z, has, book)
    for builder in (_face_family, _arm_family):  # a face seen over its height outranks a line along its top
        try:
            st = builder(points, cand, asm, evidence, roads, book, era, sid, cols)
        except Rejected as r:
            tried.append(r)
            continue
        if st is None:
            continue
        try:
            _post_fit(st, points, cand, evidence, roads, book)
        except Rejected as r:
            tried.append(r)
            continue
        return st, asm
    if not tried or any(f.startswith("FR-CL-1:rejected:") for f in asm.flags):
        return None, asm  # a rejected sign bridge keeps its own reasons and second family (D-030)
    r = tried[0]
    flags = asm.flags + [f"FR-CL-1:rejected:{x}" for x in r.reasons]
    return None, Assessment(asm.family, 0.4, r.family, True, asm.overhead, asm.section, None, flags)


def _post_fit(st: Structure, points, cand: Candidate, evidence, roads, book) -> None:
    """FR-OC-2 and AC-H3 after completion, and the template's share of the returns."""
    from signer.complete import complete
    from signer.fit.checks import reject_reasons

    own = np.zeros(len(points), dtype=bool)
    own[cand.index] = True
    complete(st, points, evidence, book, own)
    reasons = reject_reasons(st, evidence, roads, book)
    share = explained_share(st, points, cand.index, book)
    if share < value(book, "family.explained_min") / 100.0:
        reasons.append("unexplained")
    if reasons:
        raise Rejected(st.family, reasons)
    st.flags = sorted(set(st.flags + [f"FR-FT-7:template_share={share:.3f}"]))


def explained_share(st: Structure, points, idx: np.ndarray, book) -> float:
    """Share of the returns within fit.near of a template part (FR-WF-1)."""
    if not len(idx):
        return 0.0
    near = value(book, "fit.near")
    xyz = points.xyz[idx]
    ok = np.zeros(len(xyz), dtype=bool)
    for pr in P.structure_prisms(st):
        lo, hi = pr.bounds()
        box = np.flatnonzero(~ok & np.all((xyz >= lo - near) & (xyz <= hi + near), axis=1))
        if len(box):
            ok[box[pr.signed_distance(xyz[box]) <= near]] = True
    return float(ok.mean())


def _confidence(fam: str, cand: Candidate) -> float:
    hinted = any(h.kind in HINTS[fam] for h in cand.hints)
    return round(0.5 + 0.1 * hinted, 3)


def _structure(fam: str, cand: Candidate, asm: Assessment, roads, x: float, y: float, heading: float, n: int,
               era: str, sid: str, book, flags: list[str]) -> Structure:
    ref = road_ref(roads, x, y)
    rh = ref.heading if ref is not None else None
    skew = 0.0 if rh is None else ((heading + math.pi / 2 - rh + math.pi / 2) % math.pi - math.pi / 2)
    pl = Placement(x, y, heading, [ref.road_id] if ref else [], rh, float(skew), ref.station if ref else None,
                   ref.offset if ref else None, _measured(n))
    conf = _confidence(fam, cand)
    return Structure(sid, fam, pl, cluster_ids=list(cand.cluster_ids), family_confidence=conf,
                     second_family=SECOND[fam], review=conf < value(book, "classify.review_confidence"), era=era,
                     flags=sorted(set([f for f in asm.flags if not f.startswith(("FR-CL-3", "FR-CL-1:rejected"))]
                                      + flags)))


def _rule(book, rid: str, fam: str, era: str) -> tuple[float, Provenance]:
    return book.fill(rid, family=fam, era=era)


# ----------------------------------------------------------------- arm families


def _arm_family(points, cand, asm, evidence, roads, book, era, sid, cols) -> Structure | None:
    """One upright with a level arm over the road: POLE-ARM, or OH-CANT / OH-BFLY when sign
    panels hang on the arm."""
    if not cols:
        return None
    idx = cand.index
    x, y, z, has = points.x[idx], points.y[idx], points.z[idx], evidence.has[idx]
    best = None
    for col in cols[:MAX_COLUMNS]:
        a = UP.find_arm(x, y, z, has, col, book)
        if a is not None and (best is None or a.length > best[1].length + 1e-9):
            best = (col, a)
    if best is None or best[1].length < value(book, "arm.start_max") + 1.0:
        return None
    col, arm = best
    other = UP.find_arm(x, y, z, has, col, book, exclude=arm.heading)
    if other is not None and (abs((other.heading - arm.heading) % (2 * math.pi) - math.pi) > math.radians(20)
                              or other.length < value(book, "arm.length", family="OH-BFLY") / 2
                              or abs(other.top_z - arm.top_z) > value(book, "arm.rise_max")):
        other = None
    ground = surface_z(evidence, col.x, col.y)
    panels = {s: _arm_panels(x, y, z, col, a, book) for s, a in ((1, arm), (-1, other)) if a is not None}
    if panels.get(1) and panels.get(-1):
        fam = "OH-BFLY"
    elif any(panels.values()):
        fam = "OH-CANT"
    else:
        fam = "POLE-ARM"
    if other is not None and fam == "OH-CANT" and not panels.get(1):  # the panelled arm is +u
        arm, other = other, arm
        panels = {1: panels.get(-1), -1: panels.get(1)}
    reasons = _arm_reasons(fam, col, arm, other, ground, x, y, evidence, book)
    if reasons:
        raise Rejected(fam, reasons)
    return _fit_arm(points, cand, asm, evidence, roads, book, era, sid, fam, col, arm, other, panels, ground)


def _arm_reasons(fam, col, arm, other, ground, x, y, evidence, book) -> list[str]:
    out = []
    kw = {"family": fam}
    for a in [arm] + ([other] if other is not None else []):
        ok, _ = book.evaluate("arm.length", a.length, **kw)
        if not ok:
            out.append("short_arm" if a.length < book.get("arm.length", **kw).low else "long_arm")
        if a.rise > value(book, "arm.rise_max"):
            out.append("arm_not_level")
        if a.coverage < value(book, "arm.coverage") / 100.0:
            out.append("sparse_arm")
    ok, _ = book.evaluate("arm.height", arm.top_z - ground, **kw)
    if not ok:
        out.append("arm_height")
    if col.z_hi < arm.top_z - P.NODE_MARGIN - book.value("arm.diameter", **kw) - 1.0:
        out.append("arm_detached")
    env = evidence.context.envelope
    reach = False
    for a in [arm] + ([other] if other is not None else []):
        t = np.arange(a.length / 2, a.length + 1e-9, 0.25)
        ex, ey = col.x + np.cos(a.heading) * t, col.y + np.sin(a.heading) * t
        reach |= bool((np.nan_to_num(env.sample(ex, ey), nan=0.0) > 0.5).any())
    if not reach:
        out.append("arm_off_road")
    return out


def _arm_panels(x, y, z, col, arm, book) -> list[UP.Group]:
    """Sign panels on an arm: runs at least cant.panel_min_width long whose returns each span
    cant.panel_min_height (FR-FT-3); heads and brackets are narrower or shorter."""
    u, v = UP.local(x, y, col.x, col.y, arm.heading)
    reach = value(book, "cant.panel_reach")
    m = (u > 0.5) & (u <= arm.length + 0.5) & (np.abs(v) <= reach) & (z >= arm.top_z - 4.0) & (z <= arm.top_z + 3.0)
    return UP.tall_runs(u[m], z[m], v[m], value(book, "cant.panel_min_height"), value(book, "cant.panel_min_width"))


def _fit_arm(points, cand, asm, evidence, roads, book, era, sid, fam, col, arm, other, panels, ground) -> Structure:
    kw = {"family": fam, "era": era}
    flags: list[str] = []
    n = len(cand.index)
    st = _structure(fam, cand, asm, roads, col.x, col.y, arm.heading, n, era, sid, book, flags)
    depth = book.value("arm.diameter", **kw)
    pole = book.value("pole.diameter", **kw)
    node = round(max(depth, pole) + 2 * book.value("arm.node_margin", **kw), 3)
    top = arm.top_z
    fl = _range_flag(book, "arm.length", arm.length, fam, era)
    u_start = 0.0
    if other is not None:
        u_start = -other.length
        top = (arm.top_z * arm.points + other.top_z * other.points) / (arm.points + other.points)
        fl += _range_flag(book, "arm.length", other.length, fam, era)
    fl += _range_flag(book, "arm.height", top - ground, fam, era)
    rise = max(arm.rise, other.rise if other is not None else 0.0)
    if rise >= 0.1:  # the template is level through the arm's mid-height (FR-FT-2)
        fl.append(f"FR-FT-2:arm_rise={rise:.2f}")
    pts_arm = arm.points + (other.points if other is not None else 0)
    st.spans = [Span(stable_id("sn", sid, "arm", 0), "arm", u_start, arm.length, float(top), depth, depth, 1, 0.0,
                     0.0, node, _measured(pts_arm, fl, ["arm.diameter", "arm.node_margin"]))]
    sprov = _measured(col.points, rule_ids=["pole.diameter"])
    st.supports = [Support(stable_id("sp", sid, "support", 0), 0.0, 0.0, 0.0, pole, 1, 0.0, sprov)]
    P.consistent_supports(st)
    _fit_footings(st, [None], evidence, book, kw)
    idx = cand.index
    x, y, z = points.x[idx], points.y[idx], points.z[idx]
    if fam == "POLE-ARM":
        st.attachments = _heads(st, {1: arm, -1: other}, x, y, z, book, kw)
        bare = not st.attachments and not any(h.kind in HINTS[fam] for h in cand.hints)
        if bare and max(arm.length, other.length if other is not None else 0.0) < value(book, "arm.bare_min"):
            raise Rejected(fam, ["no_heads"])  # a short bare arm is as likely a light's (D-031)
    else:
        st.panels = _panels_on_arm(st, panels, book, kw)
        enclosures(st, x, y, z, book, kw)
    return st


def _heads(st: Structure, arms: dict, x, y, z, book, kw) -> list[Attachment]:
    """Signal or camera heads hanging under the arm (FR-FT-5): returns below the measured arm line
    (a rising arm's own returns are not heads), grouped along the arm; each hung from the template
    arm's bottom, its u from the returns, its height from the returns when they show more than the
    rule's low end, else head.height."""
    sp = st.spans[0]
    u, v = st.placement.to_local(x, y)
    bottom = sp.top_z - sp.depth
    line = np.full(len(u), np.inf)
    for sgn, a in arms.items():
        if a is not None:
            s = (u * sgn) > 0
            line[s] = a.line(u[s] * sgn)
    lat = value(book, "arm.lateral")
    m = ((np.abs(v) <= lat) & (z < line - sp.depth - 0.05) & (z >= bottom - value(book, "head.drop_max"))
         & (np.abs(u) > sp.node / 2 + 0.1) & (u >= sp.u_start) & (u <= sp.u_end))
    groups = UP.runs_along(u[m], z[m], v[m], value(book, "head.gap"), int(value(book, "head.min_points")))
    w = book.value("head.width", **kw)
    hrule = book.get("head.height", **kw)
    out = []
    for g in groups:
        uc = (g.u0 + g.u1) / 2
        du = max(w, g.u1 - g.u0)
        a, b = uc - du / 2, uc + du / 2
        lo, hi = (sp.u_start, -sp.node / 2) if uc < 0 else (sp.node / 2, sp.u_end)
        a, b = max(a, lo + 0.01), min(b, hi)
        if b - a < 0.1:
            continue
        seen = bottom - g.z0
        rule_ids = ["head.width"]
        if seen >= hrule.low:
            dz = min(seen, hrule.high)
        else:
            dz = hrule.typical
            rule_ids.append("head.height")
        prov = _measured(g.points, ["FR-FT-5:head"], rule_ids)
        out.append(Attachment(stable_id("at", st.id, "head", round(uc, 1)), "head", (a + b) / 2, 0.0,
                              bottom - dz / 2, b - a, w, dz, prov))
    return out


def _panels_on_arm(st: Structure, panels: dict, book, kw) -> list[Panel]:
    """Sign panels from their returns on each arm (FR-FT-3): extent, top and bottom measured;
    mounted on the arm's face on the side the returns lie."""
    sp = st.spans[0]
    th, _ = book.fill("panel.thickness", **kw)
    out = []
    for sgn, groups in panels.items():
        for g in groups or []:
            u0, u1 = (g.u0, g.u1) if sgn > 0 else (-g.u1, -g.u0)
            u0, u1 = max(u0, sp.u_start), min(u1, sp.u_end)
            if sgn > 0:
                u0 = max(u0, sp.node / 2 + 0.01)
            else:
                u1 = min(u1, -sp.node / 2 - 0.01)
            if u1 - u0 < value(book, "fit.panel_min_width"):
                continue
            side = 1 if g.v * sgn >= 0 else -1
            top, bottom = g.z1, g.z0
            prov = _measured(g.points, ["FR-FT-3:top_and_extent"], ["panel.thickness"])
            bprov = _measured(g.points, ["FR-FT-3:bottom_from_face"])
            pid = stable_id("pn", st.id, "panel", side, round((u0 + u1) / 2, 1))
            out.append(Panel(pid, "sign", (u0 + u1) / 2, u1 - u0, top, top - bottom, th, side, sp.depth / 2, prov,
                             bprov))
    out.sort(key=lambda p: (p.side, p.u_center))
    return out


def enclosures(st: Structure, x, y, z, book, kw) -> None:
    """OH-DMS (FR-FT-5, D-031): returns in front of the span face that reach `dms.depth_min` or
    more out from it over at least `fit.panel_min_width` are a deep box, an `enclosure` of the
    carrying structure, not a flat plate. Its extent, top, depth and (where its sides show) bottom
    come from the returns; panels fitted on the same stretch were its front and are dropped. A box
    that does not reach the span's height range is left to waterfall (AC-H4)."""
    if not st.spans:
        return
    sp = st.spans[0]
    face = P.front_face(sp)
    lo_u, hi_u = sp.u_start + sp.node / 2 + 0.01, sp.u_end - sp.node / 2 - 0.01
    if sp.kind == "arm":
        lo_u, hi_u = sp.u_start, sp.u_end
    # the box must reach the span's side over this z range to touch it (AC-H4)
    z_lo, z_hi = (sp.top_z - sp.depth, sp.top_z) if sp.kind == "truss" else (sp.top_z - sp.depth / 2,) * 2
    u, v = st.placement.to_local(x, y)
    u, v = np.asarray(u), np.asarray(v)
    deep_max = book.get("dms.depth", **kw).high + 0.3
    hrule = book.get("dms.height", **kw)
    nodes = [(su.u - sp.node / 2, su.u + sp.node / 2) for su in st.supports] if sp.kind == "arm" else []
    add = []
    for side in (-1, 1):
        w = v * side
        m = (u >= lo_u) & (u <= hi_u) & (w > face + 0.05) & (w <= face + deep_max) & (z >= sp.top_z - 3.5) & (
            z <= sp.top_z + 1.0)
        for g in UP.runs_along(u[m], z[m], w[m], value(book, "fit.panel_gap"), 5):
            gm = m & (u >= g.u0) & (u <= g.u1)
            top = float(np.percentile(z[gm], 95))
            roof = gm & (z >= top - 0.3)  # a box's roof is deep; a panel's top edge and a catwalk below are not
            d = float(np.percentile(w[roof], 95)) - face if roof.sum() >= 3 else 0.0
            u0, u1 = g.u0 - 0.05, g.u1 + 0.05
            for a, b in nodes:
                if u0 < b and u1 > a:
                    u0, u1 = (b + 0.01, u1) if (u0 + u1) / 2 > (a + b) / 2 else (u0, a - 0.01)
            u0, u1 = max(u0, lo_u), min(u1, hi_u)
            dz = top - g.z0  # the box's sides seen over its height; a flat roof alone may be a catwalk
            front = gm & (w >= face + 0.8 * value(book, "dms.depth_min"))  # the box's front, out from the span
            front_h = float(np.ptp(z[front])) if front.sum() >= 5 else 0.0
            if (d < value(book, "dms.depth_min") or u1 - u0 < value(book, "fit.panel_min_width") or dz < hrule.low
                    or front_h < hrule.low or top <= z_lo + 0.05 or top - dz >= z_hi - 0.05):
                continue
            fl = (["FR-FT-5:dms_enclosure"] + _range_flag(book, "dms.depth", d, kw["family"], kw["era"])
                  + _range_flag(book, "dms.height", dz, kw["family"], kw["era"]))
            add.append(Attachment(stable_id("at", st.id, "dms", side, round((u0 + u1) / 2, 1)), "dms",
                                  (u0 + u1) / 2, side * (face + d / 2), top - dz / 2, u1 - u0, d, dz,
                                  _measured(int(gm.sum()), fl)))
    if not add:
        return

    def covered(pn) -> bool:
        return any(a.v * pn.side > 0 and abs(a.u - pn.u_center) < (a.du + pn.width) / 2 for a in add)

    panels = [pn for pn in st.panels if not covered(pn)]
    keep_at = [a for a in st.attachments if a.kind != "catwalk"]  # a deep plank level with a box is its roof
    others = P.structure_prisms(Structure(st.id, st.family, st.placement, st.supports, st.spans, panels, keep_at,
                                          st.footings))
    fits = []
    for a in add:  # a box that would cut into another part stays waterfall (FR-SV-7)
        if all(P.overlap_depth(_box_of(st, a), o) <= 1e-6 for o in others):
            fits.append(a)
    if not fits:
        return
    add = fits
    walks = [a for a in st.attachments if a.kind == "catwalk"
             and any(P.overlap_depth(_box_of(st, a), _box_of(st, b)) > 1e-6 for b in add)]
    st.panels = [pn for pn in st.panels if not covered(pn)]
    st.attachments = sorted([a for a in st.attachments if a not in walks] + add, key=lambda a: a.id)
    st.flags = sorted(set(st.flags + ["FR-CL-1:dms_enclosure"] + [f"FR-FT-5:catwalk_to_enclosure:{a.id}"
                                                                 for a in walks]))


def _box_of(st: Structure, at: Attachment) -> P.Prism:
    return P.structure_prisms(Structure(st.id, st.family, st.placement, attachments=[at]))[0]


# ----------------------------------------------------------------- face families


def _face_rows(face: UP.Face, z: np.ndarray, u: np.ndarray) -> float:
    """Lowest z of the face (FR-FT-4): rows of ROW down from the top in which one run of returns,
    spaced at most FACE_BIN apart, spans FACE_FILL of the face's width, over gaps of at most
    FACE_ROW_GAP. Posts, poles and arms are separate short runs."""
    on = face.mask
    zt = face.z1
    need = FACE_FILL * (face.u1 - face.u0)
    lowest, gap, r = zt, 0.0, 0
    while zt - r * ROW > face.z0 - ROW:
        a, b = zt - (r + 1) * ROW, zt - r * ROW
        m = on & (z >= a) & (z < b + 1e-9)
        uu = np.sort(u[m])
        run = 0.0
        if len(uu) >= 2:
            run = max(float(np.ptp(p)) for p in np.split(uu, np.flatnonzero(np.diff(uu) > FACE_BIN) + 1))
        if run >= need:
            lowest, gap = a, 0.0
        else:
            gap += ROW
            if gap > FACE_ROW_GAP:
                break
        r += 1
    return max(lowest, face.z0)


def _face_family(points, cand, asm, evidence, roads, book, era, sid, cols) -> Structure | None:
    idx = cand.index
    x, y, z, has = points.x[idx], points.y[idx], points.z[idx], evidence.has[idx]
    face = UP.find_face(x, y, z, has, FACE_LOW, book)
    if face is None:
        return None
    u, _ = UP.local(x, y, face.x, face.y, face.heading)
    width = face.u1 - face.u0
    ground = surface_z(evidence, face.x, face.y)
    top_has = face.z1 - ground
    fam = "BB" if top_has >= book.get("bb.top").low else "GM-LARGE"
    above = np.isfinite(has) & (has >= FACE_LOW)
    share = (face.points + face.other) / max(int(above.sum()), 1)
    if share < FACE_SHARE or width < book.get("gm.width").low:
        return None  # no face: plates, roofs, blobs, or narrower than any sign
    zt = float(np.percentile(z[face.mask & (z >= face.z1 - 0.3)], 95))
    zb = _face_rows(face, z, u)
    if zt - zb < value(book, "gm.face_height_min"):
        return None  # a top edge alone is a line (an arm, a rail), not a face
    reasons = []
    rid = "gm" if fam == "GM-LARGE" else "bb"
    if width < book.get(f"{rid}.width").low:
        return None  # narrower than the family's faces: a luminaire, a small sign
    if width > book.get(f"{rid}.width").high:
        reasons.append("face_width")
    if not book.evaluate(f"{rid}.top", zt - ground)[0]:
        reasons.append("face_height")
    if face.angle > 10.0:
        reasons.append("v_faces")
    if len(face.planes) == 2 and face.planes[1] - face.planes[0] > book.get("bb.frame_depth").high:
        reasons.append("faces_apart")
    posts = []
    for c in cols:
        cu, cv = UP.local(c.x, c.y, face.x, face.y, face.heading)
        if face.u0 - 0.5 <= float(cu) <= face.u1 + 0.5 and abs(float(cv) - np.mean(face.planes)) <= 1.5:
            posts.append((float(cu), c))
    if not posts:
        reasons.append("no_post" if fam == "GM-LARGE" else "no_pole")
    env = evidence.context.envelope
    if fam == "BB":
        t = np.linspace(face.u0, face.u1, 25)
        ex = face.x + np.cos(face.heading) * t
        ey = face.y + np.sin(face.heading) * t
        if (np.nan_to_num(env.sample(ex, ey), nan=0.0) > 0.5).any():
            reasons.append("on_road")
        if zb - ground < value(book, "bb.face_gap_min"):
            reasons.append("no_gap")
    if reasons:
        raise Rejected(fam, reasons)
    return _fit_face(points, cand, asm, evidence, roads, book, era, sid, fam, face, posts, zt, zb, ground)


def _road_side(roads, x: float, y: float, heading: float) -> int:
    """+1 when the nearest road lies on the +v side of a face, else -1."""
    ref = road_ref(roads, x, y)
    if ref is None:
        return 1
    n = (-math.sin(heading), math.cos(heading))
    # the road centre is `offset` to the left of its own heading
    rx = x - ref.offset * -math.sin(ref.heading)
    ry = y - ref.offset * math.cos(ref.heading)
    return 1 if (rx - x) * n[0] + (ry - y) * n[1] >= 0 else -1


def _fit_face(points, cand, asm, evidence, roads, book, era, sid, fam, face, posts, zt, zb, ground) -> Structure:
    kw = {"family": fam, "era": era}
    uc = (face.u0 + face.u1) / 2
    vc = float(np.mean(face.planes))
    ox = face.x + math.cos(face.heading) * uc - math.sin(face.heading) * vc
    oy = face.y + math.sin(face.heading) * uc + math.cos(face.heading) * vc
    width = face.u1 - face.u0
    st = _structure(fam, cand, asm, roads, ox, oy, face.heading, len(cand.index), era, sid, book, [])
    side = _road_side(roads, ox, oy, face.heading)
    rid = "gm" if fam == "GM-LARGE" else "bb"
    th, _ = book.fill("panel.thickness", **kw)
    top_prov = _measured(int(face.points), ["FR-FT-4:top_and_extent"] + _range_flag(book, f"{rid}.width", width,
                                                                                         fam, era),
                         ["panel.thickness"])
    height = zt - zb  # _face_family saw the face over this height
    hid = "gm.panel_height" if fam == "GM-LARGE" else "bb.face_height"
    bprov = _measured(int(face.points), ["FR-FT-4:bottom_from_face"] + _range_flag(book, hid, height, fam, era))
    kind = "billboard" if fam == "BB" else "sign"
    if fam == "GM-LARGE":
        post, _ = _rule(book, "gm.post", fam, era)
        v_back = post / 2
        sides = [side]
    else:
        post, _ = _rule(book, "pole.diameter", fam, era)
        if len(face.planes) == 2:
            depth = face.planes[1] - face.planes[0]
            dprov_ids = []
        else:
            depth = book.value("bb.frame_depth", **kw)
            dprov_ids = ["bb.frame_depth"]
        depth = max(depth, post + 0.1)
        v_back = depth / 2
        sides = [-1, 1] if len(face.planes) == 2 else [side]
    st.panels = [Panel(stable_id("pn", sid, "face", s), kind, 0.0, width, zt, height, th, s, v_back,
                       Provenance(top_prov.source, top_prov.confidence, top_prov.point_count,
                                  rule_ids=list(top_prov.rule_ids), flags=list(top_prov.flags)),
                       Provenance(bprov.source, bprov.confidence, bprov.point_count, rule_ids=list(bprov.rule_ids),
                                  flags=list(bprov.flags)))
                 for s in sides]
    bottom = zt - height
    # supports: the seen posts or poles under the face, kept inside the face
    lim = width / 2 - post / 2 - 0.01
    seen = sorted((round(min(max(pu - uc, -lim), lim), 3), c.points) for pu, c in posts)
    placed: list[tuple[float, int | None]] = []
    for pu, npts in seen:
        if not placed or pu - placed[-1][0] > post + 0.2:
            placed.append((pu, npts))
    if fam == "GM-LARGE" and len(placed) == 1 and abs(placed[0][0]) > post:  # the second post, mirrored (rule)
        placed.append((-placed[0][0], None))
    sup_top = zt if fam == "GM-LARGE" else bottom
    size_rule = "gm.post" if fam == "GM-LARGE" else "pole.diameter"
    supports = []
    for k, (pu, npts) in enumerate(sorted(placed, key=lambda p: p[0])):
        if npts is None:
            prov = Provenance(Source.RULE, 0.3, rule_ids=[size_rule, "gm.post_spacing"],
                              flags=["FR-FT-1:post_by_rule", "FR-RL-2:placeholder"])
        else:
            prov = _measured(npts, rule_ids=[size_rule])
        supports.append(Support(stable_id("sp", sid, "support", k), pu, 0.0, sup_top, post, 1, 0.0, prov))
    st.supports = supports
    _fit_footings(st, [None] * len(supports), evidence, book, kw)
    if fam == "BB":
        fprov = Provenance(Source.MEASURED, top_prov.confidence, int(face.points),
                           rule_ids=sorted(set(dprov_ids)), flags=["FR-FT-4:head_frame"])
        st.attachments = [Attachment(stable_id("at", sid, "frame", 0), "frame", 0.0, 0.0, bottom + height / 2, width,
                                     depth, height, fprov)]
        cw, cprov = _rule(book, "catwalk.width", fam, era)
        cth = book.value("catwalk.thickness", **kw)
        for s in sides:
            p = Provenance(Source.RULE, cprov.confidence, rule_ids=["catwalk.width", "catwalk.thickness"],
                           flags=sorted(set(cprov.flags + ["FR-RD-1:catwalk_by_rule"])))
            st.attachments.append(Attachment(stable_id("at", sid, "catwalk", s), "catwalk", 0.0, s * (v_back + cw / 2),
                                             bottom - cth / 2, width, cw, cth, p))
    return st


__all__ = ["ARM_FAMILIES", "enclosures", "explained_share", "fit_family"]
