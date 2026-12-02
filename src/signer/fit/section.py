"""Measurements of an overhead candidate in its own frame (FR-CL-1, FR-FT-1, FR-FT-2).

Everything here reads only kept (non-holdout) returns of the candidate (D-011).
The frame axis u runs along the principal plan axis of the overhead returns,
oriented like the synthetic and Roader convention: u across the road to the
right, so heading = road heading - pi/2 for a square crossing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from signer.fit.params import value
from signer.model import parts as P

U_BIN = 1.0  # m, coverage bins along the span
Z_BIN = 0.1  # m
V_BIN = 0.05  # m
DECK_CELL = 0.5  # m, plan cells of the deck width (FR-EV-4)


@dataclass
class SupportEvidence:
    side: int  # -1 at the low-u end, +1 at the high-u end
    u: float
    v: float
    source: str  # column | span_end | rule
    points: int = 0
    legs: int | None = None
    spacing: float | None = None
    base_z: float | None = None  # measured footing top, if seen


@dataclass
class Section:
    heading: float
    origin: np.ndarray  # (2,) temporary plan origin of u, v
    idx: np.ndarray  # kept point indices
    u: np.ndarray
    v: np.ndarray
    z: np.ndarray
    has: np.ndarray
    over_env: np.ndarray
    env_lo: float | None  # envelope interval along u through the origin
    env_hi: float | None
    crossing: float  # share of the envelope width covered by overhead returns
    top_z: float | None = None
    top_cov: float = 0.0
    top_mask: np.ndarray | None = None
    box: bool = False  # two chord lines: a box cross-section
    vc: float = 0.0  # v of the span centre line
    core: float = 0.0  # box: chord-line separation; single member: measured width
    peaks: tuple[float, ...] = ()
    supports: list[SupportEvidence] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_xy(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(self.heading), math.sin(self.heading)
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        return self.origin[0] + c * u - s * v, self.origin[1] + s * u + c * v


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def span_skew(heading: float, road_heading: float) -> float:
    """Skew of a span to its road in (-pi/2, pi/2]: 0 for a square crossing, +-pi/2 along the road."""
    return (heading + math.pi / 2 - road_heading + math.pi / 2) % math.pi - math.pi / 2


def deck_share(sec: Section, book) -> float:
    """FR-EV-4: share of the span's 1 m bins over the envelope whose returns within
    classify.deck_band of the top are wider along the road than classify.deck_width."""
    if sec.top_z is None:
        return 0.0
    m = (sec.over_env & np.isfinite(sec.has) & (sec.has >= book.value("band.overhead_low"))
         & (sec.z >= sec.top_z - value(book, "classify.deck_band")))
    if not m.any():
        return 0.0
    cells = np.unique(np.column_stack([np.floor(sec.u[m] / U_BIN), np.floor(sec.v[m] / DECK_CELL)]).astype(np.int64),
                      axis=0)
    _, n = np.unique(cells[:, 0], return_counts=True)
    return float((n * DECK_CELL > value(book, "classify.deck_width")).mean())


def orient(heading: float, road_heading: float | None) -> float:
    """Flip an axis direction to the one closest to road heading - pi/2."""
    ref = (road_heading - math.pi / 2) if road_heading is not None else 0.0
    if abs(wrap(heading - ref)) > math.pi / 2:
        heading += math.pi
    return wrap(heading)


def _sharpness(xy: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Alignment score per heading: sum of squared v-histogram counts, two half-shifted binnings."""
    out = np.zeros(len(th))
    for k, t in enumerate(th):
        v = -math.sin(t) * xy[:, 0] + math.cos(t) * xy[:, 1]
        for shift in (0.0, 0.5):
            b = np.floor(v / V_BIN + shift).astype(np.int64)
            _, cnt = np.unique(b, return_counts=True)
            out[k] += float((cnt.astype(float) ** 2).sum())
    return out


def refine_heading(xy: np.ndarray, h0: float, search_deg: float) -> float:
    """Maximize alignment of the returns with the span axis around h0 (FR-FT-2)."""
    if len(xy) < 3:
        return h0
    xy = xy - xy.mean(0)
    best = h0
    for half, step in ((search_deg, 0.1), (0.15, 0.01)):
        th = best + np.radians(np.arange(-half, half + 1e-9, step))
        sc = _sharpness(xy, th)
        k = np.flatnonzero(sc >= sc.max() - 1e-9)
        best = float(th[k[np.argmin(np.abs(k - len(th) // 2))]])
    return best


def principal_heading(xy: np.ndarray) -> float:
    c = xy - xy.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return math.atan2(vt[0][1], vt[0][0])


def envelope_interval(sec_origin, heading, envelope, u_ref: float) -> tuple[float | None, float | None]:
    """The contiguous travel-envelope run along the u axis nearest u_ref."""
    t = np.arange(-100.0, 100.0 + 1e-9, 0.25)
    c, s = math.cos(heading), math.sin(heading)
    on = envelope.sample(sec_origin[0] + c * t, sec_origin[1] + s * t)
    on = np.nan_to_num(on, nan=0.0) > 0.5
    if not on.any():
        return None, None
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    runs = list(zip(edges[::2], edges[1::2] - 1))
    lo, hi = min(runs, key=lambda r: (0.0 if t[r[0]] <= u_ref <= t[r[1]] else min(abs(t[r[0]] - u_ref),
                                                                                    abs(t[r[1]] - u_ref)), r[0]))
    return float(t[lo] - 0.125), float(t[hi] + 0.125)


def measure(points, idx: np.ndarray, evidence, road, book) -> Section:
    """Frame, envelope crossing, span top and cross-section, and end supports of a candidate.
    `road` is the candidate's nearest Road (or None): its heading orients the frame and
    its paved width places supports by rule where none was seen."""
    idx = np.asarray(idx)
    road_heading = None
    if road is not None:
        from signer.conflate import project

        _, _, hd, _ = project(road, points.x[idx].mean(), points.y[idx].mean())
        road_heading = float(hd[0])
    x, y, z = points.x[idx], points.y[idx], points.z[idx]
    has = evidence.has[idx]
    env = np.nan_to_num(evidence.context.envelope.sample(x, y), nan=0.0) > 0.5
    lo_band = book.value("band.overhead_low")
    ov = np.isfinite(has) & (has >= lo_band)
    use = ov if ov.sum() >= 3 else np.ones(len(idx), dtype=bool)
    xy = np.column_stack([x[use], y[use]])
    h0 = orient(principal_heading(xy), road_heading) if len(xy) >= 3 else orient(0.0, road_heading)
    heading = orient(refine_heading(xy, h0, value(book, "fit.heading_search")), road_heading)
    origin = xy.mean(0)
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = x - origin[0], y - origin[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    ov_env = ov & env
    u_ref = float(np.median(u[ov_env])) if ov_env.any() else 0.0
    env_lo, env_hi = envelope_interval(origin, heading, evidence.context.envelope, u_ref)
    crossing = 0.0
    if env_lo is not None and ov.any():
        a = max(float(u[ov].min()), env_lo)
        b = min(float(u[ov].max()), env_hi)
        crossing = max(0.0, b - a) / max(env_hi - env_lo, 1e-9)
    sec = Section(heading, origin, idx, u, v, z, has, env, env_lo, env_hi, crossing)
    if ov.sum() >= 3:
        _top(sec, ov, book)
        _profile(sec, book)
        _supports(sec, ov, book, road)
    return sec


def _top(sec: Section, ov: np.ndarray, book) -> None:
    """Span top: the highest member level that runs along most of the span (FR-FT-2)."""
    u, z = sec.u[ov], sec.z[ov]
    ub = np.floor(u / U_BIN).astype(np.int64)
    nb = int(ub.max() - ub.min() + 1)
    zb = np.round(z / Z_BIN).astype(np.int64)
    need = value(book, "fit.top_coverage") / 100.0
    best, best_cov = None, -1.0
    for lev in range(int(zb.max()), int(zb.min()) - 1, -1):
        m = (zb >= lev - 1) & (zb <= lev + 1)
        cov = len(np.unique(ub[m])) / nb
        if cov >= need:
            best, best_cov = lev, cov
            break
        if cov > best_cov:
            best, best_cov = lev, cov
    lev_z = best * Z_BIN
    band = ov & (sec.z >= lev_z - 0.3) & (sec.z <= lev_z + 0.25)
    top = float(np.percentile(sec.z[band], 95))
    sec.top_z = top
    sec.top_cov = best_cov
    sec.top_mask = ov & (sec.z >= top - value(book, "fit.top_band")) & (sec.z <= top + 0.15)


def _profile(sec: Section, book) -> None:
    """Plan cross-section of the top band: two chord lines (box) or one member."""
    m = sec.top_mask
    if m.sum() < 3:
        sec.vc = float(np.median(sec.v[m])) if m.any() else 0.0
        return
    u, v = sec.u[m], sec.v[m]
    ub = np.floor(u / U_BIN).astype(np.int64)
    nb = int(ub.max() - ub.min() + 1)
    vb = np.round(v / V_BIN).astype(np.int64)
    bins = np.arange(int(vb.min()) - 1, int(vb.max()) + 2)
    cov = np.array([len(np.unique(ub[vb == b])) / nb for b in bins])
    sm = np.convolve(cov, np.ones(3), mode="same")
    k1 = int(np.argmax(sm))
    min_sep = 0.6
    far = np.abs(bins - bins[k1]) * V_BIN >= min_sep
    box = False
    if far.any():
        k2 = int(np.flatnonzero(far)[np.argmax(sm[far])])
        a, b = sorted((k1, k2))
        valley = sm[a:b + 1].min()
        if sm[k2] >= 0.4 * sm[k1] and valley <= 0.5 * min(sm[k1], sm[k2]):
            box = True
            p = []
            for k in (a, b):
                near = np.abs(v - bins[k] * V_BIN) <= 0.1
                p.append(float(np.median(v[near])))
            sec.peaks = tuple(p)
            sec.vc = (p[0] + p[1]) / 2
            sec.core = p[1] - p[0]
    sec.box = box
    if not box:
        lo, hi = np.percentile(v, [2, 98])
        sec.vc = float((lo + hi) / 2)
        sec.core = float(hi - lo)
        sec.peaks = (sec.vc,)


def _supports(sec: Section, ov: np.ndarray, book, road) -> None:
    """End supports from vertical point columns beside the envelope (FR-FT-1); else
    from where the span visibly ends past the envelope; else by rule
    (support.offset_from_edge beyond the paved edge), never inside the visible span."""
    span_has = float(np.percentile(sec.has[ov], 90))
    low = np.isfinite(sec.has) & (sec.has < 0.5 * span_has) & ~sec.over_env
    foot_hi = book.get("footing.height").high
    fam = "OH-TRUSS" if sec.box else "OH-TUBE"
    depth = book.value("truss.depth" if sec.box else "tube.diameter", family=fam)
    node = node_estimate(book, fam, depth, book.value("truss.span" if sec.box else "tube.span", family=fam))
    out = []
    for side in (-1, 1):
        if sec.env_lo is None:
            m = low & (np.sign(sec.u - np.median(sec.u)) == side)
        else:
            m = low & ((sec.u < sec.env_lo) if side < 0 else (sec.u > sec.env_hi))
        if m.sum() >= 2:
            su = SupportEvidence(side, float(np.median(sec.u[m])), float(np.median(sec.v[m])), "column", int(m.sum()))
            legpts = m & (sec.has > foot_hi)
            vv = np.sort(sec.v[legpts])
            if len(vv) >= 4:
                gaps = np.diff(vv)
                k = int(np.argmax(gaps))
                if gaps[k] >= 0.4 and k + 1 >= 2 and len(vv) - k - 1 >= 2:
                    su.legs = 2
                    su.spacing = float(np.median(vv[k + 1:]) - np.median(vv[:k + 1]))
                    su.v = float((np.median(vv[k + 1:]) + np.median(vv[:k + 1])) / 2)
                else:
                    su.legs = 1
                    su.v = float(np.median(vv))
            foot = m & (sec.has <= foot_hi) & (sec.has >= 0.1)
            if foot.sum() >= 3:
                su.base_z = float(np.median(sec.z[foot]))
            out.append(su)
            continue
        top = sec.top_mask if sec.top_mask is not None else ov
        tu = sec.u[top]
        edge = sec.env_lo if side < 0 else sec.env_hi
        ext = float(tu.min() if side < 0 else tu.max()) if len(tu) else None
        if ext is not None and edge is not None and (ext - edge) * side >= 0.5:
            out.append(SupportEvidence(side, ext + side * node / 2, sec.vc, "span_end", int(top.sum())))
            continue
        u = _rule_u(sec, side, road, book, fam)
        if ext is not None:
            u = max(u * side, (ext + side * node / 2) * side) * side
        out.append(SupportEvidence(side, u, sec.vc, "rule"))
    sec.supports = out


def _rule_u(sec: Section, side: int, road, book, fam: str) -> float:
    """u of a support support.offset_from_edge beyond the paved edge of `road` (the envelope
    edge less its margin when there is no road)."""
    off = book.value("support.offset_from_edge", family=fam)
    if road is not None:
        from signer.conflate import project

        _, o, hd, _ = project(road, sec.origin[0], sec.origin[1])
        k = math.sin(sec.heading - float(hd[0]))  # change of road offset per metre of u
        if abs(k) > 0.2:
            half = road.width / 2 + off
            us = sorted(((half - o[0]) / k, (-half - o[0]) / k))
            return float(us[0] if side < 0 else us[1])
    edge = sec.env_lo if side < 0 else sec.env_hi
    if edge is None:
        edge = float(sec.u.min() if side < 0 else sec.u.max())
    return edge - side * book.value("waterfall.envelope_margin") + side * off


def node_estimate(book, family: str, depth: float, length: float, era: str = "*") -> float:
    """Node-block side a template with these parameters would use."""
    kw = {"family": family, "era": era}
    if family == "OH-TUBE":
        return depth + book.value("tube.node_margin", **kw)
    n = max(1, round(length / book.value("truss.panel_spacing", **kw)))
    return P.truss_node_size(depth, length / n, book.value("truss.chord", **kw), book.value("truss.web", **kw))
