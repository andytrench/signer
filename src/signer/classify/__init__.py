"""Stage 5: family classification (FR-CL-1 to FR-CL-3).

Geometry first. A candidate whose overhead returns span at least
`classify.span_share` of the travel envelope and that stands on supports at
both ends is a sign bridge (one end may be placed by rule, flagged
`FR-CL-1:support_by_rule`, when the span covers `classify.rule_support_share`
and the other end was seen): `OH-TRUSS` when its top band shows two chord lines
and lower-chord returns at least `classify.box_depth_min` below the top,
`OH-TUBE` when it is one member no wider than `classify.tube_max`. Everything
else over the envelope is `UNK-OH`, everything beside it `UNK-RS`, each with a
second-family guess where the shape suggests one (D-001: only OH-TRUSS and
OH-TUBE are templated). Hints only adjust confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from signer.conflate import Candidate
from signer.fit.params import value
from signer.fit.section import Section, measure, node_estimate

BRIDGE_HINTS = ("gantry", "toll_gantry")


@dataclass
class Assessment:
    family: str
    confidence: float
    second: str | None
    review: bool
    overhead: bool
    section: Section | None = None
    lower: np.ndarray | None = None  # box: lower-chord returns (mask over section points)
    flags: list[str] = field(default_factory=list)


def classify(points, cand: Candidate, evidence, roads, book) -> Assessment:
    idx = cand.index
    review_at = value(book, "classify.review_confidence")
    if len(idx) == 0:
        return Assessment("UNK-RS", 0.3, None, True, False, flags=["FR-CL-3:no_kept_points"])
    x, y = points.x[idx], points.y[idx]
    has = evidence.has[idx]
    env = np.nan_to_num(evidence.context.envelope.sample(x, y), nan=0.0) > 0.5
    lo_band = book.value("band.overhead_low")
    overhead = bool((env & np.isfinite(has) & (has >= lo_band)).any())

    if not overhead:
        second = _roadside_guess(points, idx, has)
        conf = 0.4 if second else 0.5
        return Assessment("UNK-RS", conf, second, conf < review_at, False, flags=["FR-CL-3:unknown"])

    road = next((r for r in roads if cand.road is not None and r.id == cand.road.road_id), None)
    sec = measure(points, idx, evidence, road, book)
    hinted = any(h.kind in BRIDGE_HINTS for h in cand.hints)
    share = value(book, "classify.span_share") / 100.0
    sources = [s.source for s in sec.supports]
    seen = sum(src != "rule" for src in sources)
    columns = sum(src == "column" for src in sources)
    full = sec.crossing >= value(book, "classify.rule_support_share") / 100.0
    flags: list[str] = []
    if seen == 1 and full:
        flags.append("FR-CL-1:support_by_rule")

    if sec.crossing >= share and (seen == 2 or flags) and sec.top_z is not None:
        fam, lower = _bridge_family(sec, book)
        if fam is not None:
            conf = 0.5 + 0.1 * columns + 0.1 * (seen == 2) + 0.1 * full + 0.1 * hinted
            conf = round(min(conf, 0.95), 3)
            second = "OH-TUBE" if fam == "OH-TRUSS" else "OH-TRUSS"
            return Assessment(fam, conf, second, conf < review_at, True, sec, lower, flags)
        flags.append("FR-CL-1:section_unresolved")
        second = "OH-TRUSS" if sec.box else "OH-TUBE"
    elif sec.crossing >= share:
        flags.append("FR-CL-1:no_supports")
        second = "OH-TRUSS" if sec.box else "OH-TUBE"
    else:
        second = _overhead_guess(sec)
    conf = 0.4 if second else 0.5
    if hinted and second:
        conf = 0.5
    return Assessment("UNK-OH", conf, second, conf < review_at, True, sec, None, flags + ["FR-CL-3:unknown"])


def _bridge_family(sec: Section, book) -> tuple[str | None, np.ndarray | None]:
    """OH-TRUSS for a box with lower-chord evidence, OH-TUBE for one compact member."""
    if sec.box:
        lower = lower_chord(sec, book)
        if lower is not None and sec.top_z - float(np.percentile(sec.z[lower], 5)) >= value(
                book, "classify.box_depth_min"):
            return "OH-TRUSS", lower
        return None, None
    if sec.core <= value(book, "classify.tube_max"):
        return "OH-TUBE", None
    return None, None


def lower_chord(sec: Section, book, family: str = "OH-TRUSS") -> np.ndarray | None:
    """Returns of the truss below its top band and inside the box in plan, over at
    least three span bins, outside any plank on one side (catwalk)."""
    a, b = _interior(sec)
    if a is None:
        return None
    depth_hi = book.get("truss.depth", family=family).high
    node = node_estimate(book, "OH-TRUSS", book.value("truss.depth", family=family), b - a)
    half = (sec.core + node) / 2
    band = value(book, "fit.top_band")
    m = ((np.abs(sec.v - sec.vc) <= half + 0.1) & (sec.u > a) & (sec.u < b)
         & (sec.z < sec.top_z - band) & (sec.z >= sec.top_z - depth_hi - 0.3))
    if m.sum() < 5 or len(np.unique(np.floor(sec.u[m]))) < 3:
        return None
    return m


def _interior(sec: Section) -> tuple[float | None, float | None]:
    us = [s.u for s in sec.supports]
    if len(us) < 2:
        return None, None
    return min(us) + 0.5, max(us) - 0.5


def _overhead_guess(sec: Section) -> str | None:
    cols = [s for s in sec.supports if s.source == "column"]
    if len(cols) == 1 and sec.crossing >= 0.2:
        return "OH-CANT"
    return None


def _roadside_guess(points, idx: np.ndarray, has: np.ndarray) -> str | None:
    if len(idx) < 5 or not np.isfinite(has).any():
        return None
    xy = np.column_stack([points.x[idx], points.y[idx]])
    c = xy - xy.mean(0)
    sv = np.linalg.svd(c, compute_uv=False) / np.sqrt(len(idx))
    top = float(np.nanmax(has))
    if top >= 10.0 and sv[0] >= 1.5:
        return "BB"
    if top >= 5.0 and sv[0] < 0.75:
        return "POLE-ARM"
    if sv[0] >= 1.0 and top < 6.0:
        return "GM-LARGE"
    return None
