"""Stages 4 to 7: conflation, classification, template fit, rule completion (lane fit).

Contract:

    run(points, evidence, roads, hints, book, unit) -> tuple[list[Structure], list[Hint]]
        One Structure per static cluster group. OH-TRUSS and OH-TUBE are fitted
        from their templates, OH-TOLL from the truss template (D-018), unless the fitted template
        fails `fit.checks` (then UNK-OH); a DMS box on a sign bridge is its `dms` attachment
        (OH-DMS, D-031). A candidate that is no sign bridge is tried against POLE-ARM, OH-CANT,
        OH-BFLY, GM-LARGE and BB (`fit.families`, D-031). What fits no template is UNK-OH /
        UNK-RS with placement, family, confidence and cluster_ids but no template parts,
        for the waterfall step. Hints come back with structure_id or a reason.

Every static evidence cluster belongs to exactly one returned structure. Only
kept (non-holdout) returns are read (D-011). `unit` is a UnitRecord (or
anything with `lidar_year`, or a UnitInputs with `.record`), used for the era
(FR-OC-3); it may be None.
"""

from __future__ import annotations

import math

import numpy as np


def run(points, evidence, roads, hints, book, unit):
    from signer.classify import Assessment, classify
    from signer.complete import complete
    from signer.conflate import group, resolve_hints
    from signer.fit.checks import reject_reasons
    from signer.fit.families import enclosures, fit_family
    from signer.fit.template import fit_bridge
    from signer.model.schema import TEMPLATE_OF, UNKNOWN
    from signer.model.serialize import stable_id
    from signer.rules.book import era_of

    era = era_of(_lidar_year(unit))
    structures = []
    for cand in group(points, evidence, roads, hints, book):
        sid = stable_id("st", *cand.cluster_ids)
        asm = classify(points, cand, evidence, roads, book)
        if asm.family in TEMPLATE_OF:
            st = fit_bridge(points, cand, asm, evidence, roads, book, era, sid)
            if asm.family != "OH-TOLL":
                idx = cand.index
                enclosures(st, points.x[idx], points.y[idx], points.z[idx], book,
                           {"family": TEMPLATE_OF[asm.family], "era": era})
            own = np.zeros(len(points), dtype=bool)
            own[cand.index] = True
            complete(st, points, evidence, book, own)
            reasons = reject_reasons(st, evidence, roads, book)
            if reasons:
                asm = Assessment("UNK-OH", 0.4, asm.family, True, True, asm.section, None,
                                 asm.flags + [f"FR-CL-1:rejected:{r}" for r in reasons] + ["FR-CL-3:unknown"])
                st = None
            else:
                residual_provenance(st, points, cand.index, book)
        else:
            st = None
        if st is None and asm.family in UNKNOWN:  # D-031: the arm and face families
            st, asm = fit_family(points, cand, asm, evidence, roads, book, era, sid)
            if st is not None:
                residual_provenance(st, points, cand.index, book)
        if st is None:
            st = unknown_structure(points, cand, asm, book, era, sid)
        if era != "*":
            st.flags = sorted(set(st.flags + ["FR-OC-3:era_from_lidar"]))
        structures.append(st)
    structures.sort(key=lambda s: s.id)
    out_hints = resolve_hints(hints, structures, points, evidence, book)
    return structures, out_hints


def _lidar_year(unit) -> int | None:
    if unit is None:
        return None
    year = getattr(unit, "lidar_year", None)
    if year is None and hasattr(unit, "record"):
        year = getattr(unit.record, "lidar_year", None)
    return year


def unknown_structure(points, cand, asm, book, era, sid):
    """UNK-OH / UNK-RS (and any untemplated family): placement only, rendered as waterfall (FR-CL-3)."""
    from signer.model.provenance import measured
    from signer.model.schema import Placement, Structure

    idx = cand.index
    x = float(points.x[idx].mean()) if len(idx) else 0.0
    y = float(points.y[idx].mean()) if len(idx) else 0.0
    ref = cand.road
    rh = ref.heading if ref is not None else None
    heading = (rh - math.pi / 2) if rh is not None else 0.0
    heading = (heading + math.pi) % (2 * math.pi) - math.pi
    pl = Placement(x, y, heading, [ref.road_id] if ref else [], rh, 0.0, ref.station if ref else None,
                   ref.offset if ref else None, measured(len(idx), 0.5))
    return Structure(sid, asm.family, pl, cluster_ids=list(cand.cluster_ids), family_confidence=asm.confidence,
                     second_family=asm.second, review=asm.review, era=era, flags=sorted(set(asm.flags)),
                     prov=measured(len(idx), asm.confidence))


def residual_provenance(st, points, idx: np.ndarray, book) -> None:
    """FR-FT-7: per measured element, the returns it explains (nearest part within
    fit.near), their residual RMS and 95th percentile; per structure, the totals and
    the share of explained returns."""
    from signer.fit.params import value
    from signer.model import parts as P
    from signer.model.provenance import Provenance, Source

    near = value(book, "fit.near")
    xyz = points.xyz[idx]
    prisms = P.structure_prisms(st)
    best = np.full(len(xyz), np.inf)
    owner = np.full(len(xyz), -1)
    elems = sorted({pr.element_id for pr in prisms})
    eix = {e: k for k, e in enumerate(elems)}
    for pr in prisms:
        lo, hi = pr.bounds()
        box = np.flatnonzero(np.all((xyz >= lo - near) & (xyz <= hi + near), axis=1))
        if not len(box):
            continue
        d = pr.signed_distance(xyz[box])
        better = d < best[box]
        best[box[better]] = d[better]
        owner[box[better]] = eix[pr.element_id]
    ok = best <= near
    res = np.maximum(best, 0.0)
    stats = {}
    for e, k in eix.items():
        m = ok & (owner == k)
        r = res[m]
        stats[e] = (int(m.sum()), float(np.sqrt((r ** 2).mean())) if len(r) else None,
                    float(np.percentile(r, 95)) if len(r) else None)

    def apply(el, prov):
        if prov is None or prov.source != Source.MEASURED:
            return
        n, rms, p95 = stats.get(el.id, (0, None, None))
        prov.point_count, prov.residual_rms, prov.residual_p95 = n, _r(rms), _r(p95)

    for el in [*st.spans, *st.supports, *st.panels, *st.attachments, *st.footings]:
        apply(el, el.prov)
    r = res[ok]
    measured_n = sum(1 for el in [*st.spans, *st.supports, *st.panels, *st.attachments, *st.footings]
                     if el.prov is not None and el.prov.source == Source.MEASURED)
    total = len(st.spans) + len(st.supports) + len(st.panels) + len(st.attachments) + len(st.footings)
    share = measured_n / total if total else 0.0
    st.prov = Provenance(Source.MEASURED, st.family_confidence, int(ok.sum()),
                         _r(float(np.sqrt((r ** 2).mean())) if len(r) else None),
                         _r(float(np.percentile(r, 95)) if len(r) else None),
                         flags=[f"FR-FT-7:explained={ok.mean() if len(ok) else 0.0:.3f}",
                                f"FR-FT-7:measured_share={share:.3f}"])


def _r(x):
    return None if x is None else round(float(x), 4)


__all__ = ["run"]
