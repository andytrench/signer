"""Post-fit plausibility of a templated sign bridge (FR-CL-1, FR-FT-1, FR-SG-9, FR-SG-10, AC-H3, D-022).

A sign bridge clears the road and stands beside it. A fitted template whose span
members reach below the clearance floor over the travel envelope, whose supports
stand on a paved carriageway, or whose legs are shorter than `classify.leg_min`
is not one; `fit.run` hands it to the waterfall step as `UNK-OH`, where its
measured returns are kept, flagged `FR-SG-8:below_floor` where they are below
the floor. Measured panels and attachments below the floor leave the template
for the same reason (flag `FR-SG-10:to_waterfall:<element id>`) and the span stays.
The tests are AC-H3's own (`signer.validate.gates.gate_h3`).
"""

from __future__ import annotations

from signer.fit.params import value
from signer.model.schema import Structure


def _h3_violations(st: Structure, ctx, roads) -> list[str]:
    from signer.validate.gates import gate_h3
    from signer.validate.geometry import structure_parts

    return gate_h3(structure_parts(st, waterfall=False), ctx, roads).violations


def drop_parts_below_floor(st: Structure, ctx, roads) -> None:
    """Measured panels and attachments below the floor go to waterfall (FR-SG-10, AC-H3)."""
    if not (st.panels or st.attachments):
        return
    probe = Structure(st.id, st.family, st.placement, panels=st.panels, attachments=st.attachments)
    bad = {v.split(":")[2] for v in _h3_violations(probe, ctx, roads) if v.startswith("AC-H3:below_floor:")}
    if not bad:
        return
    st.panels = [pn for pn in st.panels if pn.id not in bad]
    st.attachments = [at for at in st.attachments if at.id not in bad]
    st.flags = sorted(set(st.flags + [f"FR-SG-10:to_waterfall:{e}" for e in bad]))


def leg_reasons(st: Structure, book) -> list[str]:
    leg_min = value(book, "classify.leg_min")
    return ["leg_height"] if any(su.top_z - su.base_z < leg_min for su in st.supports) else []


def reject_reasons(st: Structure, evidence, roads, book) -> list[str]:
    """Why a fitted structure is no sign bridge, after its measured parts below the floor
    have left the template; empty when it may be templated."""
    drop_parts_below_floor(st, evidence.context, roads)
    out = leg_reasons(st, book)
    for v in _h3_violations(st, evidence.context, roads):
        if v.startswith("AC-H3:below_floor:"):
            out.append("below_floor")
        elif v.startswith("AC-H3:support_in_carriageway:"):
            out.append("support_in_carriageway")
    return sorted(set(out))
