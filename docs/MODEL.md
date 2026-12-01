# Signer model (spec section 5)

The parametric model is the product; every mesh is regenerated from it. The
schema lives in `src/signer/model/schema.py`.

| Layer | Implementation | Notes |
|---|---|---|
| S0 Inventory | `Structure` (family, cluster ids, hint ids, confidence, review flag) | Content-derived `sgst_` ids |
| S1 Placement | `Placement` | Structure frame: origin at span midpoint, +u along the span, +v = u turned +90° (along the road), z absolute |
| S2 Supports | `Support` | One post (`legs = 1`) or a two-leg end frame |
| S3 Spans | `Span` (`truss` or `tube`) | Truss: node blocks, chords, verticals, struts, alternating diagonals. Tube: 16-gon between node blocks on the posts |
| S4 Panels | `Panel` | Plate box on the span's front face (`front_face`), `side` = ±1 |
| S5 Attachments | `Attachment` | Axis-aligned box in the structure frame (catwalk, DMS, equipment) |
| S6 Footings | `Footing` | Exposed pedestal from ground to the leg base |
| S7 Context | `Context` (`surface`, `envelope`, `floor` grids) | Floor = surface + `waterfall.floor` over the travel envelope, + `waterfall.floor_roadside` elsewhere |
| S8 Provenance | `Provenance` on every element (D-008) | measured, inventory, vector, rule |
| S9 Waterfall | `WaterfallObject` of `WaterfallCell` | Cells in the object's own grid; top and measured bottom from points, extension from FR-SG-8 |

## Geometry

`signer.model.parts.structure_prisms(structure)` is the single decomposition of
a structure's template into convex prisms (D-009). The synthetic sampler, the
solids, the waterfall cut-back (FR-WF-7) and the clearance gate (AC-H3) all use
it. `waterfall_columns(obj, structure_id)` gives each waterfall cell as a box
column.

## Conventions

- Unit frame: transverse Mercator at the unit anchor, NAVD88 heights (D-002).
- Headings: radians counter-clockwise from east.
- Serialization: canonical JSON from `signer.model.dumps`, hashed by `model_hash` (D-003).

## Synthetic scene

`signer.model.synthetic.make_scene()` builds a four-lane road with a truss and a
monotube sign bridge, a bracket under the tube, an unknown overhead box, an
unknown roadside pole, vehicles seen in one flight strip only, a tree and a
wire, and ray-casts two off-nadir flight strips against the template parts.
Every lane tests against it.
