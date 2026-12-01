# Roadside Signage and Overhead Structure Model (RSM): Build Specification

You are building a system that turns public airborne lidar plus 2D vector and inventory hints into a parametric, engineering-plausible model of the structures that stand along and over roads (overhead sign bridges, cantilevers, toll gantries and their equipment, billboards, large guide signs, signal and camera poles) and then generates closed solid meshes from that model.

The output feeds RF signal propagation and microwave obstruction analysis: ray tracing through the space above and beside roads. What matters most is that every structure that can stand in a radio path is present, at the right height, with the right extent, with its conducting surfaces and members represented as solids, and with an honest statement of what was measured and what was filled by rule.

Read this whole document before writing code. Where it gives a number, the number is a starting value you may tune unless section 9 lists it as an acceptance threshold. Section 9 thresholds are **proposed** until the maintainer approves them (section 11).

## 0. How to work on this

**The core idea.** The parametric model is the product. Meshes are a deterministic rendering of it. Never build a mesh directly from points, and never repair a mesh into validity after the fact. If a solid comes out invalid, fix the generator.

**Four principles that decide most design questions:**

1. Families first, points second. A structure that matches a known family (section 1) is built from that family's parametric template. Lidar measures and places the template's parameters; it does not invent shapes.
2. Nothing rigid above the road is dropped. Unlike the building roof work, Signer does not render only the objects it can name. Every static, non-vehicle return over or beside the road is either explained by a template part or rendered as waterfall detail (section 6, stage 8), including objects whose family is unknown.
3. The road stays passable. Anything inferred below what the lidar measured hangs down by an amount that diminishes as it nears the road's clearance floor, and never reaches below it. Only measured returns may sit below the floor, and they are flagged.
4. Keep a parametric model in the middle, and everything carries provenance. Templates and waterfall detail are both stored as parameters (template values, cell tops and bottoms) and every mesh is generated from them. Every parameter is tagged as measured, inventory, vector hint or rule, with a confidence score.

**Two steps.** Step 1 is identification and standard objects: find the structures, classify them, and build each known family from its template (stages 1 to 7). Step 2 is waterfall detail: render the points that step 1 did not explain, under every structure's template and as stand-alone unknown objects (stage 8). Milestones follow the same order.

**Build order.** Work through the milestones in section 10 in order. Do not start a milestone until the previous one passes its gates. Within a milestone, write the validity and accuracy tests from section 9 first, then the code that passes them.

**Requirement language.** "Shall" is mandatory. "Should" is a target. "May" is optional. Requirement IDs (for example FR-FT-3) are stable; use them in test names, commit messages and code comments so coverage can be traced.

**When something is unclear.** Choose the option that keeps the parametric model authoritative and the output deterministic, note the decision in `DECISIONS.md` with the requirement ID it touches, and continue. Stop and ask only if a choice would change an acceptance threshold, the data model in section 5, or the export contract in section 7.

**Suggested stack.** A default, not a requirement; change it if you have a reason and record why.

- Python for the pipeline and model; a compiled extension only where profiling demands it.
- PDAL or laspy for point I/O; pyproj for reference frames; numpy and scipy for fitting; shapely for 2D geometry.
- val3dity as an external test oracle for solid validity, run as a command, never imported.
- pytest; a small set of real lidar tiles in a fixtures cache, not the repository.
- Commercial-use-friendly licenses only (MIT, BSD, Apache-2.0) in the core library.

**Suggested repository layout.**

```
src/signer/
  io/          point, vector, inventory readers; reference frames; optional Roader model reader
  evidence/    above-road and roadside object evidence; transient and vegetation removal
  conflate/    lidar clusters matched to vector and inventory hints; candidates
  classify/    family assignment
  fit/         placement, supports, spans, panels, attachments
  complete/    rule fill for what was not observed
  rules/       design-convention rule library (data files + loader)
  model/       the section 5 schema, serialization, provenance
  solids/      member extrusion, node blocks, panels, footings
  assets/      LOD, UVs, materials, instancing, collision
  validate/    solid checks, clearance, accuracy metrics, reports
  export/      glTF, USD, CityJSON, native model
  build.py     `signer build`: one unit config to a published unit
tests/
DECISIONS.md
```

## 1. Scope

**In scope for v1:** United States public roads where airborne lidar exists, with priority on limited-access highways and their interchanges, and these structure families within 150 m of the road edge:

| Family | Code | What it is | RF relevance |
| --- | --- | --- | --- |
| Overhead sign bridge, truss | `OH-TRUSS` | Two end supports, a box or tri-chord truss spanning the road, sign panels and often a catwalk | Large conducting panels and a dense steel lattice directly over the road, 5 to 10 m up |
| Overhead sign bridge, monotube | `OH-TUBE` | Two end supports, one or two tubular span members, panels | As above, fewer members |
| Cantilever | `OH-CANT` | One support beside the road, one arm over it | Panel over the lanes, one side only |
| Butterfly | `OH-BFLY` | One central support in the median, arms both ways | Two panel groups |
| Structure-mounted sign | `OH-BRDG` | Panels fixed to a bridge fascia or parapet | Adds height and area to a bridge Roader models |
| Toll and ITS gantry | `OH-TOLL` | Open-road tolling or sensor gantry: span, readers, cameras, antennas, lights, cabinets | Dense equipment banks, often more than one span in sequence |
| Dynamic message sign structure | `OH-DMS` | Any overhead family carrying a DMS enclosure | A deep box enclosure, not a flat panel |
| Toll plaza canopy | `TP-CANOPY` | Canopy roof over toll lanes, with columns and booths | Large horizontal roof over the road |
| Billboard | `BB` | Advertising structure: monopole, multi-pole or A-frame, one to three faces, catwalk, lights | The tallest and largest roadside panels, 10 to 25 m up, off the road |
| Large ground-mounted sign | `GM-LARGE` | Guide sign on two or more posts | Panel up to several metres, low |
| Signal and camera pole | `POLE-ARM` | Mast-arm signal pole, CCTV or ITS camera pole, with arm and heads | Tall steel pole plus a horizontal arm over the road |
| Unknown overhead object | `UNK-OH` | Any static rigid cluster over the travel envelope that fits no family | Unknown, so rendered as measured: a path near it must still see it |
| Unknown roadside object | `UNK-RS` | Any static rigid cluster beside the road, in the roadside band, that fits no family and is not vegetation, a building, a bridge or a wire | As above |

### Goals

| ID | Goal | Measure |
| --- | --- | --- |
| G1 | Every structure is a set of closed solids | 100% of exported solids pass the validity tests in section 7 |
| G2 | Nothing that can block a path is missing | Detection recall targets in section 9 against reviewed reference lists; every static return in the overhead band explained or rendered |
| G2b | The road stays passable | No inferred geometry below the clearance floor over the travel envelope |
| G3 | Heights and extents follow the real structure | Top elevation, span, panel extent and clearance within section 9 tolerances of held-out lidar returns |
| G4 | It looks engineered, not scanned | Members and panels are clean parametric shapes; no lidar noise in geometry |
| G5 | It is a ray-tracing-ready asset | Analytic profile with non-overlapping solids, RF material classes, LODs, instancing, stable IDs |
| G6 | It runs unattended at state scale | No manual edits; every element has a confidence score |
| G7 | It is reproducible | Same inputs and version produce byte-identical output |

### Non-goals for v1

- Small single-post signs (regulatory, warning, route markers) placed from observation. They may be placed by rule from vectors and are low priority: they sit below most radio paths.
- Sign legends, text and symbols as geometry. They are material or decal data at most.
- Street lighting, high-mast lighting, utility poles and wires. Utility poles and lines already live in the PathFacts structure registry; lighting is an open scope question (section 11).
- Rooftop billboards on buildings. They belong with the building reconstruction; report them as candidates only.
- Structural-engineering fidelity (bolt patterns, base plates, anchor bolts, weld details, member gauges).
- Below-ground foundations. Model the exposed pedestal only.
- Bridges, decks, piers and the roads themselves. Roader owns those (section 2).

### Definitions

- **Solid:** a closed, orientable, 2-manifold mesh with outward normals and positive volume, representing one physical body.
- **Watertight:** every edge is shared by exactly two faces of the same solid, and no face intersects another face of that solid except along shared edges.
- **Structure:** one physical assembly (a sign bridge, a billboard) made of parts. A structure is atomic: never split across work units.
- **Member:** a linear steel or aluminum part (post, chord, web, arm, tube) with a cross-section swept along a straight or gently curved axis.
- **Panel:** a thin plate body (sign face, billboard face, DMS front) with real thickness.
- **Envelope:** a declared closed proxy solid that contains every part of a structure, used at the coarsest LOD and for fast conservative queries.
- **Height above surface (HAS):** a point's height above the reference surface beneath it: the road surface where a road is present, otherwise bare earth.
- **Travel envelope:** the plan area of the carriageway (pavement plus shoulders, plus a lateral margin) and the space above it from the road surface up to the clearance floor.
- **Clearance floor:** the road surface plus the clearance rule for that road (`waterfall.floor`). Inferred geometry over the travel envelope never goes below it.
- **Waterfall detail:** a solid made of plan cells, each hanging from its measured top down to its measured bottom, plus a diminishing inferred extension (section 7, FR-SG-7). It is the overhead counterpart of the PathFacts roof details, which rise from a roof plane up to their top.
- **Static return:** a return from something that does not move: seen at the same place by overlapping flight strips flown at different times where overlap exists, and not shaped like a vehicle on the road.
- **Observed vs. inferred:** the provenance tag on every parameter. It travels to every export.

## 2. Relationship to Roader and PathFacts

- **Roader** builds roads, ramps, bridges and terrain. Signer builds what stands on, over and beside them. Roader's spec lists signs and street furniture as non-goals and sign gantries as optional; in this family of tools Signer owns them.
- Signer is self-contained. It does not import, vendor or copy Roader or PathFacts code. Ideas learned there are re-implemented here and documented in `docs/`.
- Signer **may** read a published Roader unit (its `model.json` or `roads.xodr`) as an optional input, through its file contract only, to get road surface heights, lane edges, headings and structure outlines. Signer shall work without it, from lidar and vectors alone (FR-IN-5).
- **PathFacts** consumes Signer through the same export contract it uses for Roader (section 7, FR-EX-3): `published/<unit>/meshes.glb` with the frame in `asset.extras.frame`, held units in `held/`. Do not change that contract without saying so in the unit report.

## 3. Why this is hard

- **Faces are vertical and lidar looks down.** Airborne lidar sees the top chord, catwalk and top edge of a sign; it sees the face itself only at off-nadir scan angles, and often not at all. Panel bottoms, truss webs and undersides are mostly unobserved.
- **Thin members are sparse.** A 0.3 m chord at 8 points per m² gets a few returns per metre. A monotube may give a single line of returns.
- **Many things share the height band.** Bridges, trucks, trees, power lines, light poles and signal heads all occupy the space a few metres above a road.
- **Vehicles look like objects.** A truck or bus is a rigid box up to about 4.3 m tall sitting on the road. It must never be rendered, yet a low sign or an unknown object at a similar height must be. Height alone cannot separate them; contact with the road surface, footprint, and time across flight strips can.
- **Most of what hangs over a road has no name.** Cable trays, brackets, conduit, temporary structures and equipment rarely match a template, and they still matter to a radio path.
- **Vendor classification rarely helps.** Overhead structures usually sit in class 1 (unclassified). LAS 1.4 defines class 19 for overhead structures, but collections rarely use it, and billboards are sometimes left in building or vegetation classes.
- **Vectors are thin.** OSM maps some gantries, toll gantries, billboards and camera poles, but coverage is uneven, positions are approximate, and most sign bridges are not mapped at all.
- **Structures change fast.** Signs are replaced and tolling gantries are built or removed between lidar collections.

## 4. Inputs

| Input | Role | Defects to design for |
| --- | --- | --- |
| USGS 3DEP lidar point clouds (LAS 1.4 / LAZ, EPT and COPC) | Primary geometry measurement | Faces seen edge-on; sparse returns on thin members; class codes unreliable; vehicles under the structure; collection date older than the structure |
| 3DEP bare-earth DEM | Ground at support bases off the road | Interpolated under some structures; cuts and fills near the road edge |
| Road vectors: OSM, Overture, TIGER | Road position and heading, class, lane hints, toll tags | Several metres of horizontal error; no structure geometry |
| OSM point and way features: `man_made=gantry`, `highway=toll_gantry`, `barrier=toll_booth`, `advertising=billboard`, `highway=speed_camera`, `man_made=surveillance`, `highway=traffic_signals` | Structure hints and family hints | Uneven coverage; approximate positions; missing or stale; one node for a whole structure |
| State DOT ancillary-structure or sign-structure inventories, where published | Per-structure priors: type, span, year, location | Availability, schema and accuracy vary by state; locations approximate; treat per jurisdiction |
| Published Roader unit (optional) | Road surface heights, lane edges, bridge outlines | Only where Roader has built the area; may be held or out of date |
| Public aerial imagery, NAIP (optional) | Panel orientation and presence confirmation from shadows and tops | Lean, shadows, date mismatch |

### Input requirements

- FR-IN-1. Read LAS 1.4, LAZ and cloud-optimized point formats, by tile and by spatial query.
- FR-IN-2. Record per work unit: collection year, quality level, measured point density in the overhead band, and horizontal and vertical reference frames. Convert everything to one 3D reference frame before fusion.
- FR-IN-3. Treat every classification code other than ground as untrusted evidence. Re-derive object membership yourself (stage 3).
- FR-IN-4. Where two collections overlap, prefer the newer for geometry, and flag structures present in only one.
- FR-IN-5. Work with lidar and any single vector source. Inventories, Roader input and imagery are improvements, never requirements.
- FR-IN-6. Imagery is optional and off by default. Nothing in sections 6 or 7 may depend on it.
- FR-IN-7. Keep each source's attributes separable by source, so any source can be switched off by configuration. Record license and attribution per source (`docs/THIRD_PARTY.md`).

## 5. Data model

Implement this as your own schema. Every mesh must be regenerable from it.

| Layer | Contents | Constraints |
| --- | --- | --- |
| S0 Inventory | Structures with stable content-derived IDs, family, related road IDs (and Roader element IDs when available), source hints, review state | Every vector or inventory hint ends in a structure or a logged reason (unobserved, removed, out of scope) |
| S1 Placement | Structure frame: anchor point, heading, skew to the road below, station and offset along the related road | One right-handed frame per structure inside the unit frame |
| S2 Supports | Posts, uprights, truss legs, monopoles, centre columns: count, positions, base and top elevations, section type and size, batter | Base sits on terrain, road or a parent structure (AC-H4) |
| S3 Spans and arms | Horizontal members: truss (chords, verticals, diagonals, panel-point spacing), monotube, arm; span length, top elevation, depth, camber | Ends meet supports at declared node blocks |
| S4 Panels | Sign faces, billboard faces, DMS fronts: width, height, thickness, offset from the span, face normal, face count and arrangement (single, back-to-back, V) | Real thickness; never single-sided |
| S5 Attachments | Catwalks and railings, DMS enclosures, toll readers, cameras, antennas, lights, cabinets: type, size, mount point | Each attaches to a member or panel of its own structure |
| S6 Footings | Exposed pedestals and footing tops | Top at or above ground; nothing modelled below ground |
| S7 Context | The surface each structure stands on and spans over: terrain heights at bases, road surface heights and travel envelope below the span (from Roader or fitted locally) | Recorded, not regenerated; used by clearance gates |
| S8 Provenance | For every parameter: source (measured, inventory, vector hint, rule), fit residual statistics, point count used, confidence 0 to 1 | Mandatory. Exported with every format |
| S9 Waterfall detail | Per detail object: parent structure (or none for `UNK-OH`/`UNK-RS`), cell size, and per cell: plan index, measured top, measured bottom, point count, inferred extension, floor at that cell, whether the cell is over the travel envelope | Cells never overlap a template part's volume; bottoms of inferred extensions never go below the floor (FR-SG-8) |

### Model requirements

- FR-DM-1. Solids and semantics shall export to CityJSON 2.0: structures as `CityFurniture`, with parts as child objects carrying `function` = part.
- FR-DM-2. Every exported mesh primitive carries the ID of the model element and layer that produced it.
- FR-DM-3. Editing a parameter and regenerating changes only that structure's solids.
- FR-DM-4. Meters and radians. One right-handed 3D frame per unit with a documented geodetic anchor. Double precision in the model; unit-local single precision permitted in meshes.
- FR-DM-5. Element IDs are prefixed `sg` plus a kind (`sgst_` structure, `sgsp_` support, `sgsn_` span, `sgpn_` panel, `sgat_` attachment, `sgft_` footing, `sgwf_` waterfall detail) so they never collide with Roader IDs in a shared scene. Mesh IDs are `<element_id>:<part>[:<n>]`.

## 6. Functional requirements by stage

Eleven stages. Step 1 is stages 1 to 7: identification and standard objects. Step 2 is stage 8: waterfall detail. Stages 9 to 11 turn the model into assets. Every stage reads and writes the section 5 model, so any stage can be rerun alone.

### Stage 1. Work planning

- FR-PL-1. Partition work by road corridor: the road network buffered by 150 m beyond the road edge.
- FR-PL-2. A structure is atomic and never split across units. Units overlap and seams fall where no structure stands.
- FR-PL-3. Processing is deterministic and idempotent per unit, so units run in parallel and reruns reproduce bytes.
- FR-PL-4. When a Roader unit covers the area, Signer units should use the same AOI so the two land together.

### Stage 2. Point normalization

- FR-PN-1. Transform points to the working frame. Remove flagged noise and withheld points. Keep return number, number of returns, intensity, scan angle, time and source ID; scan angle matters for seeing vertical faces.
- FR-PN-2. Compute a local reference surface beneath every point: the road surface where a road is present (fitted locally, or from Roader), otherwise bare earth. Height above that surface (HAS) is the main feature downstream.
- FR-PN-3. Compute per-cell density in the overhead band and mark cells sparse or unobserved, as for pavement in Roader.

### Stage 3. Object evidence

- FR-EV-1. Remove vehicles. A cluster on the road is a vehicle, excluded and never meshed, when it rises from within 0.5 m of the road surface (it touches the road), its top is no more than 4.5 m HAS, and its footprint is vehicle-sized (default up to 3 m wide and 25 m long, aligned with the lanes). A cluster that does not touch the road surface is not a vehicle, whatever its height.
- FR-EV-1a. Use time where it exists. Where overlapping flight strips cover a cluster, a cluster present in one strip and absent from another strip that should have seen it is transient (a vehicle, a crane) and is excluded with a flag. A cluster seen in every strip that covers it is static.
- FR-EV-1b. Never meshed as Signer geometry: vehicles, vegetation, wires (FR-EV-5), bridges (FR-EV-4), buildings, and noise. Every other non-ground return in the overhead or roadside band is a static return and goes on to stage 4.
- FR-EV-2. Cluster the remaining non-ground returns into candidate objects by 3D connectivity, separately in two bands: an overhead band over the road (default 4.5 m to 15 m HAS) and a roadside band beside it (default 2 m to 35 m HAS).
- FR-EV-3. Label each cluster with the probability that it is a man-made rigid structure rather than vegetation, wire or noise, from local geometry: linearity, planarity, verticality, return-number pattern (vegetation gives many multiple returns), intensity consistency and shape regularity. Vendor class codes are one feature among others.
- FR-EV-4. Exclude bridges. A cluster that forms a continuous surface sheet carrying traffic, or wider than 6 m along the road below, is a bridge and belongs to Roader. Flag it; do not model it.
- FR-EV-5. Exclude wires. Long thin clusters with catenary sag spanning more than 30 m between supports are conductors; flag and drop them.
- FR-EV-6. Detect vertical faces where off-nadir returns allow: planar patches within 10° of vertical, with height and width.
- FR-EV-7. A learned point classifier may be used. Start with geometric features; add learning only if the geometric approach misses a section 9 target. Evaluate any classifier per lidar vintage and density class.

### Stage 4. Conflation

- FR-CF-1. Match each candidate cluster to vector and inventory hints by position, family and related road.
- FR-CF-2. A hint with no supporting cluster is flagged (unobserved, removed, below the band, or newer than the lidar), not dropped and not modelled from the hint alone, unless the family's rules allow rule-only placement (single-post signs, section 1 non-goals).
- FR-CF-3. A cluster with no hint proceeds as a candidate with geometry. Most sign bridges are expected here.
- FR-CF-4. Relate every structure to the road or roads it serves or spans, with the station and offset of each support and the span's crossing angle.

### Stage 5. Family classification

- FR-CL-1. Assign each candidate one family from section 1 using geometry first: whether it spans the road, how many supports stand and where (both sides, one side, median), whether it is off the road and tall, and whether it is attached to a bridge. Use tags and inventory types as supporting evidence.
- FR-CL-2. Record the classification confidence and the second-best family. Below a configurable confidence the structure goes to the review queue.
- FR-CL-3. A cluster that fits no family is classed `UNK-OH` over the travel envelope or `UNK-RS` beside it, never forced into a family and never dropped. It skips template fitting and is rendered entirely as waterfall detail in stage 8.

### Stage 6. Parametric fitting

- FR-FT-1. Fit support positions and base elevations from vertical clusters and the reference surface. Supports never stand in a travel lane unless observed there.
- FR-FT-2. Fit the span: top elevation from the top-chord or tube returns with a robust estimator, span length from support positions, and heading perpendicular to or at the measured skew to the road below.
- FR-FT-3. Fit panels: top edge and lateral extent from returns; bottom edge from vertical-face returns where seen (FR-EV-6), otherwise by rule. Face normal from the span heading, corrected by face returns where seen.
- FR-FT-4. Fit billboard faces from their planar returns: top, width, face count and arrangement, pole position and height.
- FR-FT-5. Fit attachments that lidar resolves (DMS enclosures, catwalks, large equipment boxes) as boxes; fill the rest by rule.
- FR-FT-6. Design-convention limits (section 8) enter as soft priors. Dense, consistent measurements override them; record the override.
- FR-FT-7. Report per structure: residual RMS, 95th-percentile residual, point count, and the fraction of parameters measured rather than filled.

### Stage 7. Completing what was not observed

- FR-OC-1. Fill unobserved parts from the rule library by family, jurisdiction and era: truss depth and web pattern, panel bottoms, catwalks, footings, arm taper, equipment banks.
- FR-OC-2. Check every completed structure against what was observed: no filled part may pass through observed free space (a volume where returns prove there is nothing), and the underside clearance above the road must be positive. On failure, refit, then flag.
- FR-OC-3. Era comes from the inventory year where available, otherwise from lidar vintage and family, and is tagged as inferred.

### Stage 8. Waterfall detail (step 2)

- FR-WF-1. Residual points. For every structure, take its static returns and remove those explained by its template parts (within 0.3 m of a part's surface, or inside it). What is left are the structure's residual points. An `UNK-OH` or `UNK-RS` cluster's residual points are all of its points.
- FR-WF-2. Cells. Bin the residual points into plan cells of 0.5 m, or one point spacing if larger, aligned to the structure frame (S1) so cells line up with its span. Cells need at least 2 points, or 1 point when density is sparse (FR-PN-3) and the cell touches a cell that qualifies.
- FR-WF-3. Top and bottom. Each cell's measured top is the 95th-percentile height of its points (the maximum below 10 points); its measured bottom is the 5th percentile (the minimum below 10 points). Heights are quantized to 0.05 m so neighbouring cells share levels.
- FR-WF-4. Hang. Below the measured bottom, each cell hangs down by an inferred extension that diminishes with height above the clearance floor (FR-SG-8), because airborne lidar sees tops and the underside of an overhead object is usually unobserved.
- FR-WF-5. Objects. Cells that touch edge to edge and whose levels overlap form one waterfall detail object. An object with a parent structure becomes that structure's child (`sgwf_`), as roof details are children of a roof plane. An object with none becomes its own `UNK-OH` or `UNK-RS` structure.
- FR-WF-6. Kind. A waterfall object may be named from its size and shape (`bracket`, `conduit`, `equipment`, `panel_extension`, `cabinet`) when rules support it, otherwise `other`. The name is an attribute and never changes the geometry.
- FR-WF-7. No double counting. Waterfall cells never overlap a template part. Where a cell would intrude into a part, it is cut back to the part's face.
- FR-WF-8. Report per unit: residual points by structure, the share of static returns explained by templates, the share rendered as waterfall, and the share left out with the reason.

### Stage 9. Solid generation

See section 7.

### Stage 10. Materials and assets

See section 8.

### Stage 11. Validation, confidence and export

- FR-EX-1. Run every section 9 test on every unit. A unit publishes only if all hard gates pass. Otherwise it is held, with `HELD.json` listing the failed gates.
- FR-EX-2. Roll parameter confidences up to per-structure and per-unit scores with a documented formula.
- FR-EX-3. Export the files in section 7's export contract. All exports of one unit share IDs.
- FR-EX-4. Produce a per-unit report: inputs and versions, structures found by family, hints not matched, flags, metric table, triangle counts, and plan and elevation figures of each structure against its points.
- FR-EX-5. Route structures above a size threshold, or with classification confidence below threshold, to a review queue instead of auto-publishing.

### Non-functional requirements

- NFR-1. Throughput target: one large state's limited-access corridors within 24 hours on commodity cloud compute. Report cost per kilometer.
- NFR-2. Incremental update: when a new lidar collection arrives, only affected units recompute, and unchanged structures keep their IDs.
- NFR-3. No manual step on the main path. Human review is a queue fed by flags.

## 7. Solid geometry and export

Construct solids; never recover them. Each body is generated as a closed shape from model parameters, so it is watertight by construction.

### Construction rules

- FR-SG-1. **Members.** Posts, chords, webs, tubes and arms are closed cross-sections (box, round tube as a polygon, simplified I-shape, angle) swept along their axis and capped. Tapered poles interpolate between compatible sections with the same vertex count.
- FR-SG-2. **Node blocks.** Where members meet (truss panel points, arm-to-pole, span-to-upright), generate a node block solid and cut each member flush to a node face, so members and nodes touch along conforming faces and never overlap. This is what keeps the analytic profile valid for lattice structures.
- FR-SG-3. **Panels.** Plate boxes with real thickness (rule default for sign panels, measured or rule for billboard faces). Back-to-back and V faces are separate solids.
- FR-SG-4. **Finite thickness everywhere.** No single-sided surfaces in any solid.
- FR-SG-5. **Booleans are a last resort.** Where one is unavoidable, use exact or provably robust arithmetic and run the FR-SV tests on the result before use.
- FR-SG-6. **Contact.** A support base or footing that meets terrain or a road shares that surface's height at its footprint within 5 mm; it does not penetrate it in the analytic profile.
- FR-SG-7. **Waterfall solids.** A waterfall object is the boundary of the union of its cell columns, each column the cell's plan square from its bottom (measured bottom minus the inferred extension) to its measured top. It is built as one closed stepped solid: shared walls between neighbouring columns are removed, and steps between different levels are closed by vertical faces. Two columns touching only along an edge or at a corner would make a non-manifold solid, so they are split into separate objects. Each object is watertight by construction and passes FR-SV-1 to FR-SV-6.
- FR-SG-8. **Height-based diminishing hang.** For each cell, with measured bottom `B`, floor `F` at that cell (FR-SG-9), maximum extension `E` (`waterfall.hang_max`), diminishing distance `D` (`waterfall.hang_fade`) and minimum thickness `t` (`waterfall.min_thickness`):

  ```
  extension = E * clamp((B - F) / D, 0, 1)
  bottom    = max(F, B - extension)
  bottom    = min(bottom, top - t)        # every column has volume
  ```

  So a cell well above the floor hangs the full `E`; one closer to the floor hangs less; one at the floor hangs nothing. Defaults (placeholders): `E` = 1.0 m, `D` = 2.0 m, `t` = 0.10 m. Only measured points may lie below `F`. When `B` is below `F` the measured bottom is kept, never clamped (FR-RL-3), the cell gets no extension, and it is flagged `FR-SG-8:below_floor`. When `top - t` is below `F`, the flag is `FR-SG-8:thin_at_floor`.
- FR-SG-9. **Floor.** Over the travel envelope, `F` is the road surface under the cell plus `waterfall.floor`, which defaults to the road class's overhead clearance rule. Beside the road, `F` is the bare earth plus `waterfall.floor_roadside` (default 0 m), and the extension fades the same way, so roadside detail hangs toward the ground but never through it. The floor is evaluated per cell, and a cell that straddles the edge of the travel envelope takes the higher floor.
- FR-SG-10. **Templates obey the floor too.** Rule-filled template parts (panel bottoms, truss depth, DMS depth) over the travel envelope are limited to the floor in the same way. A measured part below the floor is kept and flagged.

### Validity tests (hard gates)

These follow the ISO 19107 solid definition. Implement them natively and also run val3dity as an independent check.

| ID | Test | Pass condition |
| --- | --- | --- |
| FR-SV-1 | Closed shell | Every edge has exactly two incident faces |
| FR-SV-2 | Manifold | Faces around every vertex form a single fan; no edge with more than two faces |
| FR-SV-3 | Orientation | Consistent winding; normals outward; signed volume positive |
| FR-SV-4 | No self-intersection | No two faces of a solid intersect except at shared edges or vertices |
| FR-SV-5 | No degeneracy | No zero-area face, no duplicate vertex, no edge under 1 mm, no T-junction |
| FR-SV-6 | Single component | One connected shell per solid |
| FR-SV-7 | Solid-to-solid | Per export profile below |
| FR-SV-8 | Unit seams | No structure crosses a unit boundary (FR-PL-2) |

### Export profiles

| Profile | Rule | Use |
| --- | --- | --- |
| Analytic | Interiors of different solids never overlap. Touching solids share conforming faces. The union of a structure's parts is one valid solid. | Ray tracing, RF propagation, line-of-sight and obstruction analysis |
| Real-time | Parts may embed into neighbors by a declared minimum so no seam is visible. No coplanar overlapping faces. | Visualization, game engines |

Build the analytic profile first; it is the reference for acceptance.

### Export contract

The same contract PathFacts already reads from Roader, so no new consumer code is needed beyond pointing at a Signer folder.

| File | Content |
| --- | --- |
| `published/<unit>/` or `held/<unit>/` | One folder per unit; a held unit has `HELD.json` |
| `meshes.glb` | glTF 2.0 binary, one node per mesh named by mesh ID, PBR material per semantic slot, coarser LODs through `MSFT_lod`, instances through `EXT_mesh_gpu_instancing` |
| `meshes_provenance.glb` | Same geometry, colored by provenance source |
| `model.json` | Canonical JSON of the native model |
| `model.city.json` | CityJSON 2.0, `CityFurniture` objects and their parts |
| `report.json`, `report.md`, `figures/` | Section 6 FR-EX-4 report |

- FR-EX-6. Frame: transverse Mercator on GRS80 centered on the unit, heights NAVD88 orthometric, meters. glTF is Y-up with `gltf(X, Y, Z) = unit(x, z, -y)`. The anchor longitude and latitude, PROJ string and geoid model name are written to `asset.extras.frame` with the same keys Roader uses (`anchor_lon`, `anchor_lat`), so a consumer can place Roader and Signer units alike.
- FR-EX-7. Every glTF node carries in `extras`: element ID, family, part, material slot, RF material class, provenance source and confidence.

### Asset requirements

- FR-AS-1. **Levels of detail.** Four levels per structure, each independently watertight. Level 0: every member, node, panel and resolved attachment, and waterfall cells at their native size. Level 1: truss webs merged into closed chord-plane slabs; panels kept; waterfall regridded to 1 m cells taking the highest top and lowest bottom of the cells they cover. Level 2: span as one box, supports as boxes, panels kept; waterfall at 2 m cells. Level 3: the structure envelope, waterfall included. At every level, bottoms over the travel envelope still respect the floor (FR-SG-8). Panel extents and top elevation are preserved at every level; coarser levels may only grow, never shrink, the occupied volume, so a coarse obstruction answer is conservative.
- FR-AS-2. **Budgets.** At level 0: under 40,000 triangles per truss sign bridge, under 10,000 per monotube or cantilever, under 15,000 per billboard. Report actuals. Treat a threefold overrun as a defect.
- FR-AS-3. **Shading normals.** Hard at member edges and panel edges, smooth along round members. Derived from the model.
- FR-AS-4. **UVs.** Set 0 in meters along and across each member and panel; set 1 a non-overlapping atlas per structure.
- FR-AS-5. **Materials.** Metallic-roughness PBR, one material slot per semantic surface type (galvanized steel, painted steel, aluminum panel, retroreflective sheeting face, billboard flex face, LED or DMS front, concrete pedestal, equipment housing). No per-asset unique materials on the main path.
- FR-AS-6. **RF material class.** Every material slot maps to an RF class (`conductor`, `dielectric`, `composite`) in a data file, with placeholder electrical parameters marked as such until confirmed. Exports carry the class so a ray tracer can choose its own parameters.
- FR-AS-7. **Instancing.** Repeated parts (identical posts, panels, web members, equipment heads) export as instances of shared prototypes.
- FR-AS-8. **Hygiene.** Unit-local origin with documented geodetic anchor; meters; consistent up-axis per format; stable human-readable names from model IDs; no orphan nodes or empty meshes.

## 8. Realism and rules

Realism comes from being right about shape and from obeying the conventions real structures are built to. Geometry is clean and deterministic; all irregularity lives in materials.

### Design-convention rule library

- FR-RL-1. All priors live in a data-driven rule library keyed by family, jurisdiction and construction era. Do not hard-code conventions in pipeline logic.
- FR-RL-2. Each rule states a typical value, a permitted range, a unit and where the value came from. Any value not checked against a published standard is marked `placeholder`, and every value filled from it carries a placeholder flag in provenance.
- FR-RL-3. Rules act as soft priors during fitting (stage 6) and as fill values where nothing was observed (stage 7). A measured value outside a rule's range is kept and flagged, never clamped.

The rule families below are required. **No value in this table has been checked against a published standard.** Treat every magnitude as a placeholder showing scale only, until someone reads the relevant MUTCD, AASHTO sign-structure specification or state DOT standard and confirms it.

| Family | What it governs | Indicative scale (placeholder) |
| --- | --- | --- |
| Overhead clearance | Underside of sign or structure above the road surface | About 5.2 to 5.8 m over freeways |
| Overhead spans | Span length and depth by family | Truss spans about 15 to 60 m, depth about 1.2 to 2.5 m; monotube spans up to about 30 m |
| Truss layout | Panel-point spacing, web pattern, chord and web sizes | Panel points about 1.5 to 3 m |
| Supports | Upright height, section, two-leg vs single-post ends, lateral offset from the road edge | Offset beyond the shoulder or behind a barrier |
| Cantilever and butterfly arms | Arm length and taper | Arms about 6 to 15 m |
| Sign panels | Height, width, thickness, offset from the span, mounting height on ground signs | Overhead guide panels about 2 to 5 m tall |
| DMS enclosures | Width, height, depth | Depth about 0.6 to 1.2 m |
| Toll gantries | Span count, equipment spacing per lane, reader and camera mounts | One equipment set per lane |
| Billboards | Standard face sizes, height above ground, pole diameter, catwalk depth | Large faces about 3 m by 12 m, 10 to 25 m tall |
| Ground-mounted large signs | Post count by width, post section, panel bottom height | Two or three posts |
| Signal and camera poles | Pole height, arm length, head counts | Poles about 6 to 15 m |
| Footings | Pedestal height above ground and plan size | Pedestals about 0.3 to 1 m exposed |
| Waterfall | `waterfall.floor`, `waterfall.floor_roadside`, `waterfall.hang_max`, `waterfall.hang_fade`, `waterfall.min_thickness`, `waterfall.cell` | Floor from the clearance rule; hang about 1 m, fading over about 2 m; cells about 0.5 m |
| Vehicles | Largest height, width and length of a vehicle on the road; touch tolerance to the road surface | About 4.5 m tall, 3 m wide, 25 m long |

### Detail

- FR-RD-1. At level 0, every overhead structure includes supports, node blocks, span members, panels, and a catwalk with railing where the family and era carry one; every billboard includes pole, head frame, faces and catwalk.
- FR-RD-2. All exposed edges carry a small bevel or chamfer consistent with rolled or formed steel at level 0.
- FR-RD-3. Proportions vary by era and jurisdiction. A 1970s truss bridge and a 2015 monotube of the same span shall not look alike.
- FR-RD-4. Parts the lidar observed take priority over library parts.
- FR-RD-5. Seed all procedural variation from stable model IDs so output is reproducible.

### Honest presentation

- FR-RH-1. Provide a debug material mode that colors every surface by provenance: measured, inventory, vector hint, rule.
- FR-RH-2. Exports carry the provenance layer so downstream users, a ray tracer in particular, can filter on it or widen tolerances on rule-filled parts.

## 9. Acceptance criteria

A milestone is done when every hard gate passes on every test site in its scope and every target is met on the pooled test set. **The numbers below are proposed and need maintainer approval before milestone 1 closes.**

### Hard gates (100% required)

| ID | Gate | Method |
| --- | --- | --- |
| AC-H1 | Every solid passes FR-SV-1 to FR-SV-8 in the analytic profile | Native checker plus val3dity |
| AC-H2 | Every structure on the site's reviewed reference list is modelled, or flagged with a reason; no unreviewed extra structures | Compared with a hand-reviewed structure list per site (`tests/sites/<site>/structures.yaml`) |
| AC-H3 | Travel envelope is clear | Rays and boxes over every lane beneath every overhead structure and waterfall object, from the road surface to the floor, hit no Signer geometry except measured geometry flagged `FR-SG-8:below_floor` |
| AC-H4 | Grounded and connected | Every support base meets terrain, road or parent structure within 5 cm; every part of a structure is connected to its supports; no floating parts |
| AC-H5 | Determinism | Two runs on the same inputs produce identical hashes for all exports |
| AC-H6 | Provenance complete | Every parameter and every mesh primitive carries a source tag |
| AC-H7 | No conflict with roads | Where a Roader unit is used, no Signer solid intersects a Roader solid except at declared attachment faces |
| AC-H8 | Nothing static is dropped | Every static return in the overhead and roadside bands is explained by a template part, covered by a waterfall cell, or left out with a logged reason (vehicle, vegetation, wire, bridge, building, noise) |
| AC-H9 | No vehicles rendered | No Signer solid stands on the road surface within 0.5 m and below 4.5 m HAS unless it is a support standing outside the lanes, checked against a hand-labelled vehicle list per site |

### Accuracy targets

Measure against lidar returns withheld from fitting (20% of each structure's returns, held out in spatial blocks along the structure), and against independent survey or mobile lidar where a public set exists.

| ID | Quantity | Target |
| --- | --- | --- |
| AC-A1 | Top-of-structure elevation, observed parts, QL1 and QL2 | RMS at most 0.15 m |
| AC-A2 | Support plan position, observed supports | RMS at most 0.5 m |
| AC-A3 | Span length | Within 0.5 m |
| AC-A4 | Underside clearance above the road, where underside or face returns exist | Within 0.25 m |
| AC-A5 | Panel and billboard face extent, observed edges | Top within 0.2 m; width within 0.5 m |
| AC-A6 | Face orientation | Within 5° |
| AC-A7 | Detection of overhead structures and billboards against reference lists | Recall and precision each at least 98% |
| AC-A8 | Detection of large ground-mounted signs | Recall at least 90%, precision at least 95% |
| AC-A9 | Family classification | Correct for at least 95% of detected structures |
| AC-A10 | Waterfall tops against held-out returns in the same cells | RMS at most 0.15 m |
| AC-A11 | Static returns in the overhead band explained by templates or waterfall | At least 98% |

### Plausibility and asset targets

- AC-P1. Zero clearance-rule violations not backed by a measurement flag.
- AC-P2. Triangle budgets in FR-AS-2 met at the median, with no asset over three times budget.
- AC-P3. Every coarser LOD contains the finer level's occupied volume (FR-AS-1).
- AC-P4. Automated visual-defect checks pass on renders from driver and low-aerial viewpoints: no floating parts, buried parts, z-fighting, members through panels, or supports in travel lanes. Save the renders in the unit report.
- AC-P5. Confidence is calibrated: among structures scored above 0.9, at least 95% meet AC-A1 and AC-A2.

### Test-site classes

Pick at least one real site per class and record its location and lidar project in `tests/sites.yaml`. Confirm lidar coverage, vintage and that the structure existed at collection time before committing to a site. Where possible, reuse areas Roader already has pinned fixtures for, so the two can be checked together.

| Class | Why it is in the set |
| --- | --- |
| Truss sign bridge over a rural freeway | Baseline; first milestone |
| Monotube sign bridge | Sparse single-line returns |
| Cantilever and butterfly | Asymmetric and median-supported families |
| Structure-mounted signs on an overpass | Attachment to a Roader structure |
| Open-road tolling gantry with equipment | Dense equipment banks, multiple spans |
| Toll plaza canopy | Large horizontal roof over the road |
| DMS structure | Deep enclosure rather than panel |
| Billboard cluster along a freeway | Tall off-road panels, multi-face |
| Urban arterial with mast-arm signals and camera poles | Poles and arms among trees and buildings |
| QL2 or older lidar area | Sparse-data behavior |
| Structure newer than the lidar, or removed since | Change detection and flagging |
| Dense canopy beside the road | Vegetation separation |

## 10. Milestones

Complete these in order. Each ends with a passing test run and a unit report.

1. **Step 1: one sign bridge, identified and built.** A single truss or monotube sign bridge over a freeway on QL1 lidar: stages 1 to 7 and 9 to 11, analytic profile, level 0 only, flat-color materials. Vehicles rejected (AC-H9). All hard gates except AC-H8 pass. AC-A1 to AC-A3 met on that site.
2. **Step 2: waterfall detail.** Stage 8 on the same site: residual points under the sign bridge rendered as children, plus every unknown overhead and roadside object in the unit. The diminishing hang and the floor (FR-SG-8 to FR-SG-10). All hard gates including AC-H8; AC-A10 and AC-A11 met.
3. **The overhead catalogue.** Cantilever, butterfly, structure-mounted, toll gantry with equipment, DMS. Both export profiles, the LOD chain, instancing, UVs.
4. **Billboards and large ground signs.** Off-road evidence band, multi-face billboards, ground-mounted guide signs.
5. **A 100 km corridor, unattended.** Work planning, parallel units, rule library confirmed against standards where possible, RF material classes, confidence roll-up, review queue, full metric report. All accuracy targets on the pooled set.
6. **One state network.** Throughput, cost per kilometer, incremental update.

## 11. Open questions for the maintainer

1. Approve or change the section 9 thresholds.
2. Scope: should street lighting and high-mast lighting poles become a family? They are tall steel near roads and appear in the same evidence band.
3. Should Roader record a decision that sign gantries (its optional L5 part) belong to Signer?
4. Which state DOT sign-structure inventories, if any, are known to be published and usable under commercial-friendly terms?

## 12. Assumed defaults

These decisions were made so work can proceed. Record any change in `DECISIONS.md`.

- The analytic export profile is built first; real-time follows in milestone 2.
- v1 is lidar-and-vector only. Inventories, Roader input and imagery sit behind switches; imagery is off by default.
- Structures more than 150 m beyond the road edge are out of scope.
- Export targets are glTF, USD and CityJSON in Roader's export contract. OpenDRIVE `signal` and `object` records may be added later on Roader's roads.
- Frames, units, determinism, canonical JSON and provenance conventions follow the same choices Roader made, re-implemented here.
