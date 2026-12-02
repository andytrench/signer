# Milestones and test sites

The milestones are defined in [SIGNAGE_MODEL_SPEC.md](../SIGNAGE_MODEL_SPEC.md),
section 10. Each ends with a passing test run and a unit report. A milestone does
not start until the previous one passes its gates.

| Milestone | Scope | Status |
|---|---|---|
| 1. One sign bridge, identified and built | Stages 1 to 7 and 9 to 11 on `ma_i90_framingham`; all hard gates except AC-H8; AC-A1 to AC-A3 | Waiting on review: every gate passes except AC-H2 and AC-H9, which need the reviewed reference lists |
| 2. Waterfall detail | Stage 8 on the same site; all hard gates including AC-H8; AC-A10 and AC-A11 | In progress: AC-A10 not met (waterfall top RMS 0.479 m, target 0.15 m); AC-H2 and AC-H9 wait on review |
| 3. The overhead catalogue | Cantilever, butterfly, structure-mounted, toll gantry with equipment, DMS; both profiles, LODs, instancing, UVs | Not started |
| 4. Billboards and large ground signs | Off-road evidence band, multi-face billboards, ground-mounted guide signs | Not started |
| 5. A 100 km corridor, unattended | Work planning, parallel units, rule library, RF classes, review queue, full metric report | Not started |
| 6. One state network | Throughput, cost per km, incremental update | Not started |

The Boston demo area (D-027, `configs/areas/boston_demo.yaml`) is a side
workstream for the PathFacts path demo, not a milestone. Its progress is on the
demo page's Boston tab.

## How a milestone is reported

1. Build the milestone site with the rerun:
   `signer build --unit configs/units/<site>.toml --out data/out/gallery`.
2. Run the full suite (`pytest -q`) and `ruff check .`.
3. Compare the unit report (`report.md`) with the milestone's gates in spec
   section 10. A milestone is done only when every gate it names passes,
   against reviewed references.
4. Update this table: status, date, and the commit it was built from. Add a
   results section like the one below for a finished milestone.
5. Commit as `Milestone <n>: <status>` and push. The demo page
   (`scripts/gallery.py`, Gallery tab) reads this table within a minute.

## Milestone 1 and 2 site

Site `ma_i90_framingham`: the I-90 toll gantry at Framingham MA, lidar
MA_CentralEastern_1_2021. Reproduce with:

```bash
signer build --unit configs/units/ma_i90_framingham.toml --out data/out/gallery
```

Built 2026-12-02 from main `f7dd400`:

| Gate | Result |
|---|---|
| AC-H1 solids | 1031 solids valid (native and val3dity 2.7.0) |
| AC-H2 references | fail: no reviewed reference (draft in `tests/sites/ma_i90_framingham/`, waiting on review) |
| AC-H3 envelope | clear |
| AC-H4 grounding | grounded and connected |
| AC-H5 determinism | 2 runs identical |
| AC-H6 provenance | complete |
| AC-H7 Roader | skipped: no Roader unit used |
| AC-H8 explained | 100.00% of static points, 0 clusters unaccounted |
| AC-H9 vehicles | fail: 1 violation against the unreviewed reference |
| AC-A1 top | RMS 0.073 m (target 0.15 m) |
| AC-A2 supports | plan RMS 0.055 m (target 0.5 m) |
| AC-A3 span | worst error 0.003 m (target 0.5 m) |
| AC-A10 waterfall | fail: top RMS 0.479 m over 30 cells (target 0.15 m) |
| AC-A11 overhead explained | 100.00% (target 98%) |
