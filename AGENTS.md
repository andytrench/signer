# Working on Signer

Signer is a **standalone** R&D project: reconstruct roadside signage and
overhead structures (sign bridges, gantries, billboards, poles, and every
unknown static object over or beside a road) from airborne LiDAR, as closed
solids for RF and microwave obstruction modelling.

## Self-contained

- Do not import, symlink, or vendor code from outside this repository.
- If an idea was learned elsewhere (Roader, PathFacts), re-implement it here
  under Signer's license and document the approach in `docs/`.
- Never commit secrets, credentials, or absolute local paths.

## Goal

Build the Roadside Signage and Overhead Structure Model specified in
[SIGNAGE_MODEL_SPEC.md](SIGNAGE_MODEL_SPEC.md). The spec is the authority.
Work through its milestones in order, write the section 9 tests before the
code, cite requirement IDs (for example FR-SG-8) in tests, commits and
comments, and record open choices in [DECISIONS.md](DECISIONS.md).

## Stack policy

Commercial-use-friendly open libraries (MIT, BSD, Apache-2.0). Record every
dependency and its license in `docs/THIRD_PARTY.md` before adding it.

## Layout

- `src/signer/` — library and CLI, one sub-package per spec area (`io`,
  `evidence`, `conflate`, `classify`, `fit`, `complete`, `waterfall`, `rules`,
  `model`, `solids`, `assets`, `validate`, `export`); `build` chains them
- `configs/units/` — one unit config per site
- `data/` — local inputs and outputs (not committed)
- `docs/` — model, exports, rules, licenses, pilot status
- `tests/` — unit tests; `tests/sites.yaml` and `tests/sites/<site>/` hold
  real-site references

## Lanes

Parallel work uses one git worktree and branch per lane
(`../signer-lanes/<lane>`, branch `lane/<lane>`). The integrator owns `main`
and the shared files: `pyproject.toml`, `DECISIONS.md`, `docs/THIRD_PARTY.md`,
`src/signer/cli.py`, `tests/sites.yaml`. Lanes request changes to those in
their report.

## Git

Branch from `main`.
