# Signer

Signer implements the Roadside Signage and Overhead Structure Model (RSM):
public airborne lidar (USGS 3DEP) plus OpenStreetMap hints in, a parametric
model of everything static that stands over and beside a road out, and closed
solid meshes generated deterministically from that model, for RF propagation
and microwave obstruction analysis.

Two steps:

1. **Identification and standard objects.** Find sign bridges, gantries and
   other known families and build each from its parametric template.
2. **Waterfall detail.** Render every static return the templates did not
   explain, including unknown objects, as cells hanging from their measured
   tops, with a hang that diminishes toward the road's clearance floor so the
   road stays passable.

The build specification is [SIGNAGE_MODEL_SPEC.md](SIGNAGE_MODEL_SPEC.md).
Open choices are logged in [DECISIONS.md](DECISIONS.md). Contributor and agent
conventions are in [AGENTS.md](AGENTS.md).

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
signer --help
pytest
```

## Setup

Signer ships no credentials or data.

- **Python and PDAL.** Python 3.11 or later. The PDAL CLI is used by
  `scripts/fetch_fixtures.py` to crop 3DEP EPT data.
- **Unit config.** One file per site in `configs/units/` (AOI, inputs, pins).
- **Fixtures.** `python scripts/fetch_fixtures.py --site <id>` fetches and pins
  the lidar and OSM extract for a site in `tests/sites.yaml` into
  `data/fixtures/<id>/`.
- **Build a unit.** `signer build --unit configs/units/<site>.toml --out DIR`
  writes `DIR/published/<site>/` (or `DIR/held/<site>/` if a hard gate fails).
  `tools/viewer/index.html` shows the meshes.
- **val3dity (validation only).** Run `scripts/install_val3dity.sh`, then set
  `VAL3DITY` to the binary or put it on `PATH`. Without it the val3dity half of
  AC-H1 is reported as not run and the unit is held.

## Layout

| Package | Spec area |
|---|---|
| `signer.io` | Points, vectors, unit configs, optional Roader unit reader (stages 1, 2) |
| `signer.evidence` | Reference surface, vehicle rejection, clustering, object evidence (stages 2, 3) |
| `signer.conflate` | Clusters matched to hints (stage 4) |
| `signer.classify` | Family assignment (stage 5) |
| `signer.fit` | Template fitting (stage 6) |
| `signer.complete` | Rule fill (stage 7) |
| `signer.waterfall` | Waterfall detail (stage 8) |
| `signer.rules` | Design-convention rule library (section 8) |
| `signer.model` | Section 5 schema, serialization, provenance, mesh contract, synthetic scene |
| `signer.solids` | Members, node blocks, panels, footings, waterfall solids (stage 9) |
| `signer.assets` | Materials and RF classes (stage 10) |
| `signer.validate` | Solid checks, gates, accuracy metrics (stage 11) |
| `signer.export` | glTF, CityJSON, native model, report, publish (stage 11) |
| `signer.build` | `signer build`: one unit config to a published unit |

## License

Apache-2.0 for Signer code (see [LICENSE](LICENSE)). Third-party and data terms
are in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
