# Third-party code and data

Update this file before adding a dependency.

## Python libraries

| Package | License | Role |
|---|---|---|
| numpy | BSD-3 | Arrays |
| scipy | BSD-3 | KD-trees, robust fitting, connected components |
| shapely | BSD-3 (links GEOS, LGPL-2.1, dynamically) | 2D geometry |
| pyproj | MIT (bundles PROJ, MIT) | Unit working frame |
| laspy (+ lazrs) | BSD-2 (lazrs MIT/Apache-2.0) | LAS/LAZ read |
| networkx | BSD-3 | Cluster and cell connectivity |
| click | BSD-3 | CLI |
| PyYAML | MIT | `tests/sites.yaml`, site references |
| requests | Apache-2.0 | Overpass and EPT metadata in scripts |
| matplotlib | Matplotlib License (PSF-based, BSD-compatible) | Report figures |
| pytest | MIT | Tests |
| ruff | MIT | Lint |
| three.js | MIT | Dev viewer `tools/viewer/index.html`, loaded from a CDN at view time (not vendored) |

## External tools (separate processes, never imported or distributed)

| Tool | License | Role |
|---|---|---|
| PDAL CLI | BSD-3 | EPT crop in `scripts/fetch_fixtures.py` |
| val3dity 2.x (TU Delft 3D geoinformation) | GPL-3.0 | AC-H1 independent ISO 19107 solid check (D-004). External command only, never imported or vendored. Built outside the repo by `scripts/install_val3dity.sh` into `$HOME/.local/share/val3dity`; located via `VAL3DITY`, `PATH` or that directory. |
| gltf-validator (Khronos) | Apache-2.0 | Checks `meshes_realtime.glb` during development. External Node tool, never imported or vendored. |
| meshoptimizer (npm, zeux) | MIT | Optional `meshes_realtime_web.glb`: lossless `EXT_meshopt_compression` of the real-time GLB by `tools/meshopt/encode.mjs` (D-034). External Node step, installed into `tools/meshopt/node_modules` by `npm ci --prefix tools/meshopt`, never vendored; skipped when Node or the package is missing. |

## Data

| Source | Terms | Role |
|---|---|---|
| OpenStreetMap | ODbL; attribute "© OpenStreetMap contributors" | Road centrelines and structure hints (pinned extracts in `data/fixtures/`) |
| USGS 3DEP LiDAR | Public domain; credit "USGS 3D Elevation Program" | Point evidence |
