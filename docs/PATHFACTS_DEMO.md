# PathFacts path demo

The Boston path demo (`/admin/lidar/paths`) draws Signer units on the layer
**Road signs and overhead objects (Signer)**. That layer starts on. Every unit
with a mesh is drawn as it builds, held or not; the path panel counts them by
status.

## What you write

Keep the usual export: a round directory with `published/<unit>/` and
`held/<unit>/`, each with `meshes.glb` and, when held, `HELD.json`. A unit that
also has `meshes_realtime_web.glb` (or `meshes_realtime.glb`) is drawn from
that file; `meshes.glb` still supplies the frame and the extent. The frame
matches Roader's: transverse Mercator at the anchor, NAVD88 heights, Y-up
glTF.

Do not import PathFacts. Do not copy files into a PathFacts tree. Do not
weaken a gate so a unit counts as published.

What is drawn:

- `published` is drawn in the model's own colours.
- `held` whose only failed gates are AC-H2 and AC-H9 (reference lists not
  yet reviewed) is drawn amber, status "unreviewed".
- any other held unit is drawn amber too, status "held".
- an empty mesh, with a frame but no positions, is skipped.

A unit is included when its mesh extent touches a path corridor (about
±120 m). The same unit id in a later round replaces an earlier one.

## How the demo stays current

Leave this running while units are built:

    sh cache/demo/pathfacts.sh

That file is gitignored and is already on this machine. It runs PathFacts'
`scripts/demo/build_path_packs.py signer` as a separate process, against the
pack directory the viewer was started with (`LIDAR_DEMO_PACKS`). Each time a
`meshes.glb`, `meshes_realtime.glb` or `meshes_realtime_web.glb` changes, only
the sign layer of the existing packs is refreshed.
The open demo reads the new manifest within about a minute. A reload is not
required.
