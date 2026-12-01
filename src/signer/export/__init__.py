"""Stage 11: exports and publication (lane export).

Contract:

    write_unit(model, meshes, gates: GateReport, out_dir, *, lods=None, points=None,
               report_extra=None) -> Path
        Writes published/<site>/ or held/<site>/ (and removes the other copy):
        meshes.glb, meshes_provenance.glb, model.json, model.city.json,
        report.json, report.md, figures/, and HELD.json when held.
    glb_bytes(meshes, frame, *, provenance=False, lods=None) -> bytes
"""

from __future__ import annotations


def write_unit(model, meshes, gates, out_dir, *, lods=None, points=None, report_extra=None):  # pragma: no cover
    raise NotImplementedError


def glb_bytes(meshes, frame, *, provenance=False, lods=None):  # pragma: no cover
    raise NotImplementedError
