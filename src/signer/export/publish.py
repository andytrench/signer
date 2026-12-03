"""Write one unit folder: published/<site>/ or held/<site>/ (FR-EX-1, FR-EX-3, AC-H5).

The folder is built in a temporary directory beside its destination and moved
into place with a rename, so a reader never sees a half-written unit. The copy
in the other state (held vs published) is removed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from signer.export.cityjson import cityjson_bytes
from signer.export.glb import glb_bytes
from signer.export.realtime import realtime_glb_bytes
from signer.export.report import build_report, report_json_bytes, report_markdown, write_figures
from signer.export.web import WEB_NAME, write_web_glb
from signer.model.mesh import Mesh
from signer.model.points import PointSet
from signer.model.schema import SignerModel
from signer.model.serialize import dumps, to_plain
from signer.validate.report import GateReport

PUBLISHED = "published"
HELD = "held"
CITYJSON_NAME = "model.city.json"  # spec section 7 export contract


def _json(obj) -> bytes:
    return (json.dumps(to_plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _held_record(model: SignerModel, gates: GateReport) -> dict:
    return {
        "site_id": model.unit.site_id,
        "publishable": False,
        "failed_gates": [{"id": g.id, "summary": g.summary, "violations": list(g.violations)}
                         for g in gates.failed_hard()],
    }


def manifest(unit_dir: Path) -> dict:
    files = {}
    for p in sorted(unit_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[p.relative_to(unit_dir).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"files": dict(sorted(files.items()))}


def write_unit(model: SignerModel, meshes: Iterable[Mesh], gates: GateReport, out_dir, *,
               lods: Mapping[int, Iterable[Mesh]] | None = None, points: PointSet | None = None,
               report_extra: dict | None = None, realtime: Iterable[Mesh] | None = None) -> Path:
    """Write the unit's export folder and return it. `realtime` is the real-time profile's level 0
    meshes (D-031), written with its coarser levels, instances and collision boxes as
    meshes_realtime.glb for game engines and viewers (signer.export.realtime), plus
    meshes_realtime_web.glb when the optional meshopt encoder is installed (signer.export.web)."""
    meshes = sorted(meshes, key=lambda m: m.id)
    lods = {int(k): sorted(v, key=lambda m: m.id) for k, v in lods.items()} if lods else None
    site = model.unit.site_id
    if not site or "/" in site or "\\" in site or site in (".", ".."):
        raise ValueError(f"bad site id {site!r}")
    out_dir = Path(out_dir)
    state, other = (PUBLISHED, HELD) if gates.publishable else (HELD, PUBLISHED)
    parent = out_dir / state
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / site

    tmp = Path(tempfile.mkdtemp(prefix=f".{site}.", dir=parent))
    try:
        tmp.chmod(0o755)
        (tmp / "meshes.glb").write_bytes(glb_bytes(meshes, model.frame, lods=lods))
        (tmp / "meshes_provenance.glb").write_bytes(glb_bytes(meshes, model.frame, provenance=True, lods=lods))
        if realtime is not None:
            (tmp / "meshes_realtime.glb").write_bytes(realtime_glb_bytes(model, sorted(realtime, key=lambda m: m.id)))
            write_web_glb(tmp / "meshes_realtime.glb", tmp / WEB_NAME)
        (tmp / "model.json").write_bytes(dumps(model))
        (tmp / CITYJSON_NAME).write_bytes(cityjson_bytes(model, meshes))
        figures = write_figures(model, meshes, tmp / "figures", points)
        report = build_report(model, meshes, gates, report_extra=report_extra)
        (tmp / "report.json").write_bytes(report_json_bytes(report))
        (tmp / "report.md").write_text(report_markdown(report, figures), encoding="utf-8")
        if state == HELD:
            (tmp / "HELD.json").write_bytes(_json(_held_record(model, gates)))
        (tmp / "manifest.json").write_bytes(_json(manifest(tmp)))

        old = None
        if dest.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{site}.old.", dir=parent))
            dest.rename(old / site)
        tmp.rename(dest)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    stale = out_dir / other / site
    if stale.exists():
        shutil.rmtree(stale)
    return dest
