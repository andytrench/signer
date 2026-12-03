"""Stage chain for one unit (spec section 6): inputs, evidence, fit, waterfall, solids, gates, export."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from signer import evidence, export, fit, io, solids, validate
from signer import waterfall as waterfall_stage
from signer.evidence.types import Evidence
from signer.model import model_hash
from signer.model.mesh import Mesh
from signer.model.schema import SignerModel
from signer.rules.book import RuleBook, default_book
from signer.validate.model_checks import aoi_polygon_of
from signer.validate.report import GateReport


@dataclass
class StageOutput:
    model: SignerModel
    meshes: list[Mesh]
    evidence: Evidence
    coverage: dict = field(default_factory=dict)


@dataclass
class BuildResult:
    state: str  # published | held
    path: Path
    gates: GateReport
    model: SignerModel
    meshes: list[Mesh]
    hashes: list[str]


def run_stages(inputs: io.UnitInputs, book: RuleBook, *, waterfall: bool = True) -> StageOutput:
    ev = evidence.run(inputs.points, inputs.roads, book)
    unit = inputs.record
    unit.density_overhead = ev.density_overhead
    structures, hints = fit.run(inputs.points, ev, inputs.roads, inputs.hints, book, unit)
    coverage: dict = {}
    exclusions = ev.exclusions()
    if waterfall:
        aoi = None
        if unit.aoi_lonlat and len(unit.aoi_lonlat) == 4:
            aoi = aoi_polygon_of(unit.aoi_lonlat, inputs.frame)
        owns = waterfall_stage.tile_owner(inputs.frame, unit.tile_lonlat) if unit.tile_lonlat else None
        result = waterfall_stage.run(inputs.points, ev, structures, book, roads=inputs.roads, aoi=aoi, owns=owns)
        structures, coverage = result.structures, result.coverage
        exclusions += result.exclusions
        kept = {st.id for st in structures}
        hints = [h if h.structure_id is None or h.structure_id in kept
                 else dataclasses.replace(h, structure_id=None, reason="out_of_scope") for h in hints]
    model = SignerModel(unit=unit, frame=inputs.frame, context=ev.context, roads=inputs.roads,
                        structures=sorted(structures, key=lambda s: s.id),
                        exclusions=sorted(exclusions, key=lambda e: e.id),
                        hints=sorted(hints, key=lambda h: h.id), flags=sorted(set(ev.flags)))
    meshes = solids.generate(model)
    return StageOutput(model, meshes, ev, coverage)


def output_hash(out: StageOutput) -> str:
    h = hashlib.sha256(model_hash(out.model).encode())
    h.update(export.glb_bytes(out.meshes, out.model.frame))
    return h.hexdigest()


def build_unit(unit_path: Path, out_dir: Path, *, waterfall: bool = True, rerun: bool = True,
               root: Path | None = None) -> BuildResult:
    """Build one unit. With `rerun`, the stages run twice and AC-H5 compares the hashes."""
    book = default_book()
    inputs = io.load_unit(Path(unit_path), root=root)
    out = run_stages(inputs, book, waterfall=waterfall)
    hashes = [output_hash(out)]
    if rerun:
        hashes.append(output_hash(run_stages(io.load_unit(Path(unit_path), root=root), book, waterfall=waterfall)))
    references = validate.load_references(inputs.site_dir)
    gates = validate.run_gates(out.model, out.meshes, inputs.points, out.evidence, references,
                               waterfall=waterfall, rerun_hashes=hashes)
    realtime = solids.generate(out.model, profile="realtime")
    path = export.write_unit(out.model, out.meshes, gates, Path(out_dir), points=inputs.points, realtime=realtime,
                             report_extra={"waterfall": waterfall, "waterfall_coverage": out.coverage,
                                           "hashes": hashes})
    return BuildResult("published" if gates.publishable else "held", path, gates, out.model, out.meshes, hashes)
