"""Stage 11: solid checks, gates and metrics (lane validate).

Contract:

    check_solid(mesh: Mesh) -> list[str]
        FR-SV-1 to FR-SV-6 violations of one closed mesh (empty when valid).
    run_gates(model, meshes, points, evidence, references=None, *, waterfall: bool = True,
              val3dity: str | bool | None = None, rerun_hashes: list[str] | None = None) -> GateReport
    load_references(site_dir, frame=None) -> SiteReferences | None
"""

from __future__ import annotations

from signer.validate.gates import run_gates
from signer.validate.references import SiteReferences, load_references
from signer.validate.report import GateReport, GateResult
from signer.validate.solid import check_solid

__all__ = ["GateReport", "GateResult", "SiteReferences", "check_solid", "load_references", "run_gates"]
