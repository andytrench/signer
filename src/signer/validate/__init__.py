"""Stage 11: solid checks, gates and metrics (lane validate).

Contract:

    check_solid(mesh: Mesh) -> list[str]
        FR-SV-1 to FR-SV-6 violations of one closed mesh (empty when valid).
    run_gates(model, meshes, points, evidence, references=None, *, waterfall: bool = True,
              val3dity: str | None = None, rerun_hashes: tuple[str, str] | None = None) -> GateReport
    load_references(site_dir) -> SiteReferences | None
"""

from __future__ import annotations

from signer.validate.report import GateReport, GateResult


def check_solid(mesh):  # pragma: no cover - replaced by lane validate
    raise NotImplementedError


def run_gates(model, meshes, points, evidence, references=None, *, waterfall=True, val3dity=None,
              rerun_hashes=None):  # pragma: no cover
    raise NotImplementedError


def load_references(site_dir):  # pragma: no cover
    raise NotImplementedError


__all__ = ["GateReport", "GateResult", "check_solid", "load_references", "run_gates"]
