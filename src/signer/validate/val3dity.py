"""val3dity as an independent solid oracle for AC-H1 (D-004).

val3dity is GPL-3.0: it runs only as an external command, never imported or
vendored. `scripts/install_val3dity.sh` builds it. The binary is found from
$VAL3DITY, then PATH, then $HOME/.local/share/val3dity/bin/val3dity.

All meshes go into one OBJ, one `o m<k>` object per mesh (val3dity validates
each OBJ object as an ISO 19107 Solid), and `val3dity --report <json> <obj>`
writes a per-object JSON report.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HOME = Path.home() / ".local" / "share" / "val3dity" / "bin" / "val3dity"
TIMEOUT_S = 1800


@dataclass
class Val3dityResult:
    ran: bool
    version: str = ""
    binary: str = ""
    valid: dict[str, bool] = field(default_factory=dict)  # mesh id -> valid
    errors: dict[str, list[int]] = field(default_factory=dict)  # mesh id -> val3dity error codes
    dataset_errors: list[int] = field(default_factory=list)
    message: str = ""

    @property
    def passed(self) -> bool:
        return self.ran and bool(self.valid) and all(self.valid.values()) and not self.dataset_errors

    def invalid(self) -> list[str]:
        return sorted(k for k, ok in self.valid.items() if not ok)


def find_binary(path: str | os.PathLike | None = None) -> str | None:
    """The val3dity executable: an explicit path, $VAL3DITY, PATH, then the default install."""
    candidates = [path] if path else [os.environ.get("VAL3DITY"), shutil.which("val3dity"), str(DEFAULT_HOME)]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def available(path: str | os.PathLike | None = None) -> bool:
    return find_binary(path) is not None


def version(path: str | os.PathLike | None = None) -> str:
    exe = find_binary(path)
    if exe is None:
        return ""
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60, check=False)
    text = (out.stdout + out.stderr).strip()
    return text.rsplit("version:", 1)[-1].strip() if "version:" in text else text


def write_obj(meshes, path: Path) -> list[str]:
    """One OBJ with an `o m<k>` per mesh; returns the object names in mesh order."""
    names = []
    base = 1
    with open(path, "w", encoding="utf-8") as fh:
        for k, m in enumerate(meshes):
            name = f"m{k}"
            names.append(name)
            fh.write(f"o {name}\n")
            fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in m.vertices)
            fh.writelines(f"f {a + base} {b + base} {c + base}\n" for a, b, c in m.faces)
            base += len(m.vertices)
    return names


def run(meshes, binary: str | os.PathLike | None = None) -> Val3dityResult:
    """Validate every mesh as a Solid; not run when no binary is found."""
    exe = find_binary(binary)
    if exe is None:
        return Val3dityResult(False, message="val3dity not found")
    meshes = list(meshes)
    if not meshes:
        return Val3dityResult(False, binary=exe, message="no meshes")
    with tempfile.TemporaryDirectory(prefix="signer_val3dity_") as tmp:
        obj = Path(tmp) / "meshes.obj"
        rep = Path(tmp) / "report.json"
        names = write_obj(meshes, obj)
        try:
            proc = subprocess.run([exe, "--report", str(rep), str(obj)], capture_output=True, text=True,
                                  timeout=TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return Val3dityResult(False, binary=exe, message=f"val3dity failed: {exc}")
        if not rep.is_file():
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
            return Val3dityResult(False, binary=exe, message=f"val3dity wrote no report (exit {proc.returncode}): "
                                                             f"{tail[0]}")
        report = json.loads(rep.read_text(encoding="utf-8"))
    return parse_report(report, dict(zip(names, (m.id for m in meshes))), exe)


def parse_report(report: dict, names: dict[str, str], binary: str = "") -> Val3dityResult:
    """Per-mesh validity from a val3dity JSON report; names maps OBJ object name -> mesh id.
    An object missing from the report counts as invalid."""
    valid: dict[str, bool] = {mid: False for mid in names.values()}
    errors: dict[str, list[int]] = {}
    for feat in report.get("features", []):
        mid = names.get(str(feat.get("id")))
        if mid is None:
            continue
        codes = sorted({int(e["code"]) for e in feat.get("errors", []) if "code" in e})
        valid[mid] = bool(feat.get("validity")) and not codes
        if codes:
            errors[mid] = codes
    ds = sorted({int(e["code"]) for e in report.get("dataset_errors", []) if isinstance(e, dict) and "code" in e})
    return Val3dityResult(True, str(report.get("val3dity_version", "")), binary, valid, errors, ds)
