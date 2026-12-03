"""meshes_realtime_web.glb: the real-time GLB with lossless EXT_meshopt_compression (D-034).

Optional. The encoder is `tools/meshopt/encode.mjs`, run with Node and the
MIT `meshoptimizer` npm package (`npm ci --prefix tools/meshopt`). When Node or
the package is missing the web copy is skipped; when present, a failing
encode raises. `SIGNER_MESHOPT` names another encode.mjs, or `0` to disable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

WEB_NAME = "meshes_realtime_web.glb"
_DEFAULT = Path(__file__).resolve().parents[3] / "tools" / "meshopt" / "encode.mjs"


def encoder() -> tuple[str, Path] | None:
    """(node executable, encode.mjs) when the optional encoder is installed, else None."""
    env = os.environ.get("SIGNER_MESHOPT")
    if env == "0":
        return None
    script = Path(env) if env else _DEFAULT
    node = shutil.which("node")
    if node is None or not script.is_file() or not (script.parent / "node_modules" / "meshoptimizer").is_dir():
        return None
    return node, script


def write_web_glb(src: Path, dst: Path) -> bool:
    """Write the compressed copy of `src` to `dst`; False when the encoder is not installed."""
    tool = encoder()
    if tool is None:
        return False
    node, script = tool
    run = subprocess.run([node, str(script), str(src), str(dst)], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise RuntimeError(f"meshopt encode failed for {src.name}: {run.stderr.strip()}")
    return True
