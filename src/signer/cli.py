"""`signer` command line."""

from __future__ import annotations

from pathlib import Path

import click


@click.group()
@click.version_option(package_name="signer")
def main() -> None:
    """Roadside signage and overhead structure reconstruction (SIGNAGE_MODEL_SPEC.md)."""


@main.command()
@click.option("--unit", "unit_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", "out_dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--no-waterfall", is_flag=True, help="Step 1 only: skip stage 8 waterfall detail.")
def build(unit_path: Path, out_dir: Path, no_waterfall: bool) -> None:
    """Build one unit config into DIR/published/<site>/ or DIR/held/<site>/."""
    from signer.build import build_unit

    result = build_unit(unit_path, out_dir, waterfall=not no_waterfall)
    click.echo(f"{result.state}: {result.path}")
    for g in result.gates.gates:
        mark = "skip" if g.skipped else ("pass" if g.passed else "FAIL")
        click.echo(f"  {g.id:8s} {'hard' if g.hard else 'target'} {mark}  {g.summary}")


@main.command()
@click.option("--site", "sites", multiple=True, help="Site id from tests/sites.yaml (repeatable).")
@click.option("--force", is_flag=True)
def fetch(sites: tuple[str, ...], force: bool) -> None:
    """Fetch and pin fixtures (runs scripts/fetch_fixtures.py)."""
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts" / "fetch_fixtures.py"
    args = [sys.executable, str(script)] + [a for s in sites for a in ("--site", s)] + (["--force"] if force else [])
    raise SystemExit(subprocess.call(args))


@main.command()
@click.argument("unit_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def validate(unit_dir: Path) -> None:
    """Print the gate table of a written unit."""
    import json

    report = json.loads((unit_dir / "report.json").read_text())
    for g in report.get("gates", []):
        click.echo(f"{g['id']:8s} {'pass' if g['passed'] else 'FAIL'}  {g.get('summary', '')}")


if __name__ == "__main__":
    main()
