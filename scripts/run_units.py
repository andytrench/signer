#!/usr/bin/env python
"""Build many units in parallel within the machine's memory (D-027 area builds).

Starts `signer build` for each unit config while there is room: a unit starts only
when available memory, less `--reserve-gb`, covers its expected peak. The expected
peak is the unit's own peak from earlier runs (`--history`), else the largest peak
seen so far, else `--estimate-gb`, times `--margin`. Peaks are sampled from each
job's whole process tree and written back to the history as jobs finish.

When available memory drops below half the reserve, the newest running job is
paused (SIGSTOP) and resumed (SIGCONT) once there is room for it again; the
oldest job always keeps running. Each log ends with a `real <seconds>` line, as
`/usr/bin/time -p` writes, so `scripts/area_progress.py` reads build times.

    python scripts/run_units.py configs/units/boston_demo_*.toml --out data/out/boston_demo
    python scripts/run_units.py --area boston_demo --out data/out/boston_demo --skip-built
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GB = 1024 ** 3


def available_bytes() -> int:
    """Memory the OS can hand out now without swapping: free, inactive, speculative and purgeable pages."""
    if platform.system() == "Darwin":
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
        return parse_vm_stat(out)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no way to read available memory on this system")


def parse_vm_stat(text: str) -> int:
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    pages = {k.strip(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^(Pages [^:]+):\s+(\d+\.?)$", text, re.MULTILINE)}
    return page * sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))


def tree_rss(pid: int, table: list[tuple[int, int, int]]) -> int:
    """Resident bytes of `pid` and all its descendants, from (pid, ppid, rss_kb) rows."""
    kids: dict[int, list[int]] = {}
    rss = {}
    for p, pp, r in table:
        kids.setdefault(pp, []).append(p)
        rss[p] = r
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        total += rss.get(p, 0) * 1024
        todo += kids.get(p, [])
    return total


def process_table() -> list[tuple[int, int, int]]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, check=True).stdout
    return [tuple(int(v) for v in line.split()) for line in out.splitlines() if line.strip()]


def expected_peak(unit: str, history: dict, default: int, margin: float) -> int:
    seen = history.get(unit) or (max(history.values()) if history else default)
    return int(seen * margin)


@dataclass
class Job:
    unit: str
    proc: subprocess.Popen
    log: object
    started: float
    peak: int = 0
    paused: bool = False


def admit(avail: int, reserve: int, need: int, growth: int, running: int, max_jobs: int) -> bool:
    """Start one more job? `growth` is what running jobs are still expected to take on top of
    what they hold now. Always start the first, so a unit larger than the budget still runs alone."""
    if running >= max_jobs:
        return False
    return running == 0 or avail - reserve - growth >= need


def _save(path: Path, history: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(history.items())), indent=1))
    tmp.replace(path)


def units_of(args) -> list[Path]:
    paths = [Path(p) for p in args.units]
    if args.area:
        paths += sorted((ROOT / "configs" / "units").glob(f"{args.area}_*.toml"))
    if args.skip_built:
        paths = [p for p in paths if not any((args.out / s / p.stem / "report.json").exists()
                                             for s in ("published", "held"))]
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("units", nargs="*", help="unit configs (configs/units/*.toml)")
    ap.add_argument("--area", help="also every configs/units/<area>_*.toml")
    ap.add_argument("--out", type=Path, required=True, help="signer build --out")
    ap.add_argument("--logs", type=Path, default=ROOT / "data" / "logs" / "build")
    ap.add_argument("--history", type=Path, default=ROOT / "data" / "logs" / "peak_rss.json")
    ap.add_argument("--skip-built", action="store_true", help="skip units that already have a report")
    ap.add_argument("--max-jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--reserve-gb", type=float, default=16.0, help="memory left for everything else")
    ap.add_argument("--estimate-gb", type=float, default=8.0, help="peak assumed before any unit has run")
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--poll", type=float, default=3.0)
    args = ap.parse_args(argv)

    queue = units_of(args)
    history = json.loads(args.history.read_text()) if args.history.exists() else {}
    reserve, default = int(args.reserve_gb * GB), int(args.estimate_gb * GB)
    args.logs.mkdir(parents=True, exist_ok=True)
    signer = Path(sys.executable).with_name("signer")
    running: list[Job] = []
    failed = []
    print(f"{len(queue)} units, up to {args.max_jobs} at once, {args.reserve_gb:.0f} GB reserved", flush=True)

    while queue or running:
        table = process_table()
        for j in running:
            j.peak = max(j.peak, tree_rss(j.proc.pid, table))
        for j in [j for j in running if j.proc.poll() is not None]:
            running.remove(j)
            secs = time.time() - j.started
            j.log.write(f"real {secs:.2f}\npeak_rss_gb {j.peak / GB:.2f}\n")
            j.log.close()
            if j.peak:
                history[j.unit] = j.peak
                _save(args.history, history)
            state = "done" if j.proc.returncode == 0 else f"failed ({j.proc.returncode})"
            if j.proc.returncode:
                failed.append(j.unit)
            print(f"{state} {j.unit} {secs / 60:.1f} min, peak {j.peak / GB:.1f} GB; {len(queue)} queued", flush=True)

        avail = available_bytes()
        live = [j for j in running if not j.paused]
        if avail < reserve / 2 and len(live) > 1:
            j = max(live, key=lambda j: j.started)
            os.kill(j.proc.pid, signal.SIGSTOP)
            j.paused = True
            print(f"paused {j.unit}: {avail / GB:.1f} GB available", flush=True)
        else:
            for j in sorted((j for j in running if j.paused), key=lambda j: j.started):
                if avail - reserve >= expected_peak(j.unit, history, default, args.margin) - j.peak:
                    os.kill(j.proc.pid, signal.SIGCONT)
                    j.paused = False
                    print(f"resumed {j.unit}: {avail / GB:.1f} GB available", flush=True)
                    break
            else:
                if queue and not any(j.paused for j in running):
                    unit = queue[0].stem
                    need = expected_peak(unit, history, default, args.margin)
                    growth = sum(max(0, expected_peak(j.unit, history, default, args.margin) - j.peak) for j in running)
                    if admit(avail, reserve, need, growth, len(running), args.max_jobs):
                        path = queue.pop(0)
                        log = open(args.logs / f"{unit}.log", "w")  # noqa: SIM115 - closed when the job ends
                        proc = subprocess.Popen([str(signer), "build", "--unit", str(path), "--out", str(args.out)],
                                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                        running.append(Job(unit, proc, log, time.time()))
                        print(f"started {unit}: expects {need / GB:.1f} GB, {avail / GB:.1f} GB available, "
                              f"{len(running)} running", flush=True)
        time.sleep(args.poll)

    print(f"finished; {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
