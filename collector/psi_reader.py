"""Real cgroup v2 PSI reader — direct /sys/fs/cgroup reads.

Requires an actual Linux host with cgroup v2 unified hierarchy and PSI enabled
(kernel >= 4.20, `some`/`full` lines present in cpu.pressure and memory.pressure).
This module is NOT exercised by the synthetic pipeline; it's the drop-in
replacement for `collector/synthetic_psi_generator.py` once a real testbed is
available (see testbed/setup.sh, which checks for PSI support).

Usage: run standalone to sample one container's PSI once, or import
`read_container_psi()` from the collection loop.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

_PSI_LINE_RE = re.compile(
    r"^(some|full)\s+avg10=([\d.]+)\s+avg60=([\d.]+)\s+avg300=([\d.]+)\s+total=(\d+)"
)


def _parse_pressure_file(path: Path) -> dict:
    """Parse a cgroup v2 `*.pressure` file into {"some": {...}, "full": {...}}."""
    text = path.read_text()
    parsed: dict = {}
    for line in text.splitlines():
        m = _PSI_LINE_RE.match(line.strip())
        if not m:
            continue
        kind, avg10, avg60, avg300, total = m.groups()
        parsed[kind] = {
            "avg10": float(avg10),
            "avg60": float(avg60),
            "avg300": float(avg300),
            "total": int(total),
        }
    return parsed


def read_container_psi(cgroup_path: str) -> dict:
    """Read cpu.pressure and memory.pressure for one container's cgroup.

    `cgroup_path` is the container's cgroup directory, e.g.
    `/sys/fs/cgroup/system.slice/docker-<id>.scope` or the path cAdvisor/
    the container runtime exposes for it.
    """
    base = Path(cgroup_path)
    cpu = _parse_pressure_file(base / "cpu.pressure")
    mem = _parse_pressure_file(base / "memory.pressure")
    return {
        "cpu_some_avg10": cpu.get("some", {}).get("avg10", 0.0),
        "cpu_some_avg60": cpu.get("some", {}).get("avg60", 0.0),
        "cpu_full_avg10": cpu.get("full", {}).get("avg10", 0.0),
        "mem_some_avg10": mem.get("some", {}).get("avg10", 0.0),
        "mem_some_avg60": mem.get("some", {}).get("avg60", 0.0),
        "mem_full_avg10": mem.get("full", {}).get("avg10", 0.0),
    }


def is_psi_available(cgroup_path: str = "/sys/fs/cgroup") -> bool:
    """Check whether this host exposes cgroup v2 PSI at all (root-level check)."""
    root = Path(cgroup_path)
    return (root / "cpu.pressure").exists() and (root / "memory.pressure").exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample real cgroup v2 PSI once.")
    parser.add_argument("cgroup_path", help="Path to the container's cgroup directory")
    args = parser.parse_args()

    if not is_psi_available("/sys/fs/cgroup"):
        raise SystemExit(
            "cgroup v2 PSI not available on this host. This reader requires a real "
            "Linux host with PSI enabled — use collector/synthetic_psi_generator.py "
            "instead if you're on a non-Linux dev machine."
        )
    print(read_container_psi(args.cgroup_path))
