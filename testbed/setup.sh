#!/usr/bin/env bash
# Checks for real cgroup v2 PSI support and (if present) brings up a Kind cluster.
# Falls back to the synthetic pipeline with an explicit message if PSI isn't
# available — never silently fakes numbers (CLAUDE.md Section 7).
set -euo pipefail

echo "[testbed] checking for cgroup v2 PSI support..."

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "[testbed] not running on Linux ($(uname -s)) — real PSI collection is unavailable here."
  echo "[testbed] fallback: use collector/synthetic_psi_generator.py (see README.md)."
  exit 0
fi

if [[ -f /sys/fs/cgroup/cpu.pressure && -f /sys/fs/cgroup/memory.pressure ]]; then
  echo "[testbed] cgroup v2 PSI is available."
else
  echo "[testbed] Linux detected, but cgroup v2 PSI files are missing (kernel < 4.20, or"
  echo "[testbed] cgroup v1, or PSI not compiled in)."
  echo "[testbed] fallback: use collector/synthetic_psi_generator.py (see README.md)."
  exit 0
fi

if ! command -v kind >/dev/null 2>&1; then
  echo "[testbed] PSI is available but 'kind' is not installed — install kind + kubectl"
  echo "[testbed] to bring up the real testbed cluster (testbed/kind-config.yaml)."
  exit 1
fi

echo "[testbed] creating Kind cluster..."
kind create cluster --config "$(dirname "$0")/kind-config.yaml"
echo "[testbed] done. Next: workloads/ to deploy CPU/memory/mixed-service workloads."
