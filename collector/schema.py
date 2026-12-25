"""Shared record schema for collected PSI + latency data.

Used by both the synthetic generator and the real cgroup collector so
downstream stages (labeling, features) never need to know which one produced
a given raw dataset — the column contract is identical either way.
"""

from __future__ import annotations

RAW_COLUMNS = [
    "run_id",       # dataset/run identifier, for versioning
    "host_id",      # which simulated/real host
    "container_id", # which container on that host
    "workload_type",  # "cpu_bound" | "memory_bound" | "mixed_service"
    "t",            # seconds since run start (int)
    "cpu_some_avg10",   # cgroup v2 cpu.pressure "some" avg10 (%)
    "cpu_some_avg60",
    "cpu_full_avg10",   # "full" line — nonzero only for memory/io normally, kept for parity
    "mem_some_avg10",   # cgroup v2 memory.pressure "some" avg10 (%)
    "mem_some_avg60",
    "mem_full_avg10",
    "cpu_util_pct",     # raw utilization, used for the "not just overload" cross-check
    "mem_util_pct",
    "latency_ms",       # application-level latency for whatever service runs in the container
    "is_synthetic",      # bool: True for synthetic fallback data, False for real cgroup reads
]

# cgroup v2 pressure files always report `avg10`, `avg60`, `avg300`, `total` for both
# the `some` and `full` lines. We keep avg10 (fast-reacting) and avg60 (smoothed) since
# those are what feed the sliding-window features; avg300/total aren't used at this window
# size (10-30s) but nothing stops adding them later without breaking this schema.

DTYPES = {
    "run_id": "string",
    "host_id": "string",
    "container_id": "string",
    "workload_type": "string",
    "t": "int64",
    "cpu_some_avg10": "float64",
    "cpu_some_avg60": "float64",
    "cpu_full_avg10": "float64",
    "mem_some_avg10": "float64",
    "mem_some_avg60": "float64",
    "mem_full_avg10": "float64",
    "cpu_util_pct": "float64",
    "mem_util_pct": "float64",
    "latency_ms": "float64",
    "is_synthetic": "bool",
}
