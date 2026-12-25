"""External public-trace adapter — Alibaba Cluster Trace 2018 (container_usage.csv).

CLAUDE.md Section 4: "External validation: Google Cluster Data (2019) and/or
Alibaba Cluster Trace (2018/2020), resampled to approximate PSI-like pressure
signals since these traces don't natively contain PSI. Be explicit... this is
an approximation, not native PSI." This module is that explicit approximation,
documented plainly rather than left implicit:

  - Native PSI does not exist in this trace. `cpu_some_avg10`/`mem_some_avg10`
    are a DERIVED pseudo-PSI: a knee function of raw utilization (0 below the
    knee, ramping toward 100 as utilization approaches saturation), matching
    real PSI's known nonlinear relationship to load. This is NOT a measured
    stall fraction — see `_pseudo_psi()`.
  - There is no service-level latency/throughput column in this trace (it's
    an infrastructure-level usage trace, not an application trace). `cpi`
    (cycles-per-instruction — higher means more stalling per unit of useful
    work) is used as the `latency_ms` column instead, as a compute-level
    stall proxy. It is NOT literal milliseconds; the labeling logic only
    needs a monotonic "badness" signal to compare against its own rolling
    baseline, so this substitution is functionally sufficient but should
    never be reported as measured request latency.
  - Real sampling is irregular (median gap ~440s here, up to hours). Each
    container is resampled onto a REGULAR grid via nearest-preceding-value
    lookup with a tolerance (`max_gap_s`) — points with no real sample within
    tolerance are dropped rather than interpolated, so nothing is fabricated
    across long silent gaps.

Data provenance: only a 40MB byte-range prefix of the real
`container_usage.tar.gz` (declared uncompressed size ~176GB for this one file)
was fetched — not the full public trace, which is far too large to download
in this environment. See `data/external/README.md` for the exact fetch
command. This yields ~1.4M real rows spanning ~232 machines with 2+
co-located containers over ~8 days — enough to run the pipeline end-to-end
and sanity-check generalizability, NOT a claim of full-trace validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from collector.schema import RAW_COLUMNS, DTYPES

ALIBABA_COLUMNS = [
    "container_id", "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
    "cpi", "mem_gps", "mpki", "net_in", "net_out", "disk_io_percent",
]


def _pseudo_psi(util_pct: np.ndarray, knee_value: float) -> np.ndarray:
    """0 below the knee, ramping linearly to 100 as utilization -> 100.
    Approximates PSI's real nonlinear onset near saturation; NOT measured stall time.

    `knee_value` is a raw utilization VALUE (0-100), not a fixed constant — see
    `_resource_knees()`. A single fixed knee (e.g. "70% for every resource")
    doesn't work on real data: in this trace, memory utilization sits above 70%
    for 70% of ALL samples (chronically near-saturated) while CPU utilization
    almost never exceeds 30% — a fixed 70 knee would make CPU pseudo-PSI
    permanently zero and memory pseudo-PSI permanently non-zero, with no
    differentiation in either. Calibrating the knee per-resource from the
    observed distribution fixes that.
    """
    return np.clip((util_pct - knee_value) / max(1e-6, 100 - knee_value) * 100.0, 0.0, 100.0)


def _resource_knees(df: pd.DataFrame, knee_percentile: float) -> tuple[float, float]:
    """Per-resource knee VALUE, calibrated as a percentile of that resource's own
    observed utilization distribution across the filtered dataset (not a fixed
    percentage-of-100)."""
    cpu_knee = float(min(df["cpu_util_percent"].quantile(knee_percentile / 100.0), 99.0))
    mem_knee = float(min(df["mem_util_percent"].quantile(knee_percentile / 100.0), 99.0))
    return cpu_knee, mem_knee


def _resample_container(g: pd.DataFrame, grid: np.ndarray, max_gap_s: float) -> pd.DataFrame | None:
    g = g.sort_values("time_stamp").drop_duplicates("time_stamp")
    if len(g) < 3:
        return None
    grid_df = pd.DataFrame({"time_stamp": grid})
    merged = pd.merge_asof(grid_df, g, on="time_stamp", direction="backward", tolerance=max_gap_s)
    merged = merged.dropna(subset=["cpu_util_percent", "mem_util_percent"]).reset_index(drop=True)
    if len(merged) < 3:
        return None
    return merged


def adapt(raw_csv_path: str, ext_cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(raw_csv_path, names=ALIBABA_COLUMNS, header=None)
    df["container_id"] = df["container_id"].replace("", pd.NA)
    df = df.dropna(subset=["container_id", "machine_id"])
    df["cpi"] = df["cpi"].fillna(df["cpi"].median())

    counts = df.groupby("machine_id")["container_id"].nunique()
    candidate_machines = counts[counts >= ext_cfg["min_containers_per_machine"]].index
    span = df[df["machine_id"].isin(candidate_machines)].groupby("machine_id")["time_stamp"].count()
    machines = span.sort_values(ascending=False).head(ext_cfg["max_machines"]).index

    print(f"[external_trace_adapter] {len(candidate_machines)} candidate machines, "
          f"using top {len(machines)} by sample density")

    interval = ext_cfg["resample_interval_s"]
    max_gap_s = ext_cfg["max_gap_s"]
    cpi_scale = ext_cfg["cpi_latency_scale"]

    cpu_knee, mem_knee = _resource_knees(df[df["machine_id"].isin(machines)], ext_cfg["psi_knee_percentile"])
    print(f"[external_trace_adapter] calibrated knees (percentile={ext_cfg['psi_knee_percentile']}): "
          f"cpu_util={cpu_knee:.1f} mem_util={mem_knee:.1f}")

    all_rows = []
    for machine_id in machines:
        machine_df = df[df["machine_id"] == machine_id]
        t_min, t_max = machine_df["time_stamp"].min(), machine_df["time_stamp"].max()
        grid = np.arange(t_min, t_max, interval)
        if len(grid) < 5:
            continue

        container_frames = {}
        for cid, g in machine_df.groupby("container_id"):
            resampled = _resample_container(g, grid, max_gap_s)
            if resampled is not None:
                container_frames[cid] = resampled

        if len(container_frames) < ext_cfg["min_containers_per_machine"]:
            continue

        for cid, rdf in container_frames.items():
            n = len(rdf)
            cpu_psi = _pseudo_psi(rdf["cpu_util_percent"].to_numpy(dtype=float), cpu_knee)
            mem_psi = _pseudo_psi(rdf["mem_util_percent"].to_numpy(dtype=float), mem_knee)
            cpu_psi_avg60 = pd.Series(cpu_psi).rolling(6, min_periods=1).mean().to_numpy()
            mem_psi_avg60 = pd.Series(mem_psi).rolling(6, min_periods=1).mean().to_numpy()

            # IMPORTANT: t must be REAL ELAPSED SECONDS (grid value - t_min), not a bare
            # 0..n-1 sample index. Downstream code (features/build_features.py,
            # labeling/label_contention_events.py) adds window_s/horizon_s directly to t
            # assuming that unit match; with resample_interval_s=300, a bare sample index
            # would silently make an "8s horizon" mean "8 samples" (= 2400s) instead.
            # Post-dropna gaps can also make t non-contiguous here (unlike the synthetic
            # path) — rolling-window features then span a slightly different real time
            # range row-to-row across a gap. Accepted, documented limitation for this
            # generalizability check, not a rigorous benchmark.
            t_seconds = (rdf["time_stamp"].to_numpy(dtype=float) - t_min).astype("int64")

            all_rows.append(pd.DataFrame({
                "run_id": ext_cfg["run_id"],
                "host_id": str(machine_id),
                "container_id": str(cid),
                "workload_type": "external_unlabeled",
                "t": t_seconds,
                "cpu_some_avg10": cpu_psi,
                "cpu_some_avg60": cpu_psi_avg60,
                "cpu_full_avg10": cpu_psi * 0.15,
                "mem_some_avg10": mem_psi,
                "mem_some_avg60": mem_psi_avg60,
                "mem_full_avg10": mem_psi * 0.15,
                "cpu_util_pct": rdf["cpu_util_percent"].to_numpy(dtype=float),
                "mem_util_pct": rdf["mem_util_percent"].to_numpy(dtype=float),
                "latency_ms": rdf["cpi"].to_numpy(dtype=float) * cpi_scale,
                "is_synthetic": False,
            }))

    if not all_rows:
        raise RuntimeError("No machines produced usable resampled data — check min_containers_per_machine / max_gap_s.")

    out = pd.concat(all_rows, ignore_index=True)
    return out[RAW_COLUMNS].astype(DTYPES)


def main():
    parser = argparse.ArgumentParser(description="Adapt the Alibaba 2018 trace sample into the collector schema.")
    parser.add_argument("--config", default="config/config_external.yaml")
    parser.add_argument("--raw-csv", default="data/external/container_usage_sample.csv")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ext_cfg = {**cfg["external"], "run_id": cfg["run_id"]}

    out_df = adapt(args.raw_csv, ext_cfg)

    out_dir = Path(cfg["paths"]["raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg['run_id']}.parquet"
    out_df.to_parquet(out_path, index=False)

    print(f"[external_trace_adapter] wrote {len(out_df):,} rows, "
          f"{out_df['host_id'].nunique()} machines, {out_df.groupby('host_id')['container_id'].nunique().sum()} "
          f"container-slots -> {out_path}")


if __name__ == "__main__":
    main()
