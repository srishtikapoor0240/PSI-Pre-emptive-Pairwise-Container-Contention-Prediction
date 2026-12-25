"""Contention-event label construction.

A label is only valid if BOTH conditions hold (CLAUDE.md Section 4/11):
  1. PSI threshold crossing: `psi_field` (default cpu/mem `some_avg10`) exceeds a
     percentile calibrated per-container-per-signal (not a fixed global number,
     since baseline pressure differs by workload type).
  2. Degradation confirmation: within `confirm_window_s` after the crossing,
     that same container's latency exceeds `latency_degradation_factor` times its
     own rolling baseline latency.

A crossing with no confirmed degradation within the window is NOT a label — it's
discarded. This is the crux of data quality per CLAUDE.md Section 11.

Pairwise attribution requires CORROBORATION, not just co-location: a confirmed
event on container X is only attributed to pair (X, Y) if Y *also* shows
elevated pressure for the same resource within a short window around X's
event onset (`pair_corroboration_percentile` / `pair_corroboration_window_s`).
Without this, a host with >2 co-located containers would incorrectly label
EVERY pair containing X as "jointly contending" whenever X has a solo event
with some other container Z on the same host — most of those pairs never
actually contended. Corroboration is what makes this a genuinely pairwise
signal instead of a per-container signal broadcast across all of a host's pairs.

The utilization cross-check (`utilization_cross_check_max`) additionally guards
against calling something "contention" when the container's own raw utilization
was already pegged near 100% on its own (i.e., it's just busy, not being starved
by a co-located neighbor) — contention is a cross-container effect, not overload.

Output is a PAIRWISE label: for every host, for every unordered pair of
co-located containers (A, B), at every timestep t, `joint_contention_label(t)`
= 1 if EITHER A or B has a confirmed contention event whose window covers t..t+N
(N = horizon, applied later in features/build_features.py — labeling itself
just marks event onset timestamps per container; the horizon join happens in
feature building so the horizon is a single config value, not duplicated logic).
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _confirmed_events_for_container(df_c: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return rows of df_c (one container, time-sorted) where a confirmed
    contention event ONSET occurs, with columns [t, resource]."""
    lab_cfg = cfg["labeling"]
    psi_field = lab_cfg["psi_field"]  # e.g. "some_avg10" -> cpu_some_avg10 / mem_some_avg10
    pct = lab_cfg["psi_percentile_threshold"]
    factor = lab_cfg["latency_degradation_factor"]
    confirm_window_s = lab_cfg["confirm_window_s"]
    util_max = lab_cfg["utilization_cross_check_max"] * 100.0

    df_c = df_c.sort_values("t").reset_index(drop=True)
    t = df_c["t"].to_numpy()
    lat = df_c["latency_ms"].to_numpy()

    # Rolling baseline latency: trailing median over a long window, robust to the
    # spikes we're trying to detect. Window is in SECONDS (baseline_window_s) and
    # converted to a row count via the configured sample cadence — NOT a hardcoded
    # row count. At 1s cadence (the synthetic pipeline) that's the same 60 rows as
    # before; at a coarser cadence (e.g. the external-trace adapter's 300s) a fixed
    # 60-row window would silently mean a 5-hour baseline, smoothing out real spikes.
    dt = cfg["data_source"]["sample_interval_s"]
    baseline_window_s = lab_cfg.get("baseline_window_s", 60)
    baseline_window_n = max(5, round(baseline_window_s / dt))
    baseline_lat = (
        df_c["latency_ms"].rolling(baseline_window_n, min_periods=max(2, baseline_window_n // 12)).median().bfill().to_numpy()
    )

    events = []
    for resource, util_col in (("cpu", "cpu_util_pct"), ("mem", "mem_util_pct")):
        col = f"{resource}_{psi_field}"
        psi = df_c[col].to_numpy()
        threshold = np.percentile(psi, pct)
        util = df_c[util_col].to_numpy()

        crossing = (psi > threshold) & (util < util_max)
        # Only flag the RISING EDGE of a crossing run as the candidate onset,
        # so a long plateau doesn't produce one label per second.
        onset = crossing & ~np.r_[False, crossing[:-1]]
        onset_idx = np.where(onset)[0]

        for i in onset_idx:
            window_end_t = t[i] + confirm_window_s
            future_mask = (t >= t[i]) & (t <= window_end_t)
            if not future_mask.any():
                continue
            future_lat = lat[future_mask]
            future_baseline = baseline_lat[future_mask]
            degraded = future_lat >= factor * np.maximum(future_baseline, 1e-6)
            if degraded.any():
                degrade_t = t[future_mask][np.argmax(degraded)]
                events.append(
                    {
                        "t_onset": int(t[i]),
                        "t_degradation": int(degrade_t),
                        "resource": resource,
                        "lead_time_s": int(degrade_t - t[i]),
                    }
                )
    return pd.DataFrame(events, columns=["t_onset", "t_degradation", "resource", "lead_time_s"])


def _is_corroborated(partner_g: pd.DataFrame, resource: str, psi_field: str, t_onset: int, cfg: dict) -> bool:
    """Does the partner container also show SUSTAINED elevated pressure for
    `resource` around t_onset? This is the evidence the pair was jointly
    affected, not just one member having an unrelated event.

    Uses the window MEAN vs. a percentile threshold, not "any single point
    exceeds" — under IID Gaussian-ish baseline noise, "any of ~11 samples
    exceeds even the 60th percentile" is true ~99% of the time by chance
    alone (verified empirically), which would make corroboration a no-op.
    Requiring the window mean to clear a high percentile needs sustained
    co-elevation, which noise essentially never produces.
    """
    lab_cfg = cfg["labeling"]
    pct = lab_cfg.get("pair_corroboration_percentile", 85)
    window_s = lab_cfg.get("pair_corroboration_window_s", 5)
    col = f"{resource}_{psi_field}"

    partner_psi = partner_g[col].to_numpy()
    threshold = np.percentile(partner_psi, pct)

    t = partner_g["t"].to_numpy()
    in_window = (t >= t_onset - window_s) & (t <= t_onset + window_s)
    if not in_window.any():
        return False
    return bool(partner_psi[in_window].mean() > threshold)


def label_events(raw_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Build a per-container confirmed-event table, then expand to pairwise labels
    (only for pairs where the partner corroborates the event — see module docstring).

    Returns a DataFrame with columns:
      host_id, container_a, container_b, t_onset, t_degradation, resource, lead_time_s
    """
    per_container_events = []
    per_container_raw = {}
    for (host_id, cid), g in raw_df.groupby(["host_id", "container_id"], observed=True):
        g = g.sort_values("t").reset_index(drop=True)
        per_container_raw[(host_id, cid)] = g
        ev = _confirmed_events_for_container(g, cfg)
        if len(ev):
            ev["host_id"] = host_id
            ev["container_id"] = cid
            per_container_events.append(ev)

    if not per_container_events:
        return pd.DataFrame(
            columns=["host_id", "container_a", "container_b", "t_onset", "t_degradation", "resource", "lead_time_s"]
        )

    events_df = pd.concat(per_container_events, ignore_index=True)
    psi_field = cfg["labeling"]["psi_field"]

    pair_rows = []
    for host_id, host_df in raw_df.groupby("host_id", observed=True):
        containers = sorted(host_df["container_id"].unique())
        host_events = events_df[events_df["host_id"] == host_id]
        for a, b in combinations(containers, 2):
            for cid, partner in ((a, b), (b, a)):
                cid_events = host_events[host_events["container_id"] == cid]
                if cid_events.empty:
                    continue
                partner_g = per_container_raw[(host_id, partner)]
                for _, row in cid_events.iterrows():
                    if not _is_corroborated(partner_g, row["resource"], psi_field, row["t_onset"], cfg):
                        continue
                    pair_rows.append(
                        {
                            "host_id": host_id,
                            "container_a": a,
                            "container_b": b,
                            "source_container": cid,
                            "t_onset": row["t_onset"],
                            "t_degradation": row["t_degradation"],
                            "resource": row["resource"],
                            "lead_time_s": row["lead_time_s"],
                        }
                    )

    return pd.DataFrame(
        pair_rows,
        columns=[
            "host_id", "container_a", "container_b", "source_container",
            "t_onset", "t_degradation", "resource", "lead_time_s",
        ],
    ).drop_duplicates(subset=["host_id", "container_a", "container_b", "t_onset", "resource"])


def main():
    parser = argparse.ArgumentParser(description="Build contention-event labels from raw PSI/latency data.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--in", dest="in_path", default=None)
    parser.add_argument("--out", dest="out_path", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    in_path = Path(args.in_path) if args.in_path else Path(cfg["paths"]["raw_dir"]) / f"{cfg['run_id']}.parquet"
    raw_df = pd.read_parquet(in_path)

    labeled = label_events(raw_df, cfg)

    out_dir = Path(cfg["paths"]["labeled_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out_path) if args.out_path else out_dir / f"{cfg['run_id']}_events.parquet"
    labeled.to_parquet(out_path, index=False)

    print(f"[label_contention_events] {len(labeled):,} pairwise event rows -> {out_path}")
    if len(labeled):
        print(f"[label_contention_events] resource split:\n{labeled['resource'].value_counts()}")
        print(f"[label_contention_events] lead_time_s stats:\n{labeled['lead_time_s'].describe()}")


if __name__ == "__main__":
    main()
