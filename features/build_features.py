"""Sliding-window feature engineering for pairwise contention prediction.

For every co-located pair (A, B) on a host, at every timestep t (stride
`step_s`), build features from the trailing `window_s` seconds of BOTH
containers' CPU and memory PSI (rolling mean/var, slope, first-order diff) —
joint by construction, not two independent per-resource feature sets.

Label: `label` = 1 if labeling/label_contention_events.py recorded a confirmed
contention event (for this pair, either container, either resource) with
`t_onset` in (t, t + horizon_s]. This is where the horizon (5-10s, "will they
jointly contend in the next N seconds") is actually applied — labeling.py only
marks event onsets, this module does the forward-looking join.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

PSI_COLS = ["cpu_some_avg10", "mem_some_avg10"]


def _rolling_stats(series: pd.Series, window_n: int) -> pd.DataFrame:
    roll = series.rolling(window_n, min_periods=max(2, window_n // 4))
    mean = roll.mean()
    var = roll.var()
    slope = series.diff(window_n) / window_n
    diff1 = series.diff(1)
    return pd.DataFrame({"mean": mean, "var": var, "slope": slope, "diff1": diff1})


def _container_window_features(df_c: pd.DataFrame, window_n: int, prefix: str) -> pd.DataFrame:
    df_c = df_c.sort_values("t").reset_index(drop=True)
    out = pd.DataFrame({"t": df_c["t"]})
    for col in PSI_COLS + ["cpu_util_pct", "mem_util_pct", "latency_ms"]:
        stats = _rolling_stats(df_c[col], window_n)
        for stat_name in stats.columns:
            out[f"{prefix}_{col}_{stat_name}"] = stats[stat_name].to_numpy()
    return out


def _pair_labels(events_df: pd.DataFrame, host_id: str, a: str, b: str,
                  all_t: np.ndarray, horizon_s: int) -> np.ndarray:
    """label[t] = 1 iff an event onset exists in (t, t+horizon_s] for this pair."""
    sub = events_df[
        (events_df["host_id"] == host_id)
        & (events_df["container_a"] == a)
        & (events_df["container_b"] == b)
    ]
    label = np.zeros(len(all_t), dtype="int8")
    if sub.empty:
        return label
    onsets = np.sort(sub["t_onset"].unique())
    for i, t in enumerate(all_t):
        lo, hi = t, t + horizon_s
        idx = np.searchsorted(onsets, lo, side="right")
        if idx < len(onsets) and onsets[idx] <= hi:
            label[i] = 1
    return label


def _select_pairs(containers: list, host_id, events_df: pd.DataFrame,
                   max_pairs: int | None, rng: np.random.Generator) -> list:
    """All C(n,2) pairs, optionally capped per host.

    Co-location intensity in the synthetic testbed is a controlled ~4
    containers/host (CLAUDE.md workload config); real traces are not so
    obliging (the Alibaba 2018 sample averages ~14 containers/host, i.e.
    ~90 pairs/host), which blows up both row count and memory. When capped,
    pairs already known (from labeling) to have a corroborated contention
    event are always kept first — so capping loses negative-pair diversity,
    never a real positive label — then the remainder is filled by random
    sample up to the cap.
    """
    all_pairs = [(a, b) for i, a in enumerate(containers) for b in containers[i + 1:]]
    if max_pairs is None or len(all_pairs) <= max_pairs:
        return all_pairs

    host_events = events_df[events_df["host_id"] == host_id]
    positive_pairs = set(zip(host_events["container_a"], host_events["container_b"]))
    priority = [p for p in all_pairs if p in positive_pairs]
    rest = [p for p in all_pairs if p not in positive_pairs]
    rng.shuffle(rest)
    return (priority + rest)[:max_pairs]


def _iter_host_batches(raw_df: pd.DataFrame, events_df: pd.DataFrame, cfg: dict):
    """Yield one features DataFrame per host, so callers can stream to disk
    instead of holding every pair x timestep row in memory at once."""
    feat_cfg = cfg["features"]
    dt = cfg["data_source"]["sample_interval_s"]
    window_n = max(2, int(feat_cfg["window_s"] / dt))
    step_n = max(1, int(feat_cfg["step_s"] / dt))
    horizon_s = feat_cfg["horizon_s"]
    max_pairs = feat_cfg.get("max_pairs_per_host")
    rng = np.random.default_rng(feat_cfg.get("pair_sample_seed", cfg.get("model", {}).get("random_state", 42)))

    for host_id, host_df in raw_df.groupby("host_id", observed=True):
        containers = sorted(host_df["container_id"].unique())
        pairs = _select_pairs(containers, host_id, events_df, max_pairs, rng)
        needed = {c for pair in pairs for c in pair}
        per_container_raw = {cid: host_df[host_df["container_id"] == cid] for cid in needed}
        # Each container needs its own features computed twice: once with the "a_"
        # prefix (when it's the first member of a pair) and once with "b_" (when
        # it's the second), since column names encode the pair role.
        feats_as_a = {cid: _container_window_features(per_container_raw[cid], window_n, "a") for cid in needed}
        feats_as_b = {cid: _container_window_features(per_container_raw[cid], window_n, "b") for cid in needed}

        host_rows = []
        for a, b in pairs:
            fa = feats_as_a[a]
            fb = feats_as_b[b]

            merged = fa.merge(fb, on="t", suffixes=("", ""))
            merged = merged.iloc[::step_n].reset_index(drop=True)
            merged = merged.dropna().reset_index(drop=True)
            if merged.empty:
                continue

            merged["label"] = _pair_labels(events_df, host_id, a, b, merged["t"].to_numpy(), horizon_s)
            merged.insert(0, "host_id", host_id)
            merged.insert(1, "container_a", a)
            merged.insert(2, "container_b", b)
            host_rows.append(merged)

        if host_rows:
            yield pd.concat(host_rows, ignore_index=True)


def build_features(raw_df: pd.DataFrame, events_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    batches = list(_iter_host_batches(raw_df, events_df, cfg))
    return pd.concat(batches, ignore_index=True) if batches else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Build sliding-window pairwise features + labels.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--raw", default=None)
    parser.add_argument("--events", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    raw_path = Path(args.raw) if args.raw else Path(cfg["paths"]["raw_dir"]) / f"{cfg['run_id']}.parquet"
    events_path = Path(args.events) if args.events else Path(cfg["paths"]["labeled_dir"]) / f"{cfg['run_id']}_events.parquet"

    raw_df = pd.read_parquet(raw_path)
    events_df = pd.read_parquet(events_path)

    out_dir = Path(cfg["paths"]["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"{cfg['run_id']}_features.parquet"

    # Streamed host-by-host (rather than build_features()'s single concat) so a
    # trace with many more containers/host than the synthetic testbed (the
    # Alibaba sample averages ~14/host vs. the synthetic ~4) doesn't require
    # holding every pair x timestep row in memory simultaneously.
    writer = None
    n_rows = 0
    n_pos = 0
    try:
        for batch in _iter_host_batches(raw_df, events_df, cfg):
            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table)
            n_rows += len(batch)
            n_pos += int(batch["label"].sum())
    finally:
        if writer is not None:
            writer.close()

    print(f"[build_features] {n_rows:,} rows -> {out_path}")
    if n_rows:
        print(f"[build_features] positive rate: {n_pos / n_rows:.4f}")
    else:
        print("[build_features] no rows produced")


if __name__ == "__main__":
    main()
