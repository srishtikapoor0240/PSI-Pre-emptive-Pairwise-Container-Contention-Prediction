"""Shared training/eval plumbing for the contention classifiers.

Split strategy: HOST-LEVEL, not random-row. Features are built from a 20s
sliding window with a 1s stride, so adjacent rows for the same pair overlap
by ~95% — a random row split would put near-duplicate windows on both sides
of train/test and silently inflate every metric. Splitting whole hosts into
train/val/test means the model is genuinely evaluated on unseen
host/co-location contexts, which is also the more realistic generalization
question ("does this transfer to a host it hasn't seen").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

NON_FEATURE_COLS = ["host_id", "container_a", "container_b", "t", "label"]


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def host_level_split(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hosts = sorted(df["host_id"].unique())
    rng = np.random.default_rng(cfg["model"]["random_state"])
    hosts = list(hosts)
    rng.shuffle(hosts)

    n = len(hosts)
    n_test = max(1, round(n * cfg["model"]["test_size"]))
    n_val = max(1, round(n * cfg["model"]["val_size"]))
    n_train = n - n_test - n_val
    if n_train < 1:
        raise ValueError(
            f"Not enough hosts ({n}) to split into train/val/test with the configured "
            f"fractions (test={cfg['model']['test_size']}, val={cfg['model']['val_size']}). "
            "Increase synthetic.n_hosts in config."
        )

    train_hosts = set(hosts[:n_train])
    val_hosts = set(hosts[n_train:n_train + n_val])
    test_hosts = set(hosts[n_train + n_val:])

    train_df = df[df["host_id"].isin(train_hosts)].reset_index(drop=True)
    val_df = df[df["host_id"].isin(val_hosts)].reset_index(drop=True)
    test_df = df[df["host_id"].isin(test_hosts)].reset_index(drop=True)
    return train_df, val_df, test_df


def load_features(cfg: dict, path: str | None = None) -> pd.DataFrame:
    p = Path(path) if path else Path(cfg["paths"]["features_dir"]) / f"{cfg['run_id']}_features.parquet"
    return pd.read_parquet(p)


def load_raw(cfg: dict, path: str | None = None) -> pd.DataFrame:
    p = Path(path) if path else Path(cfg["paths"]["raw_dir"]) / f"{cfg['run_id']}.parquet"
    return pd.read_parquet(p)


RAW_SEQ_CHANNELS = ["cpu_some_avg10", "mem_some_avg10", "cpu_util_pct", "mem_util_pct", "latency_ms"]


def raw_signal_arrays(raw_df: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Build {(host_id, container_id): array of shape (duration_n, len(RAW_SEQ_CHANNELS))},
    sorted by t, t assumed contiguous 0..duration_n-1 (true for both the synthetic generator
    and a real collector sampling at a fixed cadence with no gaps)."""
    arrays = {}
    for (host_id, cid), g in raw_df.groupby(["host_id", "container_id"], observed=True):
        g = g.sort_values("t")
        arrays[(host_id, cid)] = g[RAW_SEQ_CHANNELS].to_numpy(dtype="float32")
    return arrays


def raw_signal_t_index(raw_df: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Per-(host_id, container_id) sorted `t` VALUES, row-aligned with raw_signal_arrays'
    output. Needed so gather_sequences can locate a trailing window by actual timestamp
    rather than by array position -- the two only coincide when sample_interval_s == 1 and
    a container has no gaps (true for the synthetic generator, false for the external trace's
    300s cadence and its dropped-beyond-tolerance samples -- see external_trace_adapter.py)."""
    idx = {}
    for (host_id, cid), g in raw_df.groupby(["host_id", "container_id"], observed=True):
        idx[(host_id, cid)] = g.sort_values("t")["t"].to_numpy()
    return idx


def trailing_positions(t_values: np.ndarray, t: int, window_n: int, dt: float) -> np.ndarray | None:
    """Row positions in `t_values` (a sorted array of actual timestamps) for the window_n
    samples at cadence dt ending at (and including) t. Returns None if any expected sample
    is missing -- a real gap, not something to paper over by substituting the nearest
    available row (that would silently shift the window in time)."""
    expected = t - np.arange(window_n - 1, -1, -1) * dt
    positions = np.searchsorted(t_values, expected)
    positions = np.clip(positions, 0, len(t_values) - 1)
    if not np.allclose(t_values[positions], expected, atol=1e-6):
        return None
    return positions


def gather_sequences(
    index_df: pd.DataFrame, raw_arrays: dict, window_n: int,
    t_index: dict | None = None, dt: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """For each row in index_df (host_id, container_a, container_b, t, label), gather the
    trailing `window_n`-step raw sequence for both containers and concatenate channel-wise.

    `t` is treated as a 0..N-1 array position by default (the synthetic generator's 1s
    cadence with no gaps). Pass `t_index` (from raw_signal_t_index) and the real `dt`
    (cfg["data_source"]["sample_interval_s"]) whenever that assumption doesn't hold -- e.g.
    any cadence other than 1s, or data with genuine per-container gaps.

    Returns X of shape (N, window_n, 2 * len(RAW_SEQ_CHANNELS)), y of shape (N,).
    """
    n = len(index_df)
    n_ch = len(RAW_SEQ_CHANNELS)
    X = np.zeros((n, window_n, 2 * n_ch), dtype="float32")
    y = index_df["label"].to_numpy(dtype="float32")

    for i, row in enumerate(index_df.itertuples(index=False)):
        t = int(row.t)
        key_a, key_b = (row.host_id, row.container_a), (row.host_id, row.container_b)
        arr_a, arr_b = raw_arrays[key_a], raw_arrays[key_b]
        if t_index is not None:
            pos_a = trailing_positions(t_index[key_a], t, window_n, dt)
            pos_b = trailing_positions(t_index[key_b], t, window_n, dt)
            if pos_a is None or pos_b is None:
                continue  # a real gap in one container's history -- leave this row zeroed
            X[i, :, :n_ch] = arr_a[pos_a]
            X[i, :, n_ch:] = arr_b[pos_b]
        else:
            lo = t - window_n + 1
            if lo < 0:
                continue  # shouldn't happen post-dropna in build_features, but stay safe
            X[i, :, :n_ch] = arr_a[lo:t + 1]
            X[i, :, n_ch:] = arr_b[lo:t + 1]
    return X, y


def stratified_subsample(
    df: pd.DataFrame, max_rows: int, neg_to_pos_ratio: float, random_state: int
) -> pd.DataFrame:
    """Keep all positives, subsample negatives to `neg_to_pos_ratio`x positives (capped by
    max_rows total). Full negative sets are 50-100x the positive count here — training on
    all of them wastes CPU time on redundant "nothing happening" windows without adding
    signal; this keeps class balance informative instead of vanishingly rare."""
    rng = np.random.default_rng(random_state)
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]

    n_neg_target = min(len(neg), int(len(pos) * neg_to_pos_ratio))
    if len(pos) + n_neg_target > max_rows:
        scale = max_rows / max(1, (len(pos) + n_neg_target))
        pos_n = max(1, int(len(pos) * scale))
        n_neg_target = max(1, int(n_neg_target * scale))
        pos = pos.iloc[rng.choice(len(pos), size=min(pos_n, len(pos)), replace=False)]

    neg_sample = neg.iloc[rng.choice(len(neg), size=n_neg_target, replace=False)] if n_neg_target else neg.iloc[:0]
    out = pd.concat([pos, neg_sample], ignore_index=True)
    return out.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
