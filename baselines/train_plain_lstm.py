"""Plain LSTM baseline — raw CPU%/memory% utilization, no PSI, not pairwise.

The other Group B.4-style baseline (CLAUDE.md Section 5): a single sequence
model trained on each container's OWN trailing [cpu_util_pct, mem_util_pct]
window (2 channels — no PSI, no latency, no partner information) predicting
whether THAT container will have a confirmed contention onset within the
horizon. To compare against the pairwise ground truth, two co-located
containers' predictions are combined via OR at evaluation time — same
combination rule the ARIMA baseline uses, so the two baselines are
comparable to each other as well as to the main models.

Uses the SAME host-level split and the SAME full-density test evaluation as
train_lstm.py/train_xgboost.py (unlike train_arima.py's coarser stride), so
this is the more directly comparable of the two baselines.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluation.metrics import classification_metrics, lead_time_before_degradation
from features.build_features import _pair_labels
from labeling.label_contention_events import _confirmed_events_for_container
from models.common import (
    host_level_split,
    load_config,
    load_raw,
    raw_signal_t_index,
    stratified_subsample,
    trailing_positions,
)
from models.train_lstm import ContentionLSTM, _predict_proba, _train_loop

UTIL_COLS = ["cpu_util_pct", "mem_util_pct"]


def _container_onsets(raw_df: pd.DataFrame, cfg: dict) -> dict[tuple[str, str], np.ndarray]:
    onsets = {}
    for (host_id, cid), g in raw_df.groupby(["host_id", "container_id"], observed=True):
        ev = _confirmed_events_for_container(g.sort_values("t").reset_index(drop=True), cfg)
        onsets[(host_id, cid)] = np.sort(ev["t_onset"].unique()) if len(ev) else np.array([], dtype=int)
    return onsets


def _container_label(onsets: np.ndarray, t_array: np.ndarray, horizon_s: int) -> np.ndarray:
    label = np.zeros(len(t_array), dtype="int8")
    if len(onsets) == 0:
        return label
    for i, t in enumerate(t_array):
        lo, hi = t, t + horizon_s
        idx = np.searchsorted(onsets, lo, side="right")
        if idx < len(onsets) and onsets[idx] <= hi:
            label[i] = 1
    return label


def _build_container_index(raw_df: pd.DataFrame, onsets_by_container: dict, cfg: dict) -> pd.DataFrame:
    dt = cfg["data_source"]["sample_interval_s"]
    window_n = max(2, int(cfg["features"]["window_s"] / dt))
    horizon_s = cfg["features"]["horizon_s"]
    rows = []
    for (host_id, cid), g in raw_df.groupby(["host_id", "container_id"], observed=True):
        g = g.sort_values("t")
        t = g["t"].to_numpy()
        valid = t >= t[0] + (window_n - 1) * dt
        t_valid = t[valid]
        labels = _container_label(onsets_by_container[(host_id, cid)], t_valid, horizon_s)
        rows.append(pd.DataFrame({"host_id": host_id, "container_id": cid, "t": t_valid, "label": labels}))
    return pd.concat(rows, ignore_index=True)


def _gather_util_sequences(
    index_df: pd.DataFrame, util_arrays: dict, t_index: dict, window_n: int, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    n = len(index_df)
    X = np.zeros((n, window_n, len(UTIL_COLS)), dtype="float32")
    y = index_df["label"].to_numpy(dtype="float32")
    for i, row in enumerate(index_df.itertuples(index=False)):
        key = (row.host_id, row.container_id)
        pos = trailing_positions(t_index[key], int(row.t), window_n, dt)
        if pos is None:
            continue  # a real gap in this container's history -- leave this row zeroed
        X[i] = util_arrays[key][pos]
    return X, y


def train_and_evaluate(cfg: dict, raw_df: pd.DataFrame, events_df: pd.DataFrame) -> dict:
    plain_cfg = cfg["baselines"]["plain_lstm"]
    dt = cfg["data_source"]["sample_interval_s"]
    window_n = max(2, int(cfg["features"]["window_s"] / dt))
    device = torch.device("cpu")
    torch.manual_seed(cfg["lstm"]["random_state"])

    util_arrays = {
        (h, c): g.sort_values("t")[UTIL_COLS].to_numpy(dtype="float32")
        for (h, c), g in raw_df.groupby(["host_id", "container_id"], observed=True)
    }
    # t_index is required (not a 0..N-1 position default) whenever cadence != 1s or a
    # container has gaps -- both true for the external trace. See
    # models/common.py::gather_sequences docstring for why this matters.
    t_index = raw_signal_t_index(raw_df)

    print("[train_plain_lstm] building per-container labels (no pairing, no PSI)...")
    onsets = _container_onsets(raw_df, cfg)
    index_df = _build_container_index(raw_df, onsets, cfg)

    train_idx, val_idx, test_idx = host_level_split(index_df.rename(columns={}), cfg)
    train_idx = stratified_subsample(train_idx, plain_cfg["max_train_rows"], plain_cfg["negative_to_positive_ratio"], cfg["lstm"]["random_state"])
    val_idx = stratified_subsample(val_idx, cfg["lstm"]["max_eval_rows"], plain_cfg["negative_to_positive_ratio"], cfg["lstm"]["random_state"])

    print(f"[train_plain_lstm] train n={len(train_idx):,} (pos={train_idx['label'].mean():.3f}) "
          f"val n={len(val_idx):,} test(container-level, full) n={len(test_idx):,}")

    X_train, y_train = _gather_util_sequences(train_idx, util_arrays, t_index, window_n, dt)
    X_val, y_val = _gather_util_sequences(val_idx, util_arrays, t_index, window_n, dt)

    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-6
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                               batch_size=plain_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                             batch_size=plain_cfg["batch_size"])

    model = ContentionLSTM(len(UTIL_COLS), plain_cfg["hidden_size"], plain_cfg["num_layers"], 0.0)
    lstm_train_cfg = {**cfg, "lstm": {**cfg["lstm"], "epochs": plain_cfg["epochs"], "lr": plain_cfg["lr"]}}
    model = _train_loop(model, train_loader, val_loader, lstm_train_cfg, device)

    y_val_proba = _predict_proba(model, X_val, device)
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_val, y_val_proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    threshold = float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5
    print(f"[train_plain_lstm] decision threshold tuned on val for best F1: {threshold:.4f}")

    X_test, _ = _gather_util_sequences(test_idx, util_arrays, t_index, window_n, dt)
    X_test = (X_test - mean) / std
    proba_test = _predict_proba(model, X_test, device)
    pred_test = (proba_test >= threshold).astype(int)

    container_pred = test_idx[["host_id", "container_id", "t"]].copy()
    container_pred["y_pred"] = pred_test
    pred_lookup = {
        (r.host_id, r.container_id, int(r.t)): int(r.y_pred) for r in container_pred.itertuples(index=False)
    }

    test_hosts = sorted(test_idx["host_id"].unique())
    pred_rows = []
    for host_id in test_hosts:
        containers = sorted(raw_df[raw_df["host_id"] == host_id]["container_id"].unique())
        common_ts = sorted(test_idx[test_idx["host_id"] == host_id]["t"].unique())
        for a, b in combinations(containers, 2):
            for t in common_ts:
                ya = pred_lookup.get((host_id, a, t))
                yb = pred_lookup.get((host_id, b, t))
                if ya is None or yb is None:
                    continue
                pred_rows.append({"host_id": host_id, "container_a": a, "container_b": b, "t": t, "y_pred": int(ya or yb)})
    pred_df = pd.DataFrame(pred_rows)

    # Compute ground truth per (host, pair) group and merge back by (host, a, b, t) —
    # explicit key-based join, not positional concatenation, so group/row ordering
    # assumptions can't silently misalign labels with predictions.
    label_frames = []
    for (host_id, a, b), sub in pred_df.groupby(["host_id", "container_a", "container_b"]):
        onsets_pair = events_df[
            (events_df["host_id"] == host_id) & (events_df["container_a"] == a) & (events_df["container_b"] == b)
        ]
        t_vals = sub["t"].to_numpy()
        labels = _pair_labels(onsets_pair, host_id, a, b, t_vals, cfg["features"]["horizon_s"])
        label_frames.append(pd.DataFrame({"host_id": host_id, "container_a": a, "container_b": b, "t": t_vals, "y_true": labels}))
    labels_df = pd.concat(label_frames, ignore_index=True)
    pred_df = pred_df.merge(labels_df, on=["host_id", "container_a", "container_b", "t"], how="left")
    assert pred_df["y_true"].notna().all()

    cls_metrics = classification_metrics(pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy(), pred_df["y_pred"].to_numpy())

    test_pairs = set(zip(pred_df["host_id"], pred_df["container_a"], pred_df["container_b"]))
    events_test = events_df[
        events_df.apply(lambda r: (r["host_id"], r["container_a"], r["container_b"]) in test_pairs, axis=1)
    ]
    lead_time_metrics = lead_time_before_degradation(pred_df, events_test, cfg["features"]["horizon_s"])

    return {
        "classification": cls_metrics,
        "lead_time": lead_time_metrics,
        "model_type": "plain_lstm",
        "note": "usage-only baseline (cpu/mem util%, no PSI), per-container model combined via OR at pair level",
    }


def main():
    parser = argparse.ArgumentParser(description="Plain LSTM usage-forecasting baseline.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_df = load_raw(cfg)
    events_df = pd.read_parquet(Path(cfg["paths"]["labeled_dir"]) / f"{cfg['run_id']}_events.parquet")

    results = train_and_evaluate(cfg, raw_df, events_df)

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / f"{cfg['run_id']}_plain_lstm_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[train_plain_lstm] results -> {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
