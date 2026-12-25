"""Train the LSTM sequence model — Phase 2's second candidate architecture.

Unlike the tree model (which consumes hand-engineered rolling stats), this
consumes the RAW trailing window directly: for each pair, the last
`window_s` seconds of both containers' [cpu_psi, mem_psi, cpu_util, mem_util,
latency] (5 channels x 2 containers = 10 input channels per timestep), fed
through an LSTM. Still one joint model over both containers/both resources —
same joint-coupling requirement as the tree model, different encoder.

Host-level split (models/common.py) is reused so results are comparable to
train_xgboost.py on the same held-out hosts. Training set is stratified-
subsampled (models.common.stratified_subsample) to keep CPU training time
reasonable — see config.yaml `lstm.max_train_rows`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation.metrics import classification_metrics, lead_time_before_degradation
from models.common import (
    RAW_SEQ_CHANNELS,
    gather_sequences,
    host_level_split,
    load_config,
    load_features,
    load_raw,
    raw_signal_arrays,
    raw_signal_t_index,
    stratified_subsample,
)


class ContentionLSTM(nn.Module):
    def __init__(self, n_channels: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        return self.head(last_hidden).squeeze(-1)


def _train_loop(model, train_loader, val_loader, cfg, device):
    lstm_cfg = cfg["lstm"]
    opt = torch.optim.Adam(model.parameters(), lr=lstm_cfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    for epoch in range(lstm_cfg["epochs"]):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += loss_fn(logits, yb).item() * len(xb)
        val_loss /= len(val_loader.dataset)

        print(f"[train_lstm] epoch {epoch + 1}/{lstm_cfg['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _predict_proba(model, X, device, batch_size=1024):
    model.eval()
    proba = np.zeros(len(X), dtype="float32")
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            logits = model(xb)
            proba[i:i + batch_size] = torch.sigmoid(logits).cpu().numpy()
    return proba


def train(cfg: dict, feats: pd.DataFrame, raw_df: pd.DataFrame) -> dict:
    lstm_cfg = cfg["lstm"]
    window_n = max(2, int(cfg["features"]["window_s"] / cfg["data_source"]["sample_interval_s"]))
    device = torch.device("cpu")
    torch.manual_seed(lstm_cfg["random_state"])

    index_cols = ["host_id", "container_a", "container_b", "t", "label"]
    index_df = feats[index_cols]
    train_idx, val_idx, test_idx = host_level_split(index_df, cfg)

    train_idx = stratified_subsample(
        train_idx, lstm_cfg["max_train_rows"], lstm_cfg["negative_to_positive_ratio"], lstm_cfg["random_state"]
    )
    val_idx = stratified_subsample(
        val_idx, lstm_cfg["max_eval_rows"], lstm_cfg["negative_to_positive_ratio"], lstm_cfg["random_state"]
    )
    test_idx_full = test_idx  # keep full test set for a fair lead-time comparison to XGBoost
    test_idx_eval = stratified_subsample(
        test_idx, lstm_cfg["max_eval_rows"], lstm_cfg["negative_to_positive_ratio"], lstm_cfg["random_state"]
    ) if len(test_idx) > lstm_cfg["max_eval_rows"] else test_idx

    print(f"[train_lstm] train n={len(train_idx):,} (pos={train_idx['label'].mean():.3f}) "
          f"val n={len(val_idx):,} test(class metrics) n={len(test_idx_eval):,} "
          f"test(lead-time, full) n={len(test_idx_full):,}")

    raw_arrays = raw_signal_arrays(raw_df)
    dt = cfg["data_source"]["sample_interval_s"]
    # t_index is required (not the position-index default) whenever cadence != 1s or a
    # container has gaps -- both true for the external trace (300s cadence, tolerance-
    # dropped samples). See models/common.py::gather_sequences docstring.
    t_index = raw_signal_t_index(raw_df)

    X_train, y_train = gather_sequences(train_idx, raw_arrays, window_n, t_index=t_index, dt=dt)
    X_val, y_val = gather_sequences(val_idx, raw_arrays, window_n, t_index=t_index, dt=dt)
    X_test, y_test = gather_sequences(test_idx_eval, raw_arrays, window_n, t_index=t_index, dt=dt)

    # Normalize using train statistics only.
    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-6
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                               batch_size=lstm_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                             batch_size=lstm_cfg["batch_size"])

    model = ContentionLSTM(2 * len(RAW_SEQ_CHANNELS), lstm_cfg["hidden_size"], lstm_cfg["num_layers"], lstm_cfg["dropout"])
    model = _train_loop(model, train_loader, val_loader, cfg, device)

    y_val_proba = _predict_proba(model, X_val, device)
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_val, y_val_proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    threshold = float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5
    print(f"[train_lstm] decision threshold tuned on val for best F1: {threshold:.4f}")

    y_test_proba = _predict_proba(model, X_test, device)
    y_test_pred = (y_test_proba >= threshold).astype(int)
    cls_metrics = classification_metrics(y_test, y_test_pred, y_test_proba)
    cls_metrics["decision_threshold"] = threshold

    # Lead-time on the FULL test set (not the class-metric subsample), same protocol as XGBoost.
    X_test_full, y_test_full = gather_sequences(test_idx_full, raw_arrays, window_n, t_index=t_index, dt=dt)
    X_test_full = (X_test_full - mean) / std
    proba_full = _predict_proba(model, X_test_full, device)
    pred_full = (proba_full >= threshold).astype(int)
    pred_df = test_idx_full[["host_id", "container_a", "container_b", "t"]].copy()
    pred_df["y_pred"] = pred_full

    events_path = Path(cfg["paths"]["labeled_dir"]) / f"{cfg['run_id']}_events.parquet"
    events_df = pd.read_parquet(events_path)
    test_pairs = set(zip(test_idx_full["host_id"], test_idx_full["container_a"], test_idx_full["container_b"]))
    events_test = events_df[
        events_df.apply(lambda r: (r["host_id"], r["container_a"], r["container_b"]) in test_pairs, axis=1)
    ]
    lead_time_metrics = lead_time_before_degradation(pred_df, events_test, cfg["features"]["horizon_s"])

    results = {"classification": cls_metrics, "lead_time": lead_time_metrics, "model_type": "lstm"}

    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{cfg['run_id']}_lstm.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "window_n": window_n,
            "channels": RAW_SEQ_CHANNELS,
            "mean": mean,
            "std": std,
            "decision_threshold": threshold,
            "hidden_size": lstm_cfg["hidden_size"],
            "num_layers": lstm_cfg["num_layers"],
            "dropout": lstm_cfg["dropout"],
        },
        model_path,
    )

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    results_path = eval_dir / f"{cfg['run_id']}_lstm_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[train_lstm] model -> {model_path}")
    print(f"[train_lstm] results -> {results_path}")
    print(f"[train_lstm] classification: {json.dumps(cls_metrics, indent=2)}")
    print(f"[train_lstm] lead_time: {json.dumps(lead_time_metrics, indent=2)}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train the LSTM sequence contention classifier.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--features", default=None)
    parser.add_argument("--raw", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    feats = load_features(cfg, args.features)
    raw_df = load_raw(cfg, args.raw)
    train(cfg, feats, raw_df)


if __name__ == "__main__":
    main()
