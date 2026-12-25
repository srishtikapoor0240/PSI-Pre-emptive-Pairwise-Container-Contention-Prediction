"""ARIMA baseline — usage-forecasting, not contention-prediction (Group B.4-style).

Deliberately the weaker approach this project is benchmarked against: forecasts
raw CPU%/memory% utilization per container, independently per resource (no PSI,
no pairing, no joint CPU+memory modeling). A pair is "predicted contending" if
EITHER container's EITHER resource forecast exceeds that container's own
calibrated percentile within the horizon.

Evaluation protocol (documented since it differs from train_xgboost.py):
  - Same TEST HOSTS as the main model (host_level_split on the same seed), for
    a fair comparison.
  - Per container-resource series: fit ARIMA on the first `train_fraction` of
    its own timeline, then walk forward through the remainder using
    statsmodels' `append(refit=False)` (cheap Kalman-filter update, no
    parameter refitting) + `forecast(horizon_n)` at each evaluation point.
  - Evaluated at a coarser stride (`eval_stride_s`, default 30s) than the main
    model's 1s — ARIMA refit/forecast is far more expensive per-point than a
    tree/LSTM inference call, and this is a baseline, not a candidate for
    production. This means its lead-time/F1 numbers are computed on a sparser
    set of instants; noted here so the comparison in docs/evaluation_report.md
    isn't read as perfectly apples-to-apples in sampling density.
"""

from __future__ import annotations

import argparse
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from evaluation.metrics import classification_metrics, lead_time_before_degradation
from features.build_features import _pair_labels
from models.common import host_level_split, load_config, load_raw

RESOURCE_COLS = {"cpu": "cpu_util_pct", "mem": "mem_util_pct"}


def _forecast_flags(series: np.ndarray, t_full: np.ndarray, cfg: dict) -> dict[int, int]:
    """Walk-forward ARIMA forecast for one container-resource series.
    Returns {t: 1 if forecast within horizon exceeds the train-calibrated
    percentile else 0} for each evaluated t in the holdout region."""
    arima_cfg = cfg["baselines"]["arima"]
    dt = cfg["data_source"]["sample_interval_s"]
    # horizon_s/eval_stride_s are SECONDS; series/t_full are indexed by sample POSITION.
    # These only coincide when dt == 1s (true for the synthetic config, which is why this
    # bug was invisible there) -- on the external trace's 300s cadence, using horizon_s
    # directly as a sample count made the split-feasibility check fail for every single
    # container, silently returning {} everywhere (0 evaluated points, no crash).
    horizon_n = max(1, round(cfg["features"]["horizon_s"] / dt))
    stride = max(1, round(arima_cfg.get("eval_stride_s", 30) / dt))
    split_idx = int(len(series) * arima_cfg["train_fraction"])
    if split_idx < 20 or split_idx >= len(series) - horizon_n - 1:
        return {}

    train_series = series[:split_idx]
    threshold = np.percentile(train_series, arima_cfg["forecast_percentile"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(train_series, order=tuple(arima_cfg["order"])).fit()

        flags = {}
        last_end = split_idx
        for t in range(split_idx, len(series) - horizon_n - 1, stride):
            new_obs = series[last_end:t + 1]
            if len(new_obs):
                res = res.append(new_obs, refit=False)
                last_end = t + 1
            fc = res.forecast(steps=horizon_n)
            flags[int(t_full[t])] = int((fc > threshold).any())
    return flags


def evaluate(cfg: dict, raw_df: pd.DataFrame, events_df: pd.DataFrame) -> dict:
    _, _, test_raw = host_level_split(raw_df, cfg)
    test_hosts = sorted(test_raw["host_id"].unique())
    print(f"[train_arima] test hosts: {test_hosts}")

    per_container_flags: dict[tuple[str, str], dict[int, int]] = {}
    for host_id in test_hosts:
        host_df = raw_df[raw_df["host_id"] == host_id]
        for cid, g in host_df.groupby("container_id", observed=True):
            g = g.sort_values("t")
            t_full = g["t"].to_numpy()
            combined_flags: dict[int, int] = {}
            for resource, col in RESOURCE_COLS.items():
                flags = _forecast_flags(g[col].to_numpy(dtype=float), t_full, cfg)
                for t, f in flags.items():
                    combined_flags[t] = combined_flags.get(t, 0) | f
            per_container_flags[(host_id, cid)] = combined_flags
            print(f"[train_arima] {host_id}/{cid}: {len(combined_flags)} evaluated points, "
                  f"{sum(combined_flags.values())} predicted-positive")

    pred_rows = []
    for host_id in test_hosts:
        host_df = raw_df[raw_df["host_id"] == host_id]
        containers = sorted(host_df["container_id"].unique())
        for a, b in combinations(containers, 2):
            flags_a = per_container_flags.get((host_id, a), {})
            flags_b = per_container_flags.get((host_id, b), {})
            common_ts = sorted(set(flags_a) & set(flags_b))
            for t in common_ts:
                pred_rows.append(
                    {
                        "host_id": host_id, "container_a": a, "container_b": b, "t": t,
                        "y_pred": int(flags_a[t] or flags_b[t]),
                    }
                )
    pred_df = pd.DataFrame(pred_rows, columns=["host_id", "container_a", "container_b", "t", "y_pred"])

    y_true = []
    for _, row in pred_df.iterrows():
        onsets = events_df[
            (events_df["host_id"] == row["host_id"])
            & (events_df["container_a"] == row["container_a"])
            & (events_df["container_b"] == row["container_b"])
        ]
        label = _pair_labels(onsets, row["host_id"], row["container_a"], row["container_b"],
                              np.array([row["t"]]), cfg["features"]["horizon_s"])
        y_true.append(int(label[0]))
    pred_df["y_true"] = y_true

    cls_metrics = classification_metrics(
        pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy(), pred_df["y_pred"].to_numpy()
    )

    test_pairs = set(zip(pred_df["host_id"], pred_df["container_a"], pred_df["container_b"]))
    events_test = events_df[
        events_df.apply(lambda r: (r["host_id"], r["container_a"], r["container_b"]) in test_pairs, axis=1)
    ]
    lead_time_metrics = lead_time_before_degradation(pred_df, events_test, cfg["features"]["horizon_s"])

    return {
        "classification": cls_metrics,
        "lead_time": lead_time_metrics,
        "model_type": "arima",
        "n_evaluated_points": len(pred_df),
        "note": "usage-forecasting baseline, no PSI, no joint modeling, coarser eval stride "
                f"({cfg['baselines']['arima'].get('eval_stride_s', 30)}s) than the main model",
    }


def main():
    parser = argparse.ArgumentParser(description="ARIMA usage-forecasting baseline.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_df = load_raw(cfg)
    events_df = pd.read_parquet(Path(cfg["paths"]["labeled_dir"]) / f"{cfg['run_id']}_events.parquet")

    results = evaluate(cfg, raw_df, events_df)

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / f"{cfg['run_id']}_arima_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[train_arima] results -> {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
