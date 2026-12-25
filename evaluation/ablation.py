"""Ablation: joint CPU+memory model vs. CPU-only vs. memory-only.

This is the evidence behind the "resource coupling" novelty claim (CLAUDE.md
Section 1/5) — not just an assertion that joint modeling helps, a measured
comparison. Same LightGBM pipeline, same host-level split, same hyperparams
across all three variants; only the feature columns change:

  joint     — all features (cpu_some_avg10, mem_some_avg10, util%, latency)
  cpu_only  — drop any mem_some_avg10 / mem_util_pct derived columns
  mem_only  — drop any cpu_some_avg10 / cpu_util_pct derived columns

latency_ms features are kept in all three variants (they're the degradation
signal the label is built from, not part of the CPU/memory coupling being
ablated).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.metrics import classification_metrics, lead_time_before_degradation
from models.common import feature_columns, host_level_split, load_config, load_features
from models.train_xgboost import _best_f1_threshold, _fit_model

MEM_MARKERS = ["mem_some_avg10", "mem_util_pct"]
CPU_MARKERS = ["cpu_some_avg10", "cpu_util_pct"]


def _variant_columns(cols: list[str], variant: str) -> list[str]:
    if variant == "joint":
        return cols
    if variant == "cpu_only":
        return [c for c in cols if not any(m in c for m in MEM_MARKERS)]
    if variant == "mem_only":
        return [c for c in cols if not any(m in c for m in CPU_MARKERS)]
    raise ValueError(f"Unknown ablation variant: {variant}")


def run_ablation(cfg: dict, feats: pd.DataFrame) -> dict:
    train_df, val_df, test_df = host_level_split(feats, cfg)
    all_cols = feature_columns(feats)

    events_path = Path(cfg["paths"]["labeled_dir"]) / f"{cfg['run_id']}_events.parquet"
    events_df = pd.read_parquet(events_path)
    test_pairs = set(zip(test_df["host_id"], test_df["container_a"], test_df["container_b"]))
    events_test = events_df[
        events_df.apply(lambda r: (r["host_id"], r["container_a"], r["container_b"]) in test_pairs, axis=1)
    ]

    results = {}
    for variant in cfg["ablation"]["variants"]:
        cols = _variant_columns(all_cols, variant)
        print(f"[ablation] variant={variant} n_features={len(cols)}")

        X_train, y_train = train_df[cols], train_df["label"]
        X_val, y_val = val_df[cols], val_df["label"]
        X_test, y_test = test_df[cols], test_df["label"]

        clf = _fit_model(cfg, X_train, y_train, X_val, y_val)
        y_val_proba = clf.predict_proba(X_val)[:, 1]
        threshold = _best_f1_threshold(y_val.to_numpy(), y_val_proba)

        y_proba = clf.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        cls_metrics = classification_metrics(y_test.to_numpy(), y_pred, y_proba)
        cls_metrics["decision_threshold"] = threshold

        pred_df = test_df[["host_id", "container_a", "container_b", "t"]].copy()
        pred_df["y_pred"] = y_pred
        lead_time_metrics = lead_time_before_degradation(pred_df, events_test, cfg["features"]["horizon_s"])

        results[variant] = {"classification": cls_metrics, "lead_time": lead_time_metrics, "n_features": len(cols)}
        print(f"[ablation] variant={variant} f1={cls_metrics['f1']:.4f} auc={cls_metrics.get('roc_auc', float('nan')):.4f} "
              f"mean_lead_time_s={lead_time_metrics['mean_lead_time_s']:.2f} detection_rate={lead_time_metrics['detection_rate']:.3f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run the joint vs. CPU-only vs. memory-only ablation.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--features", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    feats = load_features(cfg, args.features)
    results = run_ablation(cfg, feats)

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / f"{cfg['run_id']}_ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[ablation] results -> {out_path}")
    print(f"{'variant':<10} {'f1':>8} {'auc':>8} {'lead_time_s':>12} {'detect_rate':>12}")
    for variant, r in results.items():
        print(f"{variant:<10} {r['classification']['f1']:>8.4f} {r['classification'].get('roc_auc', float('nan')):>8.4f} "
              f"{r['lead_time']['mean_lead_time_s']:>12.2f} {r['lead_time']['detection_rate']:>12.3f}")


if __name__ == "__main__":
    main()
