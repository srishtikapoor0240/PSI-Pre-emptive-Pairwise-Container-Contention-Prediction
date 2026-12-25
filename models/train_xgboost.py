"""Train the gradient-boosted-trees contention classifier.

Despite the filename (kept to match CLAUDE.md's repository structure, Section
8), the actual engine is selected by `model.type` in config.yaml — "lightgbm"
(default, faster local iteration per Section 9) or "xgboost". Both are trained
identically: one joint model over CPU+memory features for both containers in
the pair, never two independent per-resource models.

This is the first working model in the pipeline (Section 10, step 6): fast
to train, gives an immediate read on whether the features/labels carry signal
before investing in the LSTM/GRU sequence model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import precision_recall_curve

from evaluation.metrics import classification_metrics, lead_time_before_degradation
from models.common import feature_columns, host_level_split, load_config, load_features


def _best_f1_threshold(y_true, y_proba) -> float:
    """Pick the decision threshold that maximizes F1 on a held-out split (val,
    never test). Class imbalance + an uncalibrated 0.5 cutoff otherwise buries
    recall — this is a standard, leakage-free correction, not tuning on test."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[best_idx]) if len(thresholds) else 0.5


def _fit_model(cfg: dict, X_train, y_train, X_val, y_val):
    model_type = cfg["model"]["type"]
    if model_type == "lightgbm":
        import lightgbm as lgb

        params = cfg["model"]["lightgbm_params"]
        clf = lgb.LGBMClassifier(**params, random_state=cfg["model"]["random_state"], verbose=-1)
        clf.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )
    elif model_type == "xgboost":
        import xgboost as xgb

        params = cfg["model"]["xgboost_params"]
        clf = xgb.XGBClassifier(**params, random_state=cfg["model"]["random_state"], eval_metric="logloss")
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        raise ValueError(f"Unknown model.type: {model_type}")
    return clf


def train(cfg: dict, feats: pd.DataFrame) -> dict:
    train_df, val_df, test_df = host_level_split(feats, cfg)
    cols = feature_columns(feats)

    X_train, y_train = train_df[cols], train_df["label"]
    X_val, y_val = val_df[cols], val_df["label"]
    X_test, y_test = test_df[cols], test_df["label"]

    print(f"[train_xgboost] train hosts={sorted(train_df['host_id'].unique())} n={len(train_df):,}")
    print(f"[train_xgboost] val hosts={sorted(val_df['host_id'].unique())} n={len(val_df):,}")
    print(f"[train_xgboost] test hosts={sorted(test_df['host_id'].unique())} n={len(test_df):,}")
    print(f"[train_xgboost] positive rate — train={y_train.mean():.3f} val={y_val.mean():.3f} test={y_test.mean():.3f}")

    clf = _fit_model(cfg, X_train, y_train, X_val, y_val)

    y_val_proba = clf.predict_proba(X_val)[:, 1]
    threshold = _best_f1_threshold(y_val.to_numpy(), y_val_proba)
    print(f"[train_xgboost] decision threshold tuned on val for best F1: {threshold:.4f}")

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    cls_metrics = classification_metrics(y_test.to_numpy(), y_pred, y_proba)
    cls_metrics["decision_threshold"] = threshold

    pred_df = test_df[["host_id", "container_a", "container_b", "t"]].copy()
    pred_df["y_pred"] = y_pred

    events_path = Path(cfg["paths"]["labeled_dir"]) / f"{cfg['run_id']}_events.parquet"
    events_df = pd.read_parquet(events_path)
    # restrict events to pairs/hosts present in the test split
    test_pairs = set(zip(test_df["host_id"], test_df["container_a"], test_df["container_b"]))
    events_test = events_df[
        events_df.apply(lambda r: (r["host_id"], r["container_a"], r["container_b"]) in test_pairs, axis=1)
    ]

    lead_time_metrics = lead_time_before_degradation(pred_df, events_test, cfg["features"]["horizon_s"])

    results = {"classification": cls_metrics, "lead_time": lead_time_metrics, "model_type": cfg["model"]["type"]}

    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{cfg['run_id']}_{cfg['model']['type']}.joblib"
    joblib.dump({"model": clf, "feature_columns": cols, "decision_threshold": threshold}, model_path)

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    results_path = eval_dir / f"{cfg['run_id']}_{cfg['model']['type']}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(clf.feature_importances_, index=cols).sort_values(ascending=False)
        print("[train_xgboost] top 15 feature importances:")
        print(importances.head(15))

    print(f"[train_xgboost] model -> {model_path}")
    print(f"[train_xgboost] results -> {results_path}")
    print(f"[train_xgboost] classification: {json.dumps(cls_metrics, indent=2)}")
    print(f"[train_xgboost] lead_time: {json.dumps(lead_time_metrics, indent=2)}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train the gradient-boosted-trees contention classifier.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--features", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    feats = load_features(cfg, args.features)
    train(cfg, feats)


if __name__ == "__main__":
    main()
