"""Evaluation metrics: precision/recall/F1 AND lead-time-before-degradation.

CLAUDE.md Section 5/11: F1 alone doesn't demonstrate the pre-emptive claim —
lead-time-before-degradation (how many seconds of advance warning the model
gave, per confirmed contention event) must always be reported alongside it.
This module is intentionally the most heavily tested one, since lead-time is
easy to get subtly wrong (off-by-one on which side of the horizon window
counts, double-counting events, etc.).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict:
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics


def lead_time_before_degradation(
    pred_df: pd.DataFrame,
    events_df: pd.DataFrame,
    horizon_s: int,
) -> dict:
    """For each confirmed contention event, find the earliest timestep within the
    horizon window before onset at which the model predicted positive for that
    exact pair. lead_time_s = t_onset - earliest_flagged_t.

    `pred_df` columns: host_id, container_a, container_b, t, y_pred (0/1)
    `events_df` columns: host_id, container_a, container_b, t_onset (one or more
        rows per event; deduplicated internally per (host, pair, t_onset))

    Returns dict with mean/median lead_time_s (over DETECTED events only),
    detection_rate (fraction of events flagged at all within their horizon
    window), and n_events. An event with no positive prediction in its window
    is a miss: it counts toward detection_rate's denominator but contributes
    no lead_time_s sample.
    """
    if events_df.empty:
        return {"mean_lead_time_s": float("nan"), "median_lead_time_s": float("nan"),
                "detection_rate": float("nan"), "n_events": 0}

    unique_events = events_df[["host_id", "container_a", "container_b", "t_onset"]].drop_duplicates()

    pred_df = pred_df.sort_values("t")
    pred_positive = pred_df[pred_df["y_pred"] == 1]

    lead_times = []
    n_detected = 0
    for (host_id, a, b), group in unique_events.groupby(["host_id", "container_a", "container_b"]):
        pair_pos = pred_positive[
            (pred_positive["host_id"] == host_id)
            & (pred_positive["container_a"] == a)
            & (pred_positive["container_b"] == b)
        ]
        if pair_pos.empty:
            continue
        pair_pos_t = pair_pos["t"].to_numpy()
        for t_onset in group["t_onset"].to_numpy():
            lo = t_onset - horizon_s
            hi = t_onset  # exclusive of onset itself, matching the (t, t+horizon] label convention
            in_window = pair_pos_t[(pair_pos_t >= lo) & (pair_pos_t < hi)]
            if len(in_window):
                earliest_t = in_window.min()
                lead_times.append(t_onset - earliest_t)
                n_detected += 1

    n_events = len(unique_events)
    return {
        "mean_lead_time_s": float(np.mean(lead_times)) if lead_times else float("nan"),
        "median_lead_time_s": float(np.median(lead_times)) if lead_times else float("nan"),
        "detection_rate": n_detected / n_events if n_events else float("nan"),
        "n_events": n_events,
    }
