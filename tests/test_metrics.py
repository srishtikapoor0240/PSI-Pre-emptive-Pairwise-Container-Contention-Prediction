import numpy as np
import pandas as pd

from evaluation.metrics import classification_metrics, lead_time_before_degradation


def test_classification_metrics_basic():
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 0, 0, 1])
    m = classification_metrics(y_true, y_pred)
    assert m["precision"] == 1.0
    assert abs(m["recall"] - 2 / 3) < 1e-9
    assert abs(m["f1"] - 0.8) < 1e-9


def test_lead_time_picks_earliest_positive_in_window():
    events_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t_onset": [50]}
    )
    # positive predictions at t=44 and t=47, within horizon=8 -> window is [42,50)
    pred_df = pd.DataFrame(
        {
            "host_id": ["h0"] * 10,
            "container_a": ["c0"] * 10,
            "container_b": ["c1"] * 10,
            "t": [40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
            "y_pred": [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
        }
    )
    result = lead_time_before_degradation(pred_df, events_df, horizon_s=8)
    assert result["n_events"] == 1
    assert result["detection_rate"] == 1.0
    assert result["mean_lead_time_s"] == 50 - 44  # earliest positive wins -> max lead time


def test_lead_time_missed_event_not_detected():
    events_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t_onset": [50]}
    )
    pred_df = pd.DataFrame(
        {
            "host_id": ["h0"] * 10,
            "container_a": ["c0"] * 10,
            "container_b": ["c1"] * 10,
            "t": list(range(40, 50)),
            "y_pred": [0] * 10,
        }
    )
    result = lead_time_before_degradation(pred_df, events_df, horizon_s=8)
    assert result["n_events"] == 1
    assert result["detection_rate"] == 0.0
    assert np.isnan(result["mean_lead_time_s"])


def test_lead_time_prediction_outside_horizon_window_ignored():
    events_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t_onset": [50]}
    )
    # positive at t=30, way outside the horizon=8 window [42,50) -> should not count
    pred_df = pd.DataFrame(
        {
            "host_id": ["h0"],
            "container_a": ["c0"],
            "container_b": ["c1"],
            "t": [30],
            "y_pred": [1],
        }
    )
    result = lead_time_before_degradation(pred_df, events_df, horizon_s=8)
    assert result["detection_rate"] == 0.0


def test_lead_time_onset_itself_not_counted_as_advance_warning():
    # A prediction exactly at t_onset is simultaneous, not advance warning.
    events_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t_onset": [50]}
    )
    pred_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t": [50], "y_pred": [1]}
    )
    result = lead_time_before_degradation(pred_df, events_df, horizon_s=8)
    assert result["detection_rate"] == 0.0


def test_lead_time_events_isolated_per_pair():
    # Positive predictions for a DIFFERENT pair on the same host must not count.
    events_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t_onset": [50]}
    )
    pred_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c2"], "t": [45], "y_pred": [1]}
    )
    result = lead_time_before_degradation(pred_df, events_df, horizon_s=8)
    assert result["detection_rate"] == 0.0
