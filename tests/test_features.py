import numpy as np
import pandas as pd

from features.build_features import _pair_labels, _rolling_stats, build_features

CFG = {
    "data_source": {"sample_interval_s": 1.0},
    "features": {"window_s": 5, "step_s": 1, "horizon_s": 8},
}


def test_rolling_stats_mean_matches_manual_window():
    s = pd.Series(np.arange(20, dtype=float))
    stats = _rolling_stats(s, window_n=5)
    # last window [15..19], mean = 17
    assert stats["mean"].iloc[-1] == 17.0


def test_pair_labels_marks_horizon_window_only():
    events_df = pd.DataFrame(
        {
            "host_id": ["h0"],
            "container_a": ["h0-c0"],
            "container_b": ["h0-c1"],
            "t_onset": [50],
        }
    )
    all_t = np.arange(0, 100)
    label = _pair_labels(events_df, "h0", "h0-c0", "h0-c1", all_t, horizon_s=8)

    # onset at t=50, horizon=8 -> label[t]=1 for t s.t. onset in (t, t+8], i.e. t in [42, 49].
    # t=50 itself is excluded: the event is happening "now", not strictly in the future.
    assert label[42:50].all()
    assert not label[:42].any()
    assert not label[50:].any()


def test_pair_labels_empty_when_no_events_for_pair():
    events_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["h0-c0"], "container_b": ["h0-c2"], "t_onset": [50]}
    )
    all_t = np.arange(0, 100)
    label = _pair_labels(events_df, "h0", "h0-c0", "h0-c1", all_t, horizon_s=8)
    assert not label.any()


def _synthetic_raw(n=200):
    rows = []
    for cid in ["h0-c0", "h0-c1"]:
        t = np.arange(n)
        rows.append(
            pd.DataFrame(
                {
                    "host_id": "h0",
                    "container_id": cid,
                    "t": t,
                    "cpu_some_avg10": np.full(n, 2.0),
                    "mem_some_avg10": np.full(n, 1.0),
                    "cpu_util_pct": np.full(n, 20.0),
                    "mem_util_pct": np.full(n, 20.0),
                    "latency_ms": np.full(n, 10.0),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_build_features_joint_columns_present_for_both_resources():
    raw_df = _synthetic_raw()
    events_df = pd.DataFrame(columns=["host_id", "container_a", "container_b", "t_onset"])
    feats = build_features(raw_df, events_df, CFG)

    assert not feats.empty
    # joint CPU+memory: both containers' both resources must appear, not just one
    for prefix in ("a", "b"):
        for col in ("cpu_some_avg10", "mem_some_avg10"):
            assert f"{prefix}_{col}_mean" in feats.columns
    assert set(feats["container_a"].unique()) == {"h0-c0"}
    assert set(feats["container_b"].unique()) == {"h0-c1"}
    assert (feats["label"] == 0).all()  # no events -> all negative
