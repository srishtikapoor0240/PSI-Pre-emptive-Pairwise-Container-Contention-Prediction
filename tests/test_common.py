import numpy as np
import pandas as pd

from models.common import (
    gather_sequences,
    raw_signal_arrays,
    raw_signal_t_index,
    stratified_subsample,
    trailing_positions,
    RAW_SEQ_CHANNELS,
)


def test_raw_signal_arrays_shape_and_order():
    n = 10
    raw_df = pd.DataFrame(
        {
            "host_id": ["h0"] * n,
            "container_id": ["c0"] * n,
            "t": np.arange(n),
            "cpu_some_avg10": np.arange(n, dtype=float),
            "mem_some_avg10": np.zeros(n),
            "cpu_util_pct": np.zeros(n),
            "mem_util_pct": np.zeros(n),
            "latency_ms": np.zeros(n),
        }
    )
    arrays = raw_signal_arrays(raw_df)
    arr = arrays[("h0", "c0")]
    assert arr.shape == (n, len(RAW_SEQ_CHANNELS))
    np.testing.assert_array_equal(arr[:, 0], np.arange(n, dtype="float32"))


def test_gather_sequences_pulls_correct_trailing_window():
    n = 20
    raw_df = pd.DataFrame(
        {
            "host_id": ["h0"] * n * 2,
            "container_id": ["c0"] * n + ["c1"] * n,
            "t": list(range(n)) * 2,
            "cpu_some_avg10": list(np.arange(n, dtype=float)) + list(np.zeros(n)),
            "mem_some_avg10": np.zeros(2 * n),
            "cpu_util_pct": np.zeros(2 * n),
            "mem_util_pct": np.zeros(2 * n),
            "latency_ms": np.zeros(2 * n),
        }
    )
    arrays = raw_signal_arrays(raw_df)
    index_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t": [15], "label": [1]}
    )
    X, y = gather_sequences(index_df, arrays, window_n=5)
    assert X.shape == (1, 5, 2 * len(RAW_SEQ_CHANNELS))
    # container_a's cpu_some_avg10 channel (index 0) for t in [11..15]
    np.testing.assert_array_equal(X[0, :, 0], np.array([11, 12, 13, 14, 15], dtype="float32"))
    assert y[0] == 1


def test_gather_sequences_skips_rows_without_full_window():
    n = 20
    raw_df = pd.DataFrame(
        {
            "host_id": ["h0"] * n,
            "container_id": ["c0"] * n,
            "t": range(n),
            "cpu_some_avg10": np.zeros(n),
            "mem_some_avg10": np.zeros(n),
            "cpu_util_pct": np.zeros(n),
            "mem_util_pct": np.zeros(n),
            "latency_ms": np.zeros(n),
        }
    )
    arrays = raw_signal_arrays(raw_df)
    index_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c0"], "t": [2], "label": [0]}
    )
    X, y = gather_sequences(index_df, arrays, window_n=10)
    # t=2 with window_n=10 -> lo=-7, not enough history -> row left as zeros, no crash
    assert X.shape == (1, 10, 2 * len(RAW_SEQ_CHANNELS))


def test_stratified_subsample_keeps_all_positives_when_under_cap():
    df = pd.DataFrame({"label": [1] * 10 + [0] * 1000})
    out = stratified_subsample(df, max_rows=500, neg_to_pos_ratio=8, random_state=0)
    assert (out["label"] == 1).sum() == 10
    assert len(out) <= 500


def test_stratified_subsample_respects_max_rows_cap():
    df = pd.DataFrame({"label": [1] * 100 + [0] * 100000})
    out = stratified_subsample(df, max_rows=200, neg_to_pos_ratio=8, random_state=0)
    assert len(out) <= 200
    assert (out["label"] == 1).sum() > 0


def test_trailing_positions_at_non_unit_cadence():
    # t values spaced 300s apart, like the external trace -- treating `t` as a
    # 0..N-1 array position (the pre-fix bug) would look up wildly wrong rows.
    t_values = np.arange(0, 10) * 300
    pos = trailing_positions(t_values, t=2700, window_n=3, dt=300)
    np.testing.assert_array_equal(pos, [7, 8, 9])  # t=2100,2400,2700 -> positions 7,8,9


def test_trailing_positions_none_on_real_gap():
    t_values = np.array([0, 300, 900])  # 600 missing -- a genuine dropped sample
    assert trailing_positions(t_values, t=900, window_n=3, dt=300) is None


def test_gather_sequences_cadence_aware_pulls_correct_window():
    # Regression test for the bug where gather_sequences indexed raw arrays by the
    # literal `t` value (a position) even when the real sampling cadence isn't 1s --
    # silently pulling the wrong rows on any trace resampled at e.g. 300s.
    n = 10
    dt = 300
    raw_df = pd.DataFrame(
        {
            "host_id": ["h0"] * n * 2,
            "container_id": ["c0"] * n + ["c1"] * n,
            "t": (np.arange(n) * dt).tolist() * 2,
            "cpu_some_avg10": list(np.arange(n, dtype=float)) + list(np.zeros(n)),
            "mem_some_avg10": np.zeros(2 * n),
            "cpu_util_pct": np.zeros(2 * n),
            "mem_util_pct": np.zeros(2 * n),
            "latency_ms": np.zeros(2 * n),
        }
    )
    arrays = raw_signal_arrays(raw_df)
    t_index = raw_signal_t_index(raw_df)
    index_df = pd.DataFrame(
        {"host_id": ["h0"], "container_a": ["c0"], "container_b": ["c1"], "t": [7 * dt], "label": [1]}
    )
    X, y = gather_sequences(index_df, arrays, window_n=3, t_index=t_index, dt=dt)
    # container_a's cpu_some_avg10 (channel 0) at t=2100 with window_n=3, dt=300
    # -> real samples at t=1500,1800,2100 -> array positions 5,6,7
    np.testing.assert_array_equal(X[0, :, 0], np.array([5, 6, 7], dtype="float32"))
    assert y[0] == 1
