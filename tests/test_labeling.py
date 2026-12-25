import numpy as np
import pandas as pd
import pytest

from labeling.label_contention_events import _confirmed_events_for_container, label_events

CFG = {
    "data_source": {"sample_interval_s": 1.0},
    "labeling": {
        "psi_field": "some_avg10",
        "psi_percentile_threshold": 90,
        "latency_degradation_factor": 1.5,
        "confirm_window_s": 10,
        "utilization_cross_check_max": 0.97,
        "baseline_window_s": 60,
    }
}


def _make_container_df(n=200, cpu_psi=None, mem_psi=None, latency=None, cpu_util=None, mem_util=None):
    t = np.arange(n)
    return pd.DataFrame(
        {
            "t": t,
            "cpu_some_avg10": cpu_psi if cpu_psi is not None else np.full(n, 1.0),
            "mem_some_avg10": mem_psi if mem_psi is not None else np.full(n, 1.0),
            "cpu_util_pct": cpu_util if cpu_util is not None else np.full(n, 20.0),
            "mem_util_pct": mem_util if mem_util is not None else np.full(n, 20.0),
            "latency_ms": latency if latency is not None else np.full(n, 10.0),
        }
    )


def test_no_crossing_no_events():
    df = _make_container_df()
    events = _confirmed_events_for_container(df, CFG)
    assert events.empty


def test_crossing_with_confirmed_degradation_is_labeled():
    n = 200
    cpu_psi = np.full(n, 1.0)
    latency = np.full(n, 10.0)
    # spike PSI at t=50..60, latency degrades at t=53 (within confirm window)
    cpu_psi[50:60] = 80.0
    latency[53:58] = 50.0  # >> 1.5x baseline of 10
    df = _make_container_df(n=n, cpu_psi=cpu_psi, latency=latency)

    events = _confirmed_events_for_container(df, CFG)
    cpu_events = events[events["resource"] == "cpu"]
    assert len(cpu_events) == 1
    assert cpu_events.iloc[0]["t_onset"] == 50
    assert cpu_events.iloc[0]["t_degradation"] == 53
    assert cpu_events.iloc[0]["lead_time_s"] == 3


def test_crossing_without_degradation_is_discarded():
    n = 200
    cpu_psi = np.full(n, 1.0)
    cpu_psi[50:60] = 80.0
    # latency never rises
    df = _make_container_df(n=n, cpu_psi=cpu_psi)

    events = _confirmed_events_for_container(df, CFG)
    assert events[events["resource"] == "cpu"].empty


def test_degradation_outside_confirm_window_is_discarded():
    n = 200
    cpu_psi = np.full(n, 1.0)
    latency = np.full(n, 10.0)
    cpu_psi[50:52] = 80.0  # brief crossing, onset at 50
    latency[75:80] = 50.0  # degradation 25s later, past confirm_window_s=10
    df = _make_container_df(n=n, cpu_psi=cpu_psi, latency=latency)

    events = _confirmed_events_for_container(df, CFG)
    assert events[events["resource"] == "cpu"].empty


def test_utilization_cross_check_rules_out_plain_overload():
    n = 200
    cpu_psi = np.full(n, 1.0)
    latency = np.full(n, 10.0)
    cpu_util = np.full(n, 20.0)
    cpu_psi[50:60] = 80.0
    latency[53:58] = 50.0
    cpu_util[50:60] = 99.0  # already saturated -> not "contention", just busy
    df = _make_container_df(n=n, cpu_psi=cpu_psi, latency=latency, cpu_util=cpu_util)

    events = _confirmed_events_for_container(df, CFG)
    assert events[events["resource"] == "cpu"].empty


def test_plateau_only_labels_rising_edge_once():
    # Keep the plateau under 10% of the series so the 90th-percentile threshold
    # falls below it (a plateau that IS >=10% of the data shifts the calibrated
    # threshold itself, which is a separate concern from rising-edge dedup).
    n = 500
    cpu_psi = np.full(n, 1.0)
    latency = np.full(n, 10.0)
    cpu_psi[50:90] = 80.0  # plateau, 8% of series
    latency[53:90] = 50.0
    df = _make_container_df(n=n, cpu_psi=cpu_psi, latency=latency)

    events = _confirmed_events_for_container(df, CFG)
    assert len(events[events["resource"] == "cpu"]) == 1


def test_label_events_drops_uncorroborated_pairs():
    # c0 has a real event; c1 and c2 stay completely flat. Without corroboration
    # from a partner, NEITHER pair should be labeled — a solo event on c0 caused
    # by whatever it was actually co-located with is not evidence that c1 or c2
    # were jointly contending with it.
    n = 100
    cpu_psi = np.full(n, 1.0)
    latency = np.full(n, 10.0)
    cpu_psi[30:40] = 80.0
    latency[32:36] = 50.0

    rows = []
    for cid in ["h0-c0", "h0-c1", "h0-c2"]:
        df = _make_container_df(n=n, latency=np.full(n, 10.0))
        df["host_id"] = "h0"
        df["container_id"] = cid
        rows.append(df)
    rows[0]["cpu_some_avg10"] = cpu_psi
    rows[0]["latency_ms"] = latency

    raw_df = pd.concat(rows, ignore_index=True)
    labeled = label_events(raw_df, CFG | {"labeling": CFG["labeling"]})

    assert labeled.empty


def test_label_events_keeps_corroborated_pair_only():
    # c0 and c1 spike together (the real contending pair); c2 stays flat.
    # Only (c0, c1) should end up labeled, not (c0, c2).
    n = 100
    cpu_psi = np.full(n, 1.0)
    latency = np.full(n, 10.0)
    cpu_psi[30:40] = 80.0
    latency[32:36] = 50.0

    partner_psi = np.full(n, 1.0)
    partner_psi[30:40] = 70.0  # c1 co-elevated near the same window -> corroborates

    rows = []
    for cid in ["h0-c0", "h0-c1", "h0-c2"]:
        df = _make_container_df(n=n, latency=np.full(n, 10.0))
        df["host_id"] = "h0"
        df["container_id"] = cid
        rows.append(df)
    rows[0]["cpu_some_avg10"] = cpu_psi
    rows[0]["latency_ms"] = latency
    rows[1]["cpu_some_avg10"] = partner_psi  # h0-c1

    raw_df = pd.concat(rows, ignore_index=True)
    labeled = label_events(raw_df, CFG | {"labeling": CFG["labeling"]})

    assert not labeled.empty
    assert set(zip(labeled["container_a"], labeled["container_b"])) == {("h0-c0", "h0-c1")}
