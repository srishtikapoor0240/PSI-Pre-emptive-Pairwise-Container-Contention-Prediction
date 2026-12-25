"""SYNTHETIC PSI fallback generator.

This is the Windows/non-Linux dev-machine stand-in for testbed/ + workloads/ +
collector/psi_reader.py. Per CLAUDE.md Section 7: real cgroup v2 PSI collection
requires a real multi-core Linux host, which this dev environment does not have.
Rather than fake real numbers quietly, every row this module produces is tagged
`is_synthetic=True` and the whole run_id is prefixed accordingly.

Simulation model (documented, not hidden):
  - Each host runs `containers_per_host` containers, workload types cycling
    through the configured mix (cpu_bound / memory_bound / mixed_service).
  - Each workload type has a baseline PSI/utilization/latency profile.
  - Contention episodes are injected at random: two co-located containers on
    the same host are picked as a "contending pair", their PSI ramps up over
    `episode_ramp_s`, holds for `episode_duration_s`, then decays.
  - Cross-resource coupling is explicit: a memory-pressure episode also raises
    CPU pressure with a delay (modeling page-cache eviction -> CPU stall), so
    joint CPU+memory modeling has real signal to learn, not just marginals.
  - Latency degradation lags the PSI ramp by a few seconds (`latency_lag_s`),
    which is what makes the lead-time-before-degradation metric meaningful.
  - Non-contending containers on the same host stay at baseline during an
    episode, so the pairwise ground truth (which pair is contending) is clean.

Swap to real data: point `data_source.mode: real` in config and use
collector/psi_reader.py + a live collection loop instead of this module. The
downstream schema (collector/schema.py) is identical either way.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from collector.schema import RAW_COLUMNS, DTYPES

# workload_type -> baseline (mean, std) for each signal, and latency baseline (ms)
BASELINE_PROFILES = {
    "cpu_bound": {
        "cpu_util": (55.0, 8.0), "mem_util": (25.0, 5.0),
        "cpu_psi": (4.0, 1.5), "mem_psi": (0.5, 0.3),
        "latency_ms": (20.0, 4.0),
    },
    "memory_bound": {
        "cpu_util": (20.0, 5.0), "mem_util": (60.0, 8.0),
        "cpu_psi": (0.8, 0.4), "mem_psi": (3.5, 1.2),
        "latency_ms": (25.0, 5.0),
    },
    "mixed_service": {
        "cpu_util": (35.0, 7.0), "mem_util": (40.0, 7.0),
        "cpu_psi": (2.0, 0.8), "mem_psi": (1.8, 0.7),
        "latency_ms": (15.0, 3.0),
    },
}

PEAK_PSI = {"cpu": 85.0, "mem": 80.0}  # saturated "some avg10" during a full episode


def _clip01_100(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 100.0)


def _simulate_host(
    host_id: str,
    rng: np.random.Generator,
    cfg: dict,
) -> pd.DataFrame:
    dt = cfg["data_source"]["sample_interval_s"]
    duration_s = cfg["synthetic"]["duration_s"]
    n_steps = int(duration_s / dt)
    t = np.arange(n_steps) * dt

    n_containers = cfg["synthetic"]["containers_per_host"]
    mix = cfg["synthetic"]["workload_mix"]
    container_ids = [f"{host_id}-c{i}" for i in range(n_containers)]
    workload_types = [mix[i % len(mix)] for i in range(n_containers)]

    signals = {}
    for cid, wl in zip(container_ids, workload_types):
        prof = BASELINE_PROFILES[wl]
        signals[cid] = {
            "workload_type": wl,
            "cpu_util": _clip01_100(rng.normal(*prof["cpu_util"], n_steps)),
            "mem_util": _clip01_100(rng.normal(*prof["mem_util"], n_steps)),
            "cpu_psi": np.clip(rng.normal(*prof["cpu_psi"], n_steps), 0, None),
            "mem_psi": np.clip(rng.normal(*prof["mem_psi"], n_steps), 0, None),
            "latency_ms": np.clip(rng.normal(*prof["latency_ms"], n_steps), 1, None),
        }

    # Inject contention episodes onto random co-located pairs.
    rate_per_hour = cfg["synthetic"]["contention_episode_rate_per_hour"]
    n_episodes = rng.poisson(rate_per_hour * duration_s / 3600.0)
    ramp_lo, ramp_hi = cfg["synthetic"]["episode_ramp_s"]
    dur_lo, dur_hi = cfg["synthetic"]["episode_duration_s"]
    latency_lag_s = 3.0  # causal delay: PSI ramps before latency responds
    cooldown_s = 6.0

    for _ in range(n_episodes):
        ramp_s = rng.uniform(ramp_lo, ramp_hi)
        hold_s = rng.uniform(dur_lo, dur_hi)
        total_span = ramp_s + hold_s + latency_lag_s + cooldown_s
        if duration_s <= total_span + 1:
            continue
        t0 = rng.uniform(0, duration_s - total_span)

        pair = rng.choice(container_ids, size=2, replace=False)
        resource = rng.choice(["cpu", "mem", "both"], p=[0.3, 0.3, 0.4])

        ramp_idx = (t >= t0) & (t < t0 + ramp_s)
        hold_idx = (t >= t0 + ramp_s) & (t < t0 + ramp_s + hold_s)
        decay_idx = (t >= t0 + ramp_s + hold_s) & (t < t0 + ramp_s + hold_s + cooldown_s)
        lat_idx = (t >= t0 + latency_lag_s) & (t < t0 + ramp_s + hold_s + cooldown_s + latency_lag_s)

        for cid in pair:
            base_cpu = signals[cid]["cpu_psi"].copy()
            base_mem = signals[cid]["mem_psi"].copy()

            def ramp_curve(mask_ramp, mask_hold, mask_decay, peak, base):
                out = base.copy()
                if mask_ramp.any():
                    frac = (t[mask_ramp] - t0) / max(ramp_s, 1e-6)
                    out[mask_ramp] = base[mask_ramp] + frac * (peak - base[mask_ramp])
                out[mask_hold] = peak + rng.normal(0, peak * 0.03, mask_hold.sum())
                if mask_decay.any():
                    frac = (t[mask_decay] - (t0 + ramp_s + hold_s)) / cooldown_s
                    out[mask_decay] = peak - frac * (peak - base[mask_decay])
                return out

            if resource in ("cpu", "both"):
                signals[cid]["cpu_psi"] = ramp_curve(ramp_idx, hold_idx, decay_idx, PEAK_PSI["cpu"], base_cpu)
                signals[cid]["cpu_util"][hold_idx] = _clip01_100(
                    signals[cid]["cpu_util"][hold_idx] + rng.normal(30, 5, hold_idx.sum())
                )
            if resource in ("mem", "both"):
                signals[cid]["mem_psi"] = ramp_curve(ramp_idx, hold_idx, decay_idx, PEAK_PSI["mem"], base_mem)
                signals[cid]["mem_util"][hold_idx] = _clip01_100(
                    signals[cid]["mem_util"][hold_idx] + rng.normal(25, 5, hold_idx.sum())
                )
                # cross-resource coupling: memory pressure -> page-cache eviction -> CPU stall
                spill = ramp_curve(ramp_idx, hold_idx, decay_idx, PEAK_PSI["cpu"] * 0.4, base_cpu)
                signals[cid]["cpu_psi"] = np.maximum(signals[cid]["cpu_psi"], spill)

            lat_peak = signals[cid]["latency_ms"][~lat_idx].mean() * rng.uniform(2.5, 4.5)
            base_lat = signals[cid]["latency_ms"].copy()
            if lat_idx.any():
                lat_ramp_frac = np.clip((t[lat_idx] - t0 - latency_lag_s) / max(ramp_s, 1e-6), 0, 1)
                signals[cid]["latency_ms"][lat_idx] = base_lat[lat_idx] + lat_ramp_frac * (
                    lat_peak - base_lat[lat_idx]
                )

    frames = []
    for cid, wl in zip(container_ids, workload_types):
        s = signals[cid]
        avg60_cpu = pd.Series(s["cpu_psi"]).rolling(60, min_periods=1).mean().to_numpy()
        avg60_mem = pd.Series(s["mem_psi"]).rolling(60, min_periods=1).mean().to_numpy()
        frames.append(
            pd.DataFrame(
                {
                    "run_id": cfg["run_id"],
                    "host_id": host_id,
                    "container_id": cid,
                    "workload_type": s["workload_type"],
                    "t": t.astype("int64"),
                    "cpu_some_avg10": s["cpu_psi"],
                    "cpu_some_avg60": avg60_cpu,
                    "cpu_full_avg10": s["cpu_psi"] * 0.15,
                    "mem_some_avg10": s["mem_psi"],
                    "mem_some_avg60": avg60_mem,
                    "mem_full_avg10": s["mem_psi"] * 0.15,
                    "cpu_util_pct": s["cpu_util"],
                    "mem_util_pct": s["mem_util"],
                    "latency_ms": s["latency_ms"],
                    "is_synthetic": True,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def generate(cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["synthetic"]["seed"])
    hosts = [f"h{i}" for i in range(cfg["synthetic"]["n_hosts"])]
    all_frames = [_simulate_host(h, rng, cfg) for h in hosts]
    df = pd.concat(all_frames, ignore_index=True)
    df = df[RAW_COLUMNS].astype(DTYPES)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic PSI + latency dataset.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--out", default=None, help="Override output path")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if cfg["data_source"]["mode"] != "synthetic":
        raise SystemExit(
            "config data_source.mode is not 'synthetic' — this script only produces "
            "synthetic fallback data. Use collector/psi_reader.py on a real host."
        )

    df = generate(cfg)

    out_dir = Path(cfg["paths"]["raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"{cfg['run_id']}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[synthetic_psi_generator] wrote {len(df):,} rows -> {out_path}")
    print(f"[synthetic_psi_generator] hosts={cfg['synthetic']['n_hosts']} "
          f"containers_per_host={cfg['synthetic']['containers_per_host']} "
          f"duration_s={cfg['synthetic']['duration_s']}")


if __name__ == "__main__":
    main()
