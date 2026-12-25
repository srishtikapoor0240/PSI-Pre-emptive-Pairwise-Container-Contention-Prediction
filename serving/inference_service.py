"""Lightweight inference wrapper (Phase 4) — the advisory signal a scheduler
extender/admission webhook would call.

Wraps a trained model (LightGBM/XGBoost bundle, or the LSTM checkpoint)
behind a single `predict()` call, with an explicit, MEASURED latency budget
(`serving.latency_budget_ms` in config, default 20ms) — CLAUDE.md Section 6:
"state and measure it, this is a load-bearing claim."

Also benchmarks inference cost against the cost of PSI collection itself
(parsing a cgroup v2 `*.pressure` file), to show the advisory signal doesn't
dominate the pipeline it feeds off of.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from collector.psi_reader import _parse_pressure_file
from models.common import feature_columns, load_config, load_features


class TreeInferenceService:
    """Wraps the LightGBM/XGBoost bundle produced by models/train_xgboost.py."""

    def __init__(self, model_path: str | Path):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]
        self.decision_threshold = bundle["decision_threshold"]

    def predict(self, feature_row: pd.Series | dict) -> dict:
        x = pd.DataFrame([feature_row])[self.feature_columns]
        proba = float(self.model.predict_proba(x)[0, 1])
        return {"proba": proba, "contending": proba >= self.decision_threshold}


def _percentiles(latencies_ms: np.ndarray) -> dict:
    return {
        "mean_ms": float(latencies_ms.mean()),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "max_ms": float(latencies_ms.max()),
    }


def benchmark_inference(service: TreeInferenceService, sample_rows: pd.DataFrame, n_calls: int, warmup: int = 20) -> dict:
    rows = sample_rows.sample(n=min(n_calls, len(sample_rows)), replace=n_calls > len(sample_rows), random_state=0)
    for _, row in rows.iloc[:warmup].iterrows():
        service.predict(row)  # first calls pay one-off import/JIT cost, excluded from the measured stats

    latencies = np.zeros(len(rows))
    for i, (_, row) in enumerate(rows.iterrows()):
        start = time.perf_counter()
        service.predict(row)
        latencies[i] = (time.perf_counter() - start) * 1000.0
    return _percentiles(latencies)


def benchmark_psi_collection(n_calls: int) -> dict:
    """Emulate the cost of reading + parsing ONE container's PSI files (the
    thing the model consumes), using a real cgroup v2-formatted temp file, so
    the two numbers are apples-to-apples: cost of the signal vs. cost of
    acting on it. Two files are read per container in the real collector
    (cpu.pressure + memory.pressure); this benchmarks one, doubled below."""
    content = (
        "some avg10=4.20 avg60=3.10 avg300=1.05 total=182991\n"
        "full avg10=0.60 avg60=0.40 avg300=0.10 total=22193\n"
    )
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cpu.pressure"
        path.write_text(content)

        latencies = np.zeros(n_calls)
        for i in range(n_calls):
            start = time.perf_counter()
            _parse_pressure_file(path)
            _parse_pressure_file(path)  # cpu.pressure + memory.pressure per container
            latencies[i] = (time.perf_counter() - start) * 1000.0
    return _percentiles(latencies)


def main():
    parser = argparse.ArgumentParser(description="Benchmark the inference service against a latency budget.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model-type", default="lightgbm", choices=["lightgbm", "xgboost"])
    parser.add_argument("--n-calls", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_path = Path(cfg["paths"]["models_dir"]) / f"{cfg['run_id']}_{args.model_type}.joblib"
    service = TreeInferenceService(model_path)

    feats = load_features(cfg)
    cols = feature_columns(feats)
    sample_rows = feats[cols]

    print(f"[inference_service] benchmarking {args.n_calls} single-row predict() calls...")
    inference_bench = benchmark_inference(service, sample_rows, args.n_calls)

    print(f"[inference_service] benchmarking {args.n_calls} PSI-file parse calls (2 files/container)...")
    psi_bench = benchmark_psi_collection(args.n_calls)

    budget_ms = cfg["serving"]["latency_budget_ms"]
    within_budget = inference_bench["p99_ms"] < budget_ms

    results = {
        "inference": inference_bench,
        "psi_collection": psi_bench,
        "latency_budget_ms": budget_ms,
        "within_budget_p99": within_budget,
        "inference_vs_collection_ratio_p50": inference_bench["p50_ms"] / max(psi_bench["p50_ms"], 1e-6),
    }

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / f"{cfg['run_id']}_serving_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"[inference_service] p99={inference_bench['p99_ms']:.3f}ms vs budget={budget_ms}ms "
          f"-> {'PASS' if within_budget else 'FAIL'}")
    print(f"[inference_service] results -> {out_path}")


if __name__ == "__main__":
    main()
