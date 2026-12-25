# Pre-emptive Pairwise Container Contention Prediction

Predict whether a specific pair of co-located containers is about to contend
for CPU and/or memory, using cgroup v2 Pressure Stall Information (PSI). The
goal is an early advisory signal a scheduler could use before application
latency degrades.

## Project status

The end-to-end pipeline is implemented and evaluated using a clearly labeled
synthetic PSI dataset. The Linux cgroup v2 reader is implemented but requires a
Linux host with cgroup v2 to validate against real PSI measurements. External
Alibaba trace support is an approximation derived from utilization counters;
it is not native PSI and does not contain application latency measurements.

The current synthetic LightGBM evaluation reports:

| Metric | Result |
| --- | ---: |
| Precision | 0.44 |
| Recall | 0.31 |
| F1 | 0.365 |
| ROC-AUC | 0.78 |
| Mean lead time before degradation | 6.7 s |
| Median lead time before degradation | 8.0 s |
| Events flagged within the prediction horizon | 36% |

These are initial synthetic-data results, not a production or real-host
benchmark. See [`features.md`](features.md) for completed work and next steps,
and [`docs/literature_review.md`](docs/literature_review.md) for the current
problem framing and prior-work comparison.

## Pipeline

1. **Collect:** read per-container CPU and memory PSI, or generate explicitly
   synthetic PSI records for development.
2. **Label:** identify pairwise contention only when pressure and workload
   degradation are corroborated.
3. **Engineer features:** build sliding-window CPU and memory features for each
   container pair.
4. **Train:** fit one joint classifier over both containers' resource signals.
5. **Evaluate:** report classification metrics alongside lead time before
   degradation.

The pipeline writes intermediate datasets and model artifacts under `data/`.
Generated datasets and models are excluded from this repository because some
are large; regenerate them locally by running the stages below. External trace
inputs must be obtained separately; see [`data/external/README.md`](data/external/README.md).

## Requirements

- Python 3.10 or newer
- Dependencies listed in [`requirements.txt`](requirements.txt)
- Linux with cgroup v2 for real PSI collection (optional; synthetic mode is
  available for development and testing)

## Quick start

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the synthetic-data pipeline from the repository root:

```bash
python -m collector.synthetic_psi_generator --config config/config.yaml
python -m labeling.label_contention_events --config config/config.yaml
python -m features.build_features --config config/config.yaml
python -m models.train_xgboost --config config/config.yaml
```

Run the tests:

```bash
python -m pytest tests/
```

The collector, labeler, feature builder, and model trainer can be run
independently. Configuration and tunable thresholds live in `config/`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `collector/` | Shared records, synthetic PSI generator, real PSI reader, and external trace adapter |
| `labeling/` | Pairwise contention-event labels |
| `features/` | Sliding-window pairwise feature engineering |
| `models/` | Training and shared train/evaluation utilities |
| `baselines/` | Usage-forecasting baseline implementations |
| `evaluation/` | Classification metrics, lead-time metrics, and ablation code |
| `serving/` | Inference wrapper and scheduler integration design |
| `testbed/`, `workloads/` | Test environment setup and workload configurations |
| `tests/` | Focused unit tests for the pipeline |
| `config/` | Synthetic and external-trace pipeline configurations |

## Scope and limitations

- The prediction target is a discrete contention event for a particular pair,
  not a continuous resource-usage forecast.
- CPU and memory pressure are modeled jointly by one classifier.
- Synthetic data is for development and must not be presented as real-host
  measurements.
- The scheduler integration is a prototype design, not a production-ready
  scheduler plugin.
