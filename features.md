# Features — AI-Based Container Resource Conflict Prediction

Each item is a concrete unit of work mapped to its module and phase. Checkboxes
track status; keep this file updated as the detailed implementation backlog.

Environment note: dev machine is Windows (win32), not Linux, so `/sys/fs/cgroup/*/*.pressure`
does not exist on the original development host. Everything below is built
against a **synthetic PSI generator** first (clearly labeled as synthetic
everywhere it appears), with the real
collector (`collector/psi_reader.py`) implemented but only runnable on an actual Linux
host with cgroup v2. Swapping synthetic → real is a config change, not a rewrite.

## Phase 1 — Characterize co-location contention via PSI

- [x] Repo scaffold (Section 8 layout) with per-module README
- [x] `testbed/` — setup script; checks for real cgroup v2 PSI, falls back to synthetic
      with an explicit warning (does not silently fake numbers)
- [x] `workloads/configs/` — CPU-bound, memory-bound, and mixed-service workload
      definitions with configurable co-location intensity
- [ ] `workloads/services/` — real docker-compose/k8s manifests for Nginx/Redis/MySQL
      (deferred until a real host is available; not needed for synthetic path)
- [x] `collector/schema.py` — shared record schema for raw PSI + latency data
- [x] `collector/synthetic_psi_generator.py` — synthetic fallback: simulates per-container
      cpu.pressure/memory.pressure + latency for co-located pairs, with causal lag
      (pressure rises before latency degrades) so lead-time is measurable later
- [ ] `collector/psi_reader.py` — real `/sys/fs/cgroup/<container>/{cpu,memory}.pressure`
      reader (implemented, untested — needs a real Linux host to validate)
- [ ] `collector/prometheus_client.py` — cAdvisor/Prometheus scrape path (real-host only)
- [x] Raw dataset artifact written to `data/raw/` (versioned by run-id) — 24 hosts x 4
      containers x 5400s = 518,400 rows

## Phase 1b — Labeling

- [x] `labeling/label_contention_events.py` — threshold crossing (PSI `some avg10` over a
      calibrated percentile) + degradation-confirmation (latency exceeds baseline within a
      confirm window) + raw-utilization cross-check (rules out "host was just busy") +
      pair-corroboration (partner must also show sustained elevated pressure, or the event
      isn't attributed to that pair — see note below)
- [x] Unit tests for label construction logic (`tests/test_labeling.py`, 8 tests)
- [x] Labeled dataset artifact written to `data/labeled/`

**Bug found and fixed during this build:** the first version of pairwise attribution
broadcast any container's own confirmed event to *every* co-located pair containing it,
not just the actual contending partner — on a 4-container host, 2 of every 3 "positive"
pairs were spurious. This diluted the label signal and capped model AUC at ~0.58-0.62.
Adding the corroboration check (partner must show sustained co-elevation) fixed it;
positive rate dropped from ~14% to ~1.8% (much more realistic for genuine pairwise
contention) and held-out AUC rose to 0.78.

## Phase 2 — Design pre-emptive pairwise contention model

- [x] `features/build_features.py` — sliding-window features per container pair (rolling
      mean/var, slopes, first-order diffs) over configurable window (20s, 1s stride)
- [x] Unit tests for feature engineering / sliding-window correctness (`tests/test_features.py`, 4 tests)
- [x] `models/common.py` — shared train/eval plumbing, config loading, host-level
      train/val/test split (avoids leakage from overlapping sliding windows)
- [x] `models/train_xgboost.py` — gradient-boosted trees classifier (**first working
      model**, LightGBM engine by default — joint CPU+memory features, single model, not
      two independent ones). Val-tuned decision threshold. Current result (synthetic_v1):
      precision 0.44, recall 0.31, F1 0.365, ROC-AUC 0.78, mean lead-time 6.7s, median 8.0s,
      detection rate 36%.
- [ ] `models/train_lstm.py` — LSTM/GRU sequence model (deferred: needs PyTorch install;
      pipeline is structured so this slots in against the same feature/label artifacts)

## Phase 3 — Benchmark against usage-forecasting baselines

- [ ] `baselines/train_arima.py` — ARIMA on raw CPU%/memory% utilization
- [ ] `baselines/train_plain_lstm.py` — plain LSTM on raw utilization (no PSI, no pairing)
- [ ] Comparative evaluation report vs. both baselines

## Phase 2b/3 — Evaluation

- [x] `evaluation/metrics.py` — precision/recall/F1 **and** lead-time-before-degradation
      (seconds of advance warning; this is the metric that proves the "pre-emptive" claim)
- [x] Unit tests for metrics, especially lead-time (`tests/test_metrics.py`, 6 tests)
- [ ] `evaluation/ablation.py` — joint CPU+memory vs. CPU-only vs. memory-only, to back the
      "joint coupling" novelty claim with evidence
- [ ] Repeat features/model/evaluation against external public trace (Google Cluster Data
      2019 and/or Alibaba Cluster Trace) resampled to approximate PSI — explicitly labeled
      as an approximation, not native PSI

## Phase 4 — Scheduler-integrable advisory signal

- [ ] `serving/inference_service.py` — lightweight inference wrapper with an explicit,
      measured latency budget
- [ ] `serving/scheduler_extender_design.md` — design doc for K8s scheduler
      extender/admission webhook integration (prototype-level)
- [ ] Benchmark inference overhead against PSI-collection cost itself

## Docs

- [x] `README.md` — human-facing project overview
- [ ] `docs/literature_review.md` — ported from Review-1 doc
- [ ] `docs/evaluation_report.md` — consolidated Review-2/final comparison table
      (signal source / timing / granularity / resource coupling: reviewed lit vs. this project)

## Project guardrails

- Per-container PSI only, never machine-wide, even in synthetic data
- CPU and memory pressure always modeled jointly (one model, joint features), never as
  two independent models "for simplicity"
- Target is always a discrete pairwise contention event, never a continuous usage curve
- No label without both a PSI threshold crossing **and** confirmed latency/throughput
  degradation
- Always report lead-time-before-degradation next to F1
