# baselines/

Not yet built — see `features.md` Phase 3.

Will hold `train_arima.py` (ARIMA on raw CPU%/memory% utilization) and
`train_plain_lstm.py` (plain LSTM on raw utilization, no PSI, no pairing),
run through the same `evaluation/metrics.py` harness as `models/` so results
are directly comparable. These are usage-forecasting baselines (Group
B.4-style) — the point is to show the pairwise-PSI-contention approach beats
predicting raw usage curves, not to build a good usage forecaster.
