# features/

Builds the sliding-window feature matrix (`data/features/<run_id>_features.parquet`)
consumed by `models/`.

For every co-located pair on a host, at every timestep (stride `step_s`),
computes rolling mean/var/slope/first-order-diff over the trailing `window_s`
seconds for BOTH containers' CPU and memory PSI, utilization, and latency —
joint by construction (one feature matrix per pair spanning both resources
and both containers, not separate per-resource models).

Label join: `label(t) = 1` iff a confirmed contention event's onset falls in
`(t, t + horizon_s]` for that exact pair — this is where the "predict N
seconds ahead" framing is actually applied (labeling.py only marks onsets;
the horizon is a single config value used here, not duplicated logic).

## Run standalone

```bash
python -m features.build_features --config config/config.yaml
pytest tests/test_features.py
```
