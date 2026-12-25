# evaluation/

- `metrics.py` — precision/recall/F1 (`classification_metrics`) and
  **lead-time-before-degradation** (`lead_time_before_degradation`): for each
  confirmed contention event, how many seconds before onset did the model
  first flag that pair as positive. This is the metric that actually
  demonstrates the "pre-emptive" claim — always report it next to F1, never
  substitute F1 alone. Heavily unit-tested since
  off-by-one errors on the horizon window are easy to introduce silently.
- `ablation.py` — not yet built (joint CPU+memory vs. CPU-only vs.
  memory-only, to back the joint-coupling novelty claim with evidence — see
  `features.md`).

## Run standalone

```bash
pytest tests/test_metrics.py
```
