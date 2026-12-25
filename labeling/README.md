# labeling/

Turns raw PSI/latency data into pairwise contention-event labels
(`data/labeled/<run_id>_events.parquet`). This is the module the whole
project's data quality rests on — see `label_contention_events.py`'s
docstring for the full rules, summarized here:

1. **Threshold crossing** — a container's own PSI (`some_avg10`) rises above
   a percentile calibrated on its own series (not a fixed global number).
2. **Degradation confirmation** — that container's latency must exceed
   `latency_degradation_factor` x its rolling baseline within
   `confirm_window_s` seconds, or the crossing is discarded.
3. **Utilization cross-check** — if raw utilization was already saturated,
   it's plain overload, not contention; discarded.
4. **Pair corroboration** — a confirmed event is only attributed to a
   specific co-located pair (A, B) if the partner ALSO shows sustained
   elevated pressure around the same time. Without this, any container's
   solo event gets broadcast to every pair it belongs to on the host, which
   is wrong on hosts with >2 containers (found and fixed during this build —
   see the top-level README).

## Run standalone

```bash
python -m labeling.label_contention_events --config config/config.yaml
pytest tests/test_labeling.py
```
