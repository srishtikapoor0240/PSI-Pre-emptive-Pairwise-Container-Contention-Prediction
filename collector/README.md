# collector/

Produces the raw PSI + latency dataset (`data/raw/<run_id>.parquet`), schema
defined once in `schema.py` and shared by both paths below.

- `synthetic_psi_generator.py` — **the path currently in use.** Simulates
  per-container cpu/memory PSI + latency for co-located containers, with
  contention episodes (ramp -> hold -> decay) and explicit cross-resource
  coupling (memory pressure episodes also raise CPU pressure, modeling
  page-cache eviction -> CPU stall). Every row is tagged `is_synthetic=True`.
- `psi_reader.py` — real `/sys/fs/cgroup/<container>/{cpu,memory}.pressure`
  reader. Only runs on a real Linux host with cgroup v2 PSI; untested here
  since this dev machine doesn't have one. Same output columns as the
  synthetic path, so downstream stages don't change when you swap to it.
- `prometheus_client.py` — not yet built (cAdvisor/Prometheus scrape path,
  real-host only, deferred — see `features.md`).

## Run standalone

```bash
python -m collector.synthetic_psi_generator --config config/config.yaml
# real host only:
python -m collector.psi_reader /sys/fs/cgroup/system.slice/docker-<id>.scope
```
