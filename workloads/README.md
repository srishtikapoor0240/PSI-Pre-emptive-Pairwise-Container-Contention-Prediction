# workloads/

Workload definitions used to generate co-location contention. `configs/`
holds parameter sets for three workload types — CPU-bound, memory-bound, and
a mixed real service — with configurable co-location intensity.

- **Real testbed** (Linux host): these configs drive `stress-ng`/`sysbench`
  invocations and the `docker-compose`/k8s manifests in `services/`.
- **Synthetic fallback** (this dev machine): `collector/synthetic_psi_generator.py`
  uses the same three workload-type names and baseline profiles are analogous
  to these configs' intensity settings, so swapping to real data later doesn't
  change workload semantics — only where the numbers come from.

`services/` (real Nginx/Redis/MySQL manifests) is not yet built — deferred
until a real host is available, per `features.md`.
