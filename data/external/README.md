# data/external/ — Alibaba Cluster Trace 2018 sample

`container_usage_sample.csv` is a **real** prefix of the public Alibaba
Cluster Trace 2018 `container_usage.csv` — NOT synthetic, NOT fabricated.

## Provenance

- Source: `http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/container_usage.tar.gz`
  (linked from https://github.com/alibaba/clusterdata, `cluster-trace-v2018/fetchData.sh`)
- The full file is a **gzip-compressed tar containing one ~176GB CSV** —
  downloading it in full isn't practical in this environment.
- Fetched instead: an HTTP range request for the first 400MB of the `.tar.gz`
  (`curl -r 0-419430399 <url>`; the connection reset after ~268MB actually
  transferred — kept as-is rather than retried), streamed through
  `zlib.decompressobj` tolerating truncation, which yields ~1.6GB of
  decompressed tar data. The tar header for `container_usage.csv` (GNU
  base-256 size field) was parsed to locate the member's content start, then
  the first 1GB of that content was read and split on newlines, dropping the
  final (possibly partial) line.
- An earlier, smaller pass (40MB range -> ~1.4M rows) was tried first and
  found to yield too few genuine pairwise contention events (1-7 depending on
  corroboration strictness) to evaluate a classifier meaningfully — this
  larger pull replaces it.
- Result: **24,444,265 real rows**, columns
  `container_id, machine_id, time_stamp, cpu_util_percent, mem_util_percent,
  cpi, mem_gps, mpki, net_in, net_out, disk_io_percent` (schema per
  `cluster-trace-v2018/schema.txt`), spanning many more machines and a wider
  timestamp range than the first pass. `container_usage_sample.csv` is
  gitignored (1GB) — see "Regenerate" below to recreate it.

## What this is NOT

- Not the full trace (a ~0.02% byte-range prefix of one file in the release).
- Not native PSI — this trace predates PSI-based collection; `collector/external_trace_adapter.py`
  derives an approximate pseudo-PSI signal from `cpu_util_percent`/`mem_util_percent`.
- Not a latency trace — there's no service-level latency column here; the
  adapter substitutes `cpi` (cycles-per-instruction) as a compute-stall proxy
  for the labeling logic's degradation-confirmation step.

All of the above is intentional: external-trace PSI is an approximation, not
the real thing. See `collector/external_trace_adapter.py`'s module docstring
for the exact transform.

## Regenerate / extend this sample

```bash
curl -r 0-<N> "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/container_usage.tar.gz" -o partial.tar.gz
# then decompress-tolerating-truncation and strip the tar header — see git history
# of this file / collector/external_trace_adapter.py for the exact steps.
```

Fetching a larger prefix (or the full 29GB file, on a machine with the
bandwidth/disk for it) would only improve machine/container coverage — the
adapter code does not change.
