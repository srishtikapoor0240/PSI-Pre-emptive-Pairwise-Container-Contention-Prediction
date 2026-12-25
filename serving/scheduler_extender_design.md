# Scheduler / admission-webhook integration design (Phase 4, prototype-level)

Design-level, not production-hardened. Goal: turn
the pairwise contention model into an advisory signal a Kubernetes scheduler
can consult *before* co-locating two containers, or a controller can consult
to pre-emptively migrate one *before* an already-placed pair starts jointly
contending.

## Where this plugs in

Two integration points, not mutually exclusive:

### 1. Scheduler extender (placement-time)

A [scheduler extender](https://kubernetes.io/docs/tasks/extend-kubernetes/configure-multiple-schedulers/)
registered for the `filter` and/or `prioritize` verbs:

```
kube-scheduler -> POST /filter or /prioritize -> contention-extender service
```

For a pod being scheduled onto a candidate node:
1. Extender looks up the other pods/containers already running on that node.
2. For each existing co-located container, build the pairwise feature window
   (trailing `window_s` seconds of PSI, already being collected on that node
   for other pods) between it and the incoming pod's expected workload
   profile (or, if the pod has run before, its own PSI history).
3. Call `TreeInferenceService.predict()` (serving/inference_service.py) —
   budgeted at `serving.latency_budget_ms` (20ms default), well inside a
   scheduler extender's typical ~100ms-per-request tolerance.
4. `filter`: reject the node if predicted contention probability exceeds a
   configurable threshold and a lower-risk node is available.
   `prioritize`: score nodes inversely by max predicted contention
   probability across existing co-located containers, so the scheduler
   prefers less-contentious placements when no node is contention-free.

This only helps for pods with *some* prior PSI history (a cold-start pod has
no window yet) — new/unknown workloads fall back to normal scheduling until
enough history accumulates, which is an acceptable and explicit limitation.

### 2. Admission webhook + running-pod advisory controller (runtime)

For pods already placed and running (the harder, more valuable case — this
is where "pre-emptive" earns its name): a lightweight controller polls
PSI for all running co-located pairs on each node at the same cadence as
`collector/`, feeds the trailing window through the same inference service,
and on a positive prediction:

- Emits a Kubernetes `Event` + Prometheus alert (`ContentionPredicted`) with
  the predicted lead time, so an operator or a `VerticalPodAutoscaler`/
  `descheduler` policy can act.
- Optionally triggers a `descheduler` eviction of the lower-priority
  container in the pair, giving it a chance to reschedule onto a
  less-contentious node *before* the predicted onset — the lead-time metric
  (`evaluation/metrics.py`) is exactly "how much runway does this action
  have," so eviction latency needs to stay well under the model's median
  lead-time (8.0s on synthetic_v1) to be useful.

An admission webhook alone (`ValidatingAdmissionWebhook`) is a natural fit
for a *stricter* policy: reject new pod creation on a node already flagged
`ContentionPredicted` for its existing tenants, until the alert clears.

## Data flow

```
node PSI (collector/) --window_s--> features (features/build_features.py)
                                          |
                                          v
                              TreeInferenceService.predict()
                                          |
                         proba >= decision_threshold?
                          /                          \
                   no: no-op                    yes: emit ContentionPredicted
                                                  -> extender filter/prioritize
                                                  -> or descheduler eviction
                                                  -> or admission reject
```

## Latency budget (measured, not assumed)

`serving/inference_service.py --model-type lightgbm` on synthetic_v1:

| | p50 | p95 | p99 | budget |
|---|---|---|---|---|
| Inference (`predict()`) | ~3.6ms | ~4.7ms | ~5.5ms | 20ms |
| PSI-file parse (2 files/container) | ~0.3ms | ~0.5ms | ~0.7ms | — |

Inference is ~12x the cost of parsing the PSI files it consumes, but both are
sub-10ms — the advisory signal doesn't dominate the collection pipeline it
sits on top of, and comfortably fits inside a scheduler extender's per-request
budget. Numbers are from the LightGBM model on this dev machine's synthetic
pipeline; re-measure on the real testbed once available (real PSI file I/O on
an actual Linux host will differ from this benchmark's in-memory temp-file
proxy — see `serving/inference_service.py`'s docstring).

## Not built here (explicitly out of scope for this prototype)

- Actual extender HTTP server / webhook server code (Flask/FastAPI wrapper
  around `TreeInferenceService` — small, but not written; this doc specifies
  the contract, not the implementation).
- Cold-start handling policy details (how much history is "enough").
- Multi-node / cluster-wide contention correlation (this project's framing is
  strictly pairwise-per-node).
