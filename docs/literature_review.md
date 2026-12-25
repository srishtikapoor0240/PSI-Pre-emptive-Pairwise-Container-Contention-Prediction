# Literature Review

**Status note:** the original Review-1 document is not present in this
repository. This is a qualitative summary of two close comparisons and the
three novelty axes used for the current project framing. If the full Review-1
text becomes available, replace this file's prior-work section with its
complete content rather than this summary.

## Problem

Containers co-located on a shared host contend for CPU and memory even when
each one, in isolation, looks well within its resource limits — contention is
an emergent property of *co-location*, not a property either container
exposes on its own. Reactive schedulers only see this after an SLO is
already violated (elevated latency, dropped throughput). The goal of this
project is a **pre-emptive** signal: predict, a few seconds ahead, whether a
*specific pair* of co-located containers is about to jointly contend, so a
scheduler can act before degradation occurs rather than after.

## Prior work

### Li et al. (2024) — custom scheduling-latency metric

Uses a custom "scheduling latency" metric to estimate host-level resource
risk. Two properties distinguish it from this project:

- **Signal**: a bespoke proxy metric, not cgroup v2 PSI.
- **Granularity**: host-level risk, not a *pairwise* signal between two named
  containers — it doesn't answer "will A and B specifically contend."

### vPALs (2024) — machine-wide PSI, single-app latency

Closer to this project in that it does use PSI, but differs on two axes:

- **Granularity**: machine-wide PSI aggregated across the whole host, not
  per-container PSI read from each container's own cgroup.
- **Resource coupling**: evaluates CPU pressure driving single-application
  latency and explicitly **discards memory-PSI as "too weak"** a signal —
  i.e., it does not attempt joint CPU+memory modeling.

## Novelty framing (do not lose this while reading results)

This project differs from both prior works on three axes simultaneously —
losing any one of them weakens the novelty claim:

| Axis | This project | Li et al. 2024 | vPALs 2024 |
|---|---|---|---|
| Signal source | Per-container cgroup v2 PSI (`cpu.pressure`, `memory.pressure`) | Custom scheduling-latency metric | Machine-wide PSI |
| Framing | Pairwise, pre-emptive classification ("will A and B jointly contend in the next N seconds?") | Host-level risk estimate | Single-app latency prediction |
| Resource coupling | CPU + memory modeled **jointly** (one model, joint features) — see `evaluation/ablation.py` | N/A | CPU only; memory-PSI explicitly discarded as too weak |

The ablation study in `evaluation/ablation.py` (joint vs. CPU-only vs.
memory-only; results in `docs/evaluation_report.md`) exists specifically to
give evidence for the "joint coupling beats single-resource" half of this
claim, rather than asserting it — vPALs asserted the opposite (memory-PSI
too weak to bother with) without running the joint-vs-single comparison this
project runs.

## What this review could not verify

Because the original Review-1 source text was unavailable in this
environment, the following are *not* included here and should be added from
the source document if it is recovered:

- Full citation details (venue, authors beyond the surname, DOI) for Li et
  al. 2024 and vPALs 2024.
- Any additional prior work surveyed in Review-1 beyond these two
  closest-comparison papers.
- Direct quotes or reported numbers (F1, latency figures, etc.) from either
  prior work, for a numeric side-by-side rather than a qualitative one.

The qualitative comparison table above records the current novelty framing,
but a final submission should reconcile this file against the actual Review-1
document rather than relying solely on this summary.
