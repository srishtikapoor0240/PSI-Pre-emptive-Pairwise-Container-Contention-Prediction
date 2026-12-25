# serving/

Not yet built — see `features.md` Phase 4.

Will hold `inference_service.py` (lightweight inference wrapper with a
measured, explicit latency budget) and `scheduler_extender_design.md` (design
doc for a K8s scheduler extender / admission webhook, prototype-level). The
inference overhead will be benchmarked against the cost of PSI collection
itself, to show the advisory signal is genuinely lightweight.
