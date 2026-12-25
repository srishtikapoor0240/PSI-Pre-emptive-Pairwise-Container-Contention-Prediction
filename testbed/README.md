# testbed/

Provisioning + PSI-availability check for the live benchmarking harness.

On a real Linux host with cgroup v2 + Kind/Minikube, `setup.sh` brings up the
cluster and verifies PSI is exposed (`cat /sys/fs/cgroup/*/cpu.pressure`).

On this dev machine (Windows), PSI isn't available, so the whole pipeline
runs against `collector/synthetic_psi_generator.py` instead — see the
top-level README. `setup.sh` still runs the availability check first and
tells you which path you're on.

## Run standalone

```bash
bash testbed/setup.sh
```
