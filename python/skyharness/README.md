# Skyharness

Preemption-safe, cost-bounded sweep orchestration for long-horizon RL post-training research.

Skyharness lets you `skyharness run sweep.yaml` and walk away — guaranteed teardown of every provisioned GPU instance and attached volume, guaranteed cost ceiling per sweep, guaranteed recovery if a spot instance is preempted mid-run.

This is the M1 P0 skeleton: YAML schema, provisioner skeleton, sqlite control plane, and mandatory teardown. The production-grade machinery (streaming logs to S3, heartbeat + automatic recovery, sweep mode, 1000-lifecycle simulation gate in CI) is scheduled for M3-M5 per `../../ROADMAP.md`.

## Status

| Component | Status | Spec |
|---|---|---|
| YAML schema (Pydantic) | M1 P0 ✅ | `skyharness/spec.py` |
| State-machine engine | M1 P0 ✅ | `skyharness/state.py` |
| Sqlite control plane | M1 P0 ✅ | `skyharness/state.py` |
| Vast.ai REST client wrapper | M1 P0 ✅ | `skyharness/provisioner.py` |
| Mock provisioner (for tests) | M1 P0 ✅ | `skyharness/mock.py` |
| `skyharness run / status / teardown` CLI | M1 P0 ✅ | `skyharness/cli.py` |
| Mandatory teardown (try/finally) | M1 P0 ✅ | `skyharness/runner.py` |
| Streaming logs to S3 | M3 ⏳ | — |
| Heartbeat + automatic recovery | M3 ⏳ | — |
| Sweep mode (matrix fan-out) | M4 ⏳ | — |
| Cost-bound contract enforcement | M4 ⏳ | — |
| Orphan-volume reaper | M4 ⏳ | — |
| 1000-lifecycle CI simulation gate | M5 ⏳ | — |

## Falsifiable engineering claims (M5-M6 deliverable)

- ≥95% successful completion on a 64-run sweep with simulated 20% preemption rate.
- Zero orphaned volumes across 1000 simulated lifecycles.
- ≥30% wall-clock cost reduction vs. SLURM / W&B sweeps / Ray on Vast clusters.

These claims become the Paper 6 (`skyharness`) submission to MLSys 2028 — or fold into Paper 5 as a major section. Decision deferred to M6 per `../../ROADMAP.md`.

## Quick start (M1 skeleton)

```sh
cd python/skyharness
pip install -e .[dev]

# Validate a sweep spec
skyharness validate sweep.example.yaml

# Dry-run (uses the mock provisioner, no real vast.ai calls)
skyharness run sweep.example.yaml --dry-run

# Inspect the control plane
skyharness status

# Tear down a sweep (idempotent)
skyharness teardown <sweep-id>
```

## Why a separate package?

- Skyharness is research-grade infrastructure that other groups can use without touching lmadapt's algorithmic core.
- Cleanly separates Python orchestration deps (pydantic, typer, boto3, requests) from the Rust workspace.
- Has its own ruff/mypy strict config and test suite.
