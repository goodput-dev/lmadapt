# Roadmap

A 12-month formal roadmap for lmadapt: a state-of-the-art, best-in-industry framework for psychometric-driven LLM training and evaluation, plus the academic research that flows from it.

Paper artifacts live in the sibling repository [`../lmadapt-paper/`](../lmadapt-paper/). Code, the experiment harness (Skyharness), and reproducibility scripts live here.

## North star

> Bring real psychometrics (multidimensional IRT, Fisher-information selection, item-level discrimination tracking) and industry-grade cloud orchestration into the LLM RL-post-training stack — and ship a framework the community actually uses.

## Research portfolio

| # | Working title | One big insight | Falsifiable claim | Target venue |
|---|---|---|---|---|
| 1 | *Calibrate Once, Train Anywhere* | Item discrimination `a_i` transfers across LLMs; calibrate once on a panel, drive D-optimal selection in any new RLVR loop | ≥1.5× sample-efficiency over scalar pass-rate / variance / value-model selectors on Qwen2.5-7B + Llama-3.1-8B; ablating `a_i` (1PL/Rasch) erases ≥60% of the gain | ICLR 2027 / NeurIPS 2027 |
| 2 | *Multi-Skill RLVR via MIRT* | Per-skill θ diverges fast; MIRT with sparse Q allocates rollouts where the model is weak | ≥30% reduction in max-min cross-skill regression vs. AdaCuRL / SEC at matched mean accuracy | NeurIPS 2027 |
| 3 | *Discrimination Decay* | When the policy starts hacking a prompt, `a_i` collapses before reward saturates | ≥200 GRPO-step lead time over reward saturation, with precision/recall competitive with energy-loss at ≥10× lower compute | NeurIPS SafeML / ICLR Safe & Trustworthy |
| 4 | *Kalman-IRT* | Forgetting under RL is Kalman drift on per-skill θ; replay budget = posterior variance | Recover code + safety regression without sacrificing math gains, beating AdaCuRL heuristic replay | NeurIPS 2027 / ICLR 2028 |
| 5 | *lmadapt: System Paper* | Unified framework with psychometric primitives + cloud-native orchestration | Reproducing Papers 1–4 needs ≤200 LOC of `lmadapt` config per paper | NeurIPS D&B / EMNLP Demo |
| 6 | *Skyharness* (candidate) | Preemption-safe, cost-bounded sweep orchestration is itself research | ≥95% sweep completion at ≥30% lower cost than SLURM / W&B / Ray under 20% preemption; zero orphaned volumes across 1000 lifecycles | MLSys 2028 (or fold into Paper 5) |

## Engineering tracks (run in parallel with the papers)

These are not "nice to have" — they are what make lmadapt credible to industry users and reproducible for reviewers.

- **Track A — Code quality.** `clippy -- -D warnings`, `cargo deny check`, `cargo audit`; Python `ruff` strict, `mypy --strict` clean, `pytest --cov ≥85%`. Pre-commit hooks.
- **Track B — Test pyramid.** Unit, property-based (proptest / Hypothesis), integration (deterministic), golden-file traces, stateful proptest on the Skyharness state machine.
- **Track C — Performance & observability.** `criterion` benchmarks at 10K / 100K / 1M items; OpenTelemetry traces; Prometheus metrics endpoint on the server crate; Grafana dashboards as JSON.
- **Track D — Documentation.** MkDocs site (scaffolded under `documentation/`); rustdoc + Sphinx; per-paper case studies.
- **Track E — Releases & community.** semver, release-please, signed releases; PyPI wheels (Linux x86_64 / aarch64, macOS arm64); conda-forge feedstock.
- **Track F — Cloud harness (Skyharness).** First-class engineering AND research artifact. See [Skyharness spec](#skyharness-spec) below.
- **Track G — Reproducibility.** Per-figure script + commit-SHA-pinned parquet in `../lmadapt-paper/paper-N-*/`; Hetzner public bucket; Hugging Face model collection mirror.

## Formal 12-month plan

Read top-to-bottom for time, left-to-right for what's happening in parallel.

| Month | Research milestone | Algorithm / paper code | Skyharness / infra | Code quality / docs | Release |
|---|---|---|---|---|---|
| **M1** | Paper 1 outline drafted | P0 #1 (`fit_theta` ✅), #2 (scale ✅), #3 (probe split ✅), #4 (item_id round-trip ✅), #5 (JSONL trace ✅), #6 (dead guard ✅), #7 (repro test ✅) | ✅ YAML schema, provisioner skeleton, sqlite control plane, mandatory teardown — see `python/skyharness/` | Clippy + ruff + mypy strict on ✅; pre-commit ✅; codecov in CI ✅ | License check; release-please bootstrap ✅ |
| **M2** | Synthetic MMLE proof-of-correctness | P0 #3–#5, #7; P1 #9 prototype | State machine + mandatory teardown; 60-sec real-vast smoke in CI | MkDocs concepts; rustdoc/Sphinx | v0.1.0 |
| **M3** | Calibration panel inference (~30 models); `(a, b)` artifact on Hetzner | P1 #9 full, #10 | Heartbeat + recovery; streaming logs to S3 | "Calibrate a panel" recipe | v0.2.0; conda-forge stub |
| **M4** | Transfer test (panel-MMLE beats panel-mean pass rate) | P1 #11, #12, #13 | Sweep mode; cost-bound contract; orphan-reaper cron | Property tests; criterion benches | v0.3.0 |
| **M5** | Paper 2 MIRT prototype on synthetic; baselines | P1 #14; P2 #18 prototype | 1000-lifecycle simulation gate in CI | ≥85% coverage gate | v0.4.0 |
| **M6** | Paper 1 main RLVR sweep launches | P1 #14, #15, #16, #17 polish | Production-grade; per-run cost reports | All adapters documented | v0.5.0 |
| **M7** | Sweep completes; OOD eval; Paper 1 figures | Paper 1 figure scripts | Skyharness write-up decision | Paper 1 case study | v0.6.0; PyPI release |
| **M8** | Paper 1 + Paper 5 internal review | Paper 2 P2 #18 wired; multi-skill sweep | Sweep #2 running | Doc-site polish | v0.7.0 |
| **M9** | **Submit Paper 1 (ICLR 2027) + Paper 5 (NeurIPS D&B / EMNLP Demo)** | Paper 2 sweep; Paper 3 benchmark scoped | — | ICLR reproducibility audit | **v1.0.0 (stable API)** |
| **M10** | Paper 2 sweep completes; Paper 3 prototype | Paper 3 P2 #19 wired | — | First community PR triage | v1.1.0 |
| **M11** | Paper 3 hacking benchmark complete; Paper 2 writeup | Paper 3 figures; Paper 4 prototype | — | — | v1.2.0 |
| **M12** | Paper 2 internal review; Paper 3 draft; **Submit Paper 2 (NeurIPS 2027)** | — | Skyharness paper draft if pursued | — | — |

## KPIs

| Track | KPI | M12 target |
|---|---|---|
| Research | Top-venue submissions | Papers 1, 5 submitted; Paper 2 submitted; Paper 3 in draft |
| Algorithm | MMLE convergence on synthetic | RMSE ≤ 0.1 on `(a, b)` recovery at n=500 |
| Algorithm | Anchor claim | ≥1.5× sample efficiency over best baseline |
| Harness | Sweep reliability | ≥95% completion on 64-run sweep w/ 20% preemption |
| Harness | Cost discipline | Zero orphaned volumes across 1000 simulated lifecycles |
| Code quality | Coverage | ≥85% line, ≥75% branch |
| Code quality | CI gate | clippy / ruff / mypy / cargo audit all clean |
| Performance | Selection p95 | <500 ms for 1M-item bank |
| Releases | Stable API | v1.0.0 on PyPI + crates.io |

## Dependencies

```
P0 #1 fit_theta ──┬─► P1 #9 MMLE (Paper 1 core)
                  ├─► P1 #10 Bayesian θ
                  └─► P2 #18 MIRT (Paper 2)
P1 #9 MMLE  ──────┬─► Paper 1 anchor claim
                  ├─► P2 #19 sliding-window a (Paper 3)
                  └─► P2 #20 Kalman-IRT (Paper 4)
P0 #8 Skyharness skeleton ──► P1 #15 production ──► all sweeps
P1 #11 TRL callback ─────────► Papers 1–4 training loop close
P1 #13 importers ────────────► Papers 1–4 data
P1 #14 baselines  ───────────► Papers 1, 2, 4 head-to-heads
```

## P0 / P1 / P2 punch list (anchored to file paths)

### P0 — blocks any experiment (M1–M2)

1. **`fit_theta` MAP/Bayesian update** at `crates/lmadapt-types/src/competence.rs:52` (replace manual setter).
2. **Unify difficulty scale** between `crates/lmadapt-judge/src/calibrator.rs:149` and `crates/lmadapt-select/src/scorer.rs:25`.
3. **Probe-set enforcement** — add `Item.split` to `crates/lmadapt-types/src/item.rs`; filter in `policy.rs::score_all_items`.
4. **`item_id` round-trip** in `crates/lmadapt-server/src/http/reward.rs` and the TRL `TrainerCallback`.
5. **Selection-decision JSONL log** — persist the currently-discarded `probability` at `crates/lmadapt-select/src/policy.rs:307`.
6. **✅ Delete dead loop guard** at `crates/lmadapt-select/src/policy.rs:245-253`.
7. **✅ End-to-end reproducibility test** at `crates/lmadapt-select/tests/integration_reproducibility.rs` (same seed → identical selection across processes + JSONL trace round-trip).
8. **✅ Skyharness skeleton** at `python/skyharness/` — YAML schema (Pydantic), MockProvisioner + VastProvisioner, sqlite-backed ControlPlane with WAL, SweepRunner with mandatory try/finally teardown, `skyharness {run,validate,status,teardown}` CLI. 17 unit/integration tests cover the state machine + mandatory-teardown contract under happy path, cost-bound rejection, idempotent teardown, and destroy-failure scenarios.

### P1 — blocks submission (M3–M6)

9. **Joint MMLE for `(a_i, b_i)`** — new `crates/lmadapt-irt` for online use; `py-irt` shell-out for offline calibration + item-fit diagnostics.
10. **Bayesian θ posterior** with proper 95% CIs.
11. **Real TRL `TrainerCallback`** at `python/lmadapt/adapters/trl_callback.py`.
12. **`adapters/lm_eval.py`** — documented but missing.
13. **Item-bank importers**: MATH-500, GSM8K, MMLU-Pro, HumanEval, BigCodeBench, MBPP+, IFEval, GPQA, AIME-2024/2025, DeepScaleR.
14. **Baseline policies as `trait Policy`** impls: Random, FixedCurriculum, RHO-Loss, LESS, AdaRFT, VCRL, PCL.
15. **Skyharness production-grade**: streaming logs, heartbeat + recovery, sweep mode, cost-bound contract, 1000-lifecycle simulation in CI.
16. **Robust LLM-output parsing** — replace `extract_json` in `calibrator.rs:310`.
17. **Capability report CLI** — `lmadapt-cli report --model X --checkpoints A,B`.

### P2 — required for Papers 2–4 (M5–M10)

18. **Multidimensional IRT** — multi-dim θ vector + sparse Q-matrix. (Paper 2.)
19. **Online sliding-window MMLE for `a_i`.** (Paper 3.)
20. **Kalman state on per-skill θ.** (Paper 4.)
21. **Anchor-item linking across checkpoints.**
22. **Item-family rotation.** (`RotationPolicy` type exists but is unused in selection.)

## Skyharness spec

A Python orchestrator: `skyharness run sweep.yaml` and walk away — guaranteed teardown, guaranteed cost ceiling, guaranteed preemption recovery.

**Components**

1. **Provisioner.** Vast.ai REST client (search + create + ssh-key + image). Interruptible (spot) and on-demand. Cost-per-hour ceiling, max-hours per run, DLPerf / GPU / region filters.
2. **Stager.** Code: `git archive @SHA | ssh tar -x`. Data: rclone / boto3 from Hetzner. KV cache pre-warm where applicable.
3. **State machine.** Typed states: `PROVISIONING → STAGING → RUNNING → CHECKPOINTING → DONE | INTERRUPTED → RECOVERY`. Persisted to sqlite control plane so the orchestrator can crash and resume.
4. **Heartbeat.** Vast instance writes `(step, theta, db_checksum)` to S3 every N seconds; missed heartbeats → mark `INTERRUPTED` → trigger recovery.
5. **Recovery.** New instance, `rclone sync` last checkpoint from S3, resume from step. Costs counted in the budget envelope.
6. **Mandatory teardown.** `try / finally` semantics at multiple layers; cron-driven reaper for orphaned volumes; CI assertion (`vastai instances list` empty after `skyharness teardown <sweep-id>`).
7. **Cost-bound contract.** Per-sweep budget cap in USD; orchestrator declines runs whose worst-case projected cost would exceed remaining envelope; reports actual vs. projected at completion.
8. **Sweep spec.** YAML grammar for matrix sweep, named seeds, conditional resume, downstream-dependency runs.

**Falsifiable engineering claims** (these become Paper 6 if pursued):
- ≥95% successful completion on 64-run sweep with simulated 20% preemption rate.
- Zero orphaned volumes across 1000 simulated lifecycles in CI.
- ≥30% wall-clock cost reduction vs. SLURM / W&B sweeps / Ray on Vast clusters.

**Test machinery.** Stateful Hypothesis property tests + mock-vast REST shim; chaos tests with random kills and network partitions; an integration test that actually provisions a `vast.ai/cheap-gpu` instance for 60 seconds and tears down.

## Decision points

- **Anchor = transferable calibration (Paper 1).** Alternative: lead with multi-skill (Paper 2). Anchor is safer on time; Paper 2 algorithmically deeper.
- **Base models:** Qwen2.5-7B + Llama-3.1-8B. Swappable.
- **Training method:** GRPO + DPO. PPO / KTO addable.
- **Skyharness as standalone Paper 6 vs. folded into Paper 5.** Decide at M6 based on engineering depth.

## Status legend

- ✅ landed
- 🚧 in progress
- ⏳ scheduled
- ❓ open decision
