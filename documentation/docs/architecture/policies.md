# Selection policies

Every selection strategy in lmadapt — the default and the five Paper-1 baselines — implements the same `Policy` trait, so the experiment harness can swap one for another via a single `--policy <name>` flag or a `build_policy(name)` call. This page documents the trait contract and walks through every implementation.

## The contract

```rust
pub trait Policy: Send + Sync + std::fmt::Debug {
    fn name(&self) -> &'static str;
    fn select(&self, db: &LmadaptDb, competence: &CompetenceState,
              batch_size: usize) -> Result<SelectionResult>;
    fn set_trace_sink(&mut self, _sink: Arc<dyn TraceSink>) {}
    fn observe_attempts(&self, _attempts: &[Attempt]) {}
}
```

Four properties every implementation must honour:

1. **Probe isolation.** Items whose `ItemSplit` is `Probe` or `Heldout` must never appear in the returned `SelectionResult.item_ids`. The check is *inside* the policy — no caller-side filter is required.
2. **Constraint compliance.** The active exposure caps and family caps must be honoured.
3. **Seeded determinism.** When the policy has been built with a seed, two consecutive calls against the same `(db_state, competence, batch_size)` must produce identical `item_ids`. The integration tests in `crates/lmadapt-select/tests/integration_reproducibility.rs` assert this for the default policy and will be expanded to every baseline.
4. **No silent truncation.** If no eligible item exists, the call must return `SelectError::NoEligibleItems` rather than silently returning zero items.

`observe_attempts` is the hook stateful baselines use to absorb reward feedback. The training adapter (`python/lmadapt/adapters/trl_callback.py`) calls it once per training step. Stateless policies (`SelectionPolicy`, `RandomPolicy`, `FixedCurriculumPolicy`) inherit the default no-op.

## Default — `SelectionPolicy` (frontier-mixture)

The IRT 2PL frontier-band + easy + explore mixture described in [Core Concepts](../getting-started/concepts.md). This is what lmadapt is for, and the baseline against which the other strategies are compared in Paper 1's headline plots.

- **State.** None at the policy level; the model's `CompetenceState` is supplied per call.
- **Selection signal.** Composite `info(p) + frontier(p) - penalties` with `p = σ(a · (θ - b))` from the panel-calibrated `(a, b)`.
- **Trait properties.** Probe split filtered in `score_all_items`; constraint check via `Constraints::can_select`; seeded via `with_seed`; `NoEligibleItems` on empty.
- **Trace category.** `frontier | easy | hard` per item.

## `RandomPolicy`

Uniform random sampling from active Train items. The simplest baseline: no IRT, no competence, no scoring. Exposure caps and family caps are still honoured — "random" here means "no scoring", not "no constraints".

- **State.** None.
- **Selection signal.** None. RNG shuffles the eligible pool.
- **Trace category.** `random`.

## `FixedCurriculumPolicy`

A naive easy-to-hard schedule. Sorts active Train items by `Item.difficulty` ascending (ties broken by `item_id` for determinism) and picks the next `batch_size` items that pass the constraint gate.

- **State.** None.
- **Selection signal.** `Item.difficulty`.
- **Trace category.** `easy-to-hard`.

## `AdaRftPolicy` — arXiv:2504.05520

[*Efficient Reinforcement Finetuning via Adaptive Curriculum Learning*](https://arxiv.org/abs/2504.05520) (ICLR 2026). Maintains a per-item EMA of observed pass-rate and prefers items whose EMA is close to a target band (default `[0.3, 0.7]`). Conceptually on the same axis as the IRT frontier band, but reached without an item-parameter model — the contrast is one of the headline comparisons in Paper 1.

- **State.** `Mutex<HashMap<item_id, EmaCell>>` with `EmaCell { ema_reward, n }`.
- **Update rule.** `ema ← (1 - α) · ema + α · reward` with `α = 0.3` by default.
- **Selection signal.** In-band items first, sorted by `|ema - target|` ascending; out-of-band items shuffled, then concatenated.
- **Trace category.** `in-band` or `out-of-band`; `probability` field carries the EMA.

## `VcrlPolicy` — arXiv:2509.19803

[*VCRL: Variance-based Curriculum Reinforcement Learning*](https://arxiv.org/abs/2509.19803). Maintains a per-item Welford-style running variance of recent rollout rewards and prefers items with the highest variance. For binary rewards, variance is maximised at pass-rate = 0.5 — the same statistical sweet spot as the IRT frontier band, but reached without an item-parameter model.

- **State.** `Mutex<HashMap<item_id, WelfordCell>>` with `WelfordCell { mean, m2, n }`.
- **Update rule.** Standard Welford update on `n ← n+1`, `mean ← mean + (x - mean) / n`, `m2 ← m2 + (x - mean)(x - new_mean)`.
- **Selection signal.** Variance descending; cold-start items (n < 2) treated as variance `1.0` so they rotate to the top until evidence accumulates.
- **Trace category.** `variance`; `score` field carries the variance estimate.

## `PclPolicy` — arXiv:2510.01135

[*Prompt Curriculum Learning*](https://arxiv.org/abs/2510.01135). A small linear value model predicts expected reward per prompt; the policy selects prompts whose predicted value is closest to a target band. The lmadapt baseline uses a per-skill 3-feature regressor `[1, Item.difficulty, n_observations / 100]`, trained by SGD on observed rewards. The point isn't to be the SOTA value model — it is to give Paper 1 a faithful in-spirit "learned value proxy" competitor.

- **State.** `Mutex<ValueModel>` (per-skill weight vectors) plus `Mutex<HashMap<item_id, n>>` for the observation count.
- **Update rule.** SGD on `pred - target`; learning rate `0.05` by default.
- **Selection signal.** `|prediction - target_value|` ascending with a tiebreaker shuffle so cold-start items don't lock into dictionary order.
- **Trace category.** `predicted-value`.

## Reproducibility: per-baseline trace records

Every policy emits a `SelectionTraceRecord` per scored candidate (selected and not). The schema is identical across policies, so a Paper-1 ablation pipeline can read `trace.jsonl` from a sweep and compare strategies row-by-row without dispatching on the category string. Fields that are not meaningful for a given policy (e.g., `frontier_band` for `RandomPolicy`) are filled with `NaN` rather than dropped — the consumer always sees the same column set.

## Adding a new policy

1. Add a new module under `crates/lmadapt-select/src/policies/` implementing the `Policy` trait.
2. Re-export it from `policies/mod.rs` and from `lib.rs`.
3. Add it to the `build_policy(name)` registry.
4. Add a dispatch arm in `crates/lmadapt-cli/src/commands/select.rs`.
5. Write unit tests asserting probe isolation, seeded determinism, and `NoEligibleItems` on an empty pool. The existing `random`, `fixed_curriculum`, `adarft`, `vcrl`, and `pcl` test modules are good templates.
