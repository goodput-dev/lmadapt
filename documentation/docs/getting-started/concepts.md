# Core Concepts

This page explains the theoretical foundations behind lmadapt's adaptive selection algorithm. Understanding these concepts will help you configure the system effectively and interpret its behavior.

---

## The Problem with Random Sampling

Traditional LLM training selects training examples uniformly at random from a dataset. This approach has several fundamental inefficiencies:

1. **Wasted compute on mastered material.** A model that has already learned basic arithmetic gains nothing from seeing "2 + 3 = ?" for the hundredth time.

2. **Wasted compute on impossible tasks.** Presenting a model with tasks far beyond its current ability (e.g., graduate-level proofs before it can do algebra) produces noisy gradients with little learning signal.

3. **No adaptation to the learner.** Every checkpoint of every model sees the same data distribution, regardless of what it already knows or where it struggles.

4. **Inefficient exploration.** Without targeted probing, you cannot quickly identify which skills have improved and which need more work.

The core insight of lmadapt is borrowed from educational testing: **the most informative items are those at the boundary of the learner's competence** -- neither too easy nor too hard.

---

## Item Response Theory (IRT)

lmadapt uses the **Two-Parameter Logistic (2PL) model** from psychometrics to model the probability that a model with ability \( \theta \) will successfully complete an item with difficulty \( b \) and discrimination \( a \):

\[
P(\text{success} \mid \theta, a, b) = \frac{1}{1 + \exp\bigl(-a(\theta - b)\bigr)}
\]

This is a sigmoid function centered at \( \theta = b \), with steepness controlled by \( a \).

### Difficulty Parameter (\( b \))

The difficulty parameter \( b \) represents the ability level at which a model has exactly a 50% chance of success:

- When \( \theta = b \): \( P = 0.5 \) (the model is at the item's level)
- When \( \theta \gg b \): \( P \to 1.0 \) (the item is easy for this model)
- When \( \theta \ll b \): \( P \to 0.0 \) (the item is too hard)

Typical values range from -3 (very easy) to +3 (very hard) on the logit scale.

### Discrimination Parameter (\( a \))

The discrimination parameter \( a \) controls how sharply the success probability transitions from 0 to 1 around the difficulty threshold:

- **Low \( a \) (e.g., 0.5):** Gradual transition. The item does not clearly distinguish between nearby ability levels.
- **High \( a \) (e.g., 2.0):** Sharp transition. The item cleanly separates models just above and just below difficulty \( b \).

!!! note "Interpreting discrimination"
    Items with high discrimination are more *informative* for estimating ability near their difficulty level. They provide a clearer signal about whether the model has reached that competence threshold.

### Item Characteristic Curves

The 2PL model produces S-shaped **Item Characteristic Curves (ICCs)**. Here are examples at different difficulty and discrimination levels:

| Item | \( b \) | \( a \) | \( P \) at \( \theta=0 \) |
|------|---------|---------|--------------------------|
| Easy arithmetic | -2.0 | 1.0 | 0.88 |
| Linear algebra | 0.0 | 1.2 | 0.50 |
| Integration by parts | 1.5 | 1.4 | 0.11 |
| Graduate topology | 3.0 | 0.8 | 0.08 |

---

## Information Function

The **Fisher information** provided by an item at ability level \( \theta \) is:

\[
I(\theta) = a^2 \cdot P(\theta) \cdot \bigl(1 - P(\theta)\bigr)
\]

where \( P(\theta) \) is the probability of success from the 2PL model.

Key properties:

- Information is maximized when \( P = 0.5 \), i.e., when \( \theta = b \).
- At the maximum: \( I_{\max} = \frac{a^2}{4} \).
- Information drops off as the item becomes too easy or too hard for the model.

!!! tip "Why information matters"
    Items with high information reduce uncertainty about ability estimates most quickly. This is why lmadapt preferentially selects items near the model's current ability -- they tell us the most about what the model can and cannot do.

---

## The Frontier Band

The **frontier band** is the range of success probabilities where an item is considered optimally challenging. By default, lmadapt uses the 30-70% band:

\[
0.3 \leq P(\text{success} \mid \theta, a, b) \leq 0.7
\]

Items in this band are:

- **Hard enough** to provide a learning signal (the model does not always succeed).
- **Easy enough** that the model can sometimes succeed (providing positive reinforcement and meaningful gradients).
- **Maximally informative** for updating competence estimates (near the peak of the information function).

### Configuring the Band

```python
from lmadapt import SelectionPolicy

# Default: 30-70%
policy = SelectionPolicy(frontier_low=0.3, frontier_high=0.7)

# Narrower band (more focused, fewer eligible items)
policy_narrow = SelectionPolicy(frontier_low=0.4, frontier_high=0.6)

# Wider band (more items qualify, less targeted)
policy_wide = SelectionPolicy(frontier_low=0.2, frontier_high=0.8)
```

!!! warning "Too narrow vs. too wide"
    A very narrow band may leave too few eligible items, causing the algorithm to fall back to exploration. A very wide band dilutes the benefit of adaptive selection. The 30-70% default works well for most use cases.

---

## Mixture Strategy

Not every item in a batch should be from the frontier. lmadapt uses a **mixture strategy** that allocates the batch across three categories:

### Frontier Items

- Selected from the frontier band (\( 0.3 \leq P \leq 0.7 \))
- Maximize learning signal per training step
- Typical allocation: 60%

### Easy Items

- Selected where \( P > 0.7 \) (the model is likely to succeed)
- Prevent catastrophic forgetting of previously learned skills
- Provide stable positive gradients that anchor training
- Typical allocation: 20%

### Explore Items

- Selected from regions of high uncertainty (skills with high variance estimates)
- Help calibrate ability estimates for under-sampled skills
- Enable discovery of unexpected competence or gaps
- Typical allocation: 20%

```python
from lmadapt import SelectionPolicy

policy = SelectionPolicy(frontier_low=0.3, frontier_high=0.7)
policy = policy.with_mixture(
    frontier=0.6,   # 60% learning frontier
    easy=0.2,       # 20% reinforcement
    explore=0.2,    # 20% calibration
)
```

!!! tip "Adjusting mixture for your use case"
    - **Early training** (high uncertainty): Increase `explore` to quickly calibrate abilities.
    - **Stable training** (low uncertainty): Increase `frontier` for maximum learning efficiency.
    - **Fine-tuning** (risk of forgetting): Increase `easy` to maintain prior capabilities.

---

## Competence Tracking

lmadapt maintains **per-skill Bayesian ability estimates** for each model checkpoint. Each skill estimate consists of:

| Field | Description |
|-------|-------------|
| `mean` (\( \mu \)) | Point estimate of ability on the logit scale |
| `variance` (\( \sigma^2 \)) | Uncertainty in the estimate |
| `n_attempts` | Number of observations contributing to the estimate |

### Bayesian Updates

When a new attempt is recorded, the ability estimate is updated using Bayesian inference. The posterior combines the prior estimate with the likelihood of the observed outcome:

\[
\mu_{\text{new}} = \mu_{\text{old}} + \frac{\sigma^2_{\text{old}} \cdot a \cdot (y - P)}{1 + \sigma^2_{\text{old}} \cdot a^2 \cdot P \cdot (1 - P)}
\]

\[
\sigma^2_{\text{new}} = \sigma^2_{\text{old}} - \frac{(\sigma^2_{\text{old}})^2 \cdot a^2 \cdot P \cdot (1-P)}{1 + \sigma^2_{\text{old}} \cdot a^2 \cdot P \cdot (1-P)}
\]

where \( y \in \{0, 1\} \) is the observed outcome and \( P \) is the predicted probability.

!!! note "Convergence"
    As `n_attempts` grows, variance shrinks and the estimate converges to the model's true ability. The selection algorithm responds by shifting the frontier to progressively harder items.

```python
from lmadapt import ItemStore

store = ItemStore.open_temp()

# Get or create competence state
competence = store.get_competence("llama-3.1-8b", "step-5000")

# Check current estimates
for skill_name in competence.skill_names():
    ability = competence.get_ability(skill_name)
    variance = competence.get_variance(skill_name)
    print(f"  {skill_name}: ability={ability:+.2f}, variance={variance:.3f}")

# Update after observing new results
competence.update_skill("calculus", mean=0.8, variance=0.15, n_attempts=25)
store.save_competence(competence)
```

---

## Selection Algorithm Flow

The following flowchart shows how lmadapt selects items for a batch:

```mermaid
flowchart TD
    A[Start: Request batch of N items] --> B[Load competence state]
    B --> C[Compute P_success for all active items]
    C --> D[Classify items into zones]

    D --> E{Frontier zone<br/>0.3 ≤ P ≤ 0.7}
    D --> F{Easy zone<br/>P > 0.7}
    D --> G{Hard zone<br/>P < 0.3}

    E --> H[Apply constraints:<br/>exposure cap, family limit]
    F --> I[Apply constraints]
    G --> J[Identify high-uncertainty skills]

    H --> K[Sample N × frontier_weight items<br/>weighted by information I_θ]
    I --> L[Sample N × easy_weight items<br/>uniform random]
    J --> M[Sample N × explore_weight items<br/>from uncertain skills]

    K --> N[Merge and deduplicate]
    L --> N
    M --> N

    N --> O{Batch full?}
    O -- Yes --> P[Return SelectionResult]
    O -- No --> Q[Fill remaining from<br/>frontier overflow or random]
    Q --> P
```

### Algorithm Details

1. **Compute success probabilities.** For each active item, compute \( P(\text{success}) \) using the 2PL model with the model's ability for the item's primary skill.

2. **Zone classification.** Partition items into frontier (\( 0.3 \leq P \leq 0.7 \)), easy (\( P > 0.7 \)), and hard (\( P < 0.3 \)) zones.

3. **Apply constraints.** Filter out items that exceed exposure caps or family limits.

4. **Sample by zone.** For each zone, sample the allocated number of items:
    - Frontier: weighted by Fisher information \( I(\theta) \)
    - Easy: uniform random
    - Explore: preferring items from high-variance skills

5. **Fill gaps.** If any zone has too few eligible items, redistribute to other zones.

---

## Constraints

lmadapt supports several constraints to prevent degenerate selection behavior:

### Exposure Cap

Limits how many times a single item can be selected within a time window. Prevents over-fitting to a small set of items.

```python
from lmadapt import SelectionPolicy

policy = SelectionPolicy(frontier_low=0.3, frontier_high=0.7)
policy = policy.with_exposure_cap(5)  # Max 5 selections per window
```

### Family Limits

Items can be grouped into "families" (e.g., variations of the same problem). The family limit prevents too many items from the same family appearing in one batch.

```python
from lmadapt import Item, SelectionPolicy

# Items in the same family
item_a = Item(item_id="quad_001", prompt="Solve x^2 - 4 = 0", skills=["algebra"], difficulty=0.3)
item_a.family_id = "quadratic_equations"

item_b = Item(item_id="quad_002", prompt="Solve x^2 + 2x - 3 = 0", skills=["algebra"], difficulty=0.5)
item_b.family_id = "quadratic_equations"

# Limit to 2 items from any single family per batch
policy = SelectionPolicy(frontier_low=0.3, frontier_high=0.7)
policy = policy.with_max_family_items(2)
```

### Coverage Targets

By distributing explore items across under-represented skills, lmadapt naturally works toward coverage of all skills in the item store.

---

## Calibration

Item parameters (\( a \) and \( b \)) can be refined over time based on observed response patterns. This is the **calibration** process:

1. **Initial parameters** are set by the item author (or estimated from item metadata).
2. **After accumulating attempts**, lmadapt can recalibrate parameters to better fit observed success rates.
3. **Well-calibrated items** produce more accurate selection and competence estimates.

!!! note "When to calibrate"
    Calibration is most important when initial difficulty estimates are rough guesses. If items come from a well-characterized benchmark with known difficulty, calibration may not be necessary.

---

## Comparison with Other Approaches

| Approach | Adapts to learner? | Targets frontier? | Prevents forgetting? | Explores gaps? |
|----------|--------------------|--------------------|----------------------|----------------|
| **Random sampling** | No | No | Only by chance | Only by chance |
| **Fixed curriculum** | No (same for all) | Partially | Manual scheduling | No |
| **Active learning** | Partially | Maximizes uncertainty | No | Yes |
| **lmadapt (IRT)** | Yes | Yes (30-70% band) | Yes (easy mixture) | Yes (explore mixture) |

### Random Sampling

The baseline approach. Simple but wasteful -- most items are either too easy (no signal) or too hard (noisy signal) for any given model checkpoint.

### Fixed Curriculum

Pre-defined ordering from easy to hard. Adapts difficulty over time but not to the individual model. Cannot handle models that excel in some skills but lag in others.

### Active Learning (Uncertainty Sampling)

Selects items where the model is most uncertain. Good for exploration but ignores the learning signal: uncertainty is high both at the frontier *and* for topics the model has never seen and may not be ready for.

### lmadapt (IRT-based Adaptive Selection)

Combines the benefits of all approaches: targets the learning frontier for maximum signal, maintains easy items to prevent forgetting, and explores uncertain regions for calibration -- all personalized to the specific model's competence profile.

---

## Best Practices

### Item Design

- **Aim for a spread of difficulties.** Include items across the full range (-3 to +3) so there is always a frontier regardless of model ability.
- **Tag skills precisely.** Fine-grained skills (e.g., "integration_by_parts" vs. just "calculus") enable more targeted selection.
- **Use families for variants.** Group paraphrases or structural variations under the same `family_id` so exposure caps apply collectively.
- **Set discrimination thoughtfully.** Items with clear pass/fail criteria (code tests, exact-match answers) typically have higher discrimination than open-ended tasks.

### Policy Configuration

- **Start with defaults.** The 30-70% frontier with 60/20/20 mixture is well-tested and works across most scenarios.
- **Increase exploration early.** When competence estimates are uncertain (high variance), use a higher explore weight (e.g., 0.3) to calibrate quickly.
- **Narrow the frontier for fine-tuning.** When doing targeted skill improvement, a 40-60% band focuses training more tightly.
- **Use seeds for reproducibility.** Set `policy.with_seed(...)` when you need deterministic batch selection for ablation studies.

### Competence Management

- **Create new checkpoints regularly.** Each training checkpoint should get its own competence state so you can track ability over time.
- **Let variance guide exploration.** Do not manually set variance to zero -- this prevents the algorithm from exploring that skill.
- **Monitor convergence.** If variance stops decreasing for a skill, the model may have plateaued. Consider adding harder items for that skill.

### Operational Tips

- **Persist the store.** Use `ItemStore.open("path.db")` for real training runs so you can resume after interruptions.
- **Flush periodically.** Call `store.flush()` at the end of each cycle to ensure durability.
- **Watch exposure counts.** If many items hit their exposure cap, you may need more items or a higher cap.
- **Batch size vs. item count.** Keep batch sizes small relative to total items (batch < 10% of store) for good selection diversity.

---

## Calibrating items with MMLE

The 2PL model is only as good as its item parameters. lmadapt ships a Bock–Aitkin marginal maximum-likelihood estimator (`lmadapt_types::fit_mmle_2pl`) that recovers `(a_j, b_j)` from a panel response matrix — one row per panel model, one column per item, binary `0/1` for fail/pass.

The estimator integrates the latent ability `θ` over a Gauss-style quadrature grid (41 nodes from −4σ to +4σ by default), then alternates:

- **E-step.** For each panel row, compute the posterior on `θ` at the quadrature nodes, then form the expected sufficient statistics per item (effective sample size `n_jk` and effective positives `r_jk` at each node `k`).
- **M-step.** For each item, run a Fisher-information Newton update on the expected complete-data log-likelihood for `(a_j, b_j)`.

Convergence on the marginal log-likelihood gives the new bank parameters. Warm-start: each item's `b_j` is initialised from the marginal-logit of its panel pass-rate, so items with extreme pass rates do not have to escape `b = 0` over many EM iterations.

The `lmadapt calibrate-mmle` CLI subcommand pulls every distinct `(model_id, checkpoint_id)` from the attempts table, assembles the sparse response matrix (using `ResponseRow.mask` for cells where the model did not attempt the item), runs the estimator, and writes the new `(a, b)` back to each Item. It emits a JSONL convergence trace plus a JSON summary so the calibration step can be audited in isolation:

```sh
lmadapt calibrate-mmle \
  --cycle-prefix eval- \
  --trace-path calibration-2026-06-01.jsonl
```

Reviewer-defensible: the per-item before/after trace makes it possible to attribute every Item parameter change to a specific calibration call.

---

## Probe-set isolation

lmadapt enforces the anti-contamination contract in code, not in policy prose. Each `Item` carries an `ItemSplit` (`Train | Probe | Heldout`) and `SelectionPolicy::select` filters out anything that is not `Train`. The probe set is therefore invisible to training selection — there is no policy configuration that could leak it.

The matching audit lives on `LmadaptDb::audit_probe_leak`: it walks every persisted `Attempt`, resolves the referenced item's split, and returns the list of `Probe`/`Heldout` attempts whose `cycle_id` does not start with `eval-`. The `lmadapt validate-no-leak` CLI subcommand fronts the audit and exits non-zero on any leak, so it can run in CI as a pre-flight check before any training run.

Together: probe items cannot enter training selection, and probe attempts on the eval side carry cycle ids that the audit can recognise. Anything else is a code-level contradiction that the audit will surface.

---

## Reproducibility & the selection trace

Every `SelectionPolicy::select` call generates a UUID `batch_id` and emits one structured record per *scored* candidate to a `TraceSink`. The record carries the IRT 2PL probability `p`, the composite score, the frontier band in effect, the chosen category (`frontier | easy | hard`), and whether the item ended up in the final batch. Sinks are pluggable: `InMemoryTraceSink` for tests and small ablation runs, `JsonlFileTraceSink` for durable per-call logs.

Combined with `SelectionPolicy::with_seed`, the trace gives a falsifiable reproducibility claim: two `select` calls with the same seed against the same DB produce identical `(item_id, selected, p, score, category)` tuples. The integration suite under `crates/lmadapt-select/tests/integration_reproducibility.rs` asserts this property — including across a DB close + reopen cycle, so insertion-order dependencies cannot hide.

---

## The Policy registry

Selection strategies plug into a common `Policy` trait. The trait is intentionally minimal: `select(db, competence, batch_size) -> SelectionResult`, plus an `observe_attempts(&[Attempt])` hook for stateful baselines that absorb reward feedback. Every implementation honours four contractual properties — probe isolation, constraint compliance (exposure caps, family caps), seeded determinism, and `NoEligibleItems` error on empty pools — so experiment harnesses can swap one for another via a single config string.

The `build_policy(name)` factory resolves names to fresh boxed implementations:

| Name | Backing struct | Stateful? | Reference |
|---|---|---|---|
| `frontier-mixture` / `frontier` | `SelectionPolicy` | no | the lmadapt default |
| `random` | `RandomPolicy` | no | uniform sampling |
| `fixed-curriculum` / `fixed` | `FixedCurriculumPolicy` | no | easy-to-hard by `Item.difficulty` |
| `adarft` | `AdaRftPolicy` | yes (per-item reward EMA) | arXiv:2504.05520 |
| `vcrl` | `VcrlPolicy` | yes (per-item Welford variance) | arXiv:2509.19803 |
| `pcl` | `PclPolicy` | yes (per-skill linear value model) | arXiv:2510.01135 |

The `lmadapt select --policy <name>` CLI dispatches through the same registry. See [the policies architecture page](../architecture/policies.md) for a per-baseline breakdown.

---

## Skyharness — preemption-safe sweep orchestration

The cloud-experiment side of lmadapt lives in a sibling package, [Skyharness](https://github.com/goodput-dev/lmadapt/tree/main/python/skyharness). It is *not* part of the Rust core; it sits next to the training adapters and treats interruption-safety and cost-bound contracts as first-class properties.

A sweep is described by a YAML spec: provisioning constraints (GPU model, max per-GPU $/hr, interruptible vs. on-demand), a cost-bound contract (`max_total_usd`, `max_hours_per_run`), and a list of runs (`entrypoint`, `artifacts_s3_prefix`). The orchestrator drives each run through a typed state machine (`PROVISIONING → STAGING → RUNNING → CHECKPOINTING → DONE | INTERRUPTED → RECOVERY`) persisted to a sqlite WAL control plane at `~/.skyharness/control.db`. Mandatory `try / finally` teardown semantics — backed by an idempotent `Provisioner.destroy` contract — guarantee no instance is left running when the orchestrator exits, with or without an exception.

The CLI:

```sh
skyharness validate sweep.yaml          # parse + admit cost-bound contract
skyharness run sweep.yaml --dry-run     # MockProvisioner, no real spend
skyharness run sweep.yaml               # VastProvisioner, real spend
skyharness status                       # inspect the control plane
skyharness teardown <sweep-id>          # idempotent re-teardown
```

Production-grade work (heartbeat-driven preemption recovery, streaming logs to S3, the 1000-lifecycle CI simulation gate that formalises the "no orphaned volumes" claim) is M3 — see [`ROADMAP.md`](https://github.com/goodput-dev/lmadapt/blob/main/ROADMAP.md). The M2 skeleton is enough to exercise the state machine and the teardown contract end-to-end on a real vast.ai instance.
