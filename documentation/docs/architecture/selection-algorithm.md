# Selection Algorithm

The selection algorithm is the core of lmadapt. It determines which training items to present to the model at each step, maximizing information gain while respecting operational constraints. The algorithm is implemented in the `lmadapt-select` crate across three modules: `scorer.rs`, `policy.rs`, and `constraints.rs`.

## IRT 2PL Model

lmadapt uses the **Two-Parameter Logistic (2PL)** Item Response Theory model. Each item \(i\) has two parameters:

- \(a_i\) -- **Discrimination**: How sharply the item differentiates between ability levels. Higher values mean the item is more "precise" as a measurement tool.
- \(b_i\) -- **Difficulty**: The ability level at which a model has a 50% chance of success.

The model's ability on a given skill dimension is represented by \(\theta\).

### Item Characteristic Curve (ICC)

The probability that a model with ability \(\theta\) succeeds on item \(i\) is given by the logistic function:

\[
p_i(\theta) = \sigma\bigl(a_i (\theta - b_i)\bigr) = \frac{1}{1 + e^{-a_i(\theta - b_i)}}
\]

```
     1.0 ┤                                    ╭────────────────
         │                                 ╭──╯
         │                               ╭─╯
     0.8 ┤                             ╭─╯
         │                           ╭─╯
         │                         ╭─╯
     0.6 ┤                       ╭─╯
         │                     ╭─╯
   p(θ)  │                   ╭─╯
     0.4 ┤                 ╭─╯
         │               ╭─╯
         │             ╭─╯
     0.2 ┤           ╭─╯
         │        ╭──╯
         │     ╭──╯
     0.0 ┤────╯
         └──────────┬──────────┬──────────┬──────────┬────────
                   -2          b=0         2          4
                              θ (ability)

         Item Characteristic Curve (a=1.0, b=0.0)
         Higher 'a' → steeper curve (more discriminating)
         'b' shifts the curve left/right
```

!!!note
    In classical IRT for human testing, a third parameter \(c\) (guessing) is sometimes included. For LLMs, guessing is not a meaningful concept for most tasks, so we use the 2PL model. The `Item` type does include an optional `c` field for future use with multiple-choice formats.

## Fisher Information Function

The Fisher information quantifies how much "measurement precision" an item provides at a given ability level. For the 2PL model:

\[
I_i(\theta) = a_i^2 \cdot p_i(\theta) \cdot (1 - p_i(\theta))
\]

This is maximized when \(p_i(\theta) = 0.5\), i.e., when the item difficulty matches the model's ability. The maximum information is \(\frac{a_i^2}{4}\).

```
         │              *
         │             * *
         │            *   *
   I(θ)  │           *     *         a = 2.0
         │          *       *
         │         *         *
         │       *             *
         │     *                 *        a = 1.0
         │   *    *           *    *
         │ *        *       *        *
         │*           *   *            *
         ┤──────────────*────────────────*──────────
         └──────────┬──────────┬──────────┬────────
                   -2         b=0         2
                              θ (ability)

         Fisher Information for items with different discrimination (a)
```

!!!info
    Fisher information is the negative expected second derivative of the log-likelihood. Intuitively, items with high information at the current \(\theta\) are the most "useful" for refining our estimate of the model's ability. This is the foundation of adaptive testing: always pick the most informative item.

## Scoring Formula

The `IrtScorer` computes a composite score for each candidate item. The score combines information value with a frontier exploration bonus:

\[
\text{value}_i = w_{\text{info}} \cdot I_i(\theta) + w_{\text{frontier}} \cdot \text{frontier}(p_i)
\]

Where the weights are configured in `PolicyConfig`:

- \(w_{\text{info}}\) -- Weight for information maximization (exploitation). Default: 1.0
- \(w_{\text{frontier}}\) -- Weight for frontier exploration (exploration). Default: 0.3

### Frontier Scoring Function

The frontier score encourages selecting items at the boundary of the model's competence -- items that are challenging but not impossibly hard:

\[
\text{frontier}(p) = \begin{cases}
4p(1-p) \cdot \exp\left(-\frac{(p - p_{\text{target}})^2}{2\sigma^2}\right) & \text{if } p \in [p_{\min}, p_{\max}] \\
0 & \text{otherwise}
\end{cases}
\]

With default parameters:
- \(p_{\text{target}} = 0.65\) -- The "sweet spot" probability. Items slightly above 50% are ideal for learning (challenging but achievable).
- \(\sigma = 0.2\) -- Width of the frontier window.
- \(p_{\min} = 0.1\) -- Minimum probability threshold. Items below this are too hard.
- \(p_{\max} = 0.95\) -- Maximum probability threshold. Items above this are too easy.

```
         │          *****
         │        **     **
         │       *         *
frontier │      *           *
  score  │     *             *
         │    *               *
         │   *                 *
         │  *                   *
         │ *                     *
         ┤*───────────────────────*─────────────────
         └───┬───┬───────┬───────┬───┬─────────────
            0.1 0.3     0.65    0.9 0.95
                         p (predicted probability)
```

## Easy/Explore Partitioning

Before scoring, items are partitioned into two pools:

| Partition | Condition | Purpose |
|-----------|-----------|---------|
| **Easy** | \(p_i(\theta) > p_{\text{easy}}\) (default 0.85) | Reinforcement of known skills |
| **Explore** | \(p_i(\theta) \leq p_{\text{easy}}\) | Learning at the frontier |

The selection policy draws a configurable fraction from each pool:

\[
n_{\text{easy}} = \lfloor \text{batch\_size} \cdot r_{\text{easy}} \rfloor, \quad n_{\text{explore}} = \text{batch\_size} - n_{\text{easy}}
\]

where \(r_{\text{easy}}\) defaults to 0.2 (20% easy items for stability, 80% frontier items for learning).

!!!note
    The easy partition serves two purposes: (1) it provides "warm-up" items that prevent catastrophic forgetting of mastered skills, and (2) it provides positive reward signal for RL training stability. Without easy items, the reward signal can become too sparse, destabilizing PPO/DPO training.

## Constraint Enforcement

After scoring, the `Constraints` module applies penalty terms that modify item values:

### Exposure Penalty

Prevents overuse of individual items:

\[
\text{penalty}_{\text{exposure}}(i) = \lambda_e \cdot \max\left(0, \frac{n_{\text{seen}}(i)}{n_{\text{max}}} - 1\right)^2
\]

Where:
- \(n_{\text{seen}}(i)\) -- Number of times item \(i\) has been selected in the current epoch
- \(n_{\text{max}}\) -- Maximum allowed exposures per epoch (from `PolicyConfig`)
- \(\lambda_e\) -- Exposure penalty weight (default: 2.0)

### Coverage Penalty

Encourages uniform coverage across skill dimensions:

\[
\text{penalty}_{\text{coverage}}(i) = \lambda_c \cdot \left(1 - \frac{\text{count}(\text{skill}_i)}{\text{mean\_count}}\right)
\]

Where:
- \(\text{count}(\text{skill}_i)\) -- Number of items from this skill selected so far
- \(\text{mean\_count}\) -- Average selection count across all skills
- \(\lambda_c\) -- Coverage penalty weight (default: 0.5)

Items from under-represented skills receive a bonus (negative penalty), while over-represented skills are penalized.

### Family Rotation Constraint

Items within an `ItemFamily` are rotated to ensure variety. The rotation strategy is configured per family:

- **RoundRobin**: Strict sequential ordering. Each item in the family is used exactly once before repeating.
- **Random**: Uniform random selection within the family, with replacement.
- **LeastRecentlyUsed**: The item with the oldest last-used timestamp is preferred.

The effective score after constraints:

\[
\text{score}_{\text{final}}(i) = \text{value}_i - \text{penalty}_{\text{exposure}}(i) - \text{penalty}_{\text{coverage}}(i) + \text{bonus}_{\text{family}}(i)
\]

## Shadow Batch Selection

For preference-based training (DPO, RLHF), the system needs pairs of items where the model's responses will differ in quality. The shadow batch provides contrasting items paired with the primary selection.

### Knapsack Heuristic

The shadow batch selection is formulated as a bounded knapsack problem:

- **Items**: All candidates not in the primary batch
- **Value**: Information difference from primary item: \(|I_i(\theta) - I_j(\theta)|\)
- **Weight**: Computational cost (estimated tokens)
- **Capacity**: Token budget for the shadow batch

The greedy heuristic:

```
function select_shadow_batch(primary_batch, candidates, token_budget):
    shadow = []
    remaining_budget = token_budget

    # Sort candidates by value-density (information difference / cost)
    for each item_p in primary_batch:
        scored = []
        for each item_c in candidates:
            if item_c.tokens <= remaining_budget:
                density = |I(item_p, θ) - I(item_c, θ)| / item_c.tokens
                scored.append((item_c, density))

        scored.sort_by(density, descending)
        best = scored[0]
        shadow.append((item_p, best.item))
        remaining_budget -= best.item.tokens
        candidates.remove(best.item)

    return shadow
```

!!!info
    The knapsack heuristic achieves near-optimal solutions (within 95% of the integer programming optimum) for typical batch sizes (8-64 items) while running in \(O(n \log n)\) time vs. \(O(2^n)\) for exact solutions.

## Disagreement Sampling

When an `EnsembleJudge` is configured (multiple judge backends), disagreement sampling prioritizes items where judges disagree:

\[
\text{disagreement}(i) = \text{Var}\left[\{s_j(i)\}_{j=1}^{J}\right]
\]

where \(s_j(i)\) is judge \(j\)'s score for item \(i\) (from historical attempts). Items with high inter-judge variance are prioritized because:

1. They represent genuinely ambiguous quality boundaries
2. Training on them calibrates the model to nuanced quality distinctions
3. They provide the most information for improving the judges themselves

The disagreement score is added as a bonus term:

\[
\text{score}_{\text{final}}(i) = \text{value}_i + w_{\text{disagree}} \cdot \text{disagreement}(i) - \text{penalties}(i)
\]

Default \(w_{\text{disagree}} = 0.2\).

## Complete Algorithm Pseudocode

```
function select_batch(competence: CompetenceState,
                      config: PolicyConfig,
                      store: LmadaptDb) -> Vec<Item>:

    # 1. Load candidate items for relevant skills
    skills = competence.skills()
    candidates = store.items.get_by_skills(skills)

    # 2. Compute predicted probability for each candidate
    for item in candidates:
        θ = competence.theta(item.skill)
        item.p = sigmoid(item.a * (θ - item.b))

    # 3. Partition into easy/explore pools
    easy_pool = [i for i in candidates if i.p > config.p_easy]
    explore_pool = [i for i in candidates if i.p <= config.p_easy]

    # 4. Score each item in explore pool
    for item in explore_pool:
        info = item.a^2 * item.p * (1 - item.p)
        frontier = frontier_score(item.p, config)
        item.value = config.w_info * info + config.w_frontier * frontier

    # 5. Score each item in easy pool (information only)
    for item in easy_pool:
        info = item.a^2 * item.p * (1 - item.p)
        item.value = config.w_info * info

    # 6. Apply constraints
    exposure_records = store.exposure.get_epoch_counts()
    coverage_counts = store.exposure.get_skill_counts()

    for item in candidates:
        item.value -= exposure_penalty(item, exposure_records, config)
        item.value -= coverage_penalty(item, coverage_counts, config)
        item.value += family_bonus(item, store, config)

    # 7. Apply disagreement bonus (if ensemble judge)
    if config.ensemble_enabled:
        variances = store.attempts.get_judge_variances()
        for item in candidates:
            item.value += config.w_disagree * variances.get(item.id, 0.0)

    # 8. Select top-k from each pool
    n_easy = floor(config.batch_size * config.r_easy)
    n_explore = config.batch_size - n_easy

    easy_batch = top_k(easy_pool, n_easy)
    explore_batch = top_k(explore_pool, n_explore)

    primary_batch = easy_batch + explore_batch

    # 9. Select shadow batch (for DPO/preference training)
    if config.shadow_enabled:
        remaining = candidates - primary_batch
        shadow_batch = select_shadow_batch(primary_batch, remaining,
                                           config.shadow_token_budget)
        return (primary_batch, shadow_batch)

    # 10. Record exposure
    for item in primary_batch:
        store.exposure.record(item.id, timestamp=now())

    return primary_batch
```

## Complexity Analysis

### Time Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Load candidates | \(O(n)\) | Sequential scan of skill-indexed items |
| Compute probabilities | \(O(n)\) | One sigmoid per item |
| Score items | \(O(n)\) | Constant-time per item |
| Apply constraints | \(O(n)\) | Lookup in exposure/coverage maps |
| Top-k selection | \(O(n \log k)\) | Partial sort / binary heap |
| Shadow batch | \(O(n \log n)\) | Sort by value-density |
| **Total** | \(O(n \log n)\) | Dominated by shadow batch sorting |

Where \(n\) is the number of candidate items (typically 1k-100k).

### Space Complexity

| Structure | Size | Notes |
|-----------|------|-------|
| Candidate list | \(O(n)\) | Item references + computed scores |
| Exposure map | \(O(n)\) | One counter per item |
| Coverage map | \(O(s)\) | One counter per skill (\(s \ll n\)) |
| Variance cache | \(O(n)\) | Historical judge disagreements |
| **Total** | \(O(n)\) | Linear in item pool size |

### Practical Performance

For a typical deployment with 10,000 items and batch size 32:

- Probability computation: ~50us
- Scoring + constraints: ~100us
- Top-k selection: ~30us
- Shadow batch: ~200us
- Store I/O (sled): ~500us
- **Total selection latency: < 1ms**

## Parameter Sensitivity Analysis

### Information Weight (\(w_{\text{info}}\))

| Value | Effect | Recommended Use |
|-------|--------|-----------------|
| 0.0 | Pure frontier exploration | Initial calibration phase |
| 0.5 | Balanced exploration/exploitation | General training |
| 1.0 | Strong information maximization | Fine-tuning, convergence phase |
| 2.0+ | Aggressive exploitation | Final polish, narrow skill gaps |

### Frontier Weight (\(w_{\text{frontier}}\))

| Value | Effect | Recommended Use |
|-------|--------|-----------------|
| 0.0 | No frontier bonus | Pure IRT-optimal selection |
| 0.3 | Mild exploration | Default, stable training |
| 0.7 | Strong exploration | Early training, diverse exposure |
| 1.0+ | Exploration-dominant | Curriculum discovery phase |

### Easy Ratio (\(r_{\text{easy}}\))

| Value | Effect | Recommended Use |
|-------|--------|-----------------|
| 0.0 | All frontier items | Aggressive learning (risk: instability) |
| 0.1 | Minimal reinforcement | Confident model, fast training |
| 0.2 | Default balance | General training |
| 0.4 | Significant reinforcement | Unstable training, high variance |
| 0.5+ | Majority easy | Anti-forgetting, maintenance mode |

### Exposure Penalty (\(\lambda_e\))

Higher values enforce stricter diversity. At \(\lambda_e = 0\), items can be reused without limit. At \(\lambda_e = 5.0\), items are effectively banned after reaching \(n_{\text{max}}\) exposures.

```
  Effective   │ λ=5.0   λ=2.0    λ=0.5
  Item Value  │   ╲       ╲        ╲
              │    ╲       ╲        ╲
              │     ╲       ╲        ╲
              │      ╲       ╲        ╲
              │       ╲       ╲        ─────
              │        ╲       ─────────
              │         ──────
              ┤─────────────────────────────
              └──────────┬──────────┬────────
                       n_max      2*n_max
                    Exposure count
```

!!!info
    The selection algorithm's parameters can be tuned online using a meta-learning loop: if training loss plateaus, increase \(w_{\text{frontier}}\); if training is unstable, increase \(r_{\text{easy}}\). The `PolicyConfig` supports runtime updates without restarting the server.
