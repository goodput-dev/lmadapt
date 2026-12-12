# Selection policies

This document defines how to choose the next items to run.

## Objectives

Selection balances three factors:

1. **Information gain**: reduce uncertainty about skills
2. **Learning value**: select items near the model's frontier
3. **Constraints**: coverage, exposure caps, safety, and diversity

## Scoring model (minimal)

Let `p = sigmoid(a * (theta - b))` be the predicted success probability for an item, where:

- `theta` is the model's skill estimate for the item skills
- `b` is the item difficulty
- `a` is discrimination

Then define:

- `info(p) = p * (1 - p)` (max at 0.5)
- `frontier(p)` is 1 if `p` is within the frontier band, else 0
- `value = w_info * info(p) + w_frontier * frontier(p)`

Finally, apply constraint penalties:

- Exposure cap penalty if item or family is overused
- Coverage penalty if a skill is underrepresented in the batch

## Shadow batch selection

A robust approach is to build a full batch that satisfies constraints, then sample the next item from that batch.

Pseudo:

```
inputs: items, competence, constraints, batch_size
scored = score(items, competence)
candidates = filter_by_constraints(scored)
shadow = solve_knapsack(candidates, constraints, batch_size)
next_item = sample_from(shadow)
```

The knapsack can be a greedy heuristic initially; upgrade to ILP or min-cost flow if needed.

## Frontier + coverage heuristic (starter)

1. Partition items by skill and compute `p`.
2. Select 60% from the frontier band (default 0.3-0.7).
3. Select 20% from easy items (stabilization).
4. Select 20% from under-sampled skills or high disagreement.
5. Enforce per-family exposure caps.

## Disagreement sampling

Prefer items where:

- model ensemble disagrees
- judge ensemble disagrees
- verifier conflicts with the judge

These tend to provide high information and reduce judge bias.

## Bandit alternative

If you want a simpler adaptive policy, treat skill clusters as arms.

- Reward = improvement on hidden probes or uncertainty reduction
- Use UCB or Thompson sampling per skill to allocate selection budgets

## Guardrails

- Always reserve a minimum quota for safety and rare skills
- Keep a frozen probe bank for evaluation only
- Rotate item families to prevent memorization
