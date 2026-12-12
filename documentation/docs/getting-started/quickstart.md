# Quick Start

This tutorial walks you through building an adaptive training pipeline with lmadapt in 8 steps. By the end, you will have a working loop that selects items at the optimal difficulty, scores model outputs, and updates competence estimates.

---

## Prerequisites

Make sure lmadapt is installed:

```bash
pip install lmadapt
```

Verify the installation:

```python
import lmadapt
print(lmadapt.__version__)
```

---

## Step 1: Create an Item Store

The `ItemStore` is the central database holding all training items, attempts, and competence states. You can create a persistent store (backed by a sled database on disk) or a temporary in-memory store for experimentation.

=== "Persistent Store"

    ```python
    from lmadapt import ItemStore

    # Creates or opens a database at this path
    store = ItemStore.open("./training.db")
    ```

=== "Temporary Store"

    ```python
    from lmadapt import ItemStore

    # In-memory, destroyed when the process exits
    store = ItemStore.open_temp()
    ```

!!! tip "When to use each"
    Use a persistent store for real training runs so you can resume across sessions. Use a temporary store for quick experiments, tests, and tutorials like this one.

For this tutorial, we will use a temporary store:

```python
from lmadapt import ItemStore

store = ItemStore.open_temp()
print(store)  # ItemStore(items=0, attempts=0, size=0KB)
```

---

## Step 2: Add Training Items

Items represent individual training tasks. Each item has a prompt, associated skills, a difficulty parameter, and a discrimination parameter.

```python
from lmadapt import Item

# Math items at various difficulty levels
items = [
    Item(
        item_id="arith_001",
        prompt="Compute 247 + 389.",
        skills=["math", "arithmetic"],
        difficulty=-1.5,       # Easy (low difficulty on IRT scale)
        discrimination=1.0,
    ),
    Item(
        item_id="algebra_001",
        prompt="Solve for x: 3x - 7 = 2x + 5",
        skills=["math", "algebra"],
        difficulty=-0.5,
        discrimination=1.2,
    ),
    Item(
        item_id="calc_001",
        prompt="Find the derivative of f(x) = 3x^4 - 2x^2 + x - 7.",
        skills=["math", "calculus", "derivatives"],
        difficulty=0.5,
        discrimination=1.3,
    ),
    Item(
        item_id="calc_002",
        prompt="Evaluate the integral: integral of x*e^x dx.",
        skills=["math", "calculus", "integration"],
        difficulty=1.2,
        discrimination=1.4,
    ),
    # Coding items
    Item(
        item_id="code_001",
        prompt="Write a Python function `is_palindrome(s: str) -> bool` that checks if a string is a palindrome.",
        skills=["coding", "python", "strings"],
        difficulty=-0.3,
        discrimination=1.1,
    ),
    Item(
        item_id="code_002",
        prompt="Implement a Python function `merge_sorted(a: list, b: list) -> list` that merges two sorted lists into one sorted list in O(n+m) time.",
        skills=["coding", "python", "algorithms"],
        difficulty=0.4,
        discrimination=1.3,
    ),
    Item(
        item_id="code_003",
        prompt="Implement a least-recently-used (LRU) cache class in Python with O(1) get and put operations.",
        skills=["coding", "python", "data_structures"],
        difficulty=1.5,
        discrimination=1.5,
    ),
    Item(
        item_id="code_004",
        prompt="Write a Python function that finds the longest common subsequence of two strings using dynamic programming.",
        skills=["coding", "python", "algorithms", "dynamic_programming"],
        difficulty=1.8,
        discrimination=1.4,
    ),
]

# Insert all items
for item in items:
    store.insert_item(item)

print(f"Stored {store.count_items()} items")
```

!!! note "Difficulty scale"
    Difficulty values are on a logit scale (typically -3 to +3). Negative values are easier, positive values are harder. The value represents the ability level at which a model has a 50% chance of success.

!!! note "Discrimination parameter"
    Discrimination (typically 0.5 to 2.5) controls how sharply the probability of success changes around the difficulty threshold. Higher discrimination means a narrower "frontier band."

---

## Step 3: Track Model Competence

Competence state tracks the model's estimated ability across different skills. Each skill has a Bayesian mean estimate and variance (uncertainty).

```python
from lmadapt import CompetenceState, SkillEstimate

# Create initial competence for a model checkpoint
competence = store.get_competence("llama-3.1-8b", "step-0")

# Set initial skill estimates (before any training data)
competence.update_skill("math", mean=0.0, variance=1.0, n_attempts=0)
competence.update_skill("coding", mean=0.0, variance=1.0, n_attempts=0)

# Save to the store
store.save_competence(competence)

print(f"Math ability: {competence.get_ability('math'):.2f} +/- {competence.get_variance('math'):.2f}")
print(f"Coding ability: {competence.get_ability('coding'):.2f} +/- {competence.get_variance('coding'):.2f}")
```

!!! tip "Variance and exploration"
    High variance means lmadapt is uncertain about the model's true ability in that skill. The selection algorithm will explore more when variance is high, helping to quickly calibrate ability estimates.

---

## Step 4: Configure Selection Policy

The selection policy controls how items are chosen. The two key settings are:

1. **Frontier band**: The success probability range that defines "optimally challenging" items (default: 30-70%).
2. **Mixture weights**: The proportion of frontier, easy, and exploration items in each batch.

```python
from lmadapt import SelectionPolicy

# Create a policy with custom frontier band and mixture
policy = SelectionPolicy(
    frontier_low=0.3,    # Lower bound of frontier (30% success probability)
    frontier_high=0.7,   # Upper bound of frontier (70% success probability)
)

# Set mixture weights (must sum to 1.0)
policy = policy.with_mixture(
    frontier=0.6,   # 60% items at the learning frontier
    easy=0.2,       # 20% easy items for reinforcement
    explore=0.2,    # 20% items to probe unknown regions
)

# Optional: set a seed for reproducibility
policy = policy.with_seed(42)

print(f"Frontier band: {policy.frontier_band}")
print(f"Mixture: {policy.mixture}")
```

!!! note "Mixture rationale"
    - **Frontier items** maximize learning signal (the model is challenged but not overwhelmed).
    - **Easy items** reinforce existing knowledge and prevent catastrophic forgetting.
    - **Explore items** are selected from high-uncertainty regions to improve calibration.

---

## Step 5: Select Items

Now use the policy to select a batch of items tailored to the model's current ability:

```python
# Select a batch of 4 items
result = policy.select(store, competence, batch_size=4)

print(f"Selected {len(result)} items:")
print(f"  Frontier: {result.frontier_count}")
print(f"  Easy:     {result.easy_count}")
print(f"  Explore:  {result.explore_count}")
print()

# Retrieve the actual items
for item_id in result.item_ids:
    item = store.get_item(item_id)
    if item:
        print(f"  [{item_id}] difficulty={item.difficulty:+.1f}  skills={item.skills}")
```

The output will show items selected at appropriate difficulty levels for the model's current competence.

---

## Step 6: Score Model Outputs with a Judge

After the model generates outputs for the selected items, use a judge backend to score them. For this tutorial, we use the mock judge. In production, you would configure an LLM-based judge (OpenAI, Anthropic, or vLLM).

=== "Mock Judge (for testing)"

    ```python
    from lmadapt import JudgeRegistry

    judge = JudgeRegistry.mock()
    ```

=== "OpenAI Judge"

    ```python
    from lmadapt import JudgeRegistry

    judge = JudgeRegistry.from_config({
        "default": "openai",
        "openai": {
            "api_key": "sk-...",
            "model": "gpt-4o-mini",
        }
    })
    ```

=== "Anthropic Judge"

    ```python
    from lmadapt import JudgeRegistry

    judge = JudgeRegistry.from_config({
        "default": "anthropic",
        "anthropic": {
            "api_key": "sk-ant-...",
            "model": "claude-3-5-haiku-20241022",
        }
    })
    ```

Score individual outputs:

```python
judge = JudgeRegistry.mock()

# Simulate model output for an item
prompt = "Solve for x: 3x - 7 = 2x + 5"
model_output = "3x - 7 = 2x + 5\n3x - 2x = 5 + 7\nx = 12"

decision = judge.score(prompt=prompt, completion=model_output)
print(f"Decision: {decision.decision}")    # "pass" or "fail"
print(f"Score: {decision.score:.2f}")       # 0.0 to 1.0
print(f"Confidence: {decision.confidence:.2f}")
```

Or score a batch:

```python
pairs = [
    ("Compute 247 + 389.", "247 + 389 = 636"),
    ("Find the derivative of f(x) = 3x^4 - 2x^2 + x - 7.", "f'(x) = 12x^3 - 4x + 1"),
]

decisions = judge.score_batch(pairs)
for (prompt, _), decision in zip(pairs, decisions):
    print(f"  {prompt[:40]}...  -> {decision.decision} ({decision.score:.2f})")
```

---

## Step 7: Record Attempts

After scoring, record the attempt in the store. This builds the history needed for competence updates and item calibration.

```python
from lmadapt import Attempt, JudgeDecision

# Create a judge decision
decision = JudgeDecision.pass_decision(score=0.9, confidence=0.85)

# Record the attempt
attempt = Attempt(
    attempt_id="attempt_001",
    item_id="algebra_001",
    model_id="llama-3.1-8b",
    checkpoint_id="step-0",
    output="3x - 7 = 2x + 5\n3x - 2x = 5 + 7\nx = 12",
    decision=decision,
)

store.insert_attempt(attempt)

# You can later query attempts
print(f"Total attempts: {store.count_attempts()}")
print(f"Pass rate for algebra_001: {store.pass_rate_for_item('algebra_001')}")
```

---

## Step 8: Update Competence

After recording attempts, update the model's competence estimates based on the results. The update uses Bayesian inference to shift the mean and reduce the variance as evidence accumulates.

```python
# Simple Bayesian update for a skill
# In practice, you would compute this from all recent attempts
skill = "math"
prior_mean = competence.get_ability(skill)
prior_var = competence.get_variance(skill)

# Suppose the model passed 3/4 math items in this batch
n_correct = 3
n_total = 4
observed_rate = n_correct / n_total

# Simple weighted update (lmadapt provides more sophisticated methods internally)
learning_rate = 0.3
new_mean = prior_mean + learning_rate * (observed_rate - 0.5) * 2
new_var = prior_var * 0.9  # Reduce uncertainty

competence.update_skill(skill, mean=new_mean, variance=new_var, n_attempts=n_total)
store.save_competence(competence)

print(f"Updated math ability: {competence.get_ability('math'):.3f}")
print(f"Updated math variance: {competence.get_variance('math'):.3f}")
```

!!! tip "Competence over time"
    As training progresses, variance shrinks and the mean converges to the model's true ability. The frontier band then shifts to select progressively harder items, creating a natural curriculum.

---

## Complete Training Loop

Here is a complete example that ties all 8 steps together into a multi-iteration training loop:

```python
"""
Complete lmadapt adaptive training loop.

This example demonstrates a full cycle of:
  1. Item selection at the frontier
  2. Model inference (simulated)
  3. Judge scoring
  4. Attempt recording
  5. Competence updates
"""

from lmadapt import (
    ItemStore, Item, SelectionPolicy,
    CompetenceState, Attempt, JudgeDecision, JudgeRegistry,
)
import random
import uuid

# ──────────────────────────────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────────────────────────────

store = ItemStore.open_temp()

# Populate with math and coding items across a range of difficulties
math_items = [
    ("Addition of large numbers", ["math", "arithmetic"], -2.0),
    ("Multi-digit multiplication", ["math", "arithmetic"], -1.5),
    ("Solve linear equation", ["math", "algebra"], -0.5),
    ("Solve quadratic equation", ["math", "algebra"], 0.3),
    ("Polynomial long division", ["math", "algebra"], 0.8),
    ("Derivative of polynomial", ["math", "calculus"], 0.5),
    ("Chain rule application", ["math", "calculus"], 1.0),
    ("Integration by parts", ["math", "calculus"], 1.5),
    ("Taylor series expansion", ["math", "calculus"], 2.0),
    ("Multivariable chain rule", ["math", "calculus"], 2.5),
]

code_items = [
    ("Reverse a string", ["coding", "python", "strings"], -1.5),
    ("FizzBuzz implementation", ["coding", "python", "loops"], -1.0),
    ("Binary search", ["coding", "python", "algorithms"], 0.0),
    ("BFS on a graph", ["coding", "python", "algorithms", "graphs"], 0.8),
    ("Implement a trie", ["coding", "python", "data_structures"], 1.2),
    ("Dijkstra's algorithm", ["coding", "python", "algorithms", "graphs"], 1.5),
    ("Red-black tree insertion", ["coding", "python", "data_structures"], 2.2),
    ("Implement A* search", ["coding", "python", "algorithms"], 1.8),
]

for i, (prompt, skills, difficulty) in enumerate(math_items):
    store.insert_item(Item(
        item_id=f"math_{i:03d}",
        prompt=prompt,
        skills=skills,
        difficulty=difficulty,
        discrimination=1.0 + random.uniform(0, 0.5),
    ))

for i, (prompt, skills, difficulty) in enumerate(code_items):
    store.insert_item(Item(
        item_id=f"code_{i:03d}",
        prompt=prompt,
        skills=skills,
        difficulty=difficulty,
        discrimination=1.0 + random.uniform(0, 0.5),
    ))

print(f"Item store: {store.count_items()} items")

# ──────────────────────────────────────────────────────────────────────
# Initialize competence
# ──────────────────────────────────────────────────────────────────────

model_id = "llama-3.1-8b"
checkpoint_id = "step-0"

competence = store.get_competence(model_id, checkpoint_id)
competence.update_skill("math", mean=0.0, variance=1.0, n_attempts=0)
competence.update_skill("coding", mean=0.0, variance=1.0, n_attempts=0)
store.save_competence(competence)

# ──────────────────────────────────────────────────────────────────────
# Configure selection
# ──────────────────────────────────────────────────────────────────────

policy = SelectionPolicy(frontier_low=0.3, frontier_high=0.7)
policy = policy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
policy = policy.with_seed(123)

judge = JudgeRegistry.mock()

# ──────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────

NUM_CYCLES = 5
BATCH_SIZE = 4

def simulate_model_success(item_difficulty: float, model_ability: float) -> bool:
    """Simulate model success using the IRT 2PL model."""
    import math
    prob = 1.0 / (1.0 + math.exp(-(model_ability - item_difficulty)))
    return random.random() < prob

print("\n--- Starting adaptive training loop ---\n")

for cycle in range(NUM_CYCLES):
    print(f"Cycle {cycle + 1}/{NUM_CYCLES}")
    print(f"  Math ability:   {competence.get_ability('math'):+.2f} (var={competence.get_variance('math'):.2f})")
    print(f"  Coding ability: {competence.get_ability('coding'):+.2f} (var={competence.get_variance('coding'):.2f})")

    # Step 1: Select items
    result = policy.select(store, competence, batch_size=BATCH_SIZE)
    print(f"  Selected: {result.frontier_count} frontier, {result.easy_count} easy, {result.explore_count} explore")

    # Step 2: Simulate model inference and scoring
    math_correct, math_total = 0, 0
    code_correct, code_total = 0, 0

    for item_id in result.item_ids:
        item = store.get_item(item_id)
        if not item:
            continue

        # Determine relevant ability
        if "math" in item.skills:
            ability = competence.get_ability("math")
            is_math = True
        else:
            ability = competence.get_ability("coding")
            is_math = False

        # Simulate success
        passed = simulate_model_success(item.difficulty, ability)

        # Record attempt
        decision = (JudgeDecision.pass_decision(1.0, 0.9) if passed
                    else JudgeDecision.fail_decision(0.0, 0.9))

        attempt = Attempt(
            attempt_id=str(uuid.uuid4()),
            item_id=item_id,
            model_id=model_id,
            checkpoint_id=checkpoint_id,
            output=f"(simulated output, passed={passed})",
            decision=decision,
        )
        store.insert_attempt(attempt)

        # Track results per skill
        if is_math:
            math_total += 1
            math_correct += int(passed)
        else:
            code_total += 1
            code_correct += int(passed)

    # Step 3: Update competence
    if math_total > 0:
        rate = math_correct / math_total
        old_mean = competence.get_ability("math")
        old_var = competence.get_variance("math")
        new_mean = old_mean + 0.3 * (rate - 0.5) * 2
        new_var = max(old_var * 0.85, 0.05)
        competence.update_skill("math", mean=new_mean, variance=new_var,
                                n_attempts=competence.skills[0].n_attempts + math_total)

    if code_total > 0:
        rate = code_correct / code_total
        old_mean = competence.get_ability("coding")
        old_var = competence.get_variance("coding")
        new_mean = old_mean + 0.3 * (rate - 0.5) * 2
        new_var = max(old_var * 0.85, 0.05)
        competence.update_skill("coding", mean=new_mean, variance=new_var,
                                n_attempts=competence.skills[1].n_attempts + code_total)

    store.save_competence(competence)
    print(f"  Results: math={math_correct}/{math_total}, code={code_correct}/{code_total}")
    print()

# ──────────────────────────────────────────────────────────────────────
# Final summary
# ──────────────────────────────────────────────────────────────────────

print("--- Training complete ---")
print(f"Final math ability:   {competence.get_ability('math'):+.3f}")
print(f"Final coding ability: {competence.get_ability('coding'):+.3f}")
print(f"Total attempts recorded: {store.count_attempts()}")

stats = store.stats()
print(f"Database stats: {stats.items_count} items, {stats.attempts_count} attempts")
```

---

## Next Steps

Now that you have a working pipeline, explore these topics:

- **[Core Concepts](concepts.md)** -- Understand the IRT math behind frontier-based selection
- **[Python Guide](../guides/python.md)** -- Full API reference for the Python library
- **[CLI Guide](../guides/cli.md)** -- Manage items and run selections from the command line
- **[Integrations](../integrations/index.md)** -- Plug lmadapt into TRL, OpenRLHF, or Axolotl
