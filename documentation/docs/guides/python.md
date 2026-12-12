# Python Library Guide

This guide covers the complete Python API for **lmadapt**, an adaptive task selection
system for LLM training built on Item Response Theory (IRT). The library is implemented
in Rust with Python bindings via PyO3 for maximum performance.

## Installation

```bash
pip install lmadapt
```

For GPU-accelerated judge backends:

```bash
pip install lmadapt[gpu]
```

## Quick Start

```python
from lmadapt import ItemStore, Item, SelectionPolicy, CompetenceState

# Open or create a database
store = ItemStore.open("training.db")

# Insert training items
item = Item(
    prompt="Prove that the sum of two even numbers is even.",
    skills=["mathematical_proof", "number_theory"],
    difficulty=0.6,
    discrimination=1.2,
)
store.insert_item(item)

# Select items for training
policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
competence = store.get_competence("my-model-v1")
result = policy.select(store, competence, batch_size=32)

print(f"Selected {result.count()} items")
```

---

## ItemStore

The `ItemStore` is the central persistence layer for items, competence states, and
training attempts. It wraps a high-performance embedded database (redb).

### Opening a Store

=== "Persistent Storage"

    ```python
    from lmadapt import ItemStore

    # Open (or create) a database file
    store = ItemStore.open("/path/to/training.db")
    ```

=== "Temporary Storage"

    ```python
    from lmadapt import ItemStore

    # Create an in-memory store for testing
    store = ItemStore.open_temp()
    ```

!!! note
    `open_temp()` creates a temporary database that is deleted when the store is
    dropped. Use it for unit tests and ephemeral experimentation.

### Inserting Items

```python
from lmadapt import ItemStore, Item

store = ItemStore.open("training.db")

item = Item(
    prompt="Write a Python function that computes the Fibonacci sequence.",
    skills=["python", "recursion", "dynamic_programming"],
    difficulty=0.4,
    discrimination=1.0,
    format="code_generation",
    eval_type="unit_test",
    source="custom",
    metadata={"topic": "algorithms", "language": "python"},
)

item_id = store.insert_item(item)
print(f"Inserted item with ID: {item_id}")
```

### Retrieving Items

```python
# Get a single item by ID
item = store.get_item("item-abc123")
if item is not None:
    print(f"Prompt: {item.prompt}")
    print(f"Skills: {item.skills}")
    print(f"Difficulty: {item.difficulty}")

# Get all items for a specific skill
math_items = store.items_by_skill("algebra")
print(f"Found {len(math_items)} algebra items")

# Count total items in the store
total = store.count_items()
print(f"Total items: {total}")
```

### Deleting Items

```python
store.delete_item("item-abc123")
```

!!! warning
    Deleting an item does not remove associated attempts. Historical attempt data is
    preserved for audit purposes.

### Store Statistics

```python
stats = store.stats()
print(f"Total items: {stats['total_items']}")
print(f"Active items: {stats['active_items']}")
print(f"Total attempts: {stats['total_attempts']}")
print(f"Skills: {stats['skill_count']}")
print(f"Database size: {stats['db_size_bytes']} bytes")
```

### Flushing to Disk

```python
# Force pending writes to disk
store.flush()
```

!!! tip
    The store automatically flushes on drop, but explicit flushing is recommended
    before long-running operations or checkpoints.

---

## Item

An `Item` represents a single training task with IRT parameters.

### Item Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `item_id` | `str` | No | Auto-generated UUID | Unique identifier |
| `prompt` | `str` | Yes | - | The task prompt text |
| `skills` | `list[str]` | Yes | - | Skills tested by this item |
| `difficulty` | `float` | No | `0.5` | IRT difficulty parameter (0.0-1.0) |
| `discrimination` | `float` | No | `1.0` | IRT discrimination parameter (0.1-5.0) |
| `family_id` | `str` | No | `None` | Group related items together |
| `format` | `str` | No | `"open_ended"` | Response format expected |
| `eval_type` | `str` | No | `"llm_judge"` | How to evaluate responses |
| `exposure_cap` | `int` | No | `None` | Max times this item can be selected |
| `active` | `bool` | No | `True` | Whether item is available for selection |
| `source` | `str` | No | `None` | Origin dataset or source |
| `metadata` | `dict` | No | `{}` | Arbitrary key-value metadata |

### Creating Items

```python
from lmadapt import Item

# Minimal item
item = Item(
    prompt="What is 2 + 2?",
    skills=["arithmetic"],
)

# Fully specified item
item = Item(
    item_id="math-001",
    prompt="Prove the Pythagorean theorem using similar triangles.",
    skills=["geometry", "mathematical_proof"],
    difficulty=0.75,
    discrimination=1.8,
    family_id="pythagorean-proofs",
    format="proof",
    eval_type="llm_judge",
    exposure_cap=5,
    active=True,
    source="custom_math_set",
    metadata={
        "grade_level": "undergraduate",
        "expected_length": "medium",
    },
)
```

### Format Types

| Format | Description |
|--------|-------------|
| `"open_ended"` | Free-form text response |
| `"code_generation"` | Generate executable code |
| `"multiple_choice"` | Select from options |
| `"proof"` | Mathematical proof |
| `"chain_of_thought"` | Step-by-step reasoning |
| `"classification"` | Categorization task |

### Evaluation Types

| Eval Type | Description |
|-----------|-------------|
| `"llm_judge"` | Evaluated by an LLM judge backend |
| `"unit_test"` | Evaluated by running test cases |
| `"exact_match"` | Compared against reference answer |
| `"regex"` | Matched against a regex pattern |
| `"human"` | Requires manual evaluation |

---

## Attempts

An `Attempt` records a model's interaction with an item and the resulting judgment.

### Recording Attempts

```python
from lmadapt import Attempt, JudgeDecision

# Create an attempt record
attempt = Attempt(
    item_id="math-001",
    model_id="my-model",
    checkpoint_id="step-5000",
    output="The sum of two even numbers 2a and 2b is 2(a+b), which is even.",
    decision=JudgeDecision.pass_decision(
        score=0.9,
        confidence=0.85,
        rationale="Correct proof using algebraic representation.",
    ),
)

# Store the attempt
store.insert_attempt(attempt)
```

### Attempt Fields

| Field | Type | Description |
|-------|------|-------------|
| `attempt_id` | `str` | Auto-generated unique identifier |
| `item_id` | `str` | The item that was attempted |
| `model_id` | `str` | Identifier for the model |
| `checkpoint_id` | `str` | Training checkpoint identifier |
| `output` | `str` | The model's generated response |
| `decision` | `JudgeDecision` | The evaluation result |

### JudgeDecision

```python
from lmadapt import JudgeDecision

# Create a passing decision
decision = JudgeDecision.pass_decision(
    score=0.92,
    confidence=0.88,
    rationale="Solution is correct and well-explained.",
)

# Create a failing decision
decision = JudgeDecision.fail_decision(
    score=0.3,
    confidence=0.95,
    rationale="Solution contains a logical error in step 3.",
)

# Access fields
print(f"Decision: {decision.decision}")    # "pass" or "fail"
print(f"Score: {decision.score}")          # 0.0 to 1.0
print(f"Confidence: {decision.confidence}")# 0.0 to 1.0
print(f"Rationale: {decision.rationale}")  # Explanation string
```

---

## CompetenceState

`CompetenceState` tracks a model's estimated ability across skills using IRT.

### Retrieving Competence

```python
from lmadapt import ItemStore

store = ItemStore.open("training.db")

# Get or create competence state for a model
competence = store.get_competence("my-model-v1")

# Check ability on a specific skill
ability = competence.get_ability("algebra")
variance = competence.get_variance("algebra")
print(f"Algebra ability: {ability:.3f} (variance: {variance:.3f})")

# List all tracked skills
skills = competence.skill_names()
print(f"Tracked skills: {skills}")
```

### Updating Competence

```python
# Update after observing performance
competence.update_skill(
    skill="algebra",
    mean=0.72,
    variance=0.15,
    n_attempts=25,
)

# Persist the updated competence
store.save_competence("my-model-v1", competence)
```

!!! note
    Competence updates are typically performed automatically by the selection system
    after recording attempts. Manual updates are useful for initializing from prior
    knowledge or importing from external evaluations.

### CompetenceState API

| Method | Returns | Description |
|--------|---------|-------------|
| `get_ability(skill)` | `float` | Current ability estimate (default 0.0) |
| `get_variance(skill)` | `float` | Uncertainty in ability estimate (default 1.0) |
| `update_skill(skill, mean, variance, n_attempts)` | `None` | Update skill parameters |
| `skill_names()` | `list[str]` | All tracked skill names |

---

## SelectionPolicy

The `SelectionPolicy` controls how items are selected for training batches using a
mixture of strategies based on IRT.

### Creating a Policy

```python
from lmadapt import SelectionPolicy

# Default mixture: 60% frontier, 20% easy, 20% explore
policy = SelectionPolicy.with_mixture(
    frontier=0.6,   # Items near the model's ability boundary
    easy=0.2,       # Items below current ability (reinforcement)
    explore=0.2,    # Random items for exploration
)
```

!!! tip
    The mixture weights must sum to 1.0. The **frontier** proportion targets items
    where the model has approximately a 50% chance of success -- the optimal learning
    zone according to IRT.

### Policy Configuration

```python
# Set random seed for reproducibility
policy = policy.with_seed(42)

# Limit exposure per item
policy = policy.with_exposure_cap(10)

# Limit items from same family per batch
policy = policy.with_max_family_items(3)
```

### Selecting Items

```python
from lmadapt import ItemStore, SelectionPolicy

store = ItemStore.open("training.db")
competence = store.get_competence("my-model-v1")

policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
result = policy.select(store, competence, batch_size=32)

# Access results
print(f"Total selected: {result.count()}")
print(f"Frontier items: {result.frontier_count}")
print(f"Easy items: {result.easy_count}")
print(f"Explore items: {result.explore_count}")
print(f"Is empty: {result.is_empty()}")

# Get the item IDs
for item_id in result.item_ids:
    item = store.get_item(item_id)
    print(f"  [{item.difficulty:.2f}] {item.prompt[:60]}...")

# Skill distribution in batch
skill_counts = result.skill_counts()
for skill, count in skill_counts.items():
    print(f"  {skill}: {count} items")
```

### SelectionResult Fields

| Field/Method | Type | Description |
|-------------|------|-------------|
| `item_ids` | `list[str]` | Selected item identifiers |
| `frontier_count` | `int` | Items from frontier strategy |
| `easy_count` | `int` | Items from easy strategy |
| `explore_count` | `int` | Items from explore strategy |
| `count()` | `int` | Total items selected |
| `is_empty()` | `bool` | Whether no items were selected |
| `skill_counts()` | `dict[str, int]` | Item count per skill |

---

## JudgeRegistry

The `JudgeRegistry` manages evaluation backends for scoring model outputs.

### Creating a Judge

=== "From Configuration"

    ```python
    from lmadapt import JudgeRegistry

    judge = JudgeRegistry.from_config({
        "backend": "openai",
        "model": "gpt-4o",
        "api_key": "${OPENAI_API_KEY}",
        "temperature": 0.0,
        "rubric": "Evaluate correctness and clarity.",
    })
    ```

=== "Mock Judge (Testing)"

    ```python
    from lmadapt import JudgeRegistry

    # Always returns pass with score 1.0
    judge = JudgeRegistry.mock()
    ```

### Scoring Responses

```python
# Score a single response
decision = judge.score(
    prompt="What is the capital of France?",
    completion="The capital of France is Paris.",
)
print(f"Score: {decision.score}, Decision: {decision.decision}")

# Batch scoring for efficiency
pairs = [
    ("What is 2+2?", "4"),
    ("What is 3*5?", "15"),
    ("What is 10/3?", "3.33"),
]
decisions = judge.score_batch(pairs)
for decision in decisions:
    print(f"  {decision.decision}: {decision.score:.2f}")
```

### Available Backends

```python
backends = JudgeRegistry.available_backends()
print(f"Available: {backends}")
# ['openai', 'anthropic', 'vllm', 'mock', 'regex', 'exact_match', 'ensemble']
```

---

## Framework Adapters

lmadapt integrates with popular LLM training frameworks to provide adaptive training
data.

### TRL (Transformer Reinforcement Learning)

```python
from lmadapt import ItemStore, SelectionPolicy
from lmadapt.adapters import TRLAdapter

store = ItemStore.open("training.db")
competence = store.get_competence("my-model")
policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
result = policy.select(store, competence, batch_size=128)

adapter = TRLAdapter(store, result)

# Convert to SFT dataset
sft_dataset = adapter.to_sft_dataset()

# Convert to DPO dataset (requires paired completions)
dpo_dataset = adapter.to_dpo_dataset()

# Get as HuggingFace Dataset
hf_dataset = adapter.to_hf_dataset()

# Create a reward function for RLHF
reward_fn = adapter.create_reward_fn()
```

### OpenRLHF

```python
from lmadapt.adapters import OpenRLHFAdapter

adapter = OpenRLHFAdapter(store, result)

# Compute rewards for model outputs
rewards = adapter.compute_rewards(outputs=["response1", "response2"])

# Export prompts in OpenRLHF format
prompts = adapter.export_prompts()
```

### Axolotl

```python
from lmadapt.adapters import AxolotlAdapter

adapter = AxolotlAdapter(store, result)

# Convert to Alpaca instruction format
alpaca_data = adapter.to_alpaca_format()

# Convert to ShareGPT conversation format
sharegpt_data = adapter.to_sharegpt_format()

# Export directly to JSONL file
adapter.export_jsonl("/path/to/training_data.jsonl")
```

---

## Error Handling

lmadapt uses a structured exception hierarchy:

```python
from lmadapt import (
    LmadaptError,          # Base exception
    StoreError,            # Database-related errors
    ItemNotFoundError,     # Item does not exist
    SelectionError,        # Selection policy errors
    JudgeError,            # Judge backend errors
    ConfigError,           # Configuration errors
    ImportError,           # Data import errors
)

from lmadapt import ItemStore

store = ItemStore.open("training.db")

try:
    item = store.get_item("nonexistent-id")
except ItemNotFoundError:
    print("Item not found")
except StoreError as e:
    print(f"Database error: {e}")
except LmadaptError as e:
    print(f"General error: {e}")
```

!!! warning
    All lmadapt exceptions inherit from `LmadaptError`. Catch specific exceptions
    first, then fall back to the base class for unexpected errors.

---

## Thread Safety

The `ItemStore` is thread-safe and can be shared across threads:

```python
import threading
from lmadapt import ItemStore, SelectionPolicy

store = ItemStore.open("training.db")

def worker(thread_id: int):
    competence = store.get_competence(f"model-{thread_id}")
    policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
    result = policy.select(store, competence, batch_size=16)
    print(f"Thread {thread_id}: selected {result.count()} items")

threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
```

!!! note
    - Read operations are fully concurrent (multiple readers).
    - Write operations are serialized internally.
    - The store uses Rust's `Arc<RwLock<_>>` internally for safe sharing.
    - Python's GIL is released during Rust operations for true parallelism.

---

## Performance Tips

### Batch Operations

```python
# Prefer batch scoring over individual calls
pairs = [(item.prompt, output) for item, output in zip(items, outputs)]
decisions = judge.score_batch(pairs)  # Single network round-trip
```

### Database Locality

```python
# Open store once, reuse across training loop
store = ItemStore.open("training.db")

for epoch in range(num_epochs):
    for step in range(steps_per_epoch):
        result = policy.select(store, competence, batch_size=32)
        # ... training step ...

store.flush()
```

### Memory Management

```python
# For large item pools, use items_by_skill for targeted queries
# instead of loading all items
relevant_items = store.items_by_skill("target_skill")
```

### Selection Performance

```python
# Larger batch sizes amortize selection overhead
result = policy.select(store, competence, batch_size=128)  # Efficient

# Use exposure caps to prevent repeated selection of easy items
policy = policy.with_exposure_cap(10)

# Family limits prevent over-representation of item variants
policy = policy.with_max_family_items(2)
```

!!! tip
    For stores with 100K+ items, ensure the database file is on SSD storage.
    The B-tree index provides O(log n) lookups regardless of store size.

### Profiling

```python
import time
from lmadapt import ItemStore, SelectionPolicy

store = ItemStore.open("training.db")
competence = store.get_competence("my-model")
policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)

start = time.perf_counter()
result = policy.select(store, competence, batch_size=256)
elapsed = time.perf_counter() - start
print(f"Selection took {elapsed*1000:.1f}ms for {result.count()} items")
```
