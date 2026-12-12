# Python API Reference

Complete reference for the `lmadapt` Python package. All classes are implemented in Rust via PyO3.

---

## Item

Training item with IRT parameters and metadata.

```python
from lmadapt import Item

item = Item(
    item_id="calc-001",
    prompt="Solve: 2x + 3 = 7",
    skills=["algebra", "linear-equations"],
    difficulty=0.5,
    discrimination=1.2,
)
item.family_id = "calc-family"
item.format = ItemFormat.ShortAnswer
item.eval_type = EvalType.ExactMatch
```

### Constructor

```python
Item(
    item_id: str,
    prompt: str,
    skills: list[str],
    difficulty: float = 0.0,
    discrimination: float = 1.0,
) -> Item
```

### Attributes

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `item_id` | `str` | required | Unique identifier |
| `prompt` | `str` | required | Task prompt text |
| `skills` | `list[str]` | required | Associated skill tags |
| `difficulty` | `float` | `0.0` | IRT difficulty parameter (logit scale) |
| `discrimination` | `float` | `1.0` | IRT discrimination parameter (positive) |
| `family_id` | `str \| None` | `None` | Group related items (variants/versions) |
| `version` | `int \| None` | `None` | Item version number |
| `format` | `ItemFormat \| None` | `None` | Expected response format |
| `eval_type` | `EvalType \| None` | `None` | Evaluation method |
| `exposure_cap` | `int \| None` | `None` | Max times item can be selected |
| `active` | `bool` | `True` | Whether item is selectable |
| `source` | `str \| None` | `None` | Origin dataset or source |
| `created_by` | `str \| None` | `None` | Creator identifier |
| `updated_by` | `str \| None` | `None` | Last updater identifier |
| `created_at` | `str \| None` | `None` | ISO 8601 creation timestamp |
| `updated_at` | `str \| None` | `None` | ISO 8601 update timestamp |
| `license` | `str \| None` | `None` | License identifier |
| `metadata` | `dict \| None` | `None` | Arbitrary key-value metadata |

---

## ItemUpdate

Partial update payload for modifying existing items.

```python
from lmadapt import ItemUpdate

update = ItemUpdate(difficulty=0.8, active=False, updated_by="calibrator")
store.update_item("calc-001", update)
```

### Constructor

All fields are optional. Only provided fields are applied.

```python
ItemUpdate(
    prompt: str | None = None,
    skills: list[str] | None = None,
    family_id: str | None = None,
    difficulty: float | None = None,
    discrimination: float | None = None,
    active: bool | None = None,
    source: str | None = None,
    license: str | None = None,
    metadata: dict | None = None,
    exposure_cap: int | None = None,
    format: ItemFormat | None = None,
    eval_type: EvalType | None = None,
    updated_by: str | None = None,
) -> ItemUpdate
```

---

## Attempt

Record of a model's attempt at an item.

```python
from lmadapt import Attempt, JudgeDecision

attempt = Attempt(
    attempt_id="att-001",
    item_id="calc-001",
    model_id="llama-7b",
    checkpoint_id="step-5000",
    output="x = 2",
    decision=JudgeDecision.pass_decision(score=1.0, confidence=0.95),
)
```

### Constructor

```python
Attempt(
    attempt_id: str,
    item_id: str,
    model_id: str,
    checkpoint_id: str,
    output: str,
    decision: JudgeDecision,
) -> Attempt
```

### Attributes

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `attempt_id` | `str` | required | Unique attempt identifier |
| `item_id` | `str` | required | Item attempted |
| `model_id` | `str` | required | Model identifier |
| `checkpoint_id` | `str` | required | Training checkpoint |
| `output` | `str` | required | Model's raw output |
| `decision` | `JudgeDecision` | required | Evaluation result |
| `timestamp` | `str \| None` | `None` | ISO 8601 timestamp |
| `cycle_id` | `str \| None` | `None` | Training cycle identifier |

### Methods

| Method | Return Type | Description |
|--------|-------------|-------------|
| `passed()` | `bool` | Whether the decision is `Pass` |
| `score()` | `float` | Numeric score from the decision |

---

## JudgeDecision

Evaluation outcome from an automated judge.

```python
from lmadapt import JudgeDecision

# Static constructors
pass_result = JudgeDecision.pass_decision(score=0.9, confidence=0.85)
fail_result = JudgeDecision.fail_decision(score=0.2, confidence=0.95)

# Full constructor
decision = JudgeDecision(
    decision="Pass",
    score=0.9,
    confidence=0.85,
    rationale="Correct solution with clear steps",
)
```

### Constructor

```python
JudgeDecision(
    decision: str,       # "Pass", "Fail", or "Partial"
    score: float,        # 0.0 - 1.0
    confidence: float,   # 0.0 - 1.0
    rationale: str | None = None,
) -> JudgeDecision
```

### Static Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `pass_decision` | `(score: float, confidence: float) -> JudgeDecision` | Create a Pass decision |
| `fail_decision` | `(score: float, confidence: float) -> JudgeDecision` | Create a Fail decision |

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `decision` | `str` | `"Pass"`, `"Fail"`, or `"Partial"` |
| `score` | `float` | Numeric score |
| `confidence` | `float` | Judge confidence |
| `rationale` | `str \| None` | Explanation text |
| `signals` | `list[Signal] \| None` | Additional evaluation signals |

---

## CompetenceState

Tracks a model's estimated ability across skills.

```python
from lmadapt import CompetenceState

state = CompetenceState(model_id="llama-7b", checkpoint_id="step-5000")
state.update_skill("algebra", mean=1.2, variance=0.3, n_attempts=15)

ability = state.get_ability("algebra")    # 1.2
var = state.get_variance("algebra")       # 0.3
skills = state.skill_names()              # ["algebra"]
```

### Constructor

```python
CompetenceState(
    model_id: str,
    checkpoint_id: str,
) -> CompetenceState
```

### Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `get_ability` | `(skill: str) -> float` | Get mean ability estimate for a skill |
| `get_variance` | `(skill: str) -> float` | Get variance of ability estimate |
| `update_skill` | `(skill: str, mean: float, variance: float, n_attempts: int) -> None` | Set skill estimate |
| `skill_names` | `() -> list[str]` | List all tracked skills |

---

## SkillEstimate

Individual skill estimate within a competence state.

```python
from lmadapt import SkillEstimate

estimate = SkillEstimate(skill="algebra", mean=1.2, variance=0.3, n_attempts=15)
sd = estimate.std_dev()  # sqrt(0.3) ~ 0.548
```

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `skill` | `str` | Skill name |
| `mean` | `float` | Ability estimate (logit scale) |
| `variance` | `float` | Estimate uncertainty |
| `n_attempts` | `int` | Number of observations |

### Methods

| Method | Return Type | Description |
|--------|-------------|-------------|
| `std_dev()` | `float` | Standard deviation (`sqrt(variance)`) |

---

## ItemStore

Persistent storage for items, attempts, competence states, and exposure data.

```python
from lmadapt import ItemStore

# Open or create a database
store = ItemStore.open("/path/to/db")

# Temporary in-memory store (for testing)
store = ItemStore.open_temp()
```

### Static Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `open` | `(path: str) -> ItemStore` | Open/create database at path |
| `open_temp` | `() -> ItemStore` | Create temporary in-memory store |

### Item Operations

| Method | Signature | Description |
|--------|-----------|-------------|
| `insert_item` | `(item: Item) -> None` | Store a new item |
| `get_item` | `(item_id: str) -> Item \| None` | Retrieve item by ID |
| `delete_item` | `(item_id: str) -> bool` | Delete item, returns success |
| `items_by_skill` | `(skill: str) -> list[Item]` | Get all items for a skill |
| `items_by_family` | `(family_id: str) -> list[Item]` | Get all items in a family |
| `active_items` | `() -> list[Item]` | Get all active items |
| `count_items` | `() -> int` | Total item count |

### Attempt Operations

| Method | Signature | Description |
|--------|-----------|-------------|
| `insert_attempt` | `(attempt: Attempt) -> None` | Store an attempt |
| `get_attempt` | `(attempt_id: str) -> Attempt \| None` | Retrieve attempt by ID |
| `attempts_by_item` | `(item_id: str) -> list[Attempt]` | Get attempts for an item |
| `get_attempts_for_item` | `(item_id: str) -> list[Attempt]` | Alias for `attempts_by_item` |
| `pass_rate_for_item` | `(item_id: str) -> float` | Fraction of passing attempts |
| `count_attempts` | `() -> int` | Total attempt count |

### Competence Operations

| Method | Signature | Description |
|--------|-----------|-------------|
| `get_competence` | `(model_id: str, checkpoint_id: str) -> CompetenceState \| None` | Get competence state |
| `save_competence` | `(state: CompetenceState) -> None` | Persist competence state |
| `update_skill` | `(model_id: str, checkpoint_id: str, skill: str, mean: float, variance: float, n_attempts: int) -> None` | Update a single skill directly |
| `checkpoints_for_model` | `(model_id: str) -> list[str]` | List checkpoints for a model |
| `all_models` | `() -> list[str]` | List all model IDs |

### Exposure Operations

| Method | Signature | Description |
|--------|-----------|-------------|
| `get_exposure_count` | `(item_id: str) -> int` | Current exposure count |
| `increment_exposure` | `(item_id: str) -> None` | Increment exposure counter |
| `total_exposures` | `() -> int` | Sum of all exposures |

### Maintenance

| Method | Signature | Description |
|--------|-----------|-------------|
| `flush` | `() -> None` | Force write pending data to disk |
| `stats` | `() -> DbStats` | Get database statistics |

---

## SelectionPolicy

Configures adaptive item selection using IRT-based frontier targeting.

```python
from lmadapt import SelectionPolicy

policy = (
    SelectionPolicy(frontier_low=0.3, frontier_high=0.7)
    .with_mixture(frontier=0.7, easy=0.2, explore=0.1)
    .with_seed(42)
    .with_exposure_cap(10)
    .with_max_family_items(2)
)

result = policy.select(store, competence, batch_size=16)
```

### Constructor

```python
SelectionPolicy(
    policy_id: str = "default",
    frontier_low: float = 0.3,
    frontier_high: float = 0.7,
) -> SelectionPolicy
```

### Builder Methods

All return `self` for chaining.

| Method | Signature | Description |
|--------|-----------|-------------|
| `with_mixture` | `(frontier: float, easy: float, explore: float) -> SelectionPolicy` | Set category proportions (must sum to 1.0) |
| `with_seed` | `(seed: int) -> SelectionPolicy` | Set RNG seed for reproducibility |
| `with_exposure_cap` | `(cap: int) -> SelectionPolicy` | Max times any item can be selected |
| `with_max_family_items` | `(max: int) -> SelectionPolicy` | Max items from same family per batch |

### Selection

| Method | Signature | Description |
|--------|-----------|-------------|
| `select` | `(store: ItemStore, competence: CompetenceState, batch_size: int) -> SelectionResult` | Select a batch of items |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `frontier_band` | `tuple[float, float]` | `(frontier_low, frontier_high)` |
| `mixture` | `tuple[float, float, float]` | `(frontier, easy, explore)` proportions |

---

## SelectionResult

Result of an item selection operation.

```python
result = policy.select(store, competence, batch_size=16)

print(result.count())            # 16
print(result.item_ids)           # ["calc-001", "calc-003", ...]
print(result.frontier_count)     # 11
print(result.easy_count)         # 3
print(result.explore_count)      # 2
print(result.skill_counts())     # {"algebra": 8, "calculus": 5, ...}
```

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `item_ids` | `list[str]` | Selected item IDs |
| `frontier_count` | `int` | Items in the frontier band |
| `easy_count` | `int` | Easy (review) items |
| `explore_count` | `int` | Exploratory items |

### Methods

| Method | Return Type | Description |
|--------|-------------|-------------|
| `count()` | `int` | Total selected items |
| `is_empty()` | `bool` | Whether no items were selected |
| `skill_counts()` | `dict[str, int]` | Item count per skill |

---

## JudgeRegistry

Manages evaluation backends for scoring model outputs.

```python
from lmadapt import JudgeRegistry

# For testing
registry = JudgeRegistry.mock()

# From configuration
registry = JudgeRegistry.from_config({
    "backends": {
        "gpt4": {"type": "openai", "model": "gpt-4"},
        "local": {"type": "local", "model_path": "/models/judge"},
    },
    "default": "gpt4",
})

# Score a single completion
decision = registry.score(
    prompt="Solve: 2x + 3 = 7",
    completion="x = 2",
    backend="gpt4",
)

# Batch scoring
decisions = registry.score_batch(
    pairs=[("prompt1", "completion1"), ("prompt2", "completion2")],
    backend="gpt4",
)
```

### Static Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `mock` | `() -> JudgeRegistry` | Create mock registry (always passes) |
| `from_config` | `(config: dict) -> JudgeRegistry` | Create from configuration dict |

### Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `score` | `(prompt: str, completion: str, backend: str \| None = None) -> JudgeDecision` | Score a single output |
| `score_batch` | `(pairs: list[tuple[str, str]], backend: str \| None = None) -> list[JudgeDecision]` | Score multiple outputs |
| `available_backends` | `() -> list[str]` | List configured backend names |
| `health_check` | `(backend: str \| None = None) -> bool` | Check backend availability |

---

## DbStats

Database statistics snapshot.

```python
stats = store.stats()
print(f"Items: {stats.items_count}")
print(f"Size: {stats.size_on_disk} bytes")
```

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `items_count` | `int` | Number of stored items |
| `attempts_count` | `int` | Number of stored attempts |
| `competence_count` | `int` | Number of competence records |
| `exposure_count` | `int` | Number of exposure records |
| `calibration_count` | `int` | Number of calibration records |
| `size_on_disk` | `int` | Database file size in bytes |
