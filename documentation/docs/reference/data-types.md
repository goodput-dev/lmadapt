# Data Types Reference

All data types with their fields, JSON serialization, and semantics.

---

## Enumerations

### ItemFormat

Response format expected from the model.

| Value | Description |
|-------|-------------|
| `FreeForm` | Open-ended text response |
| `ShortAnswer` | Brief factual answer |
| `MultipleChoice` | Selection from options (A/B/C/D) |
| `Code` | Executable code output |

JSON: serialized as string (`"FreeForm"`, `"ShortAnswer"`, etc.)

---

### EvalType

Evaluation method for judging correctness.

| Value | Description |
|-------|-------------|
| `LlmRubric` | LLM-based rubric evaluation |
| `ExactMatch` | String equality check |
| `UnitTest` | Code execution with test cases |
| `Ensemble` | Multiple evaluation methods combined |

JSON: serialized as string (`"LlmRubric"`, `"ExactMatch"`, etc.)

---

### Decision

Outcome of an attempt evaluation.

| Value | Score Range | Description |
|-------|-------------|-------------|
| `Pass` | typically >= 0.5 | Model demonstrated competence |
| `Fail` | typically < 0.5 | Model did not demonstrate competence |
| `Partial` | variable | Partial credit awarded |

JSON: serialized as string (`"Pass"`, `"Fail"`, `"Partial"`)

---

## Core Data Structures

### Item

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `item_id` | string | yes | -- | Unique identifier |
| `prompt` | string | yes | -- | Task prompt text |
| `skills` | string[] | yes | -- | Associated skill tags |
| `difficulty` | float | no | `0.0` | IRT difficulty (logit scale, range ~ -3 to +3) |
| `discrimination` | float | no | `1.0` | IRT discrimination (positive, typically 0.5-2.5) |
| `family_id` | string\|null | no | `null` | Group for related item variants |
| `version` | int\|null | no | `null` | Item version number |
| `format` | ItemFormat\|null | no | `null` | Expected response format |
| `eval_type` | EvalType\|null | no | `null` | Evaluation method |
| `exposure_cap` | int\|null | no | `null` | Max selections allowed |
| `active` | bool | no | `true` | Whether available for selection |
| `source` | string\|null | no | `null` | Origin dataset identifier |
| `created_by` | string\|null | no | `null` | Creator identifier |
| `updated_by` | string\|null | no | `null` | Last updater identifier |
| `created_at` | string\|null | no | auto | ISO 8601 timestamp |
| `updated_at` | string\|null | no | auto | ISO 8601 timestamp |
| `license` | string\|null | no | `null` | License identifier (e.g., `"MIT"`, `"CC-BY-4.0"`) |
| `metadata` | object\|null | no | `null` | Arbitrary key-value pairs |

**JSON Example:**

```json
{
  "item_id": "calc-001",
  "prompt": "Solve: 2x + 3 = 7",
  "skills": ["algebra", "linear-equations"],
  "difficulty": 0.5,
  "discrimination": 1.2,
  "family_id": "calc-family",
  "version": 2,
  "format": "ShortAnswer",
  "eval_type": "ExactMatch",
  "exposure_cap": 10,
  "active": true,
  "source": "math-dataset-v2",
  "created_by": "dataset-loader",
  "updated_by": "calibrator",
  "created_at": "2025-01-15T10:30:00Z",
  "updated_at": "2025-01-20T14:00:00Z",
  "license": "CC-BY-4.0",
  "metadata": {
    "topic": "linear algebra",
    "grade_level": 8
  }
}
```

---

### ItemUpdate

Partial update payload. Only fields present in the JSON are applied; `null` fields are ignored (not set to null).

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | string | Updated prompt text |
| `skills` | string[] | Replace skill list |
| `family_id` | string | Set family group |
| `difficulty` | float | Updated difficulty |
| `discrimination` | float | Updated discrimination |
| `active` | bool | Set active status |
| `source` | string | Set source |
| `license` | string | Set license |
| `metadata` | object | Replace metadata entirely |
| `exposure_cap` | int | Set exposure cap |
| `format` | ItemFormat | Set format |
| `eval_type` | EvalType | Set evaluation type |
| `updated_by` | string | Set updater |

**JSON Example:**

```json
{
  "difficulty": 0.8,
  "active": false,
  "updated_by": "calibration-run-42",
  "metadata": {"recalibrated": true}
}
```

---

### Attempt

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `attempt_id` | string | yes | -- | Unique attempt identifier |
| `item_id` | string | yes | -- | Item attempted |
| `model_id` | string | yes | -- | Model identifier |
| `checkpoint_id` | string | yes | -- | Training checkpoint |
| `output` | string | yes | -- | Model's raw output |
| `decision` | JudgeDecision | yes | -- | Evaluation result |
| `timestamp` | string\|null | no | auto | ISO 8601 timestamp |
| `cycle_id` | string\|null | no | `null` | Training cycle identifier |

**JSON Example:**

```json
{
  "attempt_id": "att-001",
  "item_id": "calc-001",
  "model_id": "llama-7b",
  "checkpoint_id": "step-5000",
  "output": "x = 2",
  "decision": {
    "decision": "Pass",
    "score": 1.0,
    "confidence": 0.95,
    "rationale": "Correct answer",
    "signals": []
  },
  "timestamp": "2025-01-15T12:00:00Z",
  "cycle_id": "cycle-3"
}
```

---

### JudgeDecision

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `decision` | Decision | yes | -- | `Pass`, `Fail`, or `Partial` |
| `score` | float | yes | -- | Numeric score (0.0 - 1.0) |
| `confidence` | float | yes | -- | Judge confidence (0.0 - 1.0) |
| `rationale` | string\|null | no | `null` | Explanation text |
| `signals` | Signal[] | no | `[]` | Additional evaluation signals |

**JSON Example:**

```json
{
  "decision": "Pass",
  "score": 0.92,
  "confidence": 0.88,
  "rationale": "Correct solution with minor formatting issues",
  "signals": [
    {"name": "correctness", "value": 1.0},
    {"name": "clarity", "value": 0.8}
  ]
}
```

---

### Signal

Auxiliary evaluation signal from a judge.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | Signal identifier |
| `value` | float | yes | Signal value (typically 0.0 - 1.0) |

**JSON Example:**

```json
{"name": "coherence", "value": 0.85}
```

---

### CompetenceState

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_id` | string | yes | Model identifier |
| `checkpoint_id` | string | yes | Checkpoint identifier |
| `skills` | SkillEstimate[] | no | Per-skill ability estimates |

**JSON Example:**

```json
{
  "model_id": "llama-7b",
  "checkpoint_id": "step-5000",
  "skills": [
    {"skill": "algebra", "mean": 1.2, "variance": 0.3, "n_attempts": 15},
    {"skill": "calculus", "mean": -0.5, "variance": 0.8, "n_attempts": 5}
  ]
}
```

---

### SkillEstimate

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `skill` | string | yes | Skill name |
| `mean` | float | yes | Ability estimate (logit scale) |
| `variance` | float | yes | Estimate uncertainty |
| `n_attempts` | int | yes | Number of observations |

**JSON Example:**

```json
{"skill": "algebra", "mean": 1.2, "variance": 0.3, "n_attempts": 15}
```

---

## Selection Types

### PolicyConfig

Configuration for the item selection policy.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `policy_id` | string | no | `"default"` | Policy identifier |
| `frontier_band` | [float, float] | no | `[0.3, 0.7]` | IRT probability range for frontier items |
| `mixture` | MixtureConfig | no | see below | Category proportions |
| `exposure_limit` | int\|null | no | `null` | Max selections per item |

**MixtureConfig:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `frontier` | float | `0.7` | Proportion of frontier (challenging) items |
| `easy` | float | `0.2` | Proportion of easy (review) items |
| `explore` | float | `0.1` | Proportion of exploratory items |

Values must sum to 1.0.

**JSON Example:**

```json
{
  "policy_id": "aggressive",
  "frontier_band": [0.25, 0.75],
  "mixture": {
    "frontier": 0.8,
    "easy": 0.1,
    "explore": 0.1
  },
  "exposure_limit": 5
}
```

---

### SelectionResult

| Field | Type | Description |
|-------|------|-------------|
| `item_ids` | string[] | Selected item IDs |
| `prompts` | string[] | Corresponding prompts |
| `skills` | string[][] | Skills per item |
| `frontier_count` | int | Items from frontier band |
| `easy_count` | int | Easy/review items |
| `explore_count` | int | Exploratory items |
| `skill_distribution` | object | Count per skill |

**JSON Example:**

```json
{
  "item_ids": ["calc-001", "calc-003", "geo-012"],
  "prompts": ["Solve: 2x + 3 = 7", "...", "..."],
  "skills": [["algebra"], ["calculus"], ["geometry"]],
  "frontier_count": 11,
  "easy_count": 3,
  "explore_count": 2,
  "skill_distribution": {"algebra": 8, "calculus": 5, "geometry": 3}
}
```

---

## Exposure and Calibration

### ExposureRecord

Tracks how often an item has been selected.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `item_id` | string | yes | Item identifier |
| `window` | string | yes | Time window identifier (e.g., `"all"`, `"cycle-3"`) |
| `count` | int | yes | Number of times selected |
| `last_selected` | string\|null | no | ISO 8601 timestamp of last selection |

**JSON Example:**

```json
{
  "item_id": "calc-001",
  "window": "all",
  "count": 7,
  "last_selected": "2025-01-20T14:30:00Z"
}
```

---

### CalibrationRecord

Stored calibration data for an item.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `item_id` | string | yes | Item identifier |
| `n_attempts` | int | yes | Total calibration attempts |
| `n_passes` | int | yes | Number of passes |
| `pass_rate` | float | yes | `n_passes / n_attempts` |
| `estimated_difficulty` | float | yes | Computed IRT difficulty |
| `last_updated` | string | yes | ISO 8601 timestamp |

**JSON Example:**

```json
{
  "item_id": "calc-001",
  "n_attempts": 20,
  "n_passes": 13,
  "pass_rate": 0.65,
  "estimated_difficulty": 0.5,
  "last_updated": "2025-01-20T14:00:00Z"
}
```

---

### DbStats

| Field | Type | Description |
|-------|------|-------------|
| `items_count` | int | Number of stored items |
| `attempts_count` | int | Number of stored attempts |
| `competence_count` | int | Number of competence records |
| `exposure_count` | int | Number of exposure records |
| `calibration_count` | int | Number of calibration records |
| `size_on_disk` | int | Database file size in bytes |

**JSON Example:**

```json
{
  "items_count": 1500,
  "attempts_count": 45000,
  "competence_count": 12,
  "exposure_count": 23400,
  "calibration_count": 1200,
  "size_on_disk": 2097152
}
```

---

## IRT Parameter Interpretation

lmadapt uses a two-parameter logistic (2PL) Item Response Theory model.

### Difficulty (`b`)

The ability level at which a model has a 50% probability of passing.

| Range | Interpretation | Example |
|-------|---------------|---------|
| `< -2.0` | Very easy | Basic arithmetic |
| `-2.0` to `-0.5` | Easy | Simple algebra |
| `-0.5` to `0.5` | Medium | Multi-step problems |
| `0.5` to `2.0` | Hard | Complex proofs |
| `> 2.0` | Very hard | Research-level problems |

### Discrimination (`a`)

How sharply the item differentiates between ability levels.

| Range | Interpretation | Implication |
|-------|---------------|-------------|
| `< 0.5` | Low | Noisy/unreliable item |
| `0.5` to `1.0` | Moderate | Adequate discrimination |
| `1.0` to `1.5` | Good | Clear ability threshold |
| `1.5` to `2.5` | High | Sharp pass/fail boundary |
| `> 2.5` | Very high | Nearly binary outcome |

### Probability Formula

The probability of model with ability `theta` passing item with difficulty `b` and discrimination `a`:

```
P(pass | theta, a, b) = 1 / (1 + exp(-a * (theta - b)))
```

### Frontier Band

The selection policy targets items where the model's estimated pass probability falls within `[frontier_low, frontier_high]`:

- **Frontier items** (default 0.3-0.7): Maximally informative for ability estimation
- **Easy items** (> frontier_high): Reinforcement and confidence building
- **Explore items** (random): Discover unknown skills, prevent narrow specialization

### Ability (`theta`)

The model's estimated competence on a skill (logit scale, same units as difficulty).

| Ability vs Difficulty | Pass Probability | Category |
|-----------------------|-----------------|----------|
| `theta << b` | near 0% | Too hard |
| `theta = b - 1` | ~27% | Frontier (lower) |
| `theta = b` | 50% | Matched |
| `theta = b + 1` | ~73% | Frontier (upper) |
| `theta >> b` | near 100% | Too easy |

### Variance

Uncertainty in the ability estimate. Decreases with more observations.

| Variance | Confidence | Typical n_attempts |
|----------|-----------|-------------------|
| `> 1.0` | Very low | < 5 |
| `0.5` to `1.0` | Low | 5-10 |
| `0.2` to `0.5` | Moderate | 10-25 |
| `0.05` to `0.2` | High | 25-50 |
| `< 0.05` | Very high | > 50 |
