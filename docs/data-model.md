# Data Model

This document defines lmadapt's data schemas and their mappings to industry framework formats.

## Design Principles

- **Parquet-first**: All schemas are designed for efficient columnar storage
- **Framework-compatible**: Direct conversion paths to TRL, OpenRLHF, and Axolotl formats
- **Versioned**: All entities track version and timestamp for reproducibility

## Item

Represents a single task or prompt.

```json
{
  "item_id": "string",
  "family_id": "string",
  "version": "string",
  "prompt": "string",
  "skills": ["reasoning", "coding"],
  "format": "short_answer",
  "eval_type": "unit_test",
  "difficulty": 0.0,
  "discrimination": 1.0,
  "exposure_cap": 1000,
  "active": true,
  "created_at": "2025-01-01T00:00:00Z"
}
```

## Item family

Groups variants of the same underlying task (paraphrases, rewrites).

```json
{
  "family_id": "string",
  "skills": ["reasoning"],
  "constraints": {"topic": "algebra"},
  "rotation_policy": "round_robin"
}
```

## Attempt

One model response to one item.

```json
{
  "attempt_id": "string",
  "item_id": "string",
  "model_id": "string",
  "checkpoint_id": "string",
  "output": "string",
  "judge_decision": "string",
  "judge_score": 0.0,
  "judge_confidence": 0.8,
  "timestamp": "2025-01-01T00:00:00Z"
}
```

## Judge decision

Structured output from the judge layer.

```json
{
  "decision": "pass",
  "score": 0.9,
  "confidence": 0.7,
  "rationale": "short explanation",
  "signals": {"unit_tests": "pass", "rubric": 0.8}
}
```

## Competence state

Per-skill ability and uncertainty for a model or checkpoint.

```json
{
  "model_id": "string",
  "checkpoint_id": "string",
  "skills": {
    "reasoning": {"mean": 0.2, "var": 0.1},
    "coding": {"mean": -0.1, "var": 0.2}
  },
  "last_updated": "2025-01-01T00:00:00Z"
}
```

## Calibration record

Tracks item calibration across checkpoints.

```json
{
  "item_id": "string",
  "difficulty": 0.2,
  "discrimination": 1.1,
  "support": 120,
  "last_updated": "2025-01-01T00:00:00Z"
}
```

## Exposure record

Used to enforce per-item and per-family caps.

```json
{
  "item_id": "string",
  "family_id": "string",
  "exposures": 42,
  "window": "2025-01-01/2025-01-31"
}
```

## Policy config

Selection policy parameters stored for reproducibility.

```json
{
  "policy_id": "string",
  "frontier_band": [0.3, 0.7],
  "mixture": {"frontier": 0.6, "easy": 0.2, "explore": 0.2},
  "coverage": {"reasoning": 0.2, "coding": 0.2},
  "max_exposure_ratio": 0.02
}
```

---

## Framework Format Mappings

lmadapt data converts to industry-standard formats for seamless integration.

### TRL Dataset Formats

#### SFT Format

```json
{
  "prompt": "Write a function to calculate fibonacci...",
  "completion": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
  "skill": "coding"
}
```

**Mapping from lmadapt:**
| lmadapt Field | TRL Field |
|---------------|-----------|
| `item.prompt` | `prompt` |
| `attempt.output` (if `judge_decision == "pass"`) | `completion` |
| `item.skills[0]` | `skill` (optional) |

#### DPO Format

```json
{
  "prompt": "Explain quantum entanglement",
  "chosen": "Quantum entanglement is a phenomenon where...",
  "rejected": "Quantum entanglement means particles are connected...",
  "chosen_score": 0.92,
  "rejected_score": 0.34
}
```

**Mapping from lmadapt:**
| lmadapt Field | TRL Field |
|---------------|-----------|
| `item.prompt` | `prompt` |
| `attempt.output` (highest `judge_score` for item) | `chosen` |
| `attempt.output` (lowest `judge_score` for item) | `rejected` |
| `attempt.judge_score` | `chosen_score` / `rejected_score` |

#### GRPO Prompt Format

```json
{
  "prompt": "Solve this problem step by step: ...",
  "item_id": "math_001"
}
```

### OpenRLHF Formats

#### Prompt Data (JSON Lines)

```json
{"prompt": "What is the capital of France?", "item_id": "geo_001"}
{"prompt": "Write a haiku about programming", "item_id": "creative_001"}
```

#### Reward Function Response

```json
{
  "rewards": [0.85, 0.42, 0.91],
  "kl_rewards": [0.0, 0.0, 0.0],
  "filter_score": [0.95, 0.60, 0.88]
}
```

**Mapping from lmadapt:**
| lmadapt Field | OpenRLHF Field |
|---------------|----------------|
| `judge_decision.score` | `rewards[]` |
| `judge_decision.confidence` | `filter_score[]` |

### Axolotl Formats

#### chatml.intel (DPO)

```json
{
  "system": "",
  "question": "How do you implement a binary search?",
  "chosen": "Here's an efficient binary search implementation...",
  "rejected": "Binary search is when you search..."
}
```

#### chatml.argilla (DPO)

```json
{
  "chosen": [
    {"role": "user", "content": "Explain recursion"},
    {"role": "assistant", "content": "Recursion is a technique where..."}
  ],
  "rejected": [
    {"role": "user", "content": "Explain recursion"},
    {"role": "assistant", "content": "Recursion is complicated..."}
  ]
}
```

#### alpaca (SFT)

```json
{
  "instruction": "Write a Python function to reverse a string",
  "input": "",
  "output": "def reverse_string(s):\n    return s[::-1]"
}
```

### lm-evaluation-harness Format

#### Task Document

```json
{
  "prompt": "What is 2 + 2?",
  "reference": "4",
  "skills": ["arithmetic", "basic_math"],
  "item_id": "math_basic_001",
  "difficulty": -1.5
}
```

---

## Parquet Schemas

For production storage, use these Parquet schemas:

### items.parquet

```
item_id: string (primary key)
family_id: string
version: string
prompt: string
skills: list<string>
format: string
eval_type: string
difficulty: float32
discrimination: float32
exposure_cap: int32
active: bool
created_at: timestamp[us]
```

### attempts.parquet

```
attempt_id: string (primary key)
item_id: string (foreign key)
model_id: string
checkpoint_id: string
output: string
judge_decision: string
judge_score: float32
judge_confidence: float32
judge_rationale: string
timestamp: timestamp[us]
cycle_id: string
```

### competence.parquet

```
model_id: string
checkpoint_id: string
skill: string
mean: float32
variance: float32
n_attempts: int32
last_updated: timestamp[us]
```

---

## Data Validation

### Item Validation Rules

```python
def validate_item(item: dict) -> bool:
    assert item["item_id"], "item_id required"
    assert item["prompt"], "prompt required"
    assert len(item.get("skills", [])) > 0, "at least one skill required"
    assert item.get("difficulty") is None or -5 <= item["difficulty"] <= 5
    assert item.get("discrimination") is None or 0 < item["discrimination"] <= 3
    assert item.get("exposure_cap", 1000) > 0
    return True
```

### Attempt Validation Rules

```python
def validate_attempt(attempt: dict) -> bool:
    assert attempt["attempt_id"], "attempt_id required"
    assert attempt["item_id"], "item_id required"
    assert attempt["model_id"], "model_id required"
    assert attempt["judge_decision"] in ["pass", "fail", "partial"]
    assert 0 <= attempt.get("judge_score", 0) <= 1
    assert 0 <= attempt.get("judge_confidence", 0) <= 1
    return True
```

---

## Storage Recommendations

| Scale | Item Storage | Attempt Storage | Competence Storage |
|-------|--------------|-----------------|-------------------|
| < 10K items | Single Parquet file | Single Parquet file | JSON file |
| 10K-1M items | Partitioned Parquet (by skill) | Partitioned Parquet (by date) | Database table |
| > 1M items | Delta Lake / Iceberg | Delta Lake / Iceberg | Database with caching |

### Partitioning Strategy

```
items/
├── skill=coding/
│   └── data.parquet
├── skill=reasoning/
│   └── data.parquet
└── skill=safety/
    └── data.parquet

attempts/
├── date=2025-01-01/
│   └── data.parquet
├── date=2025-01-02/
│   └── data.parquet
└── ...
```
