# Importing Data Guide

This guide covers importing training items into lmadapt from HuggingFace datasets,
local files, and custom sources. It includes difficulty calibration, skill
classification, and best practices for building effective item pools.

## Overview

lmadapt provides multiple import paths:

| Method | Best For |
|--------|----------|
| `HuggingFaceImporter` (Python) | Programmatic import with full control |
| `lmadapt import` (CLI) | Quick imports and scripting |
| REST API `/items` | Runtime insertion from services |
| Direct `store.insert_item()` | Custom import pipelines |

---

## HuggingFaceImporter

The `HuggingFaceImporter` provides the most feature-rich import path, supporting
automatic difficulty calibration and skill classification.

### Basic Usage

```python
from lmadapt import ItemStore, JudgeRegistry
from lmadapt.importers import HuggingFaceImporter

store = ItemStore.open("training.db")
judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
})

importer = HuggingFaceImporter(store, judge)

# Basic import
result = importer.import_dataset(
    name="gsm8k",
    split="train",
    default_skills=["math", "arithmetic", "word_problems"],
)

print(f"Imported {result.imported_count} items")
print(f"Skipped {result.skipped_count} items")
print(f"Errors: {result.error_count}")
```

### Full Import Options

```python
result = importer.import_dataset(
    name="hendrycks/math",
    split="train",
    default_skills=["math"],
    calibrate=True,              # Estimate difficulty using judge
    classify_skills=True,        # Auto-classify skills using LLM
    skill_taxonomy=[             # Constrain skill classification
        "algebra",
        "geometry",
        "calculus",
        "number_theory",
        "combinatorics",
        "statistics",
        "linear_algebra",
    ],
    limit=5000,                  # Import at most 5000 items
    batch_size=50,               # Process in batches of 50
)
```

### Import Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | `str` | Required | HuggingFace dataset name |
| `split` | `str` | `"train"` | Dataset split to import |
| `default_skills` | `list[str]` | `[]` | Skills assigned to all items |
| `calibrate` | `bool` | `False` | Use judge to estimate difficulty |
| `classify_skills` | `bool` | `False` | Use LLM to classify skills |
| `skill_taxonomy` | `list[str]` | `None` | Allowed skill labels |
| `limit` | `int` | `None` | Maximum items to import |
| `batch_size` | `int` | `100` | Processing batch size |

---

## ImportResult

The `import_dataset()` method returns an `ImportResult` with detailed statistics:

```python
from lmadapt.importers import HuggingFaceImporter, ImportResult

result: ImportResult = importer.import_dataset("gsm8k", split="train")

# Access result fields
print(f"Total processed: {result.total_count}")
print(f"Successfully imported: {result.imported_count}")
print(f"Skipped (duplicates): {result.skipped_count}")
print(f"Errors: {result.error_count}")
print(f"Duration: {result.duration_secs:.1f}s")

# Per-skill counts
for skill, count in result.skill_counts.items():
    print(f"  {skill}: {count} items")

# Difficulty distribution
print(f"Avg difficulty: {result.avg_difficulty:.3f}")
print(f"Min difficulty: {result.min_difficulty:.3f}")
print(f"Max difficulty: {result.max_difficulty:.3f}")

# Error details
for error in result.errors[:5]:
    print(f"  Row {error['row']}: {error['message']}")
```

### ImportResult Fields

| Field | Type | Description |
|-------|------|-------------|
| `total_count` | `int` | Total rows processed |
| `imported_count` | `int` | Successfully imported items |
| `skipped_count` | `int` | Skipped items (duplicates, invalid) |
| `error_count` | `int` | Items that failed to import |
| `duration_secs` | `float` | Total import time |
| `skill_counts` | `dict[str, int]` | Items per skill |
| `avg_difficulty` | `float` | Average difficulty of imported items |
| `min_difficulty` | `float` | Minimum difficulty |
| `max_difficulty` | `float` | Maximum difficulty |
| `errors` | `list[dict]` | Detailed error records |

---

## Supported Datasets

### Mathematics

| Dataset | HuggingFace ID | Items | Recommended Skills |
|---------|---------------|-------|-------------------|
| GSM8K | `gsm8k` | 8,792 | `math`, `arithmetic`, `word_problems` |
| MATH | `hendrycks/math` | 12,500 | `math`, `algebra`, `geometry`, `calculus` |
| MathQA | `math_qa` | 37,297 | `math`, `word_problems` |
| SVAMP | `ChilleD/SVAMP` | 1,000 | `math`, `arithmetic` |
| ASDiv | `EleutherAI/asdiv` | 2,305 | `math`, `arithmetic`, `word_problems` |
| NumGLUE | `numglue` | 10,350 | `math`, `numerical_reasoning` |
| MiniF2F | `cat-searcher/minif2f` | 488 | `math`, `formal_proof` |
| ProofNet | `hoskinson-center/proofnet` | 371 | `math`, `formal_proof`, `lean` |
| Orca-Math | `microsoft/orca-math-word-problems-200k` | 200,035 | `math`, `word_problems` |
| MetaMathQA | `meta-math/MetaMathQA` | 395,000 | `math`, `reasoning` |

### Code

| Dataset | HuggingFace ID | Items | Recommended Skills |
|---------|---------------|-------|-------------------|
| HumanEval | `openai/openai_humaneval` | 164 | `python`, `algorithms` |
| HumanEvalPack | `bigcode/humanevalpack` | 984 | `python`, `javascript`, `cpp`, `go`, `rust`, `java` |
| MBPP | `google-research-datasets/mbpp` | 974 | `python`, `algorithms` |
| APPS | `codeparrot/apps` | 10,000 | `python`, `algorithms`, `data_structures` |
| CodeContests | `deepmind/code_contests` | 13,328 | `algorithms`, `competitive_programming` |
| DS-1000 | `xlangai/DS-1000` | 1,000 | `python`, `data_science`, `numpy`, `pandas` |
| SWE-bench | `princeton-nlp/SWE-bench` | 2,294 | `python`, `software_engineering`, `debugging` |
| LiveCodeBench | `livecodebench/code_generation` | 713 | `algorithms`, `competitive_programming` |
| EvoCodeBench | `FudanSELab/EvoCodeBench` | 275 | `python`, `java`, `software_engineering` |

### Reasoning

| Dataset | HuggingFace ID | Items | Recommended Skills |
|---------|---------------|-------|-------------------|
| ARC-Challenge | `allenai/ai2_arc` | 2,590 | `reasoning`, `science` |
| HellaSwag | `Rowan/hellaswag` | 39,905 | `reasoning`, `commonsense` |
| WinoGrande | `allenai/winogrande` | 44,000 | `reasoning`, `commonsense` |
| PIQA | `ybisk/piqa` | 16,113 | `reasoning`, `physical_intuition` |
| SocialIQA | `allenai/social_i_qa` | 33,410 | `reasoning`, `social_cognition` |
| BoolQ | `google/boolq` | 9,427 | `reasoning`, `reading_comprehension` |
| LogiQA | `lucasmccabe/logiqa` | 8,678 | `logic`, `reasoning` |
| ReClor | `metaeval/reclor` | 6,138 | `logic`, `reading_comprehension` |

### Instruction Following

| Dataset | HuggingFace ID | Items | Recommended Skills |
|---------|---------------|-------|-------------------|
| Alpaca | `tatsu-lab/alpaca` | 52,002 | `instruction_following`, `general` |
| ShareGPT | `anon8231489123/ShareGPT_Vicuna_unfiltered` | 90,000 | `conversation`, `instruction_following` |
| Dolly | `databricks/databricks-dolly-15k` | 15,011 | `instruction_following`, `general` |
| OpenAssistant | `OpenAssistant/oasst1` | 66,497 | `conversation`, `helpfulness` |
| UltraChat | `stingning/ultrachat` | 675,000 | `conversation`, `instruction_following` |
| WizardLM | `WizardLMTeam/WizardLM_evol_instruct_V2_196k` | 196,000 | `instruction_following`, `reasoning` |
| Orca | `Open-Orca/OpenOrca` | 4,233,923 | `reasoning`, `instruction_following` |
| SlimOrca | `Open-Orca/SlimOrca` | 518,000 | `reasoning`, `instruction_following` |

!!! note
    Item counts are approximate and may vary by version. Some datasets require
    accepting a license on HuggingFace before they can be downloaded.

---

## Custom Field Mapping

Different datasets use different field names for prompts, answers, and skills.
The `FieldMapping` system handles this translation.

### Built-in Mappings

```python
from lmadapt.importers import get_mapping

# Get the built-in mapping for a dataset
mapping = get_mapping("gsm8k")
print(f"Prompt field: {mapping.prompt_field}")   # "question"
print(f"Answer field: {mapping.answer_field}")   # "answer"
```

### Custom Mappings

```python
from lmadapt.importers import FieldMapping, register_mapping

# Define a custom mapping
mapping = FieldMapping(
    prompt_field="instruction",
    answer_field="output",
    skills_field="category",         # Optional: field containing skill labels
    difficulty_field="complexity",    # Optional: field with pre-computed difficulty
)

# Register for reuse
register_mapping("my-custom-dataset", mapping)

# Use in import
result = importer.import_dataset(
    name="org/my-custom-dataset",
    split="train",
    field_mapping=mapping,
    default_skills=["general"],
)
```

### FieldMapping Parameters

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `prompt_field` | `str` | `"prompt"` | Field containing the task prompt |
| `answer_field` | `str` | `None` | Field containing reference answer |
| `skills_field` | `str` | `None` | Field containing skill labels |
| `difficulty_field` | `str` | `None` | Field with pre-computed difficulty |

!!! tip
    If the dataset has a `skills_field`, those skills are used instead of
    `default_skills`. If both are present, they are merged.

### Common Dataset Field Names

| Dataset | Prompt Field | Answer Field | Notes |
|---------|-------------|--------------|-------|
| GSM8K | `question` | `answer` | Answer includes chain-of-thought |
| MATH | `problem` | `solution` | Has `level` and `type` fields |
| HumanEval | `prompt` | `canonical_solution` | Has `test` field for unit tests |
| Alpaca | `instruction` | `output` | Has optional `input` field |
| ShareGPT | `conversations` | - | Multi-turn format |
| MBPP | `text` | `code` | Has `test_list` field |
| ARC | `question` | `answerKey` | Multiple choice format |

---

## LLM Difficulty Calibration

When `calibrate=True`, the importer uses the configured judge to estimate item
difficulty based on the complexity of the task.

### How Calibration Works

1. The judge evaluates each item's prompt complexity.
2. It considers factors like: required knowledge, number of reasoning steps,
   ambiguity, and expected response length.
3. Returns a difficulty score between 0.0 (trivial) and 1.0 (extremely hard).

### Calibration Configuration

```python
from lmadapt import ItemStore, JudgeRegistry
from lmadapt.importers import HuggingFaceImporter

store = ItemStore.open("training.db")

# Use a strong model for calibration
judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
    "temperature": 0.0,
    "rubric": """Rate the difficulty of this task on a scale from 0.0 to 1.0:
    - 0.0-0.2: Trivial, basic knowledge
    - 0.2-0.4: Easy, straightforward application
    - 0.4-0.6: Medium, requires reasoning
    - 0.6-0.8: Hard, complex multi-step reasoning
    - 0.8-1.0: Very hard, expert-level knowledge required
    Return only the numeric score.""",
})

importer = HuggingFaceImporter(store, judge)

result = importer.import_dataset(
    name="hendrycks/math",
    split="test",
    default_skills=["math"],
    calibrate=True,
    batch_size=25,   # Smaller batches for rate limiting
)

print(f"Average calibrated difficulty: {result.avg_difficulty:.3f}")
```

!!! warning
    Calibration makes one judge API call per item. For large datasets, this can be
    expensive. Use `limit` to calibrate a subset, or use `batch_size` to control
    rate limiting.

### Calibration Without Import

You can calibrate existing items using the CLI or API:

```bash
# Calibrate all items with default difficulty
lmadapt calibrate -d training.db \
    --uncalibrated-only \
    --judge-backend openai \
    --judge-model gpt-4o \
    --batch-size 50
```

```python
from lmadapt import ItemStore, JudgeRegistry

store = ItemStore.open("training.db")
judge = JudgeRegistry.from_config({"backend": "openai", "model": "gpt-4o"})

# Get items needing calibration
items = store.items_by_skill("math")
uncalibrated = [item for item in items if item.difficulty == 0.5]

# Calibrate in batches
for i in range(0, len(uncalibrated), 50):
    batch = uncalibrated[i:i+50]
    for item in batch:
        decision = judge.score(
            prompt=f"Rate difficulty 0.0-1.0: {item.prompt}",
            completion="",
        )
        item.difficulty = decision.score
        store.insert_item(item)  # Upsert
```

---

## Skill Classification

When `classify_skills=True`, the importer uses an LLM to automatically assign
fine-grained skill labels to each item.

### With Taxonomy

```python
result = importer.import_dataset(
    name="hendrycks/math",
    split="train",
    classify_skills=True,
    skill_taxonomy=[
        "algebra",
        "geometry",
        "trigonometry",
        "calculus",
        "number_theory",
        "combinatorics",
        "statistics",
        "linear_algebra",
        "topology",
        "abstract_algebra",
    ],
)
```

The LLM will assign one or more skills from the taxonomy to each item.

### Without Taxonomy (Open Classification)

```python
result = importer.import_dataset(
    name="tatsu-lab/alpaca",
    split="train",
    classify_skills=True,
    # No taxonomy = LLM generates skill labels freely
)
```

!!! tip
    Using a taxonomy produces more consistent labels but may miss novel skills.
    For exploratory imports, try open classification first, then use the discovered
    skills to build a taxonomy for future imports.

### Taxonomy File Format

```json
{
  "skills": [
    {
      "name": "algebra",
      "description": "Solving equations, inequalities, and algebraic expressions",
      "examples": ["Solve x^2 + 3x - 4 = 0", "Factor 6x^2 - 7x - 3"]
    },
    {
      "name": "geometry",
      "description": "Properties of shapes, angles, areas, and volumes",
      "examples": ["Find the area of a circle with radius 5"]
    }
  ]
}
```

---

## CLI Import from Files

### JSONL Import

```bash
lmadapt import -d training.db --file items.jsonl
```

Expected JSONL format:

```json
{"prompt": "What is 2+2?", "skills": ["arithmetic"], "difficulty": 0.1, "format": "open_ended"}
{"prompt": "Prove the Riemann hypothesis", "skills": ["analysis"], "difficulty": 0.99}
```

### CSV Import

```bash
lmadapt import -d training.db --file items.csv \
    --prompt-field question \
    --skills-field tags \
    --delimiter ","
```

### JSON Array Import

```bash
lmadapt import -d training.db --file items.json
```

### Import Options

| Option | Description | Default |
|--------|-------------|---------|
| `--file <PATH>` | Input file path | Required |
| `--prompt-field <NAME>` | Prompt column/field name | `"prompt"` |
| `--skills-field <NAME>` | Skills column/field name | `"skills"` |
| `--difficulty-field <NAME>` | Difficulty column/field | `"difficulty"` |
| `--default-skills <SKILLS>` | Comma-separated default skills | None |
| `--default-difficulty <FLOAT>` | Default difficulty value | `0.5` |
| `--delimiter <CHAR>` | CSV delimiter | `","` |
| `--skip-header` | Skip first row in CSV | Auto-detect |
| `--batch` | Batch insert mode | `false` |
| `--deduplicate` | Skip duplicate prompts | `true` |

---

## REST API Import

### Single Item

```bash
curl -X POST http://localhost:3000/items \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a binary search implementation.",
    "skills": ["algorithms", "python"],
    "difficulty": 0.4,
    "format": "code_generation",
    "eval_type": "unit_test"
  }'
```

### Batch Import

```bash
curl -X POST http://localhost:3000/items/batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"prompt": "Item 1...", "skills": ["math"], "difficulty": 0.3},
      {"prompt": "Item 2...", "skills": ["code"], "difficulty": 0.5},
      {"prompt": "Item 3...", "skills": ["logic"], "difficulty": 0.7}
    ]
  }'
```

### REST API Calibration

```bash
curl -X POST http://localhost:3000/calibrate \
  -H "Content-Type: application/json" \
  -d '{
    "item_ids": ["item-001", "item-002", "item-003"],
    "method": "judge",
    "judge_config": {
      "backend": "openai",
      "model": "gpt-4o"
    }
  }'
```

---

## Best Practices

### Dataset Sizing

!!! tip
    Start with 1,000-5,000 items per major skill area. The IRT model needs
    sufficient coverage to estimate ability accurately.

| Training Stage | Recommended Pool Size | Diversity |
|---------------|----------------------|-----------|
| Prototyping | 500-1,000 | 2-3 skills |
| Early training | 5,000-10,000 | 5-10 skills |
| Full training | 50,000-200,000 | 20-50 skills |
| Production | 100,000+ | 30+ skills |

### Difficulty Distribution

Aim for a roughly uniform difficulty distribution within each skill:

```python
import numpy as np

# Check difficulty distribution
items = store.items_by_skill("math")
difficulties = [item.difficulty for item in items]

print(f"Mean: {np.mean(difficulties):.3f}")
print(f"Std:  {np.std(difficulties):.3f}")
print(f"Min:  {np.min(difficulties):.3f}")
print(f"Max:  {np.max(difficulties):.3f}")

# Ideal: mean ~0.5, std ~0.25, good spread from 0.1 to 0.9
```

!!! warning
    Avoid datasets where all items have the same difficulty (e.g., all rated 0.5).
    The IRT selection algorithm needs difficulty variance to effectively target the
    model's learning frontier.

### Deduplication

The importer automatically deduplicates by prompt text. For stricter deduplication:

```python
# Check for near-duplicates before import
from lmadapt.importers import HuggingFaceImporter

result = importer.import_dataset(
    name="gsm8k",
    split="train",
    default_skills=["math"],
    deduplicate=True,          # Exact match dedup (default)
    deduplicate_threshold=0.9, # Fuzzy dedup threshold (optional)
)
```

### Incremental Import

For large-scale imports, use incremental batching:

```python
from lmadapt import ItemStore, JudgeRegistry
from lmadapt.importers import HuggingFaceImporter

store = ItemStore.open("training.db")
judge = JudgeRegistry.from_config({"backend": "openai", "model": "gpt-4o"})
importer = HuggingFaceImporter(store, judge)

datasets = [
    ("gsm8k", "train", ["math", "arithmetic"]),
    ("hendrycks/math", "train", ["math"]),
    ("bigcode/humanevalpack", "test", ["code"]),
    ("allenai/ai2_arc", "train", ["reasoning", "science"]),
]

for name, split, skills in datasets:
    print(f"Importing {name}...")
    result = importer.import_dataset(
        name=name,
        split=split,
        default_skills=skills,
        calibrate=True,
        classify_skills=True,
        batch_size=50,
    )
    print(f"  Imported: {result.imported_count}, Skipped: {result.skipped_count}")
    store.flush()

# Final statistics
stats = store.stats()
print(f"\nTotal items: {stats['total_items']}")
print(f"Total skills: {stats['skill_count']}")
```

### Quality Control

After importing, verify data quality:

```bash
# Check statistics
lmadapt stats -d training.db -v

# Spot-check items
lmadapt item list -d training.db --skill math --limit 5 --format json | jq '.'

# Verify difficulty distribution
lmadapt item list -d training.db --format json \
    | jq '[.[].difficulty] | {mean: (add/length), min: min, max: max}'

# Check for skills with too few items
lmadapt stats -d training.db --format json \
    | jq '.skills | to_entries | map(select(.value < 100)) | .[].key'
```
