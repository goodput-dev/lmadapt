# Calibration

Calibration is the process of estimating IRT parameters (difficulty and discrimination) for items in your bank. Accurate calibration is essential for adaptive selection -- without it, the system cannot determine which items are at the model's frontier.

## What Calibration Does

Calibration estimates two key parameters for each item:

| Parameter | IRT Symbol | Range | Meaning |
|-----------|-----------|-------|---------|
| Difficulty | `b` | -5.0 to 5.0 | Higher = harder item |
| Discrimination | `a` | 0.0 to 3.0 | Higher = better at distinguishing ability levels |

These parameters drive the IRT model that predicts success probability:

```
P(correct | theta, a, b) = 1 / (1 + exp(-a * (theta - b)))
```

Where `theta` is the model's estimated ability on the relevant skill.

## LLM-Based Calibration

LLM-based calibration uses a language model to estimate item difficulty before any empirical data is available. This is useful for bootstrapping a new item bank.

### How It Works

1. The item's prompt is sent to an LLM judge with a structured difficulty estimation prompt
2. The LLM evaluates the item across four factors:
   - **Cognitive Complexity** -- how many reasoning steps are required
   - **Domain Knowledge** -- how much specialized knowledge is needed
   - **Problem Size** -- how complex the input/output is
   - **Mistake Likelihood** -- how likely a capable model is to make errors
3. The LLM returns a difficulty estimate on a 0-1 scale with a confidence score
4. The 0-1 difficulty is mapped to the IRT b-parameter range (-5 to 5)

!!! note "Difficulty Scale Mapping"
    The LLM estimates difficulty on a 0-1 scale. When stored as an IRT parameter, values are typically mapped: 0.0 corresponds to very easy (b ~ -3), 0.5 to moderate (b ~ 0), and 1.0 to very hard (b ~ 3). The raw 0-1 value is stored directly in the `difficulty` field.

### Supported Backends

| Backend | Model Default | Best For |
|---------|--------------|----------|
| `openai` | `gpt-4o-mini` | General purpose, cost-effective |
| `anthropic` | `claude-3-5-haiku-20241022` | High-quality reasoning assessment |
| `vllm` | (user-specified) | Self-hosted, privacy-sensitive workloads |

## Calibration via Python

### Using HuggingFaceImporter

The simplest way to calibrate items is during import with the `calibrate=True` flag:

```python
from lmadapt import ItemStore, JudgeRegistry
from lmadapt.importers import HuggingFaceImporter

store = ItemStore.open("./lmadapt.db")

# Configure the judge
judge = JudgeRegistry()
judge.register_openai("openai", api_key="sk-...")

# Import with calibration
importer = HuggingFaceImporter(store, judge=judge, calibration_backend="openai")

result = importer.import_dataset(
    "gsm8k",
    split="train",
    default_skills=["math", "arithmetic"],
    calibrate=True,              # Enable LLM difficulty estimation
    classify_skills=True,        # Also classify skills via LLM
    skill_taxonomy=["algebra", "arithmetic", "geometry", "word_problems"],
    limit=500,
)

print(f"Imported: {result.imported_count}")
print(f"Calibrated: {result.calibrated_count}")
print(f"Avg difficulty: {result.avg_difficulty:.2f}")
print(f"Skills: {result.skill_distribution}")
```

### Calibrating Existing Items

You can also calibrate items that are already in the store:

```python
from lmadapt import ItemStore, JudgeRegistry
from lmadapt.importers import HuggingFaceImporter

store = ItemStore.open("./lmadapt.db")
judge = JudgeRegistry()
judge.register_openai("openai", api_key="sk-...")

importer = HuggingFaceImporter(store, judge=judge, calibration_backend="openai")

# Get an item and estimate its difficulty
item = store.get_item("gsm8k_abc123")
estimate = importer.estimate_difficulty(item)

if estimate:
    print(f"Difficulty: {estimate.difficulty:.2f}")
    print(f"Confidence: {estimate.confidence:.2f}")
    print(f"Rationale: {estimate.rationale}")
    print(f"Factors: {estimate.factors}")
```

## Calibration via CLI

The `lmadapt-cli calibrate` command provides full calibration capabilities from the command line.

### Basic Usage

```bash
# Calibrate all uncalibrated items with OpenAI
lmadapt-cli calibrate --backend openai --uncalibrated-only

# Calibrate specific items
lmadapt-cli calibrate --items item_001,item_002,item_003

# Calibrate items by skill
lmadapt-cli calibrate --skill math --backend anthropic

# Limit number of items to calibrate
lmadapt-cli calibrate --limit 100 --backend openai
```

### Full Options Reference

```bash
lmadapt-cli calibrate [OPTIONS]

Options:
  -b, --backend <BACKEND>         Backend to use [default: openai]
                                   Choices: openai, anthropic, vllm
      --skill <SKILL>             Filter items by skill
      --items <ITEMS>             Specific item IDs (comma-separated)
      --limit <LIMIT>             Maximum items to calibrate
      --uncalibrated-only         Only calibrate items without estimates
      --status                    Show calibration status (no changes)
      --dry-run                   Preview what would be calibrated
      --openai-api-key <KEY>      OpenAI API key (or OPENAI_API_KEY env)
      --anthropic-api-key <KEY>   Anthropic API key (or ANTHROPIC_API_KEY env)
      --vllm-endpoint <URL>       vLLM endpoint [default: http://localhost:8000]
      --model <MODEL>             Override default model for backend
      --classify-skills           Also classify skills using LLM
      --taxonomy <SKILLS>         Skill taxonomy (comma-separated)
```

### Examples

```bash
# Check calibration status
lmadapt-cli calibrate --status

# Output:
# Calibration Status
# ==================
#
# Total items:     1500
# Calibrated:      1200 (80.0%)
# Uncalibrated:    300
# Avg difficulty:  0.452

# Dry run to see what would be calibrated
lmadapt-cli calibrate --dry-run --skill coding --backend anthropic

# Calibrate with skill classification
lmadapt-cli calibrate \
  --backend openai \
  --model gpt-4o \
  --classify-skills \
  --taxonomy "algebra,calculus,geometry,statistics,number_theory" \
  --limit 200

# Use a self-hosted model via vLLM
lmadapt-cli calibrate \
  --backend vllm \
  --vllm-endpoint http://gpu-server:8000 \
  --model meta-llama/Llama-3-70b-instruct
```

## Calibration via REST API

The server exposes calibration endpoints for programmatic access.

### POST /calibrate

Trigger calibration for a set of items.

**Request:**

```json
{
  "item_ids": ["item_001", "item_002"],
  "skill": null,
  "limit": 100,
  "uncalibrated_only": true,
  "backend": "openai",
  "classify_skills": true,
  "taxonomy": ["math", "coding", "reasoning"]
}
```

**Response:**

```json
{
  "calibrated": 2,
  "failed": 0,
  "avg_difficulty": 0.65,
  "results": [
    {
      "item_id": "item_001",
      "success": true,
      "difficulty": 0.72,
      "confidence": 0.88,
      "skills": ["math", "reasoning"],
      "error": null
    },
    {
      "item_id": "item_002",
      "success": true,
      "difficulty": 0.58,
      "confidence": 0.91,
      "skills": ["coding"],
      "error": null
    }
  ]
}
```

### GET /calibrate/status

Get calibration coverage statistics.

**Query Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `skill` | string | Optional skill filter |

**Response:**

```json
{
  "total_items": 1500,
  "calibrated": 1200,
  "uncalibrated": 300,
  "percent_calibrated": 80.0,
  "avg_difficulty": 0.452,
  "difficulty_distribution": {
    "0.0-0.2": 180,
    "0.2-0.4": 320,
    "0.4-0.6": 410,
    "0.6-0.8": 220,
    "0.8-1.0": 70
  }
}
```

## Empirical Calibration

Once models have attempted items, you can update calibration from observed pass rates.

!!! info "Bayesian Update"
    Empirical calibration uses a Bayesian approach: the LLM-estimated difficulty serves as a prior, and observed pass rates provide likelihood evidence to update the posterior difficulty estimate.

The basic approach:

1. Collect pass/fail attempts for each item across multiple models and checkpoints
2. The observed pass rate provides direct evidence of difficulty
3. Items with low pass rates are harder; items with high pass rates are easier
4. The discrimination parameter is estimated from how sharply pass rates change across ability levels

```python
# Conceptual example of empirical update
observed_pass_rate = 0.35  # 35% of models pass this item
prior_difficulty = 0.6     # LLM estimated difficulty

# Bayesian update (simplified)
weight = min(num_attempts / 50, 1.0)  # Trust empirical more with more data
updated_difficulty = (1 - weight) * prior_difficulty + weight * (1 - observed_pass_rate)
```

## When to Recalibrate

Recalibration is recommended in these scenarios:

| Trigger | Reason | Action |
|---------|--------|--------|
| After N attempts | Empirical data available | Update from observed pass rates |
| Pass rate divergence | LLM estimate was wrong | Rerun LLM calibration or use empirical |
| Periodic schedule | Drift detection | Monthly recalibration check |
| New model family | Different capability profile | Review difficulty ordering |
| Item content update | Prompt changed | Recalibrate the updated item |

!!! warning "Avoid Over-Calibration"
    Frequent recalibration with too few samples can introduce noise. Wait until you have at least 20-30 attempts per item before trusting empirical estimates over LLM priors.

## Calibration Quality

### Confidence Scores

Each calibration estimate includes a confidence score (0-1) from the LLM. Use this to prioritize recalibration:

- **High confidence (> 0.8):** LLM is fairly certain about the difficulty
- **Medium confidence (0.5-0.8):** Reasonable estimate, prioritize for empirical validation
- **Low confidence (< 0.5):** Unreliable estimate, recalibrate soon

### Coverage Metrics

Monitor calibration coverage via the status endpoints:

```bash
# CLI
lmadapt-cli calibrate --status

# REST
curl http://localhost:8080/calibrate/status
```

Target at least 80% calibration coverage before relying on adaptive selection. Uncalibrated items (difficulty = 0.0) are treated as medium difficulty and may be suboptimally selected.

## Skill Classification

The `--classify-skills` option uses LLM to assign skill labels from a predefined taxonomy.

### Defining a Taxonomy

```bash
lmadapt-cli calibrate \
  --classify-skills \
  --taxonomy "algebra,calculus,geometry,statistics,combinatorics,number_theory"
```

The LLM will only assign skills that appear in your taxonomy -- it will not invent new categories.

### Best Practices for Taxonomies

- Keep taxonomies to 10-30 skills for best classification accuracy
- Use specific, non-overlapping categories
- Include a "general" or "other" category for edge cases
- Test taxonomy on a sample before full classification

```python
# Python example with taxonomy
result = importer.import_dataset(
    "math_dataset",
    classify_skills=True,
    skill_taxonomy=[
        "algebra",
        "calculus",
        "geometry",
        "statistics",
        "combinatorics",
        "number_theory",
        "logic",
        "probability",
    ],
)
```
