# CLI Tool Guide

The `lmadapt` command-line tool provides full access to the adaptive task selection
system for scripting, automation, and interactive exploration.

## Installation

```bash
# Install with CLI support
pip install lmadapt

# Verify installation
lmadapt --version
```

The CLI is also available as a standalone binary:

```bash
# From source (requires Rust toolchain)
cargo install lmadapt
```

---

## Global Options

| Option | Short | Description |
|--------|-------|-------------|
| `--db-path <PATH>` | `-d` | Path to the database file |
| `--verbose` | `-v` | Increase output verbosity |
| `--quiet` | `-q` | Suppress non-error output |
| `--format <FORMAT>` | `-f` | Output format: `text`, `json`, `csv` |
| `--help` | `-h` | Show help information |
| `--version` | `-V` | Show version |

---

## Commands

### stats

Display database statistics and summary information.

```bash
# Basic statistics
lmadapt stats -d training.db

# JSON output for scripting
lmadapt stats -d training.db --format json

# Verbose output with per-skill breakdown
lmadapt stats -d training.db -v
```

Example output:

```
Database: training.db (4.2 MB)
Items:    12,847 total (12,103 active)
Skills:   47 unique skills
Attempts: 89,231 total
Models:   3 tracked

Top skills:
  algebra          2,341 items
  python           1,892 items
  reasoning        1,654 items
  geometry         1,201 items
  data_structures    987 items
```

---

### item list

List items in the store with optional filtering.

```bash
# List all items (paginated)
lmadapt item list -d training.db

# Filter by skill
lmadapt item list -d training.db --skill algebra

# Filter by difficulty range
lmadapt item list -d training.db --min-difficulty 0.5 --max-difficulty 0.8

# Filter by source
lmadapt item list -d training.db --source gsm8k

# Limit results
lmadapt item list -d training.db --limit 20 --offset 40

# Output as JSON
lmadapt item list -d training.db --format json

# Show only active items
lmadapt item list -d training.db --active-only

# Show inactive items
lmadapt item list -d training.db --inactive-only
```

---

### item get

Retrieve a specific item by ID.

```bash
# Get item details
lmadapt item get -d training.db item-abc123

# JSON output
lmadapt item get -d training.db item-abc123 --format json
```

Example output:

```
ID:             item-abc123
Prompt:         Prove that the sum of two even numbers is even.
Skills:         mathematical_proof, number_theory
Difficulty:     0.600
Discrimination: 1.200
Family:         even-number-proofs
Format:         proof
Eval Type:      llm_judge
Exposure Cap:   5
Active:         true
Source:         custom_math
Metadata:       {"grade_level": "undergraduate"}
```

---

### item add

Add a new item to the store.

```bash
# Add an item interactively
lmadapt item add -d training.db \
    --prompt "Write a function to reverse a linked list." \
    --skills python,data_structures,algorithms \
    --difficulty 0.5 \
    --discrimination 1.2 \
    --format code_generation \
    --eval-type unit_test

# Add with family grouping
lmadapt item add -d training.db \
    --prompt "Reverse a linked list iteratively." \
    --skills python,data_structures \
    --difficulty 0.5 \
    --family-id linked-list-reversal

# Add from a JSON file
lmadapt item add -d training.db --from-file item.json

# Add multiple items from JSONL
lmadapt item add -d training.db --from-file items.jsonl --batch
```

!!! tip
    When adding items in batch mode from JSONL, each line should be a complete JSON
    object with the item fields.

---

### item update

Update an existing item's fields.

```bash
# Update difficulty after calibration
lmadapt item update -d training.db item-abc123 --difficulty 0.72

# Deactivate an item
lmadapt item update -d training.db item-abc123 --active false

# Update multiple fields
lmadapt item update -d training.db item-abc123 \
    --difficulty 0.8 \
    --discrimination 1.5 \
    --skills "algebra,proof,number_theory"

# Set exposure cap
lmadapt item update -d training.db item-abc123 --exposure-cap 10
```

---

### item delete

Remove an item from the store.

```bash
# Delete a single item
lmadapt item delete -d training.db item-abc123

# Delete with confirmation prompt
lmadapt item delete -d training.db item-abc123 --confirm

# Delete all items matching a filter
lmadapt item delete -d training.db --skill deprecated_skill --all

# Soft delete (deactivate instead of removing)
lmadapt item delete -d training.db item-abc123 --soft
```

!!! warning
    Hard deletion is irreversible. Use `--soft` to deactivate items instead, preserving
    historical data and attempt records.

---

### import

Import items from files or HuggingFace datasets.

```bash
# Import from a JSONL file
lmadapt import -d training.db --file items.jsonl

# Import from a CSV file
lmadapt import -d training.db --file items.csv \
    --prompt-field question \
    --skills-field tags

# Import from HuggingFace
lmadapt import -d training.db \
    --hf-dataset gsm8k \
    --hf-split train \
    --default-skills math,arithmetic \
    --limit 1000

# Import with difficulty calibration
lmadapt import -d training.db \
    --hf-dataset hendrycks/math \
    --hf-split test \
    --calibrate \
    --judge-backend openai \
    --judge-model gpt-4o

# Import with skill classification
lmadapt import -d training.db \
    --hf-dataset open-llm-leaderboard/tasks \
    --classify-skills \
    --skill-taxonomy taxonomy.json

# Import with batch size control
lmadapt import -d training.db \
    --hf-dataset bigcode/humanevalpack \
    --batch-size 50
```

=== "JSONL Format"

    ```json
    {"prompt": "What is 2+2?", "skills": ["arithmetic"], "difficulty": 0.1}
    {"prompt": "Prove P=NP", "skills": ["complexity_theory"], "difficulty": 0.99}
    ```

=== "CSV Format"

    ```csv
    prompt,skills,difficulty,format
    "What is 2+2?","arithmetic",0.1,open_ended
    "Write fizzbuzz","python;loops",0.3,code_generation
    ```

=== "JSON Format"

    ```json
    [
      {"prompt": "What is 2+2?", "skills": ["arithmetic"], "difficulty": 0.1},
      {"prompt": "Prove P=NP", "skills": ["complexity_theory"], "difficulty": 0.99}
    ]
    ```

---

### export

Export items and data from the store.

```bash
# Export all items to JSONL
lmadapt export -d training.db --output items.jsonl

# Export as CSV
lmadapt export -d training.db --output items.csv --format csv

# Export filtered items
lmadapt export -d training.db --output math_items.jsonl --skill algebra

# Export in Axolotl format
lmadapt export -d training.db --output train.jsonl --format alpaca

# Export in ShareGPT format
lmadapt export -d training.db --output train.jsonl --format sharegpt

# Export competence state
lmadapt export -d training.db --competence my-model-v1 --output competence.json

# Export attempt history
lmadapt export -d training.db --attempts --model my-model-v1 --output attempts.jsonl
```

---

### select

Run item selection and output selected items.

```bash
# Basic selection with default policy
lmadapt select -d training.db \
    --model my-model-v1 \
    --batch-size 32

# Custom mixture weights
lmadapt select -d training.db \
    --model my-model-v1 \
    --batch-size 64 \
    --frontier 0.7 \
    --easy 0.15 \
    --explore 0.15

# With constraints
lmadapt select -d training.db \
    --model my-model-v1 \
    --batch-size 32 \
    --exposure-cap 10 \
    --max-family-items 2 \
    --seed 42

# Output as training file
lmadapt select -d training.db \
    --model my-model-v1 \
    --batch-size 128 \
    --output batch.jsonl

# Output just item IDs
lmadapt select -d training.db \
    --model my-model-v1 \
    --batch-size 32 \
    --format ids
```

Example output:

```
Selection Summary:
  Batch size: 32
  Frontier:   19 items (59.4%)
  Easy:        7 items (21.9%)
  Explore:     6 items (18.8%)

Skill distribution:
  algebra:     8
  geometry:    7
  calculus:    6
  statistics:  5
  logic:       4
  topology:    2
```

---

### calibrate

Calibrate item difficulty using model performance or LLM judges.

```bash
# Calibrate all uncalibrated items
lmadapt calibrate -d training.db \
    --judge-backend openai \
    --judge-model gpt-4o

# Calibrate specific skill
lmadapt calibrate -d training.db \
    --skill algebra \
    --judge-backend anthropic \
    --judge-model claude-sonnet-4-20250514

# Calibrate with batch size
lmadapt calibrate -d training.db \
    --batch-size 20 \
    --judge-backend vllm \
    --judge-endpoint http://localhost:8000

# Calibrate using attempt history
lmadapt calibrate -d training.db --from-attempts --model my-model-v1

# Dry run (show what would change)
lmadapt calibrate -d training.db --dry-run --judge-backend openai
```

---

## Common Workflows

### Initial Setup

Set up a new training database from scratch:

```bash
# 1. Create database and import base dataset
lmadapt import -d training.db \
    --hf-dataset gsm8k \
    --hf-split train \
    --default-skills math,arithmetic,word_problems \
    --calibrate \
    --judge-backend openai

# 2. Import additional datasets
lmadapt import -d training.db \
    --hf-dataset bigcode/humanevalpack \
    --hf-split test \
    --default-skills python,algorithms \
    --calibrate

# 3. Verify the database
lmadapt stats -d training.db -v

# 4. Initial selection to verify policy
lmadapt select -d training.db \
    --model base-model \
    --batch-size 10 \
    --format json
```

### Training Loop Integration

Use the CLI in a training script:

```bash
#!/bin/bash
set -e

DB="training.db"
MODEL="my-model-v1"
BATCH_SIZE=64

for STEP in $(seq 1 1000); do
    # Select training batch
    lmadapt select -d "$DB" \
        --model "$MODEL" \
        --batch-size "$BATCH_SIZE" \
        --output "/tmp/batch_${STEP}.jsonl" \
        --format json

    # Run training step (your training script)
    python train_step.py \
        --data "/tmp/batch_${STEP}.jsonl" \
        --checkpoint "checkpoints/step_${STEP}"

    # Generate completions for the batch
    python generate.py \
        --model "checkpoints/step_${STEP}" \
        --prompts "/tmp/batch_${STEP}.jsonl" \
        --output "/tmp/outputs_${STEP}.jsonl"

    # Score and record attempts (via Python or server API)
    python score_and_record.py \
        --db "$DB" \
        --model "$MODEL" \
        --checkpoint "step_${STEP}" \
        --outputs "/tmp/outputs_${STEP}.jsonl"

    # Check progress
    lmadapt stats -d "$DB" --format json | jq '.total_attempts'
done
```

### Export for Training Frameworks

=== "TRL Export"

    ```bash
    # Export SFT-ready dataset
    lmadapt select -d training.db \
        --model my-model \
        --batch-size 1000 \
        --output sft_train.jsonl \
        --format trl-sft
    ```

=== "Axolotl Export"

    ```bash
    # Export in Alpaca format for Axolotl
    lmadapt export -d training.db \
        --output train.jsonl \
        --format alpaca \
        --skill python

    # Export in ShareGPT format
    lmadapt export -d training.db \
        --output train.jsonl \
        --format sharegpt
    ```

=== "OpenRLHF Export"

    ```bash
    # Export prompts for OpenRLHF
    lmadapt select -d training.db \
        --model my-model \
        --batch-size 512 \
        --output prompts.jsonl \
        --format openrlhf
    ```

### Backup and Migration

```bash
# Backup the database
cp training.db "training_backup_$(date +%Y%m%d).db"

# Export everything for migration
lmadapt export -d training.db --output full_export.jsonl --format json
lmadapt export -d training.db --competence my-model-v1 --output competence.json
lmadapt export -d training.db --attempts --output attempts.jsonl

# Import into a new database
lmadapt import -d new_training.db --file full_export.jsonl

# Verify migration
lmadapt stats -d new_training.db
lmadapt stats -d training.db
```

---

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LMADAPT_DB_PATH` | Default database path | None |
| `LMADAPT_LOG_LEVEL` | Logging level (`error`, `warn`, `info`, `debug`, `trace`) | `info` |
| `LMADAPT_FORMAT` | Default output format | `text` |
| `OPENAI_API_KEY` | OpenAI API key for judge/calibration | None |
| `ANTHROPIC_API_KEY` | Anthropic API key for judge/calibration | None |
| `LMADAPT_JUDGE_BACKEND` | Default judge backend | None |
| `LMADAPT_JUDGE_MODEL` | Default judge model | None |
| `LMADAPT_BATCH_SIZE` | Default batch size for operations | `32` |
| `LMADAPT_SEED` | Default random seed | None |
| `LMADAPT_CONFIG` | Path to configuration file | None |

!!! tip
    Set `LMADAPT_DB_PATH` in your shell profile to avoid passing `--db-path` on every
    command:
    ```bash
    export LMADAPT_DB_PATH="$HOME/training/training.db"
    ```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Success |
| `1` | General error |
| `2` | Invalid arguments or usage |
| `3` | Database error (file not found, corruption) |
| `4` | Item not found |
| `5` | Import error (parse failure, network) |
| `6` | Judge/calibration error |
| `7` | Configuration error |
| `10` | Selection returned empty (no eligible items) |

Use exit codes in scripts:

```bash
lmadapt select -d training.db --model my-model --batch-size 32 --output batch.jsonl
case $? in
    0) echo "Selection successful" ;;
    10) echo "No eligible items, consider importing more data" ;;
    3) echo "Database error, check file path" ;;
    *) echo "Unexpected error" ;;
esac
```

---

## Shell Completions

Generate shell completions for your shell:

```bash
# Bash
lmadapt completions bash > /etc/bash_completion.d/lmadapt

# Zsh
lmadapt completions zsh > "${fpath[1]}/_lmadapt"

# Fish
lmadapt completions fish > ~/.config/fish/completions/lmadapt.fish
```

---

## Combining with jq

The JSON output format works well with `jq` for scripting:

```bash
# Get average difficulty of selected items
lmadapt select -d training.db --model my-model --batch-size 100 --format json \
    | jq '[.items[].difficulty] | add / length'

# Get unique skills in the store
lmadapt item list -d training.db --format json \
    | jq '[.[].skills[]] | unique | sort'

# Count items per difficulty bucket
lmadapt item list -d training.db --format json \
    | jq 'group_by(.difficulty | floor * 10 / 10) | map({difficulty: .[0].difficulty | floor * 10 / 10, count: length})'
```
