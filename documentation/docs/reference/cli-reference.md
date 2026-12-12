# CLI Reference

```
lmadapt-cli [GLOBAL OPTIONS] <COMMAND> [ARGS]
```

## Global Options

| Option | Type | Default | Env Var | Description |
|--------|------|---------|---------|-------------|
| `--db-path` | PATH | `./lmadapt.db` | `LMADAPT_DB_PATH` | Database file path |
| `--log-level` | LEVEL | `info` | `LMADAPT_LOG_LEVEL` | `trace`, `debug`, `info`, `warn`, `error` |
| `--help`, `-h` | | | | Print help |
| `--version`, `-V` | | | | Print version |

## Environment Variables

| Variable | Description |
|----------|-------------|
| `LMADAPT_DB_PATH` | Default database path |
| `LMADAPT_LOG_LEVEL` | Default log level |
| `LMADAPT_JUDGE_CONFIG` | Path to judge configuration file |
| `LMADAPT_BIND_ADDR` | Server bind address (for serve command) |

## Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Success |
| `1` | General error |
| `2` | Invalid arguments / usage error |
| `3` | Database error |
| `4` | I/O error (file not found, permission denied) |
| `5` | Backend unavailable |

---

## stats

Display database statistics.

```
lmadapt-cli stats [OPTIONS]
```

### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--detailed` | flag | false | Show per-skill breakdowns |

### Output

```
Items:       1,500
Attempts:   45,000
Competence:     12
Exposures:  23,400
DB Size:     2.1 MB
```

With `--detailed`:

```
Items:       1,500
  algebra:       450
  calculus:      320
  geometry:      280
  ...
Attempts:   45,000
Competence:     12
Exposures:  23,400
DB Size:     2.1 MB
```

### Example

```bash
lmadapt-cli --db-path ./train.db stats --detailed
```

---

## import

Import items from a file.

```
lmadapt-cli import -i FILE [OPTIONS]
```

### Options

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--input` | `-i` | PATH | required | Input file path |
| `--format` | `-f` | string | auto-detect | `json` or `jsonl` |
| `--dry-run` | | flag | false | Validate without writing |
| `--skip-errors` | | flag | false | Skip invalid records, continue import |

### Input Formats

**JSON** -- Array of item objects:
```json
[
  {"item_id": "x", "prompt": "...", "skills": ["a"]},
  {"item_id": "y", "prompt": "...", "skills": ["b"]}
]
```

**JSONL** -- One item object per line:
```
{"item_id": "x", "prompt": "...", "skills": ["a"]}
{"item_id": "y", "prompt": "...", "skills": ["b"]}
```

### Output

```
Imported 150 items (2 skipped, 0 errors)
```

### Examples

```bash
# Import from JSONL
lmadapt-cli import -i items.jsonl -f jsonl

# Dry run to validate
lmadapt-cli import -i items.json --dry-run

# Skip malformed records
lmadapt-cli import -i items.jsonl --skip-errors
```

---

## export

Export items to a file.

```
lmadapt-cli export -o FILE [OPTIONS]
```

### Options

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--output` | `-o` | PATH | required | Output file path |
| `--format` | `-f` | string | `jsonl` | `jsonl`, `json`, `alpaca`, `sharegpt` |
| `--skill` | | string | all | Filter by skill |
| `--active-only` | | flag | false | Only active items |
| `--limit` | | int | unlimited | Max items to export |

### Output Formats

**jsonl** -- One item per line (full schema)

**json** -- Pretty-printed array of items

**alpaca** -- Alpaca training format:
```json
{"instruction": "...", "input": "", "output": ""}
```

**sharegpt** -- ShareGPT conversation format:
```json
{"conversations": [{"from": "human", "value": "..."}]}
```

### Examples

```bash
# Export all algebra items as JSONL
lmadapt-cli export -o algebra.jsonl --skill algebra

# Export active items as Alpaca format
lmadapt-cli export -o train.json -f alpaca --active-only

# Export first 100 items
lmadapt-cli export -o sample.json -f json --limit 100
```

---

## select

Select a batch of items for a model checkpoint.

```
lmadapt-cli select -m MODEL -c CHECKPOINT [OPTIONS]
```

### Options

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--model` | `-m` | string | required | Model ID |
| `--checkpoint` | `-c` | string | required | Checkpoint ID |
| `--batch-size` | `-b` | int | `16` | Number of items |
| `--output` | `-o` | PATH | stdout | Output file |
| `--format` | `-f` | string | `ids` | `ids`, `prompts`, `json` |
| `--frontier-low` | | float | `0.3` | Lower frontier bound |
| `--frontier-high` | | float | `0.7` | Upper frontier bound |
| `--mixture-frontier` | | float | `0.7` | Frontier proportion |
| `--mixture-easy` | | float | `0.2` | Easy proportion |
| `--mixture-explore` | | float | `0.1` | Explore proportion |
| `--seed` | | int | random | RNG seed |

### Output Formats

**ids** -- One item ID per line:
```
calc-001
calc-003
calc-007
```

**prompts** -- One prompt per line:
```
Solve: 2x + 3 = 7
Find the derivative of x^2
```

**json** -- Full selection result:
```json
{
  "item_ids": ["calc-001", "calc-003"],
  "frontier_count": 11,
  "easy_count": 3,
  "explore_count": 2,
  "skill_distribution": {"algebra": 8}
}
```

### Examples

```bash
# Basic selection
lmadapt-cli select -m llama-7b -c step-5000 -b 32

# Custom mixture with seed
lmadapt-cli select -m llama-7b -c step-5000 \
  --mixture-frontier 0.6 --mixture-easy 0.3 --mixture-explore 0.1 \
  --seed 42 -f json -o batch.json

# Narrow frontier band
lmadapt-cli select -m llama-7b -c step-5000 \
  --frontier-low 0.4 --frontier-high 0.6 -b 64
```

---

## item

Item management subcommands.

### item list

List items with optional filtering.

```
lmadapt-cli item list [OPTIONS]
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--skill` | string | all | Filter by skill |
| `--limit` | int | 50 | Max items to display |

**Output:**

```
ID              SKILLS              DIFFICULTY  ACTIVE
calc-001        algebra             0.50        yes
calc-002        algebra,geometry    0.80        yes
calc-003        calculus            -0.30       no
```

**Example:**

```bash
lmadapt-cli item list --skill algebra --limit 20
```

---

### item get

Display a single item's details.

```
lmadapt-cli item get ID
```

**Output:**

```
Item: calc-001
  Prompt:         Solve: 2x + 3 = 7
  Skills:         algebra, linear-equations
  Difficulty:     0.500
  Discrimination: 1.200
  Active:         yes
  Family:         calc-family
  Format:         ShortAnswer
  Eval Type:      ExactMatch
  Source:         math-dataset-v2
  Created:        2025-01-15T10:30:00Z
```

**Example:**

```bash
lmadapt-cli item get calc-001
```

---

### item add

Add a new item.

```
lmadapt-cli item add --item-id ID --prompt TEXT --skills SKILLS [OPTIONS]
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--item-id` | string | required | Unique item ID |
| `--prompt` | string | required | Prompt text |
| `--skills` | string | required | Comma-separated skills |
| `--difficulty` | float | `0.0` | IRT difficulty |
| `--discrimination` | float | `1.0` | IRT discrimination |

**Example:**

```bash
lmadapt-cli item add \
  --item-id calc-050 \
  --prompt "Find the integral of sin(x)dx" \
  --skills calculus,integration \
  --difficulty 0.7 \
  --discrimination 1.5
```

---

### item update

Update an existing item.

```
lmadapt-cli item update ID [OPTIONS]
```

| Option | Type | Description |
|--------|------|-------------|
| `--skills` | string | Comma-separated skills (replaces) |
| `--difficulty` | float | IRT difficulty |
| `--discrimination` | float | IRT discrimination |
| `--active` | bool | `true` or `false` |
| `--source` | string | Origin |
| `--license` | string | License identifier |
| `--prompt` | string | Updated prompt text |
| `--updated-by` | string | Updater identifier |

**Example:**

```bash
lmadapt-cli item update calc-001 \
  --difficulty 0.8 \
  --active false \
  --updated-by "calibration-run-42"
```

---

### item delete

Delete an item.

```
lmadapt-cli item delete ID
```

**Output:**

```
Deleted item: calc-001
```

**Example:**

```bash
lmadapt-cli item delete calc-001
```

---

## calibrate

Run item calibration.

```
lmadapt-cli calibrate [OPTIONS]
```

### Options

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--backend` | `-b` | string | default | Judge backend |
| `--skill` | | string | all | Filter by skill |
| `--items` | | string | all | Comma-separated item IDs |
| `--limit` | | int | unlimited | Max items to calibrate |
| `--uncalibrated-only` | | flag | false | Only uncalibrated items |
| `--status` | | flag | false | Show calibration status only |
| `--dry-run` | | flag | false | Preview without writing |
| `--model` | | string | none | Model to use for calibration |
| `--taxonomy` | | string | none | Comma-separated skill taxonomy |
| `--classify-skills` | | flag | false | Assign skills during calibration |

### Output

Default:
```
Calibrating items...
  calc-001: difficulty=0.50 (pass_rate=0.65, n=20)
  calc-002: difficulty=0.80 (pass_rate=0.35, n=15)
  calc-003: FAILED - insufficient data

Calibrated: 45 | Failed: 2 | Avg difficulty: 0.42
```

With `--status`:
```
Calibration Status (algebra):
  Total items:    150
  Calibrated:     120 (80.0%)
  Uncalibrated:    30
  Avg difficulty:  0.45
  Distribution:    Easy: 35 | Medium: 55 | Hard: 30
```

### Examples

```bash
# Calibrate all uncalibrated algebra items
lmadapt-cli calibrate --skill algebra --uncalibrated-only -b gpt4

# Check calibration status
lmadapt-cli calibrate --status --skill algebra

# Calibrate specific items with skill classification
lmadapt-cli calibrate --items calc-001,calc-002 \
  --classify-skills \
  --taxonomy algebra,calculus,geometry

# Dry run
lmadapt-cli calibrate --skill calculus --dry-run --limit 10
```

---

## Shell Completions

Generate shell completions for your shell:

```bash
# Bash
lmadapt-cli completions bash > ~/.local/share/bash-completion/completions/lmadapt-cli

# Zsh
lmadapt-cli completions zsh > ~/.zfunc/_lmadapt-cli

# Fish
lmadapt-cli completions fish > ~/.config/fish/completions/lmadapt-cli.fish
```
