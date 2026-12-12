# Axolotl Integration

Integrate LMAdapt with [Axolotl](https://github.com/OpenAccess-AI-Collective/axolotl)
by exporting adaptively selected items as training datasets. This approach lets you
use LMAdapt's IRT-based selection to curate datasets, then train with Axolotl's
flexible configuration system.

## Export Formats

LMAdapt supports two primary export formats for Axolotl:

=== "Alpaca Format"

    Standard instruction-following format with `instruction`, `input`, and `output` fields.

    ```json
    {
        "instruction": "Explain the concept of recursion.",
        "input": "",
        "output": "Recursion is a programming technique where a function calls itself..."
    }
    ```

    Best for: Simple instruction-following tasks, single-turn Q&A.

=== "ShareGPT Format"

    Multi-turn conversation format with role-based messages.

    ```json
    {
        "conversations": [
            {"from": "system", "value": "You are a helpful assistant."},
            {"from": "human", "value": "Explain the concept of recursion."},
            {"from": "gpt", "value": "Recursion is a programming technique..."}
        ]
    }
    ```

    Best for: Chat models, multi-turn training, system prompts.

---

## Basic Workflow

The Axolotl integration follows a four-step workflow:

```mermaid
flowchart LR
    A[Select Items] --> B[Export JSONL]
    B --> C[Configure Axolotl]
    C --> D[Train]

    style A fill:#e8f5e9
    style B fill:#e1f5fe
    style C fill:#fff3e0
    style D fill:#fce4ec
```

1. **Select** - Use LMAdapt's adaptive policies to choose training items
2. **Export** - Write selected items to JSONL in Alpaca or ShareGPT format
3. **Configure** - Point your Axolotl YAML config at the exported file
4. **Train** - Run Axolotl training as usual

---

## Python Export API

### Alpaca Format

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.integrations.axolotl import AxolotlAdapter

store = ItemStore.open("items.db")
competence = store.get_competence()

# Select items
policy = SelectionPolicy().with_mixture(
    frontier=0.6, easy=0.2, exploratory=0.2
)
selected = policy.select(store, competence, batch_size=1000)

# Export as Alpaca format
alpaca_data = AxolotlAdapter.to_alpaca_format(store, selected.ids)

# Write to JSONL file
AxolotlAdapter.export_jsonl(store, selected.ids, "train_alpaca.jsonl", format_type="alpaca")
```

### ShareGPT Format

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.integrations.axolotl import AxolotlAdapter

store = ItemStore.open("items.db")
competence = store.get_competence()

policy = SelectionPolicy().with_mixture(
    frontier=0.6, easy=0.2, exploratory=0.2
)
selected = policy.select(store, competence, batch_size=1000)

# Export as ShareGPT format with system prompt
sharegpt_data = AxolotlAdapter.to_sharegpt_format(
    store, selected.ids,
    system_prompt="You are a helpful coding assistant."
)

# Write to JSONL file
AxolotlAdapter.export_jsonl(
    store, selected.ids, "train_sharegpt.jsonl", format_type="sharegpt"
)
```

---

## CLI Export Commands

Export datasets directly from the command line:

=== "Alpaca"

    ```bash
    lmadapt export \
        --store items.db \
        --format alpaca \
        --output train_alpaca.jsonl \
        --batch-size 1000 \
        --mixture frontier=0.6,easy=0.2,exploratory=0.2
    ```

=== "ShareGPT"

    ```bash
    lmadapt export \
        --store items.db \
        --format sharegpt \
        --output train_sharegpt.jsonl \
        --batch-size 1000 \
        --mixture frontier=0.6,easy=0.2,exploratory=0.2 \
        --system-prompt "You are a helpful coding assistant."
    ```

=== "With Skill Filter"

    ```bash
    lmadapt export \
        --store items.db \
        --format alpaca \
        --output train_math.jsonl \
        --batch-size 500 \
        --mixture frontier=0.7,easy=0.1,exploratory=0.2 \
        --skills math,reasoning
    ```

---

## Multi-Phase Training

Structure training into progressive difficulty phases, exporting a separate dataset
for each phase:

### Phase Definition

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.integrations.axolotl import AxolotlAdapter

store = ItemStore.open("items.db")

phases = [
    {
        "name": "phase1_easy",
        "mixture": {"frontier": 0.2, "easy": 0.7, "exploratory": 0.1},
        "batch_size": 500,
        "output": "data/phase1_easy.jsonl",
    },
    {
        "name": "phase2_focused",
        "mixture": {"frontier": 0.6, "easy": 0.2, "exploratory": 0.2},
        "batch_size": 500,
        "output": "data/phase2_focused.jsonl",
    },
    {
        "name": "phase3_hard",
        "mixture": {"frontier": 0.8, "easy": 0.05, "exploratory": 0.15},
        "batch_size": 500,
        "output": "data/phase3_hard.jsonl",
    },
]

for phase in phases:
    competence = store.get_competence()
    policy = SelectionPolicy().with_mixture(
        frontier=phase["mixture"]["frontier"],
        easy=phase["mixture"]["easy"],
        exploratory=phase["mixture"]["exploratory"],
    )
    selected = policy.select(store, competence, batch_size=phase["batch_size"])

    AxolotlAdapter.export_jsonl(
        store, selected.ids, phase["output"], format_type="alpaca"
    )
    print(f"Exported {len(selected.ids)} items to {phase['output']}")
```

### Phase-Specific Axolotl Configs

=== "Phase 1: Easy"

    ```yaml
    # phase1_config.yml
    base_model: meta-llama/Llama-3.1-8B
    model_type: LlamaForCausalLM

    datasets:
      - path: data/phase1_easy.jsonl
        type: alpaca

    sequence_len: 2048
    num_epochs: 3
    learning_rate: 2e-5
    output_dir: ./output/phase1

    adapter: lora
    lora_r: 16
    lora_alpha: 32
    ```

=== "Phase 2: Focused"

    ```yaml
    # phase2_config.yml
    base_model: ./output/phase1  # Continue from phase 1
    model_type: LlamaForCausalLM

    datasets:
      - path: data/phase2_focused.jsonl
        type: alpaca

    sequence_len: 2048
    num_epochs: 2
    learning_rate: 1e-5  # Lower LR for fine-tuning
    output_dir: ./output/phase2

    adapter: lora
    lora_r: 16
    lora_alpha: 32
    ```

=== "Phase 3: Hard"

    ```yaml
    # phase3_config.yml
    base_model: ./output/phase2  # Continue from phase 2
    model_type: LlamaForCausalLM

    datasets:
      - path: data/phase3_hard.jsonl
        type: alpaca

    sequence_len: 4096  # Longer context for hard items
    num_epochs: 2
    learning_rate: 5e-6  # Even lower LR
    output_dir: ./output/phase3

    adapter: lora
    lora_r: 16
    lora_alpha: 32
    ```

Run each phase sequentially:

```bash
# Phase 1: Build foundations
accelerate launch -m axolotl.cli.train phase1_config.yml

# Update competence estimates between phases
lmadapt evaluate --store items.db --model ./output/phase1 --sample-size 100

# Phase 2: Focused training
accelerate launch -m axolotl.cli.train phase2_config.yml

# Update competence again
lmadapt evaluate --store items.db --model ./output/phase2 --sample-size 100

# Phase 3: Hard challenges
accelerate launch -m axolotl.cli.train phase3_config.yml
```

---

## Skill-Specific Datasets

Export separate datasets for different skill domains:

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.integrations.axolotl import AxolotlAdapter

store = ItemStore.open("items.db")
competence = store.get_competence()

skills = ["math", "coding", "reasoning", "writing"]

for skill in skills:
    policy = SelectionPolicy().with_mixture(
        frontier=0.6, easy=0.2, exploratory=0.2
    )
    selected = policy.select(
        store, competence, batch_size=300,
        filter_skills=[skill]
    )

    AxolotlAdapter.export_jsonl(
        store, selected.ids,
        f"data/{skill}_train.jsonl",
        format_type="alpaca"
    )
    print(f"Exported {len(selected.ids)} {skill} items")
```

### Axolotl Multi-Dataset Config

Combine multiple skill-specific datasets with different weights:

```yaml
# multi_skill_config.yml
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM

datasets:
  - path: data/math_train.jsonl
    type: alpaca
    ds_type: json
    weight: 0.3  # Emphasize math

  - path: data/coding_train.jsonl
    type: alpaca
    ds_type: json
    weight: 0.3  # Emphasize coding

  - path: data/reasoning_train.jsonl
    type: alpaca
    ds_type: json
    weight: 0.25

  - path: data/writing_train.jsonl
    type: alpaca
    ds_type: json
    weight: 0.15

dataset_prepared_path: ./prepared_data
sequence_len: 2048
num_epochs: 3
learning_rate: 2e-5
output_dir: ./output/multi_skill

adapter: lora
lora_r: 16
lora_alpha: 32
lora_target_modules:
  - q_proj
  - v_proj
  - k_proj
  - o_proj

micro_batch_size: 4
gradient_accumulation_steps: 8

warmup_steps: 50
optimizer: adamw_torch
lr_scheduler: cosine

bf16: true
tf32: true
gradient_checkpointing: true
```

!!! tip "Dataset Weights"
    Use dataset weights to control the emphasis on different skills. Higher weights
    mean more samples from that dataset per epoch. Adjust based on which skills
    need the most improvement according to LMAdapt's competence estimates.

---

## Adding Reference Answers

Include reference answers for items that have them, which improves training quality:

```python
from lmadapt.store import ItemStore
from lmadapt.integrations.axolotl import AxolotlAdapter

store = ItemStore.open("items.db")

# Export with reference answers as the output field
selected = policy.select(store, competence, batch_size=1000)
alpaca_data = AxolotlAdapter.to_alpaca_format(store, selected.ids)

# Items with reference answers get high-quality outputs
# Items without references can be augmented with model generations
for item in alpaca_data:
    if not item.get("output"):
        # Generate a reference answer using a strong model
        item["output"] = generate_reference(item["instruction"])
```

!!! info "Reference Quality"
    For SFT training, the quality of the `output` field directly impacts training.
    When items lack reference answers, consider using a strong model (e.g., GPT-4)
    to generate them, or filter to only items with existing references.

---

## Evaluation After Training

After training with Axolotl, evaluate the model and update competence estimates:

```python
from lmadapt.store import ItemStore
from lmadapt.judge import JudgeRegistry
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load trained model
model = AutoModelForCausalLM.from_pretrained("./output/phase3")
tokenizer = AutoTokenizer.from_pretrained("./output/phase3")

# Setup evaluation
store = ItemStore.open("items.db")
judge = JudgeRegistry.from_config({
    "type": "llm",
    "model": "gpt-4o-mini",
    "rubric": "correctness"
})

# Evaluate on a sample of items
competence = store.get_competence()
eval_policy = SelectionPolicy().with_mixture(
    frontier=0.5, easy=0.25, exploratory=0.25
)
eval_items = eval_policy.select(store, competence, batch_size=100)

scores = []
for item_id, prompt in zip(eval_items.ids, eval_items.prompts):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=512)
    completion = tokenizer.decode(outputs[0], skip_special_tokens=True)

    score = judge.score(prompt, completion)
    store.insert_attempt(item_id, score)
    scores.append(score)

avg_score = sum(scores) / len(scores)
print(f"Average evaluation score: {avg_score:.3f}")
print(f"Updated competence: {store.get_competence():.3f}")
```

Or use the CLI for quick evaluation:

```bash
lmadapt evaluate \
    --store items.db \
    --model ./output/phase3 \
    --sample-size 100 \
    --judge '{"type": "llm", "model": "gpt-4o-mini", "rubric": "correctness"}'
```

!!! tip "Evaluation Frequency"
    Evaluate after each training phase to update competence estimates. This ensures
    the next phase's selection is properly adapted to the model's current ability.
    Even 50-100 evaluation samples provide meaningful competence updates through
    the IRT model.
