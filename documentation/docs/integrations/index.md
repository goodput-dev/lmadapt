# Framework Integrations

lmadapt plugs directly into the tools you already use:

| Framework | Integration | Best For |
|-----------|-------------|----------|
| [**TRL**](trl.md) | Direct Python, `reward_func` | Single-node SFT, DPO, PPO, GRPO |
| [**OpenRLHF**](openrlhf.md) | HTTP reward server | Distributed RLHF at scale |
| [**Axolotl**](axolotl.md) | Dataset export (Alpaca, ShareGPT) | Config-driven fine-tuning |
| **lm-eval** | Custom tasks | Adaptive evaluation |

---

Choose the approach that best fits your infrastructure and training workflow.

## Integration Approaches

### Direct Python Library

Best for **single-node training** where the training script and item store run in the
same process.

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.judge import JudgeRegistry

store = ItemStore.open("items.db")
competence = store.get_competence()

policy = SelectionPolicy().with_mixture(
    frontier=0.6,
    easy=0.2,
    exploratory=0.2
)
items = policy.select(store, competence, batch_size=32)
```

!!! tip "When to use"
    - Single GPU or single-node multi-GPU training
    - Prototyping and experimentation
    - When you want the simplest setup with no external services

### HTTP Server

Best for **distributed training** where multiple workers need coordinated access to
the item store and selection logic.

```bash
# Start the lmadapt server
lmadapt serve --store items.db --port 8000

# Workers query the server
curl -X POST http://localhost:8000/select \
  -H "Content-Type: application/json" \
  -d '{"model_id": "my-model", "checkpoint_id": "step-1000", "batch_size": 32}'
```

!!! tip "When to use"
    - Multi-node distributed training (e.g., OpenRLHF with Ray)
    - When you need a centralized reward server
    - Kubernetes or Docker-based deployments

### Export Format

Best for **one-time or offline** dataset generation, where you pre-select items and
export them in a format compatible with your training framework.

```bash
# Export selected items as Alpaca-format JSONL
lmadapt export --store items.db --format alpaca --output train.jsonl --batch-size 1000
```

!!! tip "When to use"
    - Axolotl or other config-driven trainers
    - Multi-phase training with pre-planned curricula
    - When you want to inspect/edit the dataset before training

---

## Decision Flowchart

Use this flowchart to determine which integration approach is right for your use case:

```mermaid
flowchart TD
    A[Start] --> B{Training framework?}
    B -->|TRL| C{Single node?}
    B -->|OpenRLHF| D[HTTP Server]
    B -->|Axolotl| E[Export Format]
    B -->|Custom| C

    C -->|Yes| F{Need online<br/>adaptation?}
    C -->|No| D

    F -->|Yes| G[Direct Python Library]
    F -->|No| H{Pre-planned<br/>curriculum?}

    H -->|Yes| E
    H -->|No| G

    D --> I[Deploy lmadapt server<br/>Configure reward + select endpoints]
    G --> J[Import lmadapt in training script<br/>Use store + policy directly]
    E --> K[Export JSONL/dataset<br/>Point trainer config at files]

    style D fill:#e1f5fe
    style G fill:#e8f5e9
    style E fill:#fff3e0
```

---

## Common Patterns

### Adaptive Training Loop

The most powerful pattern: select items based on the model's current competence,
train on them, record results, and repeat.

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy

store = ItemStore.open("items.db")
policy = SelectionPolicy().with_mixture(
    frontier=0.7,
    easy=0.15,
    exploratory=0.15
)

for step in range(num_steps):
    # 1. Get current competence estimate
    competence = store.get_competence()

    # 2. Select items adapted to current ability
    batch = policy.select(store, competence, batch_size=32)

    # 3. Train on selected items
    outputs = model.generate(batch.prompts)

    # 4. Judge quality and record attempts
    for item_id, prompt, completion in zip(batch.ids, batch.prompts, outputs):
        score = judge.score(prompt, completion)
        store.insert_attempt(item_id, score)
```

### Reward Server

Use the HTTP server as a reward model endpoint for RLHF training. The server
evaluates completions using configured judges and returns reward signals.

```python
import requests

def get_rewards(queries, prompts):
    response = requests.post(
        "http://localhost:8000/reward",
        json={"queries": queries, "prompts": prompts}
    )
    data = response.json()
    return data["rewards"]  # List of float scores
```

**Server response format:**

```json
{
    "rewards": [0.85, 0.42, 0.91, ...],
    "kl_rewards": [0.12, 0.08, 0.15, ...],
    "filter_score": [1.0, 0.0, 1.0, ...]
}
```

### Multi-Phase Training

Structure training into phases with different selection strategies, progressively
increasing difficulty.

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy

store = ItemStore.open("items.db")

# Phase 1: Build foundations with easy items
phase1_policy = SelectionPolicy().with_mixture(
    frontier=0.2, easy=0.7, exploratory=0.1
)
phase1_items = phase1_policy.select(store, store.get_competence(), batch_size=500)

# Phase 2: Challenge with frontier items
phase2_policy = SelectionPolicy().with_mixture(
    frontier=0.7, easy=0.1, exploratory=0.2
)
phase2_items = phase2_policy.select(store, store.get_competence(), batch_size=500)

# Phase 3: Explore gaps
phase3_policy = SelectionPolicy().with_mixture(
    frontier=0.3, easy=0.1, exploratory=0.6
)
phase3_items = phase3_policy.select(store, store.get_competence(), batch_size=500)
```

---

## Framework Comparison

| Feature | TRL | OpenRLHF | Axolotl |
|---------|-----|----------|---------|
| Integration type | Direct Python | HTTP Server | Export |
| Online adaptation | Yes | Yes | No (per-phase) |
| Distributed training | Limited | Full | Limited |
| Reward server | Built-in function | HTTP endpoint | N/A |
| Setup complexity | Low | Medium | Low |
| SFT support | Yes | Yes | Yes |
| DPO support | Yes | Limited | Yes |
| RLHF/PPO support | Yes | Yes | No |
| GRPO support | Yes | No | No |

---

## Next Steps

- [TRL Integration](trl.md) - SFT, DPO, PPO, and GRPO with Hugging Face TRL
- [OpenRLHF Integration](openrlhf.md) - Distributed RLHF with reward server
- [Axolotl Integration](axolotl.md) - Export-based training with Axolotl
