# lmadapt

**Train smarter: adaptive task selection that targets your model's learning frontier.**

Plugs directly into **TRL**, **OpenRLHF**, **Axolotl**, and **lm-evaluation-harness**.

lmadapt uses Item Response Theory (IRT) to intelligently select training tasks at the optimal difficulty for your model's current ability level. Instead of random sampling or static curricula, lmadapt focuses training on the "frontier"---tasks where the model is challenged but not overwhelmed---maximizing learning efficiency per training step.

---

## Framework Integration

| Framework | Integration | Use Case |
|-----------|-------------|----------|
| [**TRL**](integrations/trl.md) | `DPOTrainer`, `GRPOTrainer`, `SFTTrainer` datasets; judge as `reward_func` | Single-node RLHF/DPO |
| [**OpenRLHF**](integrations/openrlhf.md) | `--remote_rm_url` reward server; `--prompt_data` with mixture sampling | Distributed RLHF |
| [**Axolotl**](integrations/axolotl.md) | Preprocessing pipeline, dataset export (Alpaca, ShareGPT, ChatML) | Fine-tuning workflows |
| **lm-eval** | Custom adaptive evaluation tasks | Efficient evaluation |

---

## Key Features

- **Frontier-based selection** --- Targets tasks where predicted success is 30-70%, the zone where learning signal is strongest
- **Multi-skill competence tracking** --- Maintains Bayesian ability estimates per skill with uncertainty quantification
- **Pluggable judge backends** --- Score outputs with OpenAI, Anthropic, vLLM, regex verifiers, or ensemble judges
- **Framework adapters** --- Native integration with TRL, OpenRLHF, and Axolotl
- **High performance** --- Rust core with zero-copy serialization handles millions of items with sub-second selection
- **Multiple interfaces** --- Python library, CLI tool, and HTTP REST server

---

## How It Works

```
                        ┌──────────────────┐
                        │   Item Store     │
                        │  (tasks + meta)  │
                        └────────┬─────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            │                    │                    │
            ▼                    ▼                    ▼
     ┌─────────────┐    ┌──────────────┐    ┌──────────────┐
     │  Competence  │    │  Selection   │    │    Judge     │
     │   Tracker    │    │   Policy     │    │  Backends    │
     │  (per-skill) │    │  (IRT-based) │    │ (LLM/verify) │
     └──────┬──────┘    └──────┬───────┘    └──────┬───────┘
            │                   │                   │
            └───────────────────┼───────────────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │  Training Framework  │
                     │  (TRL/OpenRLHF/etc) │
                     └─────────────────────┘
```

1. **Store items** with skills, difficulty, and discrimination parameters
2. **Track competence** as the model trains across checkpoints
3. **Select items** at the frontier where learning is maximized
4. **Score outputs** with judge backends
5. **Update competence** and repeat

---

## Quick Example

```python
from lmadapt import ItemStore, Item, SelectionPolicy, JudgeRegistry

# Open a persistent item store
store = ItemStore.open("./training.db")

# Add training tasks
store.insert_item(Item(
    item_id="calc_001",
    prompt="Find the derivative of f(x) = 3x^2 + 2x - 1",
    skills=["calculus", "derivatives"],
    difficulty=0.35,
))

# Get model competence and select optimal items
competence = store.get_competence("llama-3.1-8b", "step-5000")
policy = SelectionPolicy().with_mixture(frontier=0.6, easy=0.2, explore=0.2)
result = policy.select(store, competence, batch_size=100)

print(f"Selected {result.frontier_count} frontier, "
      f"{result.easy_count} easy, {result.explore_count} explore")
```

---

## Installation

```bash
# Quick install (builds everything)
git clone https://github.com/lmadapt/lmadapt.git
cd lmadapt
./install.sh

# Or just Python bindings
pip install lmadapt
```

See [Installation Guide](getting-started/installation.md) for all options including Docker.

---

## Architecture

lmadapt is built as a Rust workspace with Python bindings:

| Crate | Role |
|-------|------|
| `lmadapt-types` | Core data types with zero-copy serialization (rkyv) |
| `lmadapt-store` | Persistent storage using sled embedded database |
| `lmadapt-select` | IRT-based selection algorithms |
| `lmadapt-judge` | Judge backends (OpenAI, Anthropic, vLLM, verifiers) |
| `lmadapt-server` | HTTP REST API server (Axum) |
| `lmadapt-cli` | Command-line interface (Clap) |
| `lmadapt-py` | Python bindings (PyO3 + Maturin) |

---

## Next Steps

<div class="grid cards" markdown>

- **[Installation](getting-started/installation.md)** --- Set up lmadapt for your environment
- **[Quick Start](getting-started/quickstart.md)** --- Build your first adaptive training pipeline
- **[Core Concepts](getting-started/concepts.md)** --- Understand IRT and frontier-based selection
- **[Python Guide](guides/python.md)** --- Complete Python library documentation
- **[CLI Guide](guides/cli.md)** --- Command-line tool reference
- **[Integrations](integrations/index.md)** --- TRL, OpenRLHF, and Axolotl adapters

</div>
