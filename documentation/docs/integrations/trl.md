# TRL Integration

Integrate LMAdapt's adaptive task selection directly into Hugging Face TRL training
pipelines. This provides online adaptation for SFT, DPO, PPO, and GRPO training.

## Installation

```bash
pip install lmadapt[trl]
```

This installs LMAdapt along with the required TRL and transformers dependencies.

!!! note "Requirements"
    - Python >= 3.9
    - TRL >= 0.7.0
    - transformers >= 4.35.0
    - torch >= 2.0.0

---

## SFT Training

### Basic SFT with Adaptive Selection

=== "Basic Usage"

    ```python
    from lmadapt.store import ItemStore
    from lmadapt.selection import SelectionPolicy
    from lmadapt.integrations.trl import TRLAdapter
    from trl import SFTTrainer, SFTConfig

    # Open the item store
    store = ItemStore.open("items.db")
    competence = store.get_competence()

    # Select items adapted to current model ability
    policy = SelectionPolicy().with_mixture(
        frontier=0.6,
        easy=0.2,
        exploratory=0.2
    )
    selected = policy.select(store, competence, batch_size=1000)

    # Convert to HuggingFace dataset
    dataset = TRLAdapter.to_sft_dataset(store, selected.ids)

    # Train with SFTTrainer
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir="./output",
            num_train_epochs=3,
            per_device_train_batch_size=4,
        ),
        train_dataset=dataset,
    )
    trainer.train()
    ```

=== "With Formatting Function"

    ```python
    from lmadapt.store import ItemStore
    from lmadapt.selection import SelectionPolicy
    from lmadapt.integrations.trl import TRLAdapter
    from trl import SFTTrainer, SFTConfig

    store = ItemStore.open("items.db")
    competence = store.get_competence()

    policy = SelectionPolicy().with_mixture(
        frontier=0.6, easy=0.2, exploratory=0.2
    )
    selected = policy.select(store, competence, batch_size=1000)

    dataset = TRLAdapter.to_sft_dataset(store, selected.ids)

    # Custom formatting function for chat templates
    def formatting_func(example):
        return [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["completion"]},
        ]

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir="./output",
            num_train_epochs=3,
            per_device_train_batch_size=4,
        ),
        train_dataset=dataset,
        formatting_func=formatting_func,
    )
    trainer.train()
    ```

### Adaptive SFT Training Loop

Re-select items periodically as the model improves:

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.judge import JudgeRegistry
from lmadapt.integrations.trl import TRLAdapter
from trl import SFTTrainer, SFTConfig

store = ItemStore.open("items.db")
judge = JudgeRegistry.from_config({
    "type": "llm",
    "model": "gpt-4o-mini",
    "rubric": "correctness"
})

policy = SelectionPolicy().with_mixture(
    frontier=0.7, easy=0.15, exploratory=0.15
)

num_phases = 5
items_per_phase = 200

for phase in range(num_phases):
    # Select items based on current competence
    competence = store.get_competence()
    selected = policy.select(store, competence, batch_size=items_per_phase)
    dataset = TRLAdapter.to_sft_dataset(store, selected.ids)

    # Train for one phase
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=f"./output/phase-{phase}",
            num_train_epochs=1,
            per_device_train_batch_size=4,
        ),
        train_dataset=dataset,
    )
    trainer.train()

    # Evaluate and record attempts
    for item_id, prompt in zip(selected.ids, selected.prompts):
        completion = model.generate(prompt)
        score = judge.score(prompt, completion)
        store.insert_attempt(item_id, score)
```

---

## DPO Training

### Preference Pair Generation

Generate chosen/rejected pairs for Direct Preference Optimization:

```python
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.judge import JudgeRegistry
from lmadapt.integrations.trl import TRLAdapter
from trl import DPOTrainer, DPOConfig

store = ItemStore.open("items.db")
judge = JudgeRegistry.from_config({
    "type": "llm",
    "model": "gpt-4o-mini",
    "rubric": "helpfulness"
})

competence = store.get_competence()
policy = SelectionPolicy().with_mixture(
    frontier=0.7, easy=0.1, exploratory=0.2
)
selected = policy.select(store, competence, batch_size=500)

# Define how to get chosen/rejected pairs
def get_chosen_rejected(item, completions):
    """Score completions and return best/worst as chosen/rejected."""
    scores = [(c, judge.score(item.prompt, c)) for c in completions]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[0][0], scores[-1][0]  # chosen, rejected

# Build DPO dataset
dpo_dataset = TRLAdapter.to_dpo_dataset(
    store, selected.ids, get_chosen_rejected
)
```

### DPOTrainer Setup

```python
trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=DPOConfig(
        output_dir="./dpo-output",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        beta=0.1,
        learning_rate=5e-7,
    ),
    train_dataset=dpo_dataset,
    tokenizer=tokenizer,
)
trainer.train()
```

!!! warning "Reference Model Memory"
    DPO requires keeping a reference model in memory. With large models, consider
    using `peft` (LoRA) to reduce memory usage, or use `ref_model=None` with
    `DPOConfig(ref_model_type="lora")`.

---

## RLHF / PPO Training

### Reward Function

Create a reward function backed by LMAdapt judges:

```python
from lmadapt.store import ItemStore
from lmadapt.judge import JudgeRegistry
from lmadapt.integrations.trl import TRLAdapter

store = ItemStore.open("items.db")
judge = JudgeRegistry.from_config({
    "type": "composite",
    "judges": [
        {"type": "llm", "model": "gpt-4o-mini", "rubric": "correctness", "weight": 0.6},
        {"type": "llm", "model": "gpt-4o-mini", "rubric": "clarity", "weight": 0.4},
    ]
})

# Create a reward function compatible with TRL PPOTrainer
reward_fn = TRLAdapter.create_reward_fn(store, judge)
```

### PPO Training Loop

```python
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.integrations.trl import TRLAdapter

store = ItemStore.open("items.db")
policy = SelectionPolicy().with_mixture(
    frontier=0.7, easy=0.15, exploratory=0.15
)

# Setup PPO
ppo_config = PPOConfig(
    model_name="my-model",
    batch_size=16,
    learning_rate=1.41e-5,
    mini_batch_size=4,
)
model = AutoModelForCausalLMWithValueHead.from_pretrained("my-model")
ppo_trainer = PPOTrainer(ppo_config, model, tokenizer=tokenizer)

# Adaptive PPO loop
for epoch in range(num_epochs):
    competence = store.get_competence()
    selected = policy.select(store, competence, batch_size=16)

    # Tokenize prompts
    query_tensors = [tokenizer.encode(p, return_tensors="pt").squeeze()
                     for p in selected.prompts]

    # Generate responses
    response_tensors = ppo_trainer.generate(query_tensors)
    responses = [tokenizer.decode(r) for r in response_tensors]

    # Compute rewards using lmadapt judge
    rewards = [reward_fn(q, r) for q, r in zip(selected.prompts, responses)]

    # PPO step
    stats = ppo_trainer.step(query_tensors, response_tensors, rewards)

    # Record attempts for competence tracking
    for item_id, reward in zip(selected.ids, rewards):
        store.insert_attempt(item_id, reward.item())
```

---

## GRPO Training

Group Relative Policy Optimization with adaptive selection:

```python
from trl import GRPOTrainer, GRPOConfig
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.judge import JudgeRegistry
from lmadapt.integrations.trl import TRLAdapter

store = ItemStore.open("items.db")
judge = JudgeRegistry.from_config({
    "type": "llm",
    "model": "gpt-4o-mini",
    "rubric": "correctness"
})

competence = store.get_competence()
policy = SelectionPolicy().with_mixture(
    frontier=0.7, easy=0.15, exploratory=0.15
)
selected = policy.select(store, competence, batch_size=1000)

# Convert to HF dataset for GRPO
dataset = TRLAdapter.to_hf_dataset(store, selected.ids)

# Define reward function for GRPO
def reward_function(completions, prompts):
    """Score a batch of completions."""
    scores = []
    for prompt, completion in zip(prompts, completions):
        score = judge.score(prompt, completion)
        scores.append(score)
    return scores

# Configure GRPO trainer
grpo_config = GRPOConfig(
    output_dir="./grpo-output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    num_generations=4,  # Number of completions per prompt
    learning_rate=5e-7,
)

trainer = GRPOTrainer(
    model=model,
    args=grpo_config,
    train_dataset=dataset,
    reward_funcs=[reward_function],
    tokenizer=tokenizer,
)
trainer.train()

# Record results after training
for item_id, prompt in zip(selected.ids, selected.prompts):
    completion = model.generate(prompt)
    score = judge.score(prompt, completion)
    store.insert_attempt(item_id, score)
```

!!! info "GRPO vs PPO"
    GRPO eliminates the need for a separate value model by using group-relative
    advantages. This makes it more memory-efficient while often achieving comparable
    or better performance. Use GRPO when you want RLHF benefits without the
    complexity of training a value head.

---

## Best Practices

### Skill-Based Selection

Target specific skills for focused training:

```python
from lmadapt.selection import SelectionPolicy

# Focus on weak areas
policy = SelectionPolicy().with_mixture(
    frontier=0.8, easy=0.1, exploratory=0.1
)

# Filter by skill tags
competence = store.get_competence()
selected = policy.select(
    store, competence, batch_size=100,
    filter_skills=["reasoning", "math"]
)
```

### Difficulty Progression

Gradually increase difficulty across training:

```python
schedules = [
    # (phase, frontier, easy, exploratory)
    (0, 0.2, 0.7, 0.1),  # Start easy
    (1, 0.4, 0.4, 0.2),  # Balance
    (2, 0.6, 0.2, 0.2),  # Push frontier
    (3, 0.8, 0.1, 0.1),  # Challenge
]

for phase, f, e, x in schedules:
    policy = SelectionPolicy().with_mixture(
        frontier=f, easy=e, exploratory=x
    )
    competence = store.get_competence()
    selected = policy.select(store, competence, batch_size=250)
    # ... train on selected items ...
```

### Recording Attempts

Always record training outcomes for accurate competence estimation:

```python
# After generating a completion
completion = model.generate(prompt)
score = judge.score(prompt, completion)

# Record the attempt with the score
store.insert_attempt(item_id, score)
```

!!! warning "Competence Drift"
    If you skip recording attempts, the competence estimate becomes stale.
    The IRT model needs fresh observations to track the model's improving ability.

### Evaluation Between Phases

Evaluate on held-out items to track true progress:

```python
# Select evaluation items (not used in training)
eval_items = policy.select(
    store, competence, batch_size=50,
    exclude_ids=training_ids
)

eval_scores = []
for item_id, prompt in zip(eval_items.ids, eval_items.prompts):
    completion = model.generate(prompt)
    score = judge.score(prompt, completion)
    eval_scores.append(score)

avg_score = sum(eval_scores) / len(eval_scores)
print(f"Phase {phase} eval score: {avg_score:.3f}")
```

---

## Troubleshooting

### Empty Datasets

!!! failure "Problem: `to_sft_dataset` returns an empty dataset"

    **Causes:**

    1. No items match the selection criteria
    2. The item store is empty or corrupted
    3. Filter skills have no matching items

    **Solutions:**

    ```python
    # Check item count
    print(f"Total items in store: {len(store)}")

    # Check if selection returns items
    selected = policy.select(store, competence, batch_size=10)
    print(f"Selected {len(selected.ids)} items")

    # Verify items have required fields
    for item_id in selected.ids[:3]:
        item = store.get_item(item_id)
        print(f"Item {item_id}: prompt={item.prompt[:50]}...")
    ```

### Slow Selection

!!! failure "Problem: `policy.select()` takes too long"

    **Causes:**

    1. Very large item store without proper indexing
    2. Complex mixture weights requiring many IRT computations
    3. Overly restrictive filters

    **Solutions:**

    - Reduce `batch_size` for faster selection
    - Pre-compute competence estimates less frequently
    - Use skill-based partitioning to reduce the search space

    ```python
    # Cache competence between steps
    competence = store.get_competence()  # Compute once

    for mini_batch in range(num_mini_batches):
        # Reuse cached competence
        selected = policy.select(store, competence, batch_size=8)
        # ... train ...

    # Only recompute after significant training
    competence = store.get_competence()
    ```

### Memory Issues

!!! failure "Problem: Out of memory when loading datasets"

    **Solutions:**

    - Use streaming/batched dataset loading
    - Reduce batch sizes
    - Use gradient accumulation instead of large batches

    ```python
    # Use smaller selection batches with gradient accumulation
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,  # Effective batch = 16
        ),
        train_dataset=TRLAdapter.to_sft_dataset(store, selected.ids),
    )
    ```
