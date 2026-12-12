# Framework Integration Guide

This document provides detailed integration guides for connecting lmadapt with industry-standard training and evaluation frameworks.

## Supported Frameworks

| Framework | Use Case | Integration Type |
|-----------|----------|------------------|
| **TRL** | SFT, DPO, GRPO, PPO | Dataset adapter, reward function |
| **OpenRLHF** | Large-scale RLHF (30B+) | Remote reward function, prompt sampling |
| **Axolotl** | Config-driven fine-tuning | Preprocessing pipeline |
| **lm-evaluation-harness** | Evaluation | Custom task with adaptive selection |

---

## TRL Integration

[TRL](https://huggingface.co/docs/trl) is Hugging Face's library for post-training LLMs. lmadapt integrates at two levels:

### 1. Dataset Adapter

Convert lmadapt attempts into TRL-compatible datasets:

```python
from datasets import Dataset
from lmadapt import ItemStore, Judge, SelectionPolicy

class TRLAdapter:
    """Converts lmadapt data to TRL dataset formats."""

    @staticmethod
    def to_sft_dataset(attempts: list[Attempt]) -> Dataset:
        """Convert successful attempts to SFT format."""
        records = []
        for attempt in attempts:
            if attempt.judge_decision == "pass":
                records.append({
                    "prompt": attempt.item.prompt,
                    "completion": attempt.output,
                    "skill": attempt.item.skills[0] if attempt.item.skills else None,
                })
        return Dataset.from_list(records)

    @staticmethod
    def to_dpo_dataset(attempts: list[Attempt]) -> Dataset:
        """Convert attempt pairs to DPO format.

        Expects attempts grouped by item_id with varying scores.
        """
        # Group by item_id
        by_item = defaultdict(list)
        for attempt in attempts:
            by_item[attempt.item_id].append(attempt)

        records = []
        for item_id, item_attempts in by_item.items():
            if len(item_attempts) < 2:
                continue
            # Sort by score descending
            sorted_attempts = sorted(item_attempts, key=lambda a: a.judge_score, reverse=True)
            chosen = sorted_attempts[0]
            rejected = sorted_attempts[-1]

            if chosen.judge_score > rejected.judge_score:
                records.append({
                    "prompt": chosen.item.prompt,
                    "chosen": chosen.output,
                    "rejected": rejected.output,
                    "chosen_score": chosen.judge_score,
                    "rejected_score": rejected.judge_score,
                })
        return Dataset.from_list(records)

    @staticmethod
    def to_grpo_dataset(items: list[Item]) -> Dataset:
        """Convert items to GRPO prompt format."""
        return Dataset.from_list([
            {"prompt": item.prompt, "item_id": item.item_id}
            for item in items
        ])
```

### 2. Judge as Reward Function

For GRPO and online methods, use the judge as a reward signal:

```python
from lmadapt import Judge

class TRLRewardWrapper:
    """Wraps lmadapt Judge for TRL reward functions."""

    def __init__(self, judge: Judge):
        self.judge = judge

    def __call__(self, prompts: list[str], completions: list[str], **kwargs) -> list[float]:
        """Compatible with TRL's reward function signature."""
        rewards = []
        for prompt, completion in zip(prompts, completions):
            decision = self.judge.score(prompt, completion)
            rewards.append(decision.score)
        return rewards
```

### 3. Full TRL Pipeline Example

```python
from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from lmadapt import ItemStore, Judge, SelectionPolicy, CompetenceModel

# Initialize lmadapt components
item_store = ItemStore.from_parquet("items.parquet")
judge = Judge.from_config("judge_config.yaml")
policy = SelectionPolicy.from_config("policy_config.yaml")
competence = CompetenceModel.load("competence.json")

# Selection cycle
selected_items = item_store.select(competence, policy, batch_size=2000)

# Run inference (your infrastructure)
outputs = run_inference(selected_items, model)

# Judge outputs
attempts = []
for item, output in zip(selected_items, outputs):
    decision = judge.score(item, output)
    attempts.append(Attempt(item=item, output=output, decision=decision))

# Convert to TRL format
adapter = TRLAdapter()
train_dataset = adapter.to_dpo_dataset(attempts)

# Train with TRL
model = AutoModelForCausalLM.from_pretrained("base_model")
tokenizer = AutoTokenizer.from_pretrained("base_model")

training_args = DPOConfig(output_dir="./dpo_output", ...)
trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
)
trainer.train()

# Update competence for next cycle
competence.update(attempts)
competence.save("competence.json")
```

---

## OpenRLHF Integration

[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) is designed for large-scale RLHF with Ray. lmadapt integrates via:

### 1. Remote Reward Function

OpenRLHF supports `--remote_rm_url` for external reward computation:

```python
from fastapi import FastAPI
from pydantic import BaseModel
from lmadapt import Judge

app = FastAPI()
judge = Judge.from_config("judge_config.yaml")

class RewardRequest(BaseModel):
    queries: list[str]  # Full text (prompt + response)
    prompts: list[str]  # Original prompts
    labels: list[str] | None = None

class RewardResponse(BaseModel):
    rewards: list[float]
    kl_rewards: list[float]
    filter_score: list[float]  # Used for dynamic filtering

@app.post("/reward")
def compute_reward(request: RewardRequest) -> RewardResponse:
    rewards = []
    filter_scores = []

    for query, prompt in zip(request.queries, request.prompts):
        # Extract completion from query
        completion = query[len(prompt):]
        decision = judge.score(prompt, completion)
        rewards.append(decision.score)
        filter_scores.append(decision.confidence)  # High confidence = keep

    return RewardResponse(
        rewards=rewards,
        kl_rewards=[0.0] * len(rewards),  # Computed by OpenRLHF
        filter_score=filter_scores,
    )

# Run: uvicorn reward_server:app --port 8000
```

### 2. Prompt Data with Mixture Sampling

OpenRLHF's `--prompt_data_probs` aligns with lmadapt's mixture policy:

```bash
# Generate prompt files per mixture component
python -m lmadapt.export \
    --item-bank items.parquet \
    --competence competence.json \
    --output-dir ./prompts \
    --split-by-mixture

# Results in:
# ./prompts/frontier.json (60%)
# ./prompts/easy.json (20%)
# ./prompts/explore.json (20%)

# Train with OpenRLHF
python examples/train_ppo_ray.py \
    --prompt_data ./prompts/frontier.json ./prompts/easy.json ./prompts/explore.json \
    --prompt_data_probs 0.6 0.2 0.2 \
    --remote_rm_url http://localhost:8000/reward \
    --pretrain base_model \
    --save_path ./ppo_output
```

### 3. Integration with Ray Orchestration

```python
import ray
from lmadapt import ItemStore, SelectionPolicy, CompetenceModel

@ray.remote
class LMAdaptController:
    """Ray actor for managing lmadapt state across training."""

    def __init__(self, config_path: str):
        self.item_store = ItemStore.from_config(config_path)
        self.policy = SelectionPolicy.from_config(config_path)
        self.competence = CompetenceModel()

    def get_next_batch(self, batch_size: int) -> list[dict]:
        items = self.item_store.select(
            self.competence, self.policy, batch_size
        )
        return [{"prompt": i.prompt, "item_id": i.item_id} for i in items]

    def update_competence(self, attempts: list[dict]):
        self.competence.update(attempts)

    def get_competence_state(self) -> dict:
        return self.competence.to_dict()
```

---

## Axolotl Integration

[Axolotl](https://docs.axolotl.ai) wraps TRL with config-driven training. lmadapt serves as a preprocessing pipeline:

### 1. Export to Axolotl Formats

```python
import json
from lmadapt import Attempt

class AxolotlAdapter:
    """Export lmadapt data to Axolotl-compatible formats."""

    @staticmethod
    def to_chatml_intel(attempts: list[Attempt], output_path: str):
        """Export to chatml.intel format for DPO."""
        records = []
        # Group attempts by item for preference pairs
        by_item = defaultdict(list)
        for a in attempts:
            by_item[a.item_id].append(a)

        for item_id, item_attempts in by_item.items():
            if len(item_attempts) < 2:
                continue
            sorted_attempts = sorted(item_attempts, key=lambda a: a.judge_score, reverse=True)
            records.append({
                "system": "",
                "question": sorted_attempts[0].item.prompt,
                "chosen": sorted_attempts[0].output,
                "rejected": sorted_attempts[-1].output,
            })

        with open(output_path, "w") as f:
            json.dump(records, f, indent=2)

    @staticmethod
    def to_chatml_argilla(attempts: list[Attempt], output_path: str):
        """Export to chatml.argilla format for DPO."""
        records = []
        by_item = defaultdict(list)
        for a in attempts:
            by_item[a.item_id].append(a)

        for item_id, item_attempts in by_item.items():
            if len(item_attempts) < 2:
                continue
            sorted_attempts = sorted(item_attempts, key=lambda a: a.judge_score, reverse=True)
            records.append({
                "chosen": [
                    {"role": "user", "content": sorted_attempts[0].item.prompt},
                    {"role": "assistant", "content": sorted_attempts[0].output},
                ],
                "rejected": [
                    {"role": "user", "content": sorted_attempts[-1].item.prompt},
                    {"role": "assistant", "content": sorted_attempts[-1].output},
                ],
            })

        with open(output_path, "w") as f:
            json.dump(records, f, indent=2)

    @staticmethod
    def to_sft_alpaca(attempts: list[Attempt], output_path: str):
        """Export passing attempts to Alpaca format for SFT."""
        records = []
        for a in attempts:
            if a.judge_decision == "pass":
                records.append({
                    "instruction": a.item.prompt,
                    "input": "",
                    "output": a.output,
                })

        with open(output_path, "w") as f:
            json.dump(records, f, indent=2)
```

### 2. Axolotl Config Examples

**DPO with lmadapt-generated data:**

```yaml
base_model: meta-llama/Llama-3.1-8B-Instruct

rl: dpo
datasets:
  - path: ./lmadapt_output/dpo_chatml.json
    type: chatml.intel

chat_template: llama3
remove_unused_columns: false

# Training params
learning_rate: 5e-7
num_epochs: 1
micro_batch_size: 2
gradient_accumulation_steps: 4
```

**GRPO with lmadapt reward server:**

```yaml
base_model: meta-llama/Llama-3.1-8B-Instruct

rl: grpo
rl_config:
  reward_model_url: http://localhost:8000/reward  # lmadapt judge

datasets:
  - path: ./lmadapt_output/prompts.json
    type: completion
```

### 3. Pipeline Script

```bash
#!/bin/bash
# lmadapt → Axolotl pipeline

# 1. Run lmadapt selection and judging
python -m lmadapt.pipeline \
    --item-bank items.parquet \
    --model-checkpoint ./checkpoint-1000 \
    --output-dir ./lmadapt_output

# 2. Export to Axolotl format
python -m lmadapt.export \
    --attempts ./lmadapt_output/attempts.parquet \
    --format chatml.intel \
    --output ./lmadapt_output/dpo_data.json

# 3. Train with Axolotl
accelerate launch -m axolotl.cli.train config.yaml
```

---

## lm-evaluation-harness Integration

[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) is the standard for LLM evaluation. lmadapt enhances it with adaptive item selection.

### 1. Custom Task Definition

Create an lmadapt task in the harness:

```yaml
# lmadapt_tasks/adaptive_eval.yaml
task: lmadapt_adaptive
dataset_path: lmadapt
dataset_name: probe_bank  # Points to lmadapt probe items
output_type: generate_until
generation_kwargs:
  max_gen_toks: 512
  temperature: 0.0
  do_sample: false
doc_to_text: "{{prompt}}"
doc_to_target: "{{reference}}"
process_results: !function lmadapt.lm_eval.process_results
metric_list:
  - metric: lmadapt_score
    aggregation: mean
    higher_is_better: true
  - metric: competence_estimate
    aggregation: !function lmadapt.lm_eval.aggregate_competence
```

### 2. Custom Metrics with Judge

```python
# lmadapt/lm_eval.py
from lmadapt import Judge

_judge = None

def get_judge():
    global _judge
    if _judge is None:
        _judge = Judge.from_config("judge_config.yaml")
    return _judge

def process_results(doc, results):
    """Process generation results through lmadapt judge."""
    judge = get_judge()
    prompt = doc["prompt"]
    output = results[0]  # First generation

    decision = judge.score(prompt, output)

    return {
        "lmadapt_score": decision.score,
        "competence_estimate": {
            "skills": doc.get("skills", []),
            "score": decision.score,
            "confidence": decision.confidence,
        },
    }

def aggregate_competence(items):
    """Aggregate per-skill competence estimates."""
    from collections import defaultdict

    skill_scores = defaultdict(list)
    for item in items:
        for skill in item["skills"]:
            skill_scores[skill].append(item["score"])

    return {
        skill: {"mean": sum(scores) / len(scores), "n": len(scores)}
        for skill, scores in skill_scores.items()
    }
```

### 3. Adaptive Probe Selection

Rather than running all probes, select informative ones:

```python
# lmadapt/lm_eval_adaptive.py
from lm_eval.api.task import Task
from lmadapt import ItemStore, SelectionPolicy, CompetenceModel

class AdaptiveTask(Task):
    """lm-eval task with adaptive item selection."""

    def __init__(self, config=None):
        super().__init__(config)
        self.item_store = ItemStore.from_parquet(config["item_bank"])
        self.policy = SelectionPolicy.from_config(config["policy"])
        self.competence = CompetenceModel.load(config.get("competence"))

    def download(self, *args, **kwargs):
        pass  # Items loaded from item store

    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return True

    def validation_docs(self):
        # Adaptive selection instead of full bank
        selected = self.item_store.select(
            self.competence,
            self.policy,
            batch_size=self.config.get("eval_batch_size", 500)
        )
        for item in selected:
            yield {
                "prompt": item.prompt,
                "skills": item.skills,
                "item_id": item.item_id,
                "difficulty": item.difficulty,
            }
```

### 4. Running Adaptive Evaluation

```bash
# Register lmadapt tasks
export LMADAPT_CONFIG=./config.yaml

# Run adaptive evaluation
lm_eval \
    --model hf \
    --model_args pretrained=meta-llama/Llama-3.1-8B \
    --tasks lmadapt_adaptive \
    --batch_size 8 \
    --output_path ./eval_results

# Results include per-skill competence estimates with uncertainty
```

---

## Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                         lmadapt Core                            │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │
│  │  Item Bank   │──►│  Selection   │──►│    Judge     │        │
│  │  (Parquet)   │   │   Service    │   │   Service    │        │
│  └──────────────┘   └──────────────┘   └──────────────┘        │
│          │                  │                  │                │
│          ▼                  ▼                  ▼                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    Attempt Store                          │  │
│  │              (attempts.parquet / database)                │  │
│  └──────────────────────────────────────────────────────────┘  │
│                            │                                    │
└────────────────────────────┼────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  TRLAdapter     │  │ OpenRLHFAdapter │  │ AxolotlAdapter  │
│  .to_dpo_dataset│  │ .reward_func()  │  │ .to_chatml()    │
│  .to_sft_dataset│  │ .to_prompts()   │  │ .to_alpaca()    │
└────────┬────────┘  └────────┬────────┘  └────────┬────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  TRL Trainers   │  │   OpenRLHF      │  │    Axolotl      │
│  DPO/SFT/GRPO   │  │   PPO/GRPO      │  │   DPO/GRPO      │
└─────────────────┘  └─────────────────┘  └─────────────────┘
         │                    │                    │
         └────────────────────┴────────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  New Checkpoint │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  lm-eval-harness│
                    │  + lmadapt task │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Competence Model│
                    │     Update      │
                    └─────────────────┘
```

---

## Orchestration Examples

### Airflow DAG

```python
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime

default_args = {"start_date": datetime(2025, 1, 1)}

with DAG("lmadapt_training_cycle", default_args=default_args, schedule="@daily") as dag:

    select = PythonOperator(
        task_id="select_items",
        python_callable=lambda: lmadapt_select(batch_size=10000),
    )

    infer = PythonOperator(
        task_id="run_inference",
        python_callable=lambda: run_inference("{{ ti.xcom_pull('select_items') }}"),
    )

    judge = PythonOperator(
        task_id="judge_outputs",
        python_callable=lambda: lmadapt_judge("{{ ti.xcom_pull('run_inference') }}"),
    )

    export = PythonOperator(
        task_id="export_to_trl",
        python_callable=lambda: export_dpo_dataset("{{ ti.xcom_pull('judge_outputs') }}"),
    )

    train = PythonOperator(
        task_id="train_dpo",
        python_callable=lambda: run_trl_training("{{ ti.xcom_pull('export_to_trl') }}"),
    )

    evaluate = PythonOperator(
        task_id="run_probes",
        python_callable=lambda: run_lm_eval("{{ ti.xcom_pull('train_dpo') }}"),
    )

    update = PythonOperator(
        task_id="update_competence",
        python_callable=lambda: update_competence_model(),
    )

    select >> infer >> judge >> export >> train >> evaluate >> update
```

### Ray Job

```python
import ray
from ray import train
from ray.train import ScalingConfig

@ray.remote
def lmadapt_cycle(config):
    from lmadapt import ItemStore, Judge, SelectionPolicy, CompetenceModel

    # Initialize
    items = ItemStore.from_parquet(config["item_bank"])
    judge = Judge.from_config(config["judge"])
    policy = SelectionPolicy.from_config(config["policy"])
    competence = CompetenceModel.load(config["competence"])

    # Select
    selected = items.select(competence, policy, config["batch_size"])

    # Judge (parallelize)
    attempts = ray.get([
        judge_item.remote(item, config["model"])
        for item in selected
    ])

    # Export
    from lmadapt import TRLAdapter
    dataset = TRLAdapter.to_dpo_dataset(attempts)
    dataset.save_to_disk(config["output_path"])

    return {"n_attempts": len(attempts), "output": config["output_path"]}

# Submit job
ray.init()
result = ray.get(lmadapt_cycle.remote({
    "item_bank": "s3://bucket/items.parquet",
    "judge": "judge_config.yaml",
    "policy": "policy_config.yaml",
    "competence": "competence.json",
    "model": "checkpoint-1000",
    "batch_size": 10000,
    "output_path": "./dpo_dataset",
}))
```

---

## Migration Guide

### From Static Datasets

If you're currently using static datasets:

1. **Import existing data as items**: Convert your prompts/tasks to lmadapt Item format
2. **Run calibration**: Use several checkpoints to estimate difficulties
3. **Start with uniform selection**: Disable adaptive features initially
4. **Enable adaptive selection**: Once calibration is stable, turn on frontier + coverage policy
5. **Monitor and tune**: Adjust mixture weights based on training dynamics

### From Custom Curriculum

If you have a custom curriculum system:

1. **Map curriculum stages to skills**: Use lmadapt's skill tags to represent stages
2. **Set coverage constraints**: Ensure all stages get minimum representation
3. **Let selection optimize within constraints**: lmadapt finds optimal items per stage
