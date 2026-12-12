# Architecture

This document describes lmadapt's system architecture, designed for seamless integration with industry training frameworks.

## Design Philosophy

lmadapt sits **between your data and your training framework**, providing:

1. **Intelligent selection** instead of random sampling
2. **Unified judging** that serves as both evaluator and reward signal
3. **Framework adapters** for drop-in integration with TRL, OpenRLHF, Axolotl
4. **Competence tracking** for adaptive curriculum

## System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ORCHESTRATION LAYER                         │
│                    (Airflow / Argo / Ray / Custom)                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌───────────────────────── lmadapt Core ─────────────────────────┐ │
│  │                                                                 │ │
│  │  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐          │ │
│  │  │  Item Bank  │──►│  Selection  │──►│   Judge     │          │ │
│  │  │             │   │   Service   │   │  Service    │          │ │
│  │  └─────────────┘   └──────┬──────┘   └──────┬──────┘          │ │
│  │         │                 │                 │                  │ │
│  │         │                 ▼                 ▼                  │ │
│  │         │          ┌─────────────┐   ┌─────────────┐          │ │
│  │         │          │ Competence  │   │ Calibration │          │ │
│  │         │          │   Model     │   │  Service    │          │ │
│  │         │          └─────────────┘   └─────────────┘          │ │
│  │         │                 │                 │                  │ │
│  │         └─────────────────┴─────────────────┘                  │ │
│  │                           │                                    │ │
│  └───────────────────────────┼────────────────────────────────────┘ │
│                              │                                      │
│  ┌───────────────────────────┼────────────────────────────────────┐ │
│  │                  FRAMEWORK ADAPTERS                            │ │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │ │
│  │  │   TRL    │  │ OpenRLHF │  │ Axolotl  │  │  lm-eval │       │ │
│  │  │ Adapter  │  │ Adapter  │  │ Adapter  │  │ Adapter  │       │ │
│  │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘       │ │
│  └───────┼─────────────┼─────────────┼─────────────┼─────────────┘ │
│          │             │             │             │                │
├──────────┼─────────────┼─────────────┼─────────────┼────────────────┤
│          ▼             ▼             ▼             ▼                │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐       │
│  │    TRL     │ │  OpenRLHF  │ │  Axolotl   │ │  lm-eval   │       │
│  │ DPO/GRPO   │ │ PPO/GRPO   │ │ DPO/SFT    │ │  harness   │       │
│  └────────────┘ └────────────┘ └────────────┘ └────────────┘       │
│                                                                     │
│                      TRAINING / EVALUATION LAYER                    │
└─────────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Item Bank

The foundation of lmadapt: a versioned store of tasks/prompts with metadata.

**Responsibilities:**
- Store items with skill tags, difficulty, and format metadata
- Track exposure history and enforce caps
- Support item families for paraphrase rotation
- Provide efficient querying by skill, difficulty, or constraints

**Storage options:**
- Parquet files (default, scales to millions of items)
- PostgreSQL/SQLite (for transactional updates)
- Delta Lake / Iceberg (for large-scale versioned data)

**Key interface:**
```python
class ItemStore:
    def list(self, filters: ItemFilter) -> list[Item]
    def select(self, competence: CompetenceState, policy: Policy, batch_size: int) -> list[Item]
    def record_exposure(self, item_ids: list[str], cycle_id: str) -> None
    def get_by_skill(self, skill: str, limit: int) -> list[Item]
```

### 2. Selection Service

The core value: intelligent item selection that maximizes learning signal.

**Responsibilities:**
- Compute selection scores based on competence and policy
- Balance frontier items (max learning), easy items (stability), and exploration
- Enforce constraints (coverage, exposure caps, safety quotas)
- Support shadow batch selection for optimal batch-level planning

**Selection algorithm:**
```
score(item) = w_info * info(p) + w_frontier * frontier(p) - penalties

where:
  p = sigmoid(a * (theta - b))
  info(p) = p * (1 - p)
  frontier(p) = 1 if p in [0.3, 0.7] else 0
  penalties = exposure_penalty + coverage_penalty
```

**Key interface:**
```python
class SelectionService:
    def select(self, items: list[Item], competence: CompetenceState,
               policy: Policy, batch_size: int) -> list[Item]
    def score_items(self, items: list[Item], competence: CompetenceState) -> list[float]
```

### 3. Judge Service

Unified scoring layer that works as both evaluator and reward signal.

**Responsibilities:**
- Score model outputs using verifiers and/or LLM rubrics
- Produce structured decisions with confidence
- Serve as reward function for online RL (GRPO, PPO)
- Track reliability via control items

**Judge types:**
| Type | Use Case | Precision | Cost |
|------|----------|-----------|------|
| Deterministic verifier | Code, math, factual | Highest | Lowest |
| LLM rubric | Open-ended, creative | Medium | Medium |
| Ensemble | High-stakes | Highest | Highest |

**Key interface:**
```python
class Judge:
    def score(self, item: Item, output: str) -> JudgeDecision
    def batch_score(self, items: list[Item], outputs: list[str]) -> list[JudgeDecision]

    # For reward function use
    def as_reward_func(self) -> Callable[[list[str], list[str]], list[float]]
```

### 4. Competence Model

Tracks per-skill ability estimates with uncertainty.

**Responsibilities:**
- Maintain ability estimates per skill
- Update estimates after each judged attempt
- Compute uncertainty for selection decisions
- Support checkpoint-level tracking

**Key interface:**
```python
class CompetenceModel:
    def get_ability(self, skill: str) -> tuple[float, float]  # (mean, variance)
    def update(self, attempts: list[Attempt]) -> None
    def predict_success(self, item: Item) -> float
    def to_dict(self) -> dict
    def save(self, path: str) -> None
    def load(cls, path: str) -> "CompetenceModel"
```

### 5. Calibration Service

Estimates item parameters and monitors judge reliability.

**Responsibilities:**
- Estimate item difficulty and discrimination
- Track judge agreement on control items
- Detect and alert on judge drift
- Maintain calibration history

**Key interface:**
```python
class CalibrationService:
    def calibrate_items(self, attempts: list[Attempt]) -> dict[str, ItemCalibration]
    def check_judge_reliability(self) -> JudgeReliabilityReport
    def get_drift_alerts(self) -> list[DriftAlert]
```

### 6. Framework Adapters

Drop-in integration with industry training frameworks.

**Responsibilities:**
- Convert lmadapt data to framework-specific formats
- Expose judge as reward function (for online RL)
- Generate compatible dataset files
- Provide CLI tools for pipeline integration

**Available adapters:**

| Adapter | Output Formats | Reward Function |
|---------|---------------|-----------------|
| `TRLAdapter` | HF Dataset (SFT, DPO, GRPO) | `reward_func()` for GRPOTrainer |
| `OpenRLHFAdapter` | JSON prompt files | FastAPI server for `--remote_rm_url` |
| `AxolotlAdapter` | JSON (chatml, alpaca, argilla) | Config-based |
| `LMEvalAdapter` | Custom task YAML | Judge-based metrics |

---

## Data Flow

### Training Cycle

```
1. SELECTION
   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
   │  Item Bank  │────►│  Selection  │────►│  Selected   │
   │             │     │   Service   │     │   Items     │
   └─────────────┘     └──────┬──────┘     └─────────────┘
                              │
                    ┌─────────┴─────────┐
                    │  Competence Model │
                    └───────────────────┘

2. EXECUTION
   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
   │  Selected   │────►│   Model     │────►│   Outputs   │
   │   Items     │     │  Inference  │     │             │
   └─────────────┘     └─────────────┘     └─────────────┘

3. JUDGING
   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
   │   Outputs   │────►│   Judge     │────►│  Attempts   │
   │             │     │   Service   │     │  (scored)   │
   └─────────────┘     └─────────────┘     └─────────────┘

4. ADAPTATION
   ┌─────────────┐     ┌─────────────┐
   │  Attempts   │────►│  Framework  │────►  Training Framework
   │             │     │   Adapter   │     (TRL/OpenRLHF/Axolotl)
   └─────────────┘     └─────────────┘

5. TRAINING
   Training Framework ────► New Checkpoint

6. EVALUATION
   ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
   │    New      │────►│  lm-eval +  │────►│   Metrics   │
   │ Checkpoint  │     │  lmadapt    │     │             │
   └─────────────┘     └─────────────┘     └─────────────┘

7. UPDATE
   ┌─────────────┐     ┌─────────────┐
   │   Metrics   │────►│  Competence │────►  Next Cycle
   │             │     │   Update    │
   └─────────────┘     └─────────────┘
```

### Online RL Flow (GRPO/PPO)

For online methods, the judge serves directly as reward:

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Selection  │────►│   Model     │────►│   Judge     │
│  (prompts)  │     │ Generation  │     │ (reward)    │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                    ┌─────────────┐            │
                    │   Policy    │◄───────────┘
                    │   Update    │
                    └─────────────┘
```

---

## Deployment Modes

### Offline Batch

Best for: Initial setup, stable training pipelines

```yaml
schedule: daily
steps:
  - select: batch_size=10000
  - execute: checkpoint=latest
  - judge: parallel=true
  - export: format=dpo
  - train: epochs=1
  - evaluate: probes=hidden_set
  - update: competence=true
```

### Online Adaptive

Best for: Continuous training, rapid iteration

```yaml
schedule: continuous
steps:
  - select: batch_size=256
  - execute_and_judge: streaming=true
  - train: online=true, reward_func=judge
  - update: competence=true, frequency=per_batch
  - evaluate: frequency=every_1000_steps
```

### Hybrid

Best for: Production systems balancing stability and adaptability

```yaml
schedule:
  selection: hourly
  training: every_4_hours
  evaluation: daily

selection:
  batch_size: 5000
  policy: frontier_0.6_easy_0.2_explore_0.2

training:
  framework: trl
  method: dpo

evaluation:
  hidden_probes: true
  adaptive_probes: true
```

---

## Scaling Considerations

| Component | Scaling Strategy |
|-----------|-----------------|
| Item Bank | Partition by skill, cache hot items |
| Selection | Parallelize scoring, batch constraints |
| Judge | Async LLM calls, cache deterministic results |
| Competence | Checkpoint-level snapshots, incremental updates |
| Adapters | Streaming export for large batches |

### Performance Targets

| Operation | Target Latency | Target Throughput |
|-----------|---------------|-------------------|
| Select 10K items | < 1s | - |
| Judge (deterministic) | < 10ms | 10K/s |
| Judge (LLM rubric) | < 500ms | 100/s (parallel) |
| Export to DPO format | < 5s for 100K | - |
| Competence update | < 100ms | - |

---

## Security Boundaries

```
┌─────────────────────────────────────────────────────────┐
│                    TRAINING ZONE                        │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐   │
│  │ Train Items │   │   Judge     │   │  Training   │   │
│  │             │   │  (train)    │   │  Framework  │   │
│  └─────────────┘   └─────────────┘   └─────────────┘   │
└─────────────────────────────────────────────────────────┘
                           │
                    STRICT SEPARATION
                           │
┌─────────────────────────────────────────────────────────┐
│                   EVALUATION ZONE                       │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐   │
│  │ Probe Items │   │   Judge     │   │  lm-eval    │   │
│  │  (hidden)   │   │  (eval)     │   │  harness    │   │
│  └─────────────┘   └─────────────┘   └─────────────┘   │
└─────────────────────────────────────────────────────────┘
```

**Rules:**
- Probe items never appear in training selection
- Probe families are isolated from training families
- Separate judge instances (or modes) for train vs. eval
- Access controls on probe item storage
