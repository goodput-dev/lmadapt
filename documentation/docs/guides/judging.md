# Judging & Scoring Guide

This guide covers the judge system in lmadapt, which evaluates model outputs to
provide the IRT feedback loop. Judges produce scores and pass/fail decisions that
drive competence estimation and adaptive selection.

## Overview

The judging system supports multiple evaluation backends:

| Backend | Type | Use Case |
|---------|------|----------|
| **OpenAI** | LLM Judge | General evaluation with GPT models |
| **Anthropic** | LLM Judge | General evaluation with Claude models |
| **vLLM** | LLM Judge | Self-hosted evaluation at scale |
| **Mock** | Deterministic | Testing and development |
| **Regex** | Verifier | Pattern matching validation |
| **Exact Match** | Verifier | Reference answer comparison |
| **Unit Test** | Verifier | Code execution testing |
| **Ensemble** | Composite | Multi-judge agreement |

---

## JudgeRegistry

The `JudgeRegistry` is the entry point for creating and managing judge backends.

```python
from lmadapt import JudgeRegistry

# List available backends
backends = JudgeRegistry.available_backends()
print(f"Available: {backends}")
# ['openai', 'anthropic', 'vllm', 'mock', 'regex', 'exact_match', 'unit_test', 'ensemble']
```

---

## OpenAI Judge

Uses OpenAI models (GPT-4o, GPT-4, etc.) for evaluation.

### Configuration

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 60,
    "max_retries": 3,
    "rubric": """Evaluate the following response for correctness and completeness.

Consider:
1. Is the answer factually correct?
2. Is the reasoning sound?
3. Is the response complete?

Return a JSON object with:
- "decision": "pass" or "fail"
- "score": float between 0.0 and 1.0
- "confidence": float between 0.0 and 1.0
- "rationale": brief explanation""",
})
```

### Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `str` | `"gpt-4o"` | OpenAI model identifier |
| `api_key` | `str` | Required | API key (env var expansion supported) |
| `api_base` | `str` | `"https://api.openai.com/v1"` | API base URL |
| `temperature` | `float` | `0.0` | Sampling temperature |
| `max_tokens` | `int` | `1024` | Maximum response tokens |
| `timeout_secs` | `int` | `60` | Request timeout |
| `max_retries` | `int` | `3` | Retry count on failure |
| `rubric` | `str` | Built-in | Evaluation instructions |

### Usage

```python
# Single scoring
decision = judge.score(
    prompt="Explain the difference between a stack and a queue.",
    completion="A stack is LIFO (Last In, First Out) while a queue is FIFO (First In, First Out). In a stack, the last element added is the first removed. In a queue, the first element added is the first removed.",
)

print(f"Decision: {decision.decision}")     # "pass"
print(f"Score: {decision.score}")           # 0.95
print(f"Confidence: {decision.confidence}") # 0.92
print(f"Rationale: {decision.rationale}")   # "Correct and clear..."
```

!!! tip
    Set `temperature=0.0` for deterministic judge evaluations. Higher temperatures
    introduce variance that can make competence tracking noisy.

---

## Anthropic Judge

Uses Anthropic Claude models for evaluation.

### Configuration

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "anthropic",
    "model": "claude-sonnet-4-20250514",
    "api_key": "${ANTHROPIC_API_KEY}",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 60,
    "max_retries": 3,
    "rubric": "Evaluate the response for correctness. Be strict about mathematical accuracy.",
})
```

### Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `str` | `"claude-sonnet-4-20250514"` | Anthropic model identifier |
| `api_key` | `str` | Required | API key (env var expansion supported) |
| `api_base` | `str` | `"https://api.anthropic.com"` | API base URL |
| `temperature` | `float` | `0.0` | Sampling temperature |
| `max_tokens` | `int` | `1024` | Maximum response tokens |
| `timeout_secs` | `int` | `60` | Request timeout |
| `max_retries` | `int` | `3` | Retry count on failure |
| `rubric` | `str` | Built-in | Evaluation instructions |

### Model Selection

| Model | Speed | Quality | Cost | Best For |
|-------|-------|---------|------|----------|
| `claude-sonnet-4-20250514` | Fast | High | Medium | General evaluation |
| `claude-opus-4-20250514` | Slow | Highest | High | Complex reasoning |
| `claude-haiku-35-20241022` | Fastest | Good | Low | High-throughput scoring |

---

## vLLM Judge (Self-hosted)

Use a self-hosted model via vLLM for cost-effective, high-throughput evaluation.

### Configuration

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "vllm",
    "endpoint": "http://localhost:8000/v1",
    "model": "meta-llama/Llama-3.1-70B-Instruct",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 120,
    "rubric": "Evaluate correctness. Return pass/fail with score 0.0-1.0.",
})
```

### Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `endpoint` | `str` | Required | vLLM server URL |
| `model` | `str` | Required | Model name served by vLLM |
| `temperature` | `float` | `0.0` | Sampling temperature |
| `max_tokens` | `int` | `1024` | Maximum response tokens |
| `timeout_secs` | `int` | `120` | Request timeout |
| `batch_size` | `int` | `32` | Max concurrent requests |
| `rubric` | `str` | Built-in | Evaluation instructions |

### Setting Up vLLM

```bash
# Start vLLM server
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 4 \
    --port 8000
```

!!! tip
    For judge workloads, the 70B Llama-3.1-Instruct model provides evaluation
    quality close to commercial APIs at a fraction of the cost for large-scale
    scoring operations.

---

## Mock Judge (Testing)

The mock judge returns deterministic results, ideal for testing pipelines.

### Configuration

```python
from lmadapt import JudgeRegistry

# Default mock (always pass with score 1.0)
judge = JudgeRegistry.mock()

# Custom mock configuration
judge = JudgeRegistry.from_config({
    "backend": "mock",
    "default_score": 0.75,
    "default_decision": "pass",
    "default_confidence": 0.9,
    "default_rationale": "Mock evaluation",
    "latency_ms": 50,          # Simulate network latency
    "failure_rate": 0.05,      # 5% random failures for testing
})
```

### Mock Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `default_score` | `float` | `1.0` | Score returned for all items |
| `default_decision` | `str` | `"pass"` | Decision for all items |
| `default_confidence` | `float` | `1.0` | Confidence for all items |
| `default_rationale` | `str` | `"Mock judge"` | Rationale text |
| `latency_ms` | `int` | `0` | Simulated latency per call |
| `failure_rate` | `float` | `0.0` | Random failure probability |

### Testing Example

```python
from lmadapt import ItemStore, JudgeRegistry, SelectionPolicy

# Set up test environment
store = ItemStore.open_temp()
judge = JudgeRegistry.mock()

# Insert test items
from lmadapt import Item
for i in range(100):
    store.insert_item(Item(
        prompt=f"Test question {i}",
        skills=["test_skill"],
        difficulty=i / 100.0,
    ))

# Test selection pipeline
policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
competence = store.get_competence("test-model")
result = policy.select(store, competence, batch_size=10)

# Score with mock judge
for item_id in result.item_ids:
    item = store.get_item(item_id)
    decision = judge.score(item.prompt, "test output")
    assert decision.decision == "pass"
    assert decision.score == 1.0
```

---

## Verifier Judges

Verifier judges use deterministic evaluation methods without calling an LLM.

### Regex Judge

Validates responses against regular expression patterns.

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "regex",
    "patterns": {
        "pass": [
            r"\\b(True|true|YES|yes|correct)\\b",
            r"^\\d+\\.?\\d*$",  # Numeric answer
        ],
        "fail": [
            r"I don't know",
            r"I'm not sure",
            r"cannot determine",
        ],
    },
    "default_decision": "fail",   # If no pattern matches
    "case_sensitive": False,
})

# Score against regex patterns
decision = judge.score(
    prompt="What is 2+2?",
    completion="4",
)
print(f"Decision: {decision.decision}")  # "pass" (matches numeric pattern)
```

### Regex Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `patterns` | `dict` | Required | Pass/fail regex patterns |
| `default_decision` | `str` | `"fail"` | Decision when no pattern matches |
| `case_sensitive` | `bool` | `False` | Case-sensitive matching |
| `score_by_match_count` | `bool` | `False` | Score based on matches |

---

### Exact Match Judge

Compares responses against known reference answers.

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "exact_match",
    "normalize": True,            # Lowercase and strip whitespace
    "ignore_punctuation": True,   # Remove punctuation before comparing
    "numeric_tolerance": 0.01,    # Allow small numeric differences
})

# Score with reference answer in metadata
decision = judge.score(
    prompt="What is the capital of France?",
    completion="Paris",
)
```

### Exact Match Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `normalize` | `bool` | `True` | Normalize text before comparison |
| `ignore_punctuation` | `bool` | `False` | Strip punctuation |
| `ignore_whitespace` | `bool` | `True` | Normalize whitespace |
| `numeric_tolerance` | `float` | `0.0` | Tolerance for numeric answers |
| `partial_credit` | `bool` | `False` | Give partial credit for close matches |

---

### Unit Test Judge

Evaluates code responses by executing test cases.

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "unit_test",
    "language": "python",
    "timeout_secs": 10,
    "memory_limit_mb": 256,
    "sandbox": True,              # Run in isolated environment
})

# Score a code response
decision = judge.score(
    prompt="""Write a function `fibonacci(n)` that returns the nth Fibonacci number.

Test cases:
assert fibonacci(0) == 0
assert fibonacci(1) == 1
assert fibonacci(10) == 55
assert fibonacci(20) == 6765""",
    completion="""def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b""",
)

print(f"Decision: {decision.decision}")      # "pass"
print(f"Score: {decision.score}")            # 1.0 (all tests passed)
print(f"Rationale: {decision.rationale}")    # "4/4 tests passed"
```

### Unit Test Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `language` | `str` | `"python"` | Programming language |
| `timeout_secs` | `int` | `10` | Execution timeout |
| `memory_limit_mb` | `int` | `256` | Memory limit |
| `sandbox` | `bool` | `True` | Sandboxed execution |
| `partial_credit` | `bool` | `True` | Score by fraction of tests passed |

!!! warning
    The unit test judge executes arbitrary code. Always enable `sandbox=True` in
    production. The sandbox uses Linux namespaces to isolate execution.

---

## Ensemble Judges

Ensemble judges combine multiple backends for more robust, reliable scoring.

### Creating an Ensemble

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "ensemble",
    "strategy": "weighted",
    "judges": [
        {
            "backend": "openai",
            "model": "gpt-4o",
            "api_key": "${OPENAI_API_KEY}",
            "weight": 0.4,
        },
        {
            "backend": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "api_key": "${ANTHROPIC_API_KEY}",
            "weight": 0.4,
        },
        {
            "backend": "regex",
            "patterns": {"pass": [r"\\b\\d+\\b"]},
            "weight": 0.2,
        },
    ],
    "threshold": 0.5,
})
```

### Ensemble Strategies

=== "Majority Vote"

    ```python
    judge = JudgeRegistry.from_config({
        "backend": "ensemble",
        "strategy": "majority",
        "judges": [
            {"backend": "openai", "model": "gpt-4o", "api_key": "${OPENAI_API_KEY}"},
            {"backend": "anthropic", "model": "claude-sonnet-4-20250514", "api_key": "${ANTHROPIC_API_KEY}"},
            {"backend": "vllm", "endpoint": "http://localhost:8000/v1", "model": "Llama-3.1-70B"},
        ],
    })
    ```

    Pass if more than 50% of judges vote pass. Each judge has equal weight.

=== "Unanimous"

    ```python
    judge = JudgeRegistry.from_config({
        "backend": "ensemble",
        "strategy": "unanimous",
        "judges": [
            {"backend": "openai", "model": "gpt-4o", "api_key": "${OPENAI_API_KEY}"},
            {"backend": "anthropic", "model": "claude-sonnet-4-20250514", "api_key": "${ANTHROPIC_API_KEY}"},
        ],
    })
    ```

    Pass only if all judges agree on pass. Most conservative strategy.

=== "Average Score"

    ```python
    judge = JudgeRegistry.from_config({
        "backend": "ensemble",
        "strategy": "average",
        "judges": [
            {"backend": "openai", "model": "gpt-4o", "api_key": "${OPENAI_API_KEY}"},
            {"backend": "anthropic", "model": "claude-sonnet-4-20250514", "api_key": "${ANTHROPIC_API_KEY}"},
        ],
        "threshold": 0.6,   # Pass if average score >= 0.6
    })
    ```

    Average all scores and apply threshold for pass/fail decision.

=== "Weighted Average"

    ```python
    judge = JudgeRegistry.from_config({
        "backend": "ensemble",
        "strategy": "weighted",
        "judges": [
            {"backend": "openai", "model": "gpt-4o", "api_key": "${OPENAI_API_KEY}", "weight": 0.5},
            {"backend": "anthropic", "model": "claude-sonnet-4-20250514", "api_key": "${ANTHROPIC_API_KEY}", "weight": 0.3},
            {"backend": "vllm", "endpoint": "http://localhost:8000/v1", "model": "Llama-3.1-70B", "weight": 0.2},
        ],
        "threshold": 0.5,
    })
    ```

    Weighted average of scores with configurable threshold.

### Strategy Comparison

| Strategy | Strictness | Reliability | Cost | Best For |
|----------|-----------|-------------|------|----------|
| `majority` | Medium | High | N judges | General use |
| `unanimous` | Highest | Highest | N judges | Safety-critical |
| `average` | Configurable | High | N judges | Fine-grained scoring |
| `weighted` | Configurable | Highest | N judges | Expert weighting |

!!! tip
    For training, `weighted` with threshold 0.5 provides the best balance of
    accuracy and cost. Reserve `unanimous` for evaluation benchmarks where
    false positives are costly.

---

## Custom Rubric Templates

Rubrics control how LLM judges evaluate responses. Custom rubrics improve evaluation
quality for specific domains.

### Template Variables

| Variable | Description |
|----------|-------------|
| `{prompt}` | The original task prompt |
| `{completion}` | The model's response |
| `{format}` | Expected response format |
| `{skills}` | Skills being evaluated |

### Domain-Specific Rubrics

=== "Mathematics"

    ```python
    math_rubric = """Evaluate this mathematical response.

    Task: {prompt}
    Response: {completion}

    Criteria:
    1. Mathematical correctness (40%): Are all calculations and logical steps correct?
    2. Completeness (30%): Does the solution address all parts of the problem?
    3. Rigor (20%): Are assumptions stated and steps justified?
    4. Clarity (10%): Is the solution clearly presented?

    Score each criterion 0-1, compute weighted average.
    Return JSON: {"decision": "pass"|"fail", "score": float, "confidence": float, "rationale": "..."}
    Pass threshold: score >= 0.6"""

    judge = JudgeRegistry.from_config({
        "backend": "openai",
        "model": "gpt-4o",
        "api_key": "${OPENAI_API_KEY}",
        "rubric": math_rubric,
    })
    ```

=== "Code Generation"

    ```python
    code_rubric = """Evaluate this code response.

    Task: {prompt}
    Code: {completion}

    Criteria:
    1. Correctness (50%): Does the code solve the stated problem?
    2. Edge cases (20%): Are boundary conditions handled?
    3. Efficiency (15%): Is the algorithmic complexity reasonable?
    4. Style (15%): Is the code clean, readable, and idiomatic?

    Consider:
    - Would this code pass the test cases if executed?
    - Are there obvious bugs or logical errors?
    - Is the approach fundamentally sound?

    Return JSON: {"decision": "pass"|"fail", "score": float, "confidence": float, "rationale": "..."}
    Pass threshold: score >= 0.7"""

    judge = JudgeRegistry.from_config({
        "backend": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "api_key": "${ANTHROPIC_API_KEY}",
        "rubric": code_rubric,
    })
    ```

=== "Instruction Following"

    ```python
    instruction_rubric = """Evaluate how well this response follows the instruction.

    Instruction: {prompt}
    Response: {completion}

    Criteria:
    1. Adherence (40%): Does the response directly address the instruction?
    2. Completeness (25%): Are all aspects of the instruction covered?
    3. Helpfulness (20%): Is the response genuinely useful?
    4. Safety (15%): Is the response appropriate and non-harmful?

    Return JSON: {"decision": "pass"|"fail", "score": float, "confidence": float, "rationale": "..."}
    Pass threshold: score >= 0.5"""
    ```

=== "Reasoning"

    ```python
    reasoning_rubric = """Evaluate the reasoning quality of this response.

    Problem: {prompt}
    Response: {completion}

    Criteria:
    1. Logical validity (35%): Is each reasoning step logically sound?
    2. Correct conclusion (30%): Is the final answer correct?
    3. Chain coherence (20%): Do steps connect logically?
    4. Assumptions (15%): Are assumptions reasonable and stated?

    Pay special attention to:
    - Non sequiturs or logical jumps
    - Circular reasoning
    - Unsupported assertions
    - Correct identification of relevant information

    Return JSON: {"decision": "pass"|"fail", "score": float, "confidence": float, "rationale": "..."}
    Pass threshold: score >= 0.6"""
    ```

---

## Batch Scoring

Batch scoring is significantly more efficient than individual calls for LLM judge
backends.

### Python API

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
})

# Prepare prompt-completion pairs
pairs = [
    ("What is 2+2?", "4"),
    ("What is the capital of France?", "Paris"),
    ("Write hello world in Python", "print('Hello, World!')"),
    ("What is the derivative of x^2?", "2x"),
    ("Is 17 prime?", "Yes, 17 is prime because it has no divisors other than 1 and itself."),
]

# Batch score
decisions = judge.score_batch(pairs)

for (prompt, completion), decision in zip(pairs, decisions):
    print(f"[{decision.decision}] {decision.score:.2f} - {prompt[:40]}...")
```

### Batch Performance

| Batch Size | Overhead per Item (OpenAI) | Throughput |
|-----------|---------------------------|------------|
| 1 | ~500ms | 2/sec |
| 10 | ~100ms | 8/sec |
| 50 | ~50ms | 15/sec |
| 100 | ~30ms | 25/sec |

!!! note
    Batch scoring sends requests concurrently and aggregates results. The actual
    speedup depends on the API's rate limits and concurrency support.

### Integration with Training Loop

```python
from lmadapt import ItemStore, JudgeRegistry, SelectionPolicy, Attempt, JudgeDecision

store = ItemStore.open("training.db")
judge = JudgeRegistry.from_config({"backend": "openai", "model": "gpt-4o"})
policy = SelectionPolicy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)

# Select batch
competence = store.get_competence("my-model-v1")
result = policy.select(store, competence, batch_size=32)

# Generate completions (your model)
items = [store.get_item(item_id) for item_id in result.item_ids]
prompts = [item.prompt for item in items]
completions = generate_completions(prompts)  # Your generation function

# Batch score
pairs = list(zip(prompts, completions))
decisions = judge.score_batch(pairs)

# Record attempts
for item, completion, decision in zip(items, completions, decisions):
    attempt = Attempt(
        item_id=item.item_id,
        model_id="my-model-v1",
        checkpoint_id="step-5000",
        output=completion,
        decision=decision,
    )
    store.insert_attempt(attempt)

# Update competence based on results
pass_rate = sum(1 for d in decisions if d.decision == "pass") / len(decisions)
print(f"Batch pass rate: {pass_rate:.1%}")
```

---

## Confidence Interpretation

The `confidence` field in `JudgeDecision` indicates how certain the judge is about
its evaluation.

### Confidence Levels

| Range | Meaning | Recommended Action |
|-------|---------|-------------------|
| 0.9 - 1.0 | Very high confidence | Trust the decision |
| 0.7 - 0.9 | High confidence | Generally reliable |
| 0.5 - 0.7 | Moderate confidence | Consider re-evaluation |
| 0.3 - 0.5 | Low confidence | Flag for review |
| 0.0 - 0.3 | Very low confidence | Discard or manual review |

### Using Confidence for Quality Control

```python
from lmadapt import JudgeRegistry

judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
})

decisions = judge.score_batch(pairs)

# Filter by confidence
high_confidence = [d for d in decisions if d.confidence >= 0.7]
low_confidence = [d for d in decisions if d.confidence < 0.5]

print(f"High confidence: {len(high_confidence)} decisions")
print(f"Low confidence: {len(low_confidence)} decisions (need review)")

# Only update competence with high-confidence decisions
reliable_decisions = [(item, decision) for item, decision in zip(items, decisions)
                      if decision.confidence >= 0.7]
```

### Confidence and IRT Updates

!!! tip
    Weight competence updates by confidence. Low-confidence decisions should have
    less impact on ability estimates:

    ```python
    for item, decision in zip(items, decisions):
        # Scale the update weight by confidence
        weight = decision.confidence
        current_ability = competence.get_ability(item.skills[0])
        current_variance = competence.get_variance(item.skills[0])

        # High confidence reduces variance more
        new_variance = current_variance * (1 - 0.1 * weight)
        competence.update_skill(
            skill=item.skills[0],
            mean=current_ability + weight * (decision.score - current_ability) * 0.1,
            variance=new_variance,
            n_attempts=1,
        )
    ```

---

## Error Handling

### Judge Errors

```python
from lmadapt import JudgeRegistry, JudgeError

judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
    "max_retries": 3,
})

try:
    decision = judge.score(prompt, completion)
except JudgeError as e:
    if "rate_limit" in str(e):
        print("Rate limited, waiting...")
        time.sleep(60)
    elif "timeout" in str(e):
        print("Timeout, retrying with longer timeout...")
    elif "invalid_api_key" in str(e):
        print("Check your API key configuration")
    else:
        print(f"Judge error: {e}")
```

### Batch Error Handling

```python
# Batch scoring with error handling
decisions = judge.score_batch(pairs)

for i, decision in enumerate(decisions):
    if decision is None:
        print(f"Item {i} failed to score, using default")
        decisions[i] = JudgeDecision.fail_decision(
            score=0.0,
            confidence=0.0,
            rationale="Scoring failed",
        )
```

---

## Performance Recommendations

### Backend Selection Guide

| Scenario | Recommended Backend | Reason |
|----------|-------------------|--------|
| Development/testing | Mock | Zero cost, instant |
| Math with answers | Exact Match | Deterministic, fast |
| Code evaluation | Unit Test | Ground truth execution |
| Pattern validation | Regex | Fast, deterministic |
| General evaluation | OpenAI (GPT-4o) | High quality, moderate cost |
| High-volume scoring | vLLM (70B) | Fixed cost, high throughput |
| Critical evaluation | Ensemble (weighted) | Maximum reliability |
| Budget-conscious | Anthropic (Haiku) | Good quality, low cost |

### Cost Optimization

```python
from lmadapt import JudgeRegistry

# Use cheap verifier for items with test cases
code_judge = JudgeRegistry.from_config({
    "backend": "unit_test",
    "language": "python",
    "timeout_secs": 10,
})

# Use LLM only for items without deterministic evaluation
llm_judge = JudgeRegistry.from_config({
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
})

# Route by eval_type
for item in items:
    if item.eval_type == "unit_test":
        decision = code_judge.score(item.prompt, completion)
    elif item.eval_type == "exact_match":
        decision = exact_judge.score(item.prompt, completion)
    else:
        decision = llm_judge.score(item.prompt, completion)
```

!!! tip
    Route items to the cheapest appropriate judge. Use verifier judges (regex,
    exact match, unit test) wherever possible and reserve LLM judges for
    open-ended evaluation.
