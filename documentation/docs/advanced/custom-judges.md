# Building Custom Judges

lmadapt's judge system is extensible at multiple levels: custom rubric templates for LLM judges, deterministic verifiers for programmatic evaluation, ensemble strategies for combining multiple judges, and fully custom backends for specialized needs.

## Custom Rubric Templates

LLM judges (OpenAI, Anthropic, vLLM) use rubric templates that define how to evaluate responses. You can customize these to match your domain.

### Template Placeholders

Rubric templates support two placeholders:

| Placeholder | Replaced With |
|-------------|--------------|
| `{prompt}` | The original task/question |
| `{completion}` | The model's response |

### Basic Custom Rubric

```json
{
  "judge": {
    "openai": {
      "api_key": "sk-...",
      "model": "gpt-4o-mini",
      "rubric": "Evaluate the following response to the given task.\n\nTask: {prompt}\n\nResponse: {completion}\n\nScore from 0.0 (completely wrong) to 1.0 (perfect).\nRespond with JSON: {\"score\": X.X, \"rationale\": \"...\"}"
    }
  }
}
```

### Domain-Specific Rubrics

#### Mathematics

```python
MATH_RUBRIC = """You are a mathematics grading expert.

Problem: {prompt}

Student Solution: {completion}

Evaluate the solution on these criteria:
1. **Correctness** (0-1): Is the final answer correct?
2. **Method** (0-1): Is the approach valid?
3. **Completeness** (0-1): Are all steps shown?

Respond in JSON only:
{{
  "score": 0.XX,
  "rationale": "Brief explanation",
  "criteria": {{
    "correctness": 0.XX,
    "method": 0.XX,
    "completeness": 0.XX
  }}
}}"""
```

#### Code Quality

```python
CODE_RUBRIC = """You are a code review expert.

Task: {prompt}

Code: {completion}

Evaluate on:
1. **Correctness** (0-1): Does the code solve the problem?
2. **Efficiency** (0-1): Is it reasonably efficient?
3. **Style** (0-1): Is it clean and readable?
4. **Edge Cases** (0-1): Does it handle edge cases?

Respond in JSON only:
{{
  "score": 0.XX,
  "rationale": "Brief explanation",
  "criteria": {{
    "correctness": 0.XX,
    "efficiency": 0.XX,
    "style": 0.XX,
    "edge_cases": 0.XX
  }}
}}"""
```

#### Instruction Following

```python
INSTRUCTION_RUBRIC = """You are evaluating how well an AI follows instructions.

Instructions: {prompt}

Response: {completion}

Evaluate:
1. **Adherence** (0-1): Does the response follow ALL instructions?
2. **Completeness** (0-1): Are all parts of the task addressed?
3. **Format** (0-1): Is the output in the requested format?
4. **Quality** (0-1): Is the content high quality?

Respond in JSON only:
{{
  "score": 0.XX,
  "rationale": "Brief explanation"
}}"""
```

#### Reasoning Chains

```python
REASONING_RUBRIC = """Evaluate the reasoning quality of this response.

Question: {prompt}

Response: {completion}

Assess:
1. **Logical Validity** (0-1): Are all logical steps valid?
2. **Chain Completeness** (0-1): Are there missing steps?
3. **Assumption Clarity** (0-1): Are assumptions stated?
4. **Conclusion Support** (0-1): Does evidence support the conclusion?

Respond in JSON only:
{{
  "score": 0.XX,
  "rationale": "Brief explanation"
}}"""
```

## Verifier Judges

Verifier judges provide fast, deterministic evaluation without LLM API calls. They are ideal for items with clear-cut correct answers.

!!! info "Performance"
    Verifier judges typically evaluate in under 1ms, compared to 200-500ms for LLM judges. Use them wherever possible for cost and speed.

### Regex Patterns

Match responses against regular expressions:

```rust
use lmadapt_judge::VerifierJudge;

// Match any number
let judge = VerifierJudge::regex(r"\b\d+\b");

// Match specific format (e.g., "Answer: X")
let judge = VerifierJudge::regex(r"(?i)answer:\s*42");

// Match multiline code blocks
let judge = VerifierJudge::regex(r"```[\s\S]*def\s+solve[\s\S]*```");

// Case-insensitive match
let judge = VerifierJudge::regex(r"(?i)\b(yes|correct|true)\b");
```

**Regex features:**

| Feature | Syntax | Example |
|---------|--------|---------|
| Case insensitive | `(?i)` prefix | `(?i)hello` matches "HELLO" |
| Multiline | `(?m)` prefix | `(?m)^answer:` matches at line start |
| Word boundaries | `\b` | `\b42\b` matches "42" not "421" |
| Alternation | `\|` | `yes\|no\|maybe` |
| Character classes | `[...]` | `[0-9]+` for digits |

### Exact Match

Compare responses against expected answers:

```rust
use lmadapt_judge::VerifierJudge;

// Case-sensitive exact match (trims whitespace)
let judge = VerifierJudge::exact_match("42");
// "42" -> Pass, " 42 " -> Pass (trimmed), "42." -> Fail

// Case-insensitive exact match
let judge = VerifierJudge::exact_match_ignore_case("Paris");
// "paris" -> Pass, "PARIS" -> Pass, "Paris, France" -> Fail
```

!!! tip "Normalization"
    Exact match automatically trims leading/trailing whitespace. For numeric tolerance or more complex normalization, use a regex pattern or custom backend.

**Numeric Tolerance Example:**

```rust
// For numeric answers with tolerance, use regex
// Match "42" with +/- 0.5 tolerance (matches 41.5 to 42.5)
let judge = VerifierJudge::regex(r"(?:41\.[5-9]|42(?:\.[0-5])?)");

// Or for simpler cases, match any of several acceptable forms
let judge = VerifierJudge::contains_any(vec![
    "42".to_string(),
    "42.0".to_string(),
    "42.00".to_string(),
]);
```

### Contains Checks

Verify that responses include required content:

```rust
use lmadapt_judge::VerifierJudge;

// Contains a specific substring
let judge = VerifierJudge::contains("def fibonacci");

// Contains ANY of these (logical OR)
let judge = VerifierJudge::contains_any(vec![
    "correct".to_string(),
    "right".to_string(),
    "yes".to_string(),
]);

// Contains ALL of these (logical AND)
let judge = VerifierJudge::contains_all(vec![
    "import".to_string(),
    "def ".to_string(),
    "return".to_string(),
]);
```

### Unit Test Judges

For code evaluation, unit test judges execute the model's code in a sandbox and check outputs:

```python
# Conceptual unit test judge configuration
unit_test_config = {
    "type": "unit_test",
    "language": "python",
    "timeout_ms": 5000,        # 5 second timeout per test
    "sandbox": "docker",        # Execution environment
    "test_cases": [
        {"input": "[3, 1, 4, 1, 5]", "expected": "[1, 1, 3, 4, 5]"},
        {"input": "[]", "expected": "[]"},
        {"input": "[1]", "expected": "[1]"},
    ],
    "partial_credit": True,     # Score = fraction of tests passed
}
```

**Execution model:**

1. Model's code is placed in a sandboxed environment
2. Each test case is executed with the specified timeout
3. Output is compared against expected results
4. Score is the fraction of passing tests (with `partial_credit=True`)

!!! warning "Security"
    Always run unit tests in an isolated sandbox (Docker container, gVisor, etc.). Never execute untrusted code directly on the host.

## Ensemble Strategies

The `EnsembleJudge` combines decisions from multiple backends using a configurable aggregation strategy.

### Strategy Comparison

| Strategy | Decision Rule | Score | Confidence | Best For |
|----------|--------------|-------|------------|----------|
| **MajorityVote** | Most common pass/fail | Average of all | Average of all | General purpose, odd number of judges |
| **Unanimous** | All must pass | Average of all | Minimum of all | High-stakes, conservative evaluation |
| **AverageScore** | Pass if avg >= 0.5 | Mean score | Mean confidence | Continuous scoring, nuanced assessment |
| **MaxScore** | Highest scorer wins | Maximum | From max scorer | Optimistic, catch partial correctness |
| **MinScore** | Lowest scorer wins | Minimum | From min scorer | Pessimistic, strict quality gate |
| **WeightedByConfidence** | Confidence-weighted avg >= 0.5 | Weighted mean | Mean confidence | When judges have varying reliability |

### Configuration

```json
{
  "judge": {
    "openai": {
      "api_key": "sk-...",
      "model": "gpt-4o-mini"
    },
    "anthropic": {
      "api_key": "sk-ant-...",
      "model": "claude-3-5-haiku-20241022"
    },
    "ensemble": {
      "backends": ["openai", "anthropic"],
      "strategy": "majority"
    },
    "default": "ensemble"
  }
}
```

### Strategy Details

#### Majority Vote (default)

```
Judges: [Pass, Pass, Fail] -> Pass (2 > 1)
Judges: [Pass, Fail, Fail] -> Fail (2 > 1)
Judges: [Pass, Fail]       -> Partial (tie)
```

Best with an odd number of judges to avoid ties.

#### Unanimous

```
Judges: [Pass, Pass, Pass] -> Pass (all agree)
Judges: [Pass, Pass, Fail] -> Fail (not unanimous)
```

Use when false positives are costly. A single dissenting judge blocks a pass.

#### Average Score

```
Judges: [0.8, 0.6, 0.7] -> Score: 0.7 -> Pass (>= 0.5)
Judges: [0.3, 0.4, 0.5] -> Score: 0.4 -> Fail (< 0.5)
```

Produces smooth, continuous scores. Good for reward model training.

#### Weighted by Confidence

```
Judge A: score=0.8, confidence=0.9  (weight: 0.9)
Judge B: score=0.3, confidence=0.5  (weight: 0.5)

Weighted score = (0.8*0.9 + 0.3*0.5) / (0.9 + 0.5) = 0.62 -> Pass
```

Automatically trusts more confident judges. Falls back to average if all confidences are zero.

### Rust Usage

```rust
use lmadapt_judge::{EnsembleJudge, AggregationStrategy, OpenAIJudge, AnthropicJudge};
use std::sync::Arc;

let ensemble = EnsembleJudge::new(vec![
    Arc::new(OpenAIJudge::new("sk-...".into(), "gpt-4o-mini".into())),
    Arc::new(AnthropicJudge::new("sk-ant-...".into(), "claude-3-5-haiku-20241022".into())),
    Arc::new(VerifierJudge::regex(r"\b42\b")),  // Deterministic check
])
.with_strategy(AggregationStrategy::MajorityVote);

let result = ensemble.score("What is 6*7?", "The answer is 42.").await?;
```

## Building a New Backend

### Implementing JudgeBackend in Rust

To create a custom judge backend, implement the `JudgeBackend` trait:

```rust
use async_trait::async_trait;
use lmadapt_judge::{JudgeBackend, Result};
use lmadapt_types::JudgeDecision;

pub struct MyCustomJudge {
    endpoint: String,
    api_key: String,
}

#[async_trait]
impl JudgeBackend for MyCustomJudge {
    /// Score a single (prompt, completion) pair.
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision> {
        // Call your custom evaluation service
        let response = reqwest::Client::new()
            .post(&self.endpoint)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .json(&serde_json::json!({
                "prompt": prompt,
                "completion": completion,
            }))
            .send()
            .await
            .map_err(|e| lmadapt_judge::JudgeError::Network(e.to_string()))?;

        let data: serde_json::Value = response.json().await
            .map_err(|e| lmadapt_judge::JudgeError::Parsing(e.to_string()))?;

        let score = data["score"].as_f64().unwrap_or(0.0) as f32;
        let confidence = data["confidence"].as_f64().unwrap_or(0.5) as f32;

        if score >= 0.5 {
            Ok(JudgeDecision::pass(score, confidence))
        } else {
            Ok(JudgeDecision::fail(score, confidence))
        }
    }

    /// Optional: efficient batch scoring
    async fn score_batch(
        &self,
        pairs: &[(String, String)],
    ) -> Result<Vec<JudgeDecision>> {
        // Custom batch implementation for efficiency
        // Default calls score() sequentially
        let mut results = Vec::with_capacity(pairs.len());
        for (prompt, completion) in pairs {
            results.push(self.score(prompt, completion).await?);
        }
        Ok(results)
    }

    fn name(&self) -> &'static str {
        "my_custom_judge"
    }

    /// Optional: health check
    async fn health_check(&self) -> Result<bool> {
        let resp = reqwest::get(&format!("{}/health", self.endpoint)).await;
        Ok(resp.is_ok())
    }
}
```

### Registering Custom Backends

```rust
use std::sync::Arc;

let mut registry = JudgeRegistry::from_config(&config)?;

// Register your custom backend
let custom = MyCustomJudge {
    endpoint: "https://my-judge.example.com/evaluate".into(),
    api_key: "secret".into(),
};
registry.register("custom", Arc::new(custom));

// Use it
let result = registry.get(Some("custom")).unwrap()
    .score("What is 2+2?", "4")
    .await?;
```

### Wrapping via HTTP

If your judge is an external service, you can wrap it as an HTTP backend:

```python
# Python side: register a custom HTTP judge
from lmadapt import JudgeRegistry

judge = JudgeRegistry()

# Register with custom endpoint (uses OpenAI-compatible API format)
judge.register_openai(
    "custom_judge",
    api_key="my-key",
    base_url="https://my-judge-service.example.com/v1",
    model="my-custom-model",
)
```

## Cost Optimization

Route items to judges based on complexity to minimize costs while maintaining quality.

### Tiered Judging Strategy

```python
def select_judge(item, confidence_threshold=0.8):
    """Route items to appropriate judges based on cost/quality tradeoff."""

    # Tier 1: Deterministic (free, instant)
    if item.eval_type == "exact_match":
        return "verifier"

    # Tier 2: Fast/cheap LLM for easy items
    if item.difficulty < 0.3:
        return "gpt-4o-mini"  # ~$0.15/1M tokens

    # Tier 3: Powerful LLM for hard items
    if item.difficulty > 0.7:
        return "gpt-4o"  # ~$2.50/1M tokens

    # Tier 4: Ensemble for medium items (highest quality)
    return "ensemble"
```

### Cost Comparison

| Judge Type | Cost per 1K Evals | Latency | Accuracy |
|-----------|-------------------|---------|----------|
| Verifier (regex/exact) | $0 | < 1ms | Perfect (when applicable) |
| gpt-4o-mini | ~$0.15 | ~300ms | Good |
| claude-3-5-haiku | ~$0.25 | ~400ms | Good |
| gpt-4o | ~$2.50 | ~500ms | Excellent |
| Ensemble (3 judges) | ~$3.00 | ~600ms | Best |

!!! tip "Cost Savings"
    Using deterministic verifiers for 50% of items and routing only complex items to LLM judges can reduce costs by 60-80% with minimal quality loss.

## Quality Assurance

### Inter-Judge Agreement

Monitor agreement between judges to identify problematic items or unreliable judges:

```python
def compute_agreement(results_judge_a, results_judge_b):
    """Compute Cohen's kappa between two judges."""
    agreements = sum(
        1 for a, b in zip(results_judge_a, results_judge_b)
        if a.decision == b.decision
    )
    agreement_rate = agreements / len(results_judge_a)

    # Kappa adjusts for chance agreement
    # kappa > 0.8: excellent, 0.6-0.8: good, < 0.6: investigate
    return agreement_rate
```

### Calibration of Judge Scores

Verify that judge scores correlate with actual difficulty:

- Items judged as "pass" by confident judges should have high observed pass rates
- Score distributions should be well-calibrated (a score of 0.7 should mean ~70% pass rate)
- Regularly audit a sample of judge decisions manually

### Testing Custom Judges

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_custom_judge_pass() {
        let judge = MyCustomJudge { /* ... */ };

        let result = judge.score(
            "What is the capital of France?",
            "The capital of France is Paris."
        ).await.unwrap();

        assert_eq!(result.decision, Decision::Pass);
        assert!(result.score >= 0.8);
    }

    #[tokio::test]
    async fn test_custom_judge_fail() {
        let judge = MyCustomJudge { /* ... */ };

        let result = judge.score(
            "What is the capital of France?",
            "London is a big city."
        ).await.unwrap();

        assert_eq!(result.decision, Decision::Fail);
        assert!(result.score < 0.5);
    }

    #[tokio::test]
    async fn test_custom_judge_edge_cases() {
        let judge = MyCustomJudge { /* ... */ };

        // Empty completion
        let result = judge.score("Question?", "").await.unwrap();
        assert_eq!(result.decision, Decision::Fail);

        // Very long completion
        let long = "word ".repeat(10000);
        let result = judge.score("Question?", &long).await.unwrap();
        assert!(result.score >= 0.0 && result.score <= 1.0);
    }
}
```
