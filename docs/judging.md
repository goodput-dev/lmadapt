# Judging and scoring

This document describes how to score model outputs and manage judge reliability.

## Judge layers

1. **Deterministic verifiers**
   - Unit tests, math checkers, string matchers
   - Highest precision, low cost

2. **LLM rubric judge**
   - Used for open-ended tasks
   - Returns structured decisions with confidence

3. **Ensembles**
   - Multiple rubric prompts or judge models
   - Aggregate with majority vote or weighted average

## Judge output format

A judge should produce a structured response:

```
{
  "decision": "pass" | "fail" | "partial",
  "score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "rationale": "short explanation",
  "signals": {
    "rubric": 0.8,
    "verifier": "pass"
  }
}
```

## Calibration and drift

- Maintain a set of **control items** with known outcomes
- Track judge agreement on these items over time
- Alert if agreement drops or score distributions shift

## Bias and gaming mitigation

- Mix deterministic checks and rubric judgments
- Use paraphrased variants to reduce surface-form gaming
- Keep a hidden probe bank for evaluation only
- Randomize among equivalent rubrics to reduce overfitting

## Measuring reliability

Recommended metrics:

- Inter-judge agreement (kappa or raw agreement)
- Judge vs verifier consistency
- Score calibration curves (expected vs observed)

## Safety considerations

- All safety-critical items should have explicit rubrics
- Require human review for borderline cases during early phases
