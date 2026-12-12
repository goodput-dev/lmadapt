# Evaluation

This document outlines how to run adaptive evaluation and regression checks.

## Two evaluation tracks

1. **Adaptive evaluation**
   - Uses the same selection policy to measure skills efficiently
   - Reports ability estimates with uncertainty

2. **Fixed probe evaluation**
   - Runs a frozen probe set
   - Provides longitudinal comparability and drift detection

## Capability reporting

Report per-skill estimates with confidence intervals:

- mean ability per skill
- uncertainty (variance or interval)
- coverage stats (items used per skill)

## Regression detection

- Use the fixed probe set as the primary guardrail
- Track deltas by skill and by format
- Require manual review if confidence intervals overlap poorly

## Evaluation cadence

- Run probes on every checkpoint
- Run adaptive eval on larger cadence (e.g., weekly)

## Anti-contamination rules

- Probe items never appear in training
- Probe families are isolated from training families
- Use strict access controls for probe sets
