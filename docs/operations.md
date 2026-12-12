# Operations and monitoring

This document covers operational concerns for running the system.

## Monitoring

Track the following metrics:

- Selection distribution by skill and difficulty
- Judge confidence and agreement rates
- Exposure rates per item and family
- Training loss and probe performance

## Alerts

- Judge drift or loss of agreement
- Exposure caps exceeded
- Probe regressions beyond thresholds

## Item bank hygiene

- Version items and keep change history
- Rotate item families periodically
- Retire compromised or overexposed items

## Safety and access control

- Separate training and probe banks
- Restrict access to probe items
- Keep an audit log of item access and selection

## Reproducibility

- Store selection manifests and policy configs
- Tag attempts with cycle_id and policy_id
- Keep immutable snapshots for critical runs
