# Configuration Guide

This guide covers all configuration options for lmadapt, including selection policies,
judge backends, server settings, database tuning, and best practices for different
training phases.

## Configuration Methods

lmadapt supports configuration through multiple sources, applied in priority order:

1. **Explicit API parameters** (highest priority)
2. **Configuration file** (`--config` or `LMADAPT_CONFIG`)
3. **Environment variables** (`LMADAPT_*`)
4. **Built-in defaults** (lowest priority)

---

## Selection Policy Configuration

The selection policy controls how training items are chosen using Item Response Theory
(IRT) principles.

### Mixture Weights

The core selection mechanism uses a mixture of three strategies:

| Strategy | Description | Target |
|----------|-------------|--------|
| **Frontier** | Items near the model's ability boundary | ~50% success probability |
| **Easy** | Items below current ability | Reinforcement and fluency |
| **Explore** | Random items regardless of ability | Discovery and coverage |

=== "Python"

    ```python
    from lmadapt import SelectionPolicy

    policy = SelectionPolicy.with_mixture(
        frontier=0.6,   # 60% at the learning edge
        easy=0.2,       # 20% reinforcement
        explore=0.2,    # 20% exploration
    )
    ```

=== "Config File"

    ```json
    {
      "selection": {
        "default_frontier": 0.6,
        "default_easy": 0.2,
        "default_explore": 0.2
      }
    }
    ```

=== "CLI"

    ```bash
    lmadapt select --frontier 0.6 --easy 0.2 --explore 0.2
    ```

!!! warning
    Mixture weights must sum to exactly 1.0. The system will return an error if they
    do not.

### Frontier Band

The frontier band defines how "near" to the model's ability boundary an item must be
to qualify as a frontier item:

```json
{
  "selection": {
    "frontier_band_width": 0.3,
    "frontier_band_center": 0.5
  }
}
```

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `frontier_band_width` | Width of the ability band | `0.3` | 0.05 - 1.0 |
| `frontier_band_center` | Target success probability | `0.5` | 0.2 - 0.8 |

!!! tip
    A narrower band (e.g., 0.15) produces more precisely targeted items but may
    yield smaller candidate pools. Widen the band if selections frequently come up
    short.

### Constraints

```json
{
  "selection": {
    "default_batch_size": 32,
    "max_batch_size": 512,
    "exposure_cap": 20,
    "max_family_items": 3,
    "min_discrimination": 0.5,
    "require_active": true
  }
}
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `default_batch_size` | Default items per selection | `32` |
| `max_batch_size` | Maximum allowed batch size | `512` |
| `exposure_cap` | Max selections per item globally | `None` (unlimited) |
| `max_family_items` | Max items from same family per batch | `None` (unlimited) |
| `min_discrimination` | Minimum item discrimination to include | `0.1` |
| `require_active` | Only select active items | `true` |

### Seed

```python
from lmadapt import SelectionPolicy

# Reproducible selections
policy = policy.with_seed(42)
```

```json
{
  "selection": {
    "seed": 42
  }
}
```

!!! note
    Setting a seed makes selections deterministic given the same store state and
    competence. Useful for debugging and reproducible experiments.

---

## Judge Backend Configuration

### OpenAI

```json
{
  "judge": {
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
    "api_base": "https://api.openai.com/v1",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 60,
    "max_retries": 3,
    "rubric": "Evaluate the response for correctness, completeness, and clarity. Return PASS if the answer is substantially correct, FAIL otherwise."
  }
}
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | OpenAI model identifier | `"gpt-4o"` |
| `api_key` | API key (supports env var expansion) | Required |
| `api_base` | API base URL | `"https://api.openai.com/v1"` |
| `temperature` | Sampling temperature | `0.0` |
| `max_tokens` | Max response tokens | `1024` |
| `timeout_secs` | Request timeout | `60` |
| `max_retries` | Retry count on failure | `3` |
| `rubric` | Evaluation instructions | Built-in default |

### Anthropic

```json
{
  "judge": {
    "backend": "anthropic",
    "model": "claude-sonnet-4-20250514",
    "api_key": "${ANTHROPIC_API_KEY}",
    "api_base": "https://api.anthropic.com",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 60,
    "max_retries": 3,
    "rubric": "Evaluate correctness and reasoning quality."
  }
}
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Anthropic model identifier | `"claude-sonnet-4-20250514"` |
| `api_key` | API key (supports env var expansion) | Required |
| `api_base` | API base URL | `"https://api.anthropic.com"` |
| `temperature` | Sampling temperature | `0.0` |
| `max_tokens` | Max response tokens | `1024` |

### vLLM (Self-hosted)

```json
{
  "judge": {
    "backend": "vllm",
    "endpoint": "http://localhost:8000/v1",
    "model": "meta-llama/Llama-3.1-70B-Instruct",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 120,
    "rubric": "Evaluate the response for correctness."
  }
}
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `endpoint` | vLLM server URL | Required |
| `model` | Model name served by vLLM | Required |
| `temperature` | Sampling temperature | `0.0` |
| `max_tokens` | Max response tokens | `1024` |
| `timeout_secs` | Request timeout | `120` |

!!! tip
    vLLM backends are ideal for high-throughput scoring without per-token costs.
    Deploy a 70B+ model for judge quality comparable to commercial APIs.

### Mock (Testing)

```json
{
  "judge": {
    "backend": "mock",
    "default_score": 0.8,
    "default_decision": "pass",
    "latency_ms": 10
  }
}
```

The mock backend always returns the configured score and decision. Use it for
testing pipelines without incurring API costs.

### Ensemble

Combine multiple judges for more robust scoring:

```json
{
  "judge": {
    "backend": "ensemble",
    "strategy": "weighted",
    "judges": [
      {
        "backend": "openai",
        "model": "gpt-4o",
        "api_key": "${OPENAI_API_KEY}",
        "weight": 0.5
      },
      {
        "backend": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "api_key": "${ANTHROPIC_API_KEY}",
        "weight": 0.3
      },
      {
        "backend": "vllm",
        "endpoint": "http://localhost:8000/v1",
        "model": "meta-llama/Llama-3.1-70B-Instruct",
        "weight": 0.2
      }
    ],
    "threshold": 0.5
  }
}
```

| Strategy | Description |
|----------|-------------|
| `"majority"` | Pass if >50% of judges agree |
| `"unanimous"` | Pass only if all judges agree |
| `"average"` | Average scores, apply threshold |
| `"weighted"` | Weighted average of scores |

---

## Server Configuration

### Full Server Config

```json
{
  "server": {
    "addr": "0.0.0.0",
    "port": 8080,
    "cors_origins": ["http://localhost:3000"],
    "request_timeout_secs": 30,
    "max_body_size_mb": 10,
    "workers": 4,
    "keep_alive_secs": 75,
    "shutdown_timeout_secs": 30
  }
}
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `addr` | Bind address | `"127.0.0.1"` |
| `port` | Bind port | `3000` |
| `cors_origins` | Allowed CORS origins | `[]` (disabled) |
| `request_timeout_secs` | Request timeout | `30` |
| `max_body_size_mb` | Max request body size | `10` |
| `workers` | Thread pool size | CPU count |
| `keep_alive_secs` | HTTP keep-alive timeout | `75` |
| `shutdown_timeout_secs` | Graceful shutdown timeout | `30` |

---

## Environment Variables

### Core Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LMADAPT_DB_PATH` | Database file path | None |
| `LMADAPT_CONFIG` | Configuration file path | None |
| `LMADAPT_LOG_LEVEL` | Log level | `"info"` |
| `LMADAPT_LOG_FORMAT` | Log format (`text` or `json`) | `"text"` |
| `LMADAPT_SEED` | Default random seed | None |

### Judge Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_API_BASE` | OpenAI API base URL |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `ANTHROPIC_API_BASE` | Anthropic API base URL |
| `LMADAPT_JUDGE_BACKEND` | Default judge backend |
| `LMADAPT_JUDGE_MODEL` | Default judge model |
| `LMADAPT_JUDGE_TIMEOUT` | Judge timeout in seconds |

### Server Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LMADAPT_HTTP_ADDR` | Server bind address | `"127.0.0.1"` |
| `LMADAPT_HTTP_PORT` | Server bind port | `3000` |
| `LMADAPT_CORS_ORIGINS` | Comma-separated CORS origins | None |
| `LMADAPT_WORKERS` | Server worker threads | CPU count |

---

## Database Tuning

### Cache Configuration

```json
{
  "database": {
    "path": "/data/training.db",
    "cache_size_mb": 256,
    "wal_mode": true,
    "sync_mode": "normal",
    "max_readers": 128
  }
}
```

| Parameter | Description | Default | Recommendation |
|-----------|-------------|---------|----------------|
| `cache_size_mb` | In-memory page cache | `64` | 256-512 for production |
| `wal_mode` | Write-ahead logging | `true` | Always enable |
| `sync_mode` | Sync behavior | `"normal"` | `"full"` for durability |
| `max_readers` | Concurrent reader limit | `128` | Increase for high concurrency |

### Database Sizing Guidelines

| Item Count | Expected DB Size | Recommended Cache |
|-----------|------------------|-------------------|
| 1,000 | ~1 MB | 32 MB |
| 10,000 | ~10 MB | 64 MB |
| 100,000 | ~100 MB | 256 MB |
| 1,000,000 | ~1 GB | 512 MB |

!!! tip
    Place the database on SSD storage for optimal performance. Random read latency
    is the primary bottleneck for large stores with diverse skill queries.

---

## Logging Configuration

### Log Levels

| Level | Description |
|-------|-------------|
| `error` | Only errors |
| `warn` | Errors and warnings |
| `info` | General operational information |
| `debug` | Detailed debugging information |
| `trace` | Very verbose, includes internal state |

### Configuration

```json
{
  "logging": {
    "level": "info",
    "format": "json",
    "file": "/var/log/lmadapt/server.log",
    "rotation": {
      "max_size_mb": 100,
      "max_files": 10,
      "compress": true
    }
  }
}
```

=== "Text Format"

    ```
    2024-01-15T10:30:00Z INFO  lmadapt::server: Started on 0.0.0.0:8080
    2024-01-15T10:30:05Z INFO  lmadapt::selection: Selected 32 items for model-v1
    2024-01-15T10:30:06Z DEBUG lmadapt::judge: Scoring batch of 32 items
    ```

=== "JSON Format"

    ```json
    {"timestamp":"2024-01-15T10:30:00Z","level":"INFO","target":"lmadapt::server","message":"Started on 0.0.0.0:8080"}
    {"timestamp":"2024-01-15T10:30:05Z","level":"INFO","target":"lmadapt::selection","message":"Selected 32 items","model":"model-v1","batch_size":32}
    ```

!!! note
    Use JSON format in production for structured log ingestion by tools like
    Elasticsearch, Loki, or CloudWatch.

---

## Best Practices by Training Phase

### Phase 1: Initial Exploration

When starting training with a new model, use high exploration to build a competence profile:

```json
{
  "selection": {
    "default_frontier": 0.3,
    "default_easy": 0.1,
    "default_explore": 0.6
  }
}
```

```python
from lmadapt import SelectionPolicy

# High exploration for initial assessment
policy = SelectionPolicy.with_mixture(
    frontier=0.3,
    easy=0.1,
    explore=0.6,
)
```

!!! tip
    Run 5-10 batches with high exploration before switching to frontier-heavy
    selection. This builds accurate ability estimates across skills.

### Phase 2: Active Learning

Once the competence profile is established, maximize frontier learning:

```json
{
  "selection": {
    "default_frontier": 0.7,
    "default_easy": 0.15,
    "default_explore": 0.15,
    "frontier_band_width": 0.25
  }
}
```

```python
# Focused learning at the ability boundary
policy = SelectionPolicy.with_mixture(
    frontier=0.7,
    easy=0.15,
    explore=0.15,
)
```

### Phase 3: Reinforcement

After significant improvement, increase easy items to consolidate gains:

```json
{
  "selection": {
    "default_frontier": 0.4,
    "default_easy": 0.5,
    "default_explore": 0.1
  }
}
```

```python
# Consolidation and reinforcement
policy = SelectionPolicy.with_mixture(
    frontier=0.4,
    easy=0.5,
    explore=0.1,
)
```

### Phase 4: Fine-tuning

For targeted skill improvement, combine policy with skill filtering:

```python
from lmadapt import SelectionPolicy, ItemStore

store = ItemStore.open("training.db")

# Focus on weak skills
competence = store.get_competence("my-model-v1")
weak_skills = [
    skill for skill in competence.skill_names()
    if competence.get_ability(skill) < 0.5
]

# Use narrow frontier for precise targeting
policy = SelectionPolicy.with_mixture(
    frontier=0.8,
    easy=0.1,
    explore=0.1,
)
```

### Training Phase Summary

| Phase | Frontier | Easy | Explore | Band Width | Duration |
|-------|----------|------|---------|------------|----------|
| Exploration | 0.3 | 0.1 | 0.6 | 0.5 | 5-10 batches |
| Active Learning | 0.7 | 0.15 | 0.15 | 0.25 | Main training |
| Reinforcement | 0.4 | 0.5 | 0.1 | 0.3 | 10-20% of training |
| Fine-tuning | 0.8 | 0.1 | 0.1 | 0.15 | As needed |

---

## Complete Configuration Example

A production-ready configuration file combining all options:

```json
{
  "database": {
    "path": "/data/training.db",
    "cache_size_mb": 512,
    "wal_mode": true,
    "sync_mode": "normal",
    "max_readers": 128
  },
  "server": {
    "addr": "0.0.0.0",
    "port": 8080,
    "cors_origins": ["https://dashboard.example.com"],
    "request_timeout_secs": 60,
    "max_body_size_mb": 10,
    "workers": 8,
    "keep_alive_secs": 75,
    "shutdown_timeout_secs": 30
  },
  "selection": {
    "default_frontier": 0.6,
    "default_easy": 0.2,
    "default_explore": 0.2,
    "default_batch_size": 64,
    "max_batch_size": 512,
    "exposure_cap": 20,
    "max_family_items": 3,
    "frontier_band_width": 0.3,
    "frontier_band_center": 0.5,
    "min_discrimination": 0.5,
    "require_active": true
  },
  "judge": {
    "backend": "ensemble",
    "strategy": "weighted",
    "judges": [
      {
        "backend": "openai",
        "model": "gpt-4o",
        "api_key": "${OPENAI_API_KEY}",
        "weight": 0.5,
        "temperature": 0.0,
        "max_tokens": 1024
      },
      {
        "backend": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "api_key": "${ANTHROPIC_API_KEY}",
        "weight": 0.3,
        "temperature": 0.0,
        "max_tokens": 1024
      },
      {
        "backend": "vllm",
        "endpoint": "http://judge-server:8000/v1",
        "model": "meta-llama/Llama-3.1-70B-Instruct",
        "weight": 0.2,
        "temperature": 0.0,
        "max_tokens": 1024
      }
    ],
    "threshold": 0.5
  },
  "logging": {
    "level": "info",
    "format": "json",
    "file": "/var/log/lmadapt/server.log",
    "rotation": {
      "max_size_mb": 100,
      "max_files": 10,
      "compress": true
    }
  }
}
```

---

## Configuration Validation

Validate your configuration without starting the server:

```bash
# Validate config file
lmadapt config validate --config config.json

# Show effective configuration (all sources merged)
lmadapt config show --config config.json

# Show defaults
lmadapt config defaults
```

```python
from lmadapt import validate_config

# Validate programmatically
errors = validate_config({
    "selection": {"default_frontier": 0.6, "default_easy": 0.2, "default_explore": 0.2},
    "judge": {"backend": "openai", "model": "gpt-4o"},
})

if errors:
    for error in errors:
        print(f"Config error: {error}")
```
