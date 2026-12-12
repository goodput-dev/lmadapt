# HTTP Server Guide

The lmadapt server exposes the adaptive task selection system as an HTTP API,
enabling integration with distributed training pipelines, reward servers, and
orchestration systems.

## Starting the Server

### Basic Usage

```bash
# Start with defaults (port 3000)
lmadapt server --db-path training.db

# Custom address and port
lmadapt server --db-path training.db --http-addr 0.0.0.0:8080

# With configuration file
lmadapt server --db-path training.db --config config.json

# Enable CORS for browser access
lmadapt server --db-path training.db --cors "*"

# Set log level
lmadapt server --db-path training.db --log-level debug
```

### Server Options

| Option | Description | Default |
|--------|-------------|---------|
| `--db-path <PATH>` | Path to database file | Required |
| `--http-addr <ADDR>` | Bind address and port | `127.0.0.1:3000` |
| `--config <PATH>` | Path to JSON config file | None |
| `--cors <ORIGIN>` | CORS allowed origins | None (disabled) |
| `--log-level <LEVEL>` | Log verbosity | `info` |

---

## Configuration File

The server accepts a JSON configuration file for comprehensive setup:

```json
{
  "database": {
    "path": "/data/training.db",
    "cache_size_mb": 256,
    "wal_mode": true
  },
  "server": {
    "addr": "0.0.0.0",
    "port": 8080,
    "cors_origins": ["http://localhost:3000", "https://dashboard.example.com"],
    "request_timeout_secs": 30,
    "max_body_size_mb": 10,
    "workers": 4
  },
  "judge": {
    "backend": "openai",
    "model": "gpt-4o",
    "api_key": "${OPENAI_API_KEY}",
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout_secs": 60
  },
  "selection": {
    "default_frontier": 0.6,
    "default_easy": 0.2,
    "default_explore": 0.2,
    "default_batch_size": 32,
    "max_batch_size": 512,
    "exposure_cap": 20
  },
  "logging": {
    "level": "info",
    "format": "json",
    "file": "/var/log/lmadapt/server.log"
  }
}
```

!!! note
    Environment variables in the config file can be referenced using `${VAR_NAME}`
    syntax. They are expanded at server startup.

---

## API Endpoints

### Health Check

```bash
curl http://localhost:3000/health
```

Response:

```json
{
  "status": "healthy",
  "version": "0.5.0",
  "uptime_secs": 3621,
  "db_size_bytes": 4194304,
  "item_count": 12847
}
```

---

### Statistics

```bash
curl http://localhost:3000/stats
```

Response:

```json
{
  "total_items": 12847,
  "active_items": 12103,
  "total_attempts": 89231,
  "skill_count": 47,
  "model_count": 3,
  "db_size_bytes": 4194304,
  "skills": {
    "algebra": 2341,
    "python": 1892,
    "reasoning": 1654
  }
}
```

---

### Items - Create

```bash
curl -X POST http://localhost:3000/items \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a function to compute Fibonacci numbers.",
    "skills": ["python", "recursion", "dynamic_programming"],
    "difficulty": 0.4,
    "discrimination": 1.0,
    "format": "code_generation",
    "eval_type": "unit_test",
    "metadata": {"topic": "algorithms"}
  }'
```

Response:

```json
{
  "item_id": "item-7f3a2b1c",
  "created": true
}
```

---

### Items - Get

```bash
curl http://localhost:3000/items/item-7f3a2b1c
```

Response:

```json
{
  "item_id": "item-7f3a2b1c",
  "prompt": "Write a function to compute Fibonacci numbers.",
  "skills": ["python", "recursion", "dynamic_programming"],
  "difficulty": 0.4,
  "discrimination": 1.0,
  "family_id": null,
  "format": "code_generation",
  "eval_type": "unit_test",
  "exposure_cap": null,
  "active": true,
  "source": null,
  "metadata": {"topic": "algorithms"}
}
```

---

### Items - List

```bash
# List all items (paginated)
curl "http://localhost:3000/items?limit=20&offset=0"

# Filter by skill
curl "http://localhost:3000/items?skill=python"

# Filter by difficulty range
curl "http://localhost:3000/items?min_difficulty=0.3&max_difficulty=0.7"

# Filter by source
curl "http://localhost:3000/items?source=gsm8k"
```

---

### Items - Update

```bash
curl -X PUT http://localhost:3000/items/item-7f3a2b1c \
  -H "Content-Type: application/json" \
  -d '{
    "difficulty": 0.55,
    "active": true,
    "exposure_cap": 10
  }'
```

---

### Items - Delete

```bash
curl -X DELETE http://localhost:3000/items/item-7f3a2b1c
```

---

### Selection

Request an adaptive batch selection:

```bash
curl -X POST http://localhost:3000/select \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "my-model-v1",
    "batch_size": 32,
    "policy": {
      "frontier": 0.6,
      "easy": 0.2,
      "explore": 0.2
    },
    "constraints": {
      "exposure_cap": 10,
      "max_family_items": 2,
      "seed": 42
    }
  }'
```

Response:

```json
{
  "item_ids": ["item-abc123", "item-def456", "..."],
  "frontier_count": 19,
  "easy_count": 7,
  "explore_count": 6,
  "skill_counts": {
    "algebra": 8,
    "geometry": 7,
    "calculus": 6
  },
  "total": 32
}
```

!!! tip
    If the model has no competence state yet, the system defaults to uniform ability
    and will heavily favor exploration to build an initial profile.

---

### Reward Scoring

Score model outputs using the configured judge:

```bash
# Score a single response
curl -X POST http://localhost:3000/reward \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the capital of France?",
    "completion": "The capital of France is Paris.",
    "model_id": "my-model-v1",
    "item_id": "item-abc123",
    "checkpoint_id": "step-5000"
  }'
```

Response:

```json
{
  "decision": "pass",
  "score": 0.92,
  "confidence": 0.88,
  "rationale": "Correct answer provided clearly.",
  "attempt_id": "attempt-xyz789"
}
```

Batch scoring:

```bash
curl -X POST http://localhost:3000/reward/batch \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "my-model-v1",
    "checkpoint_id": "step-5000",
    "items": [
      {"item_id": "item-001", "prompt": "What is 2+2?", "completion": "4"},
      {"item_id": "item-002", "prompt": "What is 3*5?", "completion": "15"},
      {"item_id": "item-003", "prompt": "Solve x^2=4", "completion": "x=2 or x=-2"}
    ]
  }'
```

Response:

```json
{
  "results": [
    {"decision": "pass", "score": 1.0, "confidence": 0.99, "attempt_id": "attempt-001"},
    {"decision": "pass", "score": 1.0, "confidence": 0.99, "attempt_id": "attempt-002"},
    {"decision": "pass", "score": 0.95, "confidence": 0.90, "attempt_id": "attempt-003"}
  ],
  "total": 3,
  "passed": 3,
  "failed": 0
}
```

---

### Calibration

Trigger difficulty calibration for items:

```bash
curl -X POST http://localhost:3000/calibrate \
  -H "Content-Type: application/json" \
  -d '{
    "skill": "algebra",
    "batch_size": 50,
    "method": "judge",
    "judge_config": {
      "backend": "openai",
      "model": "gpt-4o"
    }
  }'
```

Response:

```json
{
  "calibrated_count": 50,
  "avg_difficulty_before": 0.5,
  "avg_difficulty_after": 0.62,
  "items_updated": [
    {"item_id": "item-001", "old_difficulty": 0.5, "new_difficulty": 0.73},
    {"item_id": "item-002", "old_difficulty": 0.5, "new_difficulty": 0.41}
  ]
}
```

---

## OpenRLHF Reward Integration

lmadapt can serve as a reward server for OpenRLHF training pipelines.

### Configuration

```json
{
  "server": {
    "addr": "0.0.0.0",
    "port": 8080
  },
  "judge": {
    "backend": "ensemble",
    "judges": [
      {"backend": "openai", "model": "gpt-4o", "weight": 0.6},
      {"backend": "anthropic", "model": "claude-sonnet-4-20250514", "weight": 0.4}
    ],
    "strategy": "weighted"
  }
}
```

### OpenRLHF Integration

In your OpenRLHF config, point the reward model to the lmadapt server:

```yaml
# openrlhf_config.yaml
reward:
  type: remote
  url: http://lmadapt-server:8080/reward/batch
  batch_size: 64
  timeout: 120
```

The reward endpoint returns scores compatible with OpenRLHF's expected format:

```python
from lmadapt.adapters import OpenRLHFAdapter

# In your reward computation script
adapter = OpenRLHFAdapter(store, result)
rewards = adapter.compute_rewards(outputs=model_outputs)
# Returns list of float scores [0.0, 1.0]
```

---

## Docker Deployment

### Dockerfile

```dockerfile
FROM rust:1.75-slim AS builder

WORKDIR /app
COPY . .
RUN cargo build --release --bin lmadapt-server

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/lmadapt-server /usr/local/bin/
COPY config.json /etc/lmadapt/config.json

EXPOSE 8080

VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["lmadapt-server"]
CMD ["--config", "/etc/lmadapt/config.json", "--db-path", "/data/training.db"]
```

### Docker Compose

```yaml
version: "3.8"

services:
  lmadapt:
    build: .
    ports:
      - "8080:8080"
    volumes:
      - lmadapt-data:/data
      - ./config.json:/etc/lmadapt/config.json:ro
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - LMADAPT_LOG_LEVEL=info
    restart: unless-stopped
    deploy:
      resources:
        limits:
          memory: 2G
          cpus: "2.0"
        reservations:
          memory: 512M
          cpus: "0.5"

  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports:
      - "9090:9090"

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin

volumes:
  lmadapt-data:
  grafana-data:
```

---

## Kubernetes Deployment

### Deployment Manifest

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lmadapt-server
  labels:
    app: lmadapt
spec:
  replicas: 1
  selector:
    matchLabels:
      app: lmadapt
  template:
    metadata:
      labels:
        app: lmadapt
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "8080"
        prometheus.io/path: "/metrics"
    spec:
      containers:
        - name: lmadapt
          image: your-registry/lmadapt-server:latest
          ports:
            - containerPort: 8080
              name: http
          env:
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: lmadapt-secrets
                  key: openai-api-key
            - name: ANTHROPIC_API_KEY
              valueFrom:
                secretKeyRef:
                  name: lmadapt-secrets
                  key: anthropic-api-key
          volumeMounts:
            - name: data
              mountPath: /data
            - name: config
              mountPath: /etc/lmadapt
          resources:
            requests:
              memory: "512Mi"
              cpu: "500m"
            limits:
              memory: "2Gi"
              cpu: "2000m"
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 5
            periodSeconds: 30
          readinessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 3
            periodSeconds: 10
      volumes:
        - name: data
          persistentVolumeClaim:
            claimName: lmadapt-pvc
        - name: config
          configMap:
            name: lmadapt-config

---
apiVersion: v1
kind: Service
metadata:
  name: lmadapt-server
spec:
  selector:
    app: lmadapt
  ports:
    - port: 8080
      targetPort: 8080
      name: http
  type: ClusterIP

---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: lmadapt-pvc
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
  storageClassName: fast-ssd

---
apiVersion: v1
kind: ConfigMap
metadata:
  name: lmadapt-config
data:
  config.json: |
    {
      "database": {
        "path": "/data/training.db",
        "cache_size_mb": 512
      },
      "server": {
        "addr": "0.0.0.0",
        "port": 8080,
        "workers": 4
      },
      "judge": {
        "backend": "openai",
        "model": "gpt-4o",
        "api_key": "${OPENAI_API_KEY}"
      }
    }

---
apiVersion: v1
kind: Secret
metadata:
  name: lmadapt-secrets
type: Opaque
stringData:
  openai-api-key: "your-openai-key-here"
  anthropic-api-key: "your-anthropic-key-here"
```

!!! warning
    Replace secret values with your actual API keys. In production, use a secrets
    manager like HashiCorp Vault or AWS Secrets Manager with External Secrets Operator.

---

## Security Considerations

### Authentication

The server does not include built-in authentication. Use a reverse proxy for
production deployments:

=== "Nginx"

    ```nginx
    server {
        listen 443 ssl;
        server_name lmadapt.example.com;

        ssl_certificate /etc/ssl/certs/lmadapt.crt;
        ssl_certificate_key /etc/ssl/private/lmadapt.key;

        location / {
            auth_basic "lmadapt";
            auth_basic_user_file /etc/nginx/.htpasswd;

            proxy_pass http://127.0.0.1:8080;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
    }
    ```

=== "Caddy"

    ```caddyfile
    lmadapt.example.com {
        basicauth / {
            admin $2a$14$hashed_password_here
        }
        reverse_proxy localhost:8080
    }
    ```

### Network Security

- Bind to `127.0.0.1` (not `0.0.0.0`) unless you need external access.
- Use TLS termination at the reverse proxy layer.
- Set `--cors` only to trusted origins.
- Consider network policies in Kubernetes to restrict pod-to-pod traffic.

### API Key Protection

- Never embed API keys directly in config files committed to version control.
- Use environment variable substitution (`${VAR_NAME}`) in config files.
- In Kubernetes, use Secrets or external secret stores.
- Rotate API keys regularly and use separate keys for development and production.

---

## Monitoring

### Prometheus Metrics

The server exposes Prometheus metrics at `/metrics`:

```
# HELP lmadapt_requests_total Total HTTP requests
# TYPE lmadapt_requests_total counter
lmadapt_requests_total{method="POST",endpoint="/select",status="200"} 1523

# HELP lmadapt_request_duration_seconds Request latency
# TYPE lmadapt_request_duration_seconds histogram
lmadapt_request_duration_seconds_bucket{endpoint="/select",le="0.01"} 1200
lmadapt_request_duration_seconds_bucket{endpoint="/select",le="0.05"} 1480

# HELP lmadapt_items_total Total items in store
# TYPE lmadapt_items_total gauge
lmadapt_items_total 12847

# HELP lmadapt_selection_batch_size Selected batch sizes
# TYPE lmadapt_selection_batch_size histogram
lmadapt_selection_batch_size_bucket{le="32"} 890

# HELP lmadapt_judge_score_seconds Judge scoring latency
# TYPE lmadapt_judge_score_seconds histogram
lmadapt_judge_score_seconds_bucket{backend="openai",le="1.0"} 450
```

### Prometheus Configuration

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'lmadapt'
    scrape_interval: 15s
    static_configs:
      - targets: ['lmadapt-server:8080']
    metrics_path: /metrics
```

### Key Metrics to Monitor

| Metric | Description | Alert Threshold |
|--------|-------------|-----------------|
| `lmadapt_requests_total` | Request count by endpoint | Error rate > 5% |
| `lmadapt_request_duration_seconds` | Latency per endpoint | p99 > 5s |
| `lmadapt_judge_score_seconds` | Judge backend latency | p95 > 10s |
| `lmadapt_items_total` | Total item count | Unexpected drops |
| `lmadapt_selection_empty_total` | Empty selection results | Sustained > 0 |
| `lmadapt_db_size_bytes` | Database file size | > 90% disk |

---

## Performance Tuning

### Server Workers

```json
{
  "server": {
    "workers": 8
  }
}
```

!!! tip
    Set workers to the number of CPU cores available. For judge-heavy workloads,
    more workers help overlap I/O wait with computation.

### Database Tuning

```json
{
  "database": {
    "cache_size_mb": 512,
    "wal_mode": true
  }
}
```

- **cache_size_mb**: Increase for larger databases or read-heavy workloads.
- **wal_mode**: Enables write-ahead logging for better concurrent read performance.

### Request Timeouts

```json
{
  "server": {
    "request_timeout_secs": 60
  }
}
```

Set longer timeouts for batch scoring endpoints that call external LLM APIs.

### Batch Size Limits

```json
{
  "selection": {
    "max_batch_size": 512
  }
}
```

!!! warning
    Very large batch sizes (>1000) may cause memory pressure. The selection algorithm
    is O(n log n) in the item pool size, but result serialization is linear in batch size.

### Connection Pooling

For high-throughput deployments, configure connection pooling at the client side:

```python
import requests
from requests.adapters import HTTPAdapter

session = requests.Session()
adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20)
session.mount("http://", adapter)

response = session.post("http://localhost:8080/select", json={
    "model_id": "my-model",
    "batch_size": 32,
})
```

### Load Testing

```bash
# Using hey for load testing
hey -n 1000 -c 50 -m POST \
    -H "Content-Type: application/json" \
    -d '{"model_id": "test", "batch_size": 32}' \
    http://localhost:8080/select
```

Expected performance on a modern server (8 cores, 32GB RAM, SSD):

| Endpoint | p50 Latency | p99 Latency | Throughput |
|----------|-------------|-------------|------------|
| `/health` | 0.1ms | 1ms | 50,000 rps |
| `/stats` | 1ms | 5ms | 10,000 rps |
| `/items/{id}` | 0.5ms | 3ms | 20,000 rps |
| `/select` (32 items) | 5ms | 25ms | 2,000 rps |
| `/reward` (single) | 500ms | 2s | 100 rps* |
| `/reward/batch` (64) | 3s | 10s | 20 rps* |

*Reward latency is dominated by external LLM API calls.
