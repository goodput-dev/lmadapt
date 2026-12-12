# OpenRLHF Integration

Integrate LMAdapt with [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) for distributed
RLHF training. LMAdapt acts as both a reward server and an adaptive prompt selection
service, enabling curriculum-driven reinforcement learning at scale.

## Architecture

```
+-------------------+       +-------------------+       +-------------------+
|                   |       |                   |       |                   |
|  OpenRLHF Master  |<----->|   LMAdapt Server  |<----->|    Item Store     |
|  (Ray Driver)     |       |   (Flask/FastAPI) |       |    (SQLite/PG)    |
|                   |       |                   |       |                   |
+--------+----------+       +--------+----------+       +-------------------+
         |                           |
         |                           |
    +----+----+                 +----+----+
    |         |                 |         |
+---+---+ +---+---+       +----+---+ +---+----+
| Actor | | Actor |       | Judge  | | Judge  |
| Worker| | Worker|       | Backend| | Backend|
+-------+ +-------+       +--------+ +--------+
```

The LMAdapt server provides two key endpoints:

- **`/select`** - Returns adaptively selected prompts for training
- **`/reward`** - Scores completions and returns reward signals

---

## Setup

### 1. Start the LMAdapt Server

```bash
# Start with default configuration
lmadapt serve \
    --store items.db \
    --host 0.0.0.0 \
    --port 8000 \
    --judge-config judge.yaml

# Or with inline judge configuration
lmadapt serve \
    --store items.db \
    --port 8000 \
    --judge '{"type": "llm", "model": "gpt-4o-mini", "rubric": "correctness"}'
```

### 2. Import Items

```python
from lmadapt.store import ItemStore

store = ItemStore.open("items.db")

# Import from JSONL
store.import_jsonl("prompts.jsonl")

# Or add items programmatically
store.add_item(
    prompt="Explain the concept of recursion with an example.",
    metadata={"skill": "programming", "difficulty": 0.6}
)
```

### 3. Configure OpenRLHF

Point OpenRLHF to the LMAdapt server for reward computation and prompt selection:

```bash
python -m openrlhf.cli.train_ppo \
    --pretrain my-model \
    --reward_model_url http://lmadapt-server:8000/reward \
    --prompt_data_url http://lmadapt-server:8000/select \
    --micro_train_batch_size 4 \
    --train_batch_size 128 \
    --max_epochs 1 \
    --prompt_max_len 1024 \
    --generate_max_len 512
```

---

## Reward Endpoint

### Request Format

```
POST /reward
Content-Type: application/json
```

```json
{
    "queries": [
        "Explain recursion with an example.",
        "What is the time complexity of merge sort?"
    ],
    "prompts": [
        "Recursion is a programming concept where a function calls itself...",
        "Merge sort has a time complexity of O(n) because..."
    ]
}
```

!!! note "Terminology"
    In the OpenRLHF convention, `queries` are the input prompts and `prompts` are
    the model-generated completions (responses). LMAdapt follows this convention
    for compatibility.

### Response Format

```json
{
    "rewards": [0.85, 0.32],
    "kl_rewards": [0.12, 0.08],
    "filter_score": [1.0, 0.0]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `rewards` | `List[float]` | Primary reward scores (0.0 to 1.0) |
| `kl_rewards` | `List[float]` | KL penalty component for regularization |
| `filter_score` | `List[float]` | Binary filter (1.0 = keep, 0.0 = discard) |

### Using the Reward Endpoint from Python

```python
from lmadapt.integrations.openrlhf import OpenRLHFAdapter
from lmadapt.judge import JudgeRegistry

judge = JudgeRegistry.from_config({
    "type": "llm",
    "model": "gpt-4o-mini",
    "rubric": "correctness"
})

queries = ["Explain recursion.", "What is Big-O notation?"]
prompts = ["Recursion is when...", "Big-O describes..."]

rewards = OpenRLHFAdapter.compute_rewards(judge, queries, prompts)
# Returns: [0.85, 0.72]
```

---

## Selection Endpoint

### Request Format

```
POST /select
Content-Type: application/json
```

```json
{
    "model_id": "my-model-v2",
    "checkpoint_id": "step-5000",
    "batch_size": 32
}
```

### Response Format

```json
{
    "item_ids": ["item_001", "item_042", "item_187", "..."],
    "prompts": ["Explain...", "Write a...", "Solve..."],
    "metadata": {
        "competence": 0.65,
        "mixture": {"frontier": 0.7, "easy": 0.15, "exploratory": 0.15}
    }
}
```

### Using the Selection Endpoint

```python
from lmadapt.store import ItemStore
from lmadapt.integrations.openrlhf import OpenRLHFAdapter

store = ItemStore.open("items.db")
competence = store.get_competence()

# Export prompts for OpenRLHF consumption
prompts = OpenRLHFAdapter.export_prompts(store, selected_ids)
```

---

## Full Training Loop Example

```python
"""Complete OpenRLHF + LMAdapt adaptive training example."""
import requests
from lmadapt.store import ItemStore
from lmadapt.selection import SelectionPolicy
from lmadapt.judge import JudgeRegistry
from lmadapt.integrations.openrlhf import OpenRLHFAdapter

LMADAPT_URL = "http://localhost:8000"

# Initialize
store = ItemStore.open("items.db")
judge = JudgeRegistry.from_config({
    "type": "llm",
    "model": "gpt-4o-mini",
    "rubric": "correctness"
})
policy = SelectionPolicy().with_mixture(
    frontier=0.7, easy=0.15, exploratory=0.15
)

def select_batch(model_id, checkpoint_id, batch_size=32):
    """Request adaptively selected prompts from the server."""
    response = requests.post(f"{LMADAPT_URL}/select", json={
        "model_id": model_id,
        "checkpoint_id": checkpoint_id,
        "batch_size": batch_size
    })
    return response.json()

def compute_rewards(queries, completions):
    """Score completions using the reward endpoint."""
    response = requests.post(f"{LMADAPT_URL}/reward", json={
        "queries": queries,
        "prompts": completions
    })
    return response.json()["rewards"]

# Training loop (called by OpenRLHF actor workers)
for step in range(num_steps):
    # 1. Get adaptive prompts
    batch = select_batch("my-model", f"step-{step}", batch_size=32)

    # 2. Model generates completions (handled by OpenRLHF)
    completions = model.generate(batch["prompts"])

    # 3. Score completions
    rewards = compute_rewards(batch["prompts"], completions)

    # 4. PPO update (handled by OpenRLHF)
    # ...

    # 5. Record attempts for competence tracking
    for item_id, reward in zip(batch["item_ids"], rewards):
        store.insert_attempt(item_id, reward)
```

---

## Advanced Configuration

### Multiple Judges

Use composite judges for multi-dimensional reward signals:

```yaml
# judge.yaml
type: composite
judges:
  - type: llm
    model: gpt-4o-mini
    rubric: correctness
    weight: 0.5
  - type: llm
    model: gpt-4o-mini
    rubric: clarity
    weight: 0.3
  - type: llm
    model: gpt-4o-mini
    rubric: completeness
    weight: 0.2
```

### Custom Rubrics

Define domain-specific evaluation rubrics:

```yaml
# judge.yaml
type: llm
model: gpt-4o-mini
rubric: |
  Evaluate the response on a scale of 0.0 to 1.0 based on:
  1. Mathematical correctness (0.4 weight)
  2. Step-by-step reasoning shown (0.3 weight)
  3. Final answer clearly stated (0.2 weight)
  4. Edge cases considered (0.1 weight)

  Return only a single float score.
```

### Per-Request Backend Override

Override the judge backend on a per-request basis:

```json
{
    "queries": ["..."],
    "prompts": ["..."],
    "judge_config": {
        "type": "llm",
        "model": "claude-3-haiku-20240307",
        "rubric": "correctness"
    }
}
```

---

## Docker Compose Deployment

Deploy the full stack with Docker Compose:

```yaml
# docker-compose.yml
version: "3.8"

services:
  lmadapt:
    image: lmadapt/server:latest
    ports:
      - "8000:8000"
    volumes:
      - ./data:/data
      - ./judge.yaml:/config/judge.yaml
    environment:
      - LMADAPT_STORE=/data/items.db
      - LMADAPT_JUDGE_CONFIG=/config/judge.yaml
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    command: serve --host 0.0.0.0 --port 8000
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 3

  openrlhf-master:
    image: openrlhf/openrlhf:latest
    depends_on:
      lmadapt:
        condition: service_healthy
    environment:
      - REWARD_MODEL_URL=http://lmadapt:8000/reward
      - PROMPT_DATA_URL=http://lmadapt:8000/select
    volumes:
      - ./models:/models
      - ./output:/output
    command: >
      python -m openrlhf.cli.train_ppo
        --pretrain /models/base-model
        --reward_model_url http://lmadapt:8000/reward
        --prompt_data_url http://lmadapt:8000/select
        --save_path /output/trained-model
        --train_batch_size 128
        --micro_train_batch_size 4

  openrlhf-worker-1:
    image: openrlhf/openrlhf:latest
    depends_on:
      - openrlhf-master
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - RAY_ADDRESS=openrlhf-master:6379
    command: ray start --address=openrlhf-master:6379 --block

  openrlhf-worker-2:
    image: openrlhf/openrlhf:latest
    depends_on:
      - openrlhf-master
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - RAY_ADDRESS=openrlhf-master:6379
    command: ray start --address=openrlhf-master:6379 --block
```

Start the full stack:

```bash
docker compose up -d
docker compose logs -f openrlhf-master
```

---

## Kubernetes Deployment

### LMAdapt Server Deployment

```yaml
# k8s/lmadapt-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lmadapt-server
  labels:
    app: lmadapt
spec:
  replicas: 2
  selector:
    matchLabels:
      app: lmadapt
  template:
    metadata:
      labels:
        app: lmadapt
    spec:
      containers:
        - name: lmadapt
          image: lmadapt/server:latest
          ports:
            - containerPort: 8000
          env:
            - name: LMADAPT_STORE
              value: /data/items.db
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: lmadapt-secrets
                  key: openai-api-key
          volumeMounts:
            - name: data
              mountPath: /data
            - name: config
              mountPath: /config
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
          resources:
            requests:
              cpu: "500m"
              memory: "1Gi"
            limits:
              cpu: "2"
              memory: "4Gi"
      volumes:
        - name: data
          persistentVolumeClaim:
            claimName: lmadapt-data
        - name: config
          configMap:
            name: lmadapt-config
---
apiVersion: v1
kind: Service
metadata:
  name: lmadapt-service
spec:
  selector:
    app: lmadapt
  ports:
    - port: 8000
      targetPort: 8000
  type: ClusterIP
```

### ConfigMap for Judge Configuration

```yaml
# k8s/lmadapt-config.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: lmadapt-config
data:
  judge.yaml: |
    type: composite
    judges:
      - type: llm
        model: gpt-4o-mini
        rubric: correctness
        weight: 0.6
      - type: llm
        model: gpt-4o-mini
        rubric: clarity
        weight: 0.4
```

### PersistentVolumeClaim

```yaml
# k8s/lmadapt-pvc.yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: lmadapt-data
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
```

### Secrets

```yaml
# k8s/lmadapt-secrets.yaml
apiVersion: v1
kind: Secret
metadata:
  name: lmadapt-secrets
type: Opaque
stringData:
  openai-api-key: "sk-..."
```

Deploy to the cluster:

```bash
kubectl apply -f k8s/
kubectl get pods -l app=lmadapt
kubectl logs -f deployment/lmadapt-server
```

---

## Performance Tuning

### Batch Sizes

Optimal batch sizes depend on your judge backend latency:

| Judge Backend | Recommended Batch Size | Notes |
|---------------|----------------------|-------|
| GPT-4o-mini | 32-64 | Rate limits apply |
| Local LLM | 64-256 | Limited by GPU memory |
| Rule-based | 256-1024 | CPU-bound, very fast |
| Composite | 32-64 | Limited by slowest judge |

```python
# Server-side configuration
lmadapt serve \
    --store items.db \
    --max-batch-size 128 \
    --judge-concurrency 8  # Parallel judge calls
```

### Caching

Enable reward caching to avoid re-scoring identical prompt-completion pairs:

```bash
lmadapt serve \
    --store items.db \
    --reward-cache-size 10000 \
    --reward-cache-ttl 3600  # 1 hour TTL
```

!!! tip "Cache Hit Rate"
    In PPO training, the same prompt may be sampled multiple times across epochs.
    A reward cache with 10K entries typically achieves 15-30% hit rate, significantly
    reducing judge API costs.

### Horizontal Scaling

For high-throughput training, run multiple LMAdapt server replicas behind a load
balancer:

```yaml
# Increase replicas in Kubernetes
spec:
  replicas: 4
```

!!! warning "Shared State"
    When running multiple replicas, use PostgreSQL instead of SQLite for the item
    store to ensure consistent competence estimates across replicas.

    ```bash
    lmadapt serve --store postgresql://user:pass@db-host:5432/lmadapt
    ```

---

## Monitoring and Troubleshooting

### Health Check

```bash
curl http://localhost:8000/health
# {"status": "ok", "store_items": 5000, "competence": 0.65}
```

### Metrics

The server exposes Prometheus-compatible metrics:

```bash
curl http://localhost:8000/metrics
```

Key metrics to monitor:

| Metric | Description | Alert Threshold |
|--------|-------------|-----------------|
| `lmadapt_reward_latency_seconds` | Time to compute rewards | > 5s |
| `lmadapt_select_latency_seconds` | Time to select items | > 2s |
| `lmadapt_judge_errors_total` | Judge backend failures | > 0 (rate) |
| `lmadapt_competence_estimate` | Current model competence | Stagnant |
| `lmadapt_items_attempted_total` | Total attempts recorded | Not increasing |

### Common Issues

!!! failure "Problem: Reward endpoint returns 500 errors"

    **Causes:**

    1. Judge backend API key expired or rate-limited
    2. Network connectivity to judge API
    3. Malformed request payload

    **Solutions:**

    ```bash
    # Check server logs
    docker compose logs lmadapt

    # Test judge directly
    curl -X POST http://localhost:8000/reward \
      -H "Content-Type: application/json" \
      -d '{"queries": ["test prompt"], "prompts": ["test response"]}'

    # Verify API key
    curl https://api.openai.com/v1/models \
      -H "Authorization: Bearer $OPENAI_API_KEY"
    ```

!!! failure "Problem: Selection returns the same items repeatedly"

    **Causes:**

    1. Competence estimate is not being updated (no attempts recorded)
    2. Very small item store
    3. Mixture weights heavily favor one category

    **Solutions:**

    - Ensure `insert_attempt()` is called after each training step
    - Increase the item store size
    - Adjust mixture weights to increase exploration

    ```bash
    # Check competence and attempt count
    curl http://localhost:8000/health
    ```

!!! failure "Problem: OpenRLHF workers cannot connect to LMAdapt"

    **Solutions:**

    - Verify network connectivity between containers/pods
    - Check that the service name resolves correctly
    - Ensure the LMAdapt server is healthy before starting workers

    ```bash
    # From worker container
    curl http://lmadapt:8000/health

    # Check DNS resolution
    nslookup lmadapt-service
    ```

!!! failure "Problem: Training is slow due to reward computation"

    **Solutions:**

    - Enable reward caching (see Caching section above)
    - Use a faster judge backend (e.g., local LLM or rule-based)
    - Increase judge concurrency
    - Scale LMAdapt server horizontally
    - Use asynchronous reward computation where supported
