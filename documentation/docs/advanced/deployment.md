# Production Deployment

lmadapt can be deployed in multiple configurations, from a simple Python library embedded in your training script to a multi-node Kubernetes cluster with monitoring.

## Single-Node (Python Library)

The simplest deployment embeds lmadapt directly in your training process:

```python
from lmadapt import ItemStore, SelectionPolicy

# Open embedded database (sled)
store = ItemStore.open("./lmadapt.db")

# Use directly in training loop
policy = SelectionPolicy(frontier_band=(0.3, 0.7))
items = store.select("my-model", "step-1000", batch_size=32, policy=policy)
```

**Pros:** Zero infrastructure, lowest latency, no network calls.
**Cons:** Single process only, no remote access, no monitoring dashboard.

!!! tip "When to Use"
    Use the embedded library mode for prototyping, single-GPU training, or when you want the simplest possible setup.

## Docker

### Dockerfile (Multi-Stage Build)

```dockerfile
# Stage 1: Build
FROM rust:1.75-slim as builder

WORKDIR /app
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates/ crates/

# Build release binary
RUN cargo build --release --bin lmadapt-server

# Stage 2: Runtime
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/lmadapt-server /usr/local/bin/

# Create data directory
RUN mkdir -p /data

EXPOSE 8080

ENV LMADAPT_DB_PATH=/data/lmadapt.db
ENV LMADAPT_HTTP_ADDR=0.0.0.0:8080
ENV RUST_LOG=info

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["lmadapt-server"]
CMD ["--db-path", "/data/lmadapt.db", "--http-addr", "0.0.0.0:8080"]
```

### Building and Running

```bash
# Build the image
docker build -t lmadapt-server:latest .

# Run with persistent storage
docker run -d \
    --name lmadapt \
    -p 8080:8080 \
    -v lmadapt-data:/data \
    -e OPENAI_API_KEY=sk-... \
    lmadapt-server:latest

# Check logs
docker logs -f lmadapt

# Check health
curl http://localhost:8080/health
```

### Docker Compose

Basic setup with persistent volumes:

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
      - RUST_LOG=info
    command: >
      --db-path /data/lmadapt.db
      --http-addr 0.0.0.0:8080
      --config /etc/lmadapt/config.json
      --cors
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 10s
    restart: unless-stopped
    deploy:
      resources:
        limits:
          memory: 2G
        reservations:
          memory: 512M

volumes:
  lmadapt-data:
    driver: local
```

## Docker Compose with Monitoring Stack

Full production setup with Prometheus and Grafana:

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
      - RUST_LOG=info
    command: >
      --db-path /data/lmadapt.db
      --http-addr 0.0.0.0:8080
      --config /etc/lmadapt/config.json
      --cors
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 15s
      timeout: 5s
      retries: 3
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:v2.48.0
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.retention.time=30d'
    restart: unless-stopped

  grafana:
    image: grafana/grafana:10.2.0
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana
      - ./monitoring/dashboards:/etc/grafana/provisioning/dashboards:ro
      - ./monitoring/datasources:/etc/grafana/provisioning/datasources:ro
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_PASSWORD:-admin}
    restart: unless-stopped

volumes:
  lmadapt-data:
  prometheus-data:
  grafana-data:
```

**Prometheus configuration** (`monitoring/prometheus.yml`):

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'lmadapt'
    metrics_path: '/stats'
    static_configs:
      - targets: ['lmadapt:8080']
```

## Kubernetes

### Deployment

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
    spec:
      containers:
        - name: lmadapt
          image: lmadapt-server:latest
          ports:
            - containerPort: 8080
              name: http
          args:
            - "--db-path"
            - "/data/lmadapt.db"
            - "--http-addr"
            - "0.0.0.0:8080"
            - "--config"
            - "/etc/lmadapt/config.json"
            - "--cors"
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
            - name: RUST_LOG
              value: "info"
          volumeMounts:
            - name: data
              mountPath: /data
            - name: config
              mountPath: /etc/lmadapt
          resources:
            requests:
              memory: "512Mi"
              cpu: "250m"
            limits:
              memory: "2Gi"
              cpu: "2000m"
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 10
            periodSeconds: 30
          readinessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 5
            periodSeconds: 10
      volumes:
        - name: data
          persistentVolumeClaim:
            claimName: lmadapt-data
        - name: config
          configMap:
            name: lmadapt-config
```

### Service

```yaml
apiVersion: v1
kind: Service
metadata:
  name: lmadapt
  labels:
    app: lmadapt
spec:
  type: ClusterIP
  ports:
    - port: 8080
      targetPort: 8080
      protocol: TCP
      name: http
  selector:
    app: lmadapt
```

### PersistentVolumeClaim

```yaml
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
  storageClassName: fast-ssd  # Use SSD for sled performance
```

### ConfigMap

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: lmadapt-config
data:
  config.json: |
    {
      "http": {
        "address": "0.0.0.0:8080",
        "cors": true,
        "timeout_secs": 30
      },
      "database": {
        "path": "/data/lmadapt.db"
      },
      "selection": {
        "frontier_low": 0.3,
        "frontier_high": 0.7,
        "mixture_frontier": 0.6,
        "mixture_easy": 0.2,
        "mixture_explore": 0.2
      },
      "judge": {
        "default": "openai",
        "openai": {
          "model": "gpt-4o-mini"
        }
      }
    }
```

### Secret

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: lmadapt-secrets
type: Opaque
data:
  openai-api-key: <base64-encoded-key>
  anthropic-api-key: <base64-encoded-key>
```

!!! warning "Secret Management"
    Never commit secrets to version control. Use `kubectl create secret` or a secrets manager (Vault, AWS Secrets Manager, etc.).

### HorizontalPodAutoscaler

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: lmadapt-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: lmadapt-server
  minReplicas: 1
  maxReplicas: 5
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
```

!!! note "Scaling Limitations"
    HPA with multiple replicas requires shared or replicated storage. sled is a single-writer database -- see the High Availability section for details.

## Reverse Proxy

### Nginx Configuration

```nginx
upstream lmadapt {
    server 127.0.0.1:8080;
    keepalive 32;
}

server {
    listen 443 ssl;
    server_name lmadapt.example.com;

    # TLS
    ssl_certificate /etc/letsencrypt/live/lmadapt.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/lmadapt.example.com/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;

    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=100r/s;
    limit_req zone=api burst=200 nodelay;

    # API key validation (optional)
    set $api_key_valid 0;
    if ($http_authorization = "Bearer ${LMADAPT_API_KEY}") {
        set $api_key_valid 1;
    }

    location / {
        if ($api_key_valid = 0) {
            return 401 '{"error": "Unauthorized"}';
        }

        proxy_pass http://lmadapt;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Timeouts
        proxy_connect_timeout 5s;
        proxy_send_timeout 30s;
        proxy_read_timeout 30s;

        # Buffer settings
        proxy_buffering on;
        proxy_buffer_size 4k;
        proxy_buffers 8 4k;
    }

    # Health check (no auth required)
    location /health {
        proxy_pass http://lmadapt;
        limit_req off;
    }

    # Request size limit
    client_max_body_size 10m;
}

# Redirect HTTP to HTTPS
server {
    listen 80;
    server_name lmadapt.example.com;
    return 301 https://$server_name$request_uri;
}
```

## High Availability

### Multiple Replicas

sled is a single-writer embedded database, which presents challenges for multi-replica deployments:

| Approach | Pros | Cons |
|----------|------|------|
| Single replica + fast restart | Simple, consistent | Single point of failure |
| Read replicas (snapshot) | Read scaling | Stale reads, complex sync |
| External DB (future) | True HA | Not yet supported |

**Recommended approach for most deployments:** Single replica with persistent storage and fast restart (< 5s recovery with Kubernetes).

### Shared Storage Considerations

If using multiple replicas with shared storage (NFS, EFS):

!!! danger "Do Not Share sled DB"
    sled does not support concurrent access from multiple processes. Sharing the DB file between replicas will cause data corruption. Use a single writer with read-only snapshots for scaling reads.

## Security

### Authentication

lmadapt does not include built-in authentication. Secure your deployment using:

1. **Reverse proxy authentication** (recommended): Use Nginx, Traefik, or cloud load balancers with API key or OAuth2
2. **Network isolation**: Deploy on internal network, restrict access via security groups
3. **Environment variables**: Store API keys as environment variables, never in config files

### API Key via Environment

```bash
# Set in deployment
export LMADAPT_API_KEY="your-secret-key"

# Validate in reverse proxy (see Nginx config above)
```

### Network Isolation

```yaml
# Kubernetes NetworkPolicy
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: lmadapt-network-policy
spec:
  podSelector:
    matchLabels:
      app: lmadapt
  policyTypes:
    - Ingress
  ingress:
    - from:
        - podSelector:
            matchLabels:
              role: training-worker
      ports:
        - port: 8080
```

### Security Checklist

- [ ] Deploy behind reverse proxy with TLS
- [ ] Enable API key authentication
- [ ] Restrict network access to training infrastructure
- [ ] Store LLM API keys in secrets manager
- [ ] Set resource limits to prevent DoS
- [ ] Enable rate limiting
- [ ] Disable CORS in production (or restrict origins)
- [ ] Regular security updates for base images

## Backup

### sled Database Backup

The sled database is stored as a directory on disk. Back it up with standard file copy:

```bash
# Stop the server or flush first
curl -X POST http://localhost:8080/flush

# Copy the database directory
cp -r /data/lmadapt.db /backup/lmadapt-$(date +%Y%m%d).db

# Or use tar for compression
tar -czf /backup/lmadapt-$(date +%Y%m%d).tar.gz /data/lmadapt.db
```

!!! warning "Consistency"
    For a consistent backup, either stop the server or ensure a flush before copying. Copying during active writes may result in an inconsistent snapshot.

### Export/Import for Migration

```bash
# Export all items to JSON
lmadapt-cli export --format json --output items.json

# Import into a new database
lmadapt-cli import --format json --input items.json --db-path /new/lmadapt.db
```

### Automated Backup Script

```bash
#!/bin/bash
# backup.sh - Run daily via cron

BACKUP_DIR="/backup/lmadapt"
RETENTION_DAYS=30
DB_PATH="/data/lmadapt.db"
SERVER_URL="http://localhost:8080"

# Flush pending writes
curl -s -X POST "${SERVER_URL}/flush" || true

# Create timestamped backup
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
tar -czf "${BACKUP_DIR}/lmadapt-${TIMESTAMP}.tar.gz" "${DB_PATH}"

# Remove old backups
find "${BACKUP_DIR}" -name "lmadapt-*.tar.gz" -mtime +${RETENTION_DAYS} -delete

echo "Backup completed: lmadapt-${TIMESTAMP}.tar.gz"
```

## Monitoring

### Structured Logging

lmadapt uses `tracing` for structured logging. Control verbosity with `--log-level`:

```bash
# Production
lmadapt-server --log-level info

# Debugging
lmadapt-server --log-level debug

# Full trace (performance impact)
lmadapt-server --log-level trace
```

Log output (JSON format for log aggregators):

```json
{"timestamp":"2025-01-15T10:30:00Z","level":"INFO","target":"lmadapt_server","message":"POST /select","latency_ms":12,"items_selected":32}
```

### Health Endpoint

```bash
# Simple health check
curl http://localhost:8080/health
# Returns: {"status": "ok"}
```

### Stats Endpoint

```bash
# Database statistics for dashboards
curl http://localhost:8080/stats

# Response:
{
  "items_count": 15000,
  "attempts_count": 250000,
  "competence_count": 48,
  "exposure_count": 180000,
  "calibration_count": 12500,
  "size_on_disk": 524288000
}
```

### Key Metrics to Monitor

| Metric | Source | Warning Threshold |
|--------|--------|-------------------|
| Request latency (p99) | Access logs | > 1s for select, > 500ms for judge |
| Error rate | HTTP status codes | > 1% |
| Database size | `/stats` | > 80% disk capacity |
| Items count | `/stats` | Unexpected drops |
| Memory usage | System metrics | > 80% of limit |
| Judge API errors | Application logs | > 5% failure rate |

## Alerting

### When to Alert

| Condition | Severity | Action |
|-----------|----------|--------|
| Health check failing | Critical | Restart pod, check storage |
| Error rate > 5% for 5min | High | Check logs, judge API status |
| Response time p99 > 2s | Medium | Check DB size, increase resources |
| Disk usage > 80% | Medium | Compact DB, increase PVC |
| Disk usage > 95% | Critical | Immediate intervention needed |
| Judge API consistently failing | High | Check API keys, rate limits |
| No requests for > 1 hour | Low | Verify training pipeline running |

### Example AlertManager Rules (Prometheus)

```yaml
groups:
  - name: lmadapt
    rules:
      - alert: LmadaptDown
        expr: up{job="lmadapt"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "lmadapt server is down"

      - alert: LmadaptHighLatency
        expr: histogram_quantile(0.99, http_request_duration_seconds_bucket{job="lmadapt"}) > 2
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "lmadapt p99 latency > 2s"

      - alert: LmadaptDiskUsage
        expr: lmadapt_disk_usage_bytes / lmadapt_disk_capacity_bytes > 0.8
        for: 10m
        labels:
          severity: warning
        annotations:
          summary: "lmadapt disk usage > 80%"
```
