# Performance & Scaling

lmadapt is designed for high-throughput training workloads where selection and judging must not become bottlenecks. This page covers performance targets, tuning parameters, and scaling strategies.

## Performance Targets

| Operation | Target Latency | Conditions |
|-----------|---------------|------------|
| Select 10K items | < 1s | 100K item bank, warm cache |
| Select 1K items | < 100ms | 100K item bank, warm cache |
| Select 32 items (typical batch) | < 10ms | 100K item bank, warm cache |
| Judge (deterministic verifier) | < 10ms | Regex/exact match |
| Judge (LLM, single item) | < 500ms | API call to OpenAI/Anthropic |
| Judge (LLM, batch of 32) | < 2s | Parallel API calls |
| Competence update | < 5ms | Single skill update |
| Item insert | < 1ms | Single item with indexing |
| Export 100K items | < 5s | JSON serialization |
| Database open (cold start) | < 2s | 1M items, SSD storage |

!!! info "Measurement Conditions"
    Targets are measured on a 4-core machine with SSD storage. Network latency for LLM judges is not included in the judge targets -- those represent API processing time only.

## Scaling Item Count

### sled Capacity

sled handles millions of items efficiently with its LSM-tree based architecture:

| Item Count | DB Size (approx) | Cold Start | Select 32 |
|-----------|------------------|------------|-----------|
| 1,000 | ~5 MB | < 100ms | < 1ms |
| 10,000 | ~50 MB | < 200ms | < 5ms |
| 100,000 | ~500 MB | < 1s | < 10ms |
| 1,000,000 | ~5 GB | < 2s | < 50ms |
| 10,000,000 | ~50 GB | < 10s | < 200ms |

### Memory vs. Disk Trade-offs

sled uses a page cache to keep frequently accessed data in memory:

```bash
# Default cache: 1 GB
export SLED_CACHE_CAPACITY=1073741824

# For large item banks (10M+ items), increase cache
export SLED_CACHE_CAPACITY=4294967296  # 4 GB

# For memory-constrained environments, reduce cache
export SLED_CACHE_CAPACITY=268435456   # 256 MB
```

| Cache Size | Working Set in Memory | Access Pattern |
|-----------|----------------------|----------------|
| 256 MB | ~50K items | Budget/constrained environments |
| 1 GB (default) | ~200K items | Typical training workloads |
| 4 GB | ~800K items | Large item banks |
| 8 GB+ | ~2M+ items | Maximum performance |

!!! tip "Cache Sizing Rule"
    Set the cache to hold your active working set -- items that are likely to be selected. If you have 1M items but only 100K are active, a 1 GB cache is sufficient.

### Cache Hit Rate

Monitor cache effectiveness:

```bash
# Enable trace logging to see cache stats
lmadapt-server --log-level trace

# Look for entries like:
# cache_hit_rate=0.95, cache_size=1073741824, items_accessed=50000
```

Target a cache hit rate > 90%. If it drops below this, increase `SLED_CACHE_CAPACITY`.

## Selection Performance

### O(n) Scoring

Selection iterates over all active items to compute IRT scores. This is O(n) in the number of items:

```
Time = n_items * (IRT_score_time + constraint_check_time)
     ~ n_items * 2us
```

For 100K items: ~200ms. For 1M items: ~2s.

### Optimizing Selection

**Batch size impact:**

| Batch Size | Overhead | Notes |
|-----------|----------|-------|
| 8-32 | Minimal | Most constraint checking is fast |
| 64-128 | Low | Family limits may require more candidates |
| 256-512 | Moderate | Shuffling larger candidate pools |
| 1000+ | Higher | Consider multiple smaller batches |

**Seed for determinism:**

```python
# Setting a seed makes selection reproducible
policy = SelectionPolicy(seed=42)
result1 = store.select("model", "step-100", batch_size=32, policy=policy)

# Same seed = same result (given same DB state)
result2 = store.select("model", "step-100", batch_size=32, policy=policy)
assert result1 == result2
```

!!! note "Performance Impact of Seeds"
    Using a fixed seed has no performance impact. The RNG initialization is constant-time regardless of whether using a fixed seed or entropy.

### Reducing Selection Time for Large Banks

1. **Deactivate unused items:** Set `active=false` on items that should not be selected
2. **Use skill filters:** If the model only needs items from specific skills, filter at query time
3. **Limit exposure:** Items that have hit their exposure cap are skipped quickly
4. **Pre-warm the cache:** Access items once after startup to populate the cache

```python
# Deactivate items not needed for current training phase
store.batch_update(
    skill="deprecated_topic",
    update=ItemUpdate(active=False),
)
```

## Judge Throughput

### LLM API Rate Limits

| Provider | Default Rate Limit | Tokens/min | Effective Items/min |
|----------|-------------------|------------|---------------------|
| OpenAI (gpt-4o-mini) | 500 RPM | 200K TPM | ~400 items |
| OpenAI (gpt-4o) | 500 RPM | 30K TPM | ~200 items |
| Anthropic (claude-3-5-haiku) | 1000 RPM | 100K TPM | ~500 items |
| vLLM (self-hosted) | Unlimited | GPU-bound | ~1000+ items |

### Parallel Requests

The server handles judge requests concurrently via tokio:

```rust
// Ensemble judges call backends in parallel internally
let ensemble = EnsembleJudge::new(vec![
    Arc::new(openai_judge),
    Arc::new(anthropic_judge),
]);

// Batch scoring can also be parallelized
let results = judge.score_batch(&pairs).await?;
```

### Caching Judge Responses

For deterministic items (exact same prompt + completion), cache results:

```python
import hashlib
from functools import lru_cache

@lru_cache(maxsize=10000)
def cached_judge(prompt_hash: str, completion_hash: str):
    """Cache judge results for identical inputs."""
    return judge.score(prompt, completion)

# Hash inputs for cache key
def judge_with_cache(prompt: str, completion: str):
    p_hash = hashlib.sha256(prompt.encode()).hexdigest()
    c_hash = hashlib.sha256(completion.encode()).hexdigest()
    return cached_judge(p_hash, c_hash)
```

!!! warning "Cache Invalidation"
    Only cache results for deterministic judges (verifiers). LLM judges may return different scores for the same input, making caching inappropriate unless you want stable scoring.

## Database Tuning

### Key Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SLED_CACHE_CAPACITY` | 1 GB | Page cache size in bytes |
| `SLED_FLUSH_EVERY_MS` | 500 | Flush interval (lower = more durable, slower) |
| `SLED_SNAPSHOT_AFTER_OPS` | 1M | Snapshot after N operations |

### Flush Frequency

```bash
# High durability (production)
export SLED_FLUSH_EVERY_MS=100

# Balanced (default)
export SLED_FLUSH_EVERY_MS=500

# High throughput (acceptable data loss on crash)
export SLED_FLUSH_EVERY_MS=5000
```

!!! info "Durability vs. Performance"
    Lower flush intervals mean less potential data loss on crash but higher I/O overhead. For training workloads where data can be regenerated, higher intervals (1000-5000ms) are often acceptable.

### Compaction

sled automatically compacts its storage, but you can trigger manual compaction for reclaiming space after large deletes:

```bash
# Via CLI
lmadapt-cli db compact

# The server also exposes this
curl -X POST http://localhost:8080/db/compact
```

### Storage Backend Recommendations

| Storage Type | Performance | Recommendation |
|-------------|-------------|----------------|
| NVMe SSD | Excellent | Best for production |
| SATA SSD | Good | Acceptable for most workloads |
| HDD | Poor | Not recommended (10x slower cold start) |
| Network (NFS/EFS) | Variable | Only for backup, not active use |
| tmpfs (RAM) | Fastest | Testing only (data lost on restart) |

## Memory Optimization

### rkyv Zero-Copy Deserialization

lmadapt uses rkyv for zero-copy deserialization of items. This means:

- Items stored in sled are directly accessible without copying into new allocations
- The archived format is memory-mapped and can be read in-place
- No allocation overhead per item during selection scanning

```rust
// Zero-copy access: no allocation, reads directly from page cache
let archived = rkyv::access::<ArchivedItem, rancor::Error>(&bytes)?;
let difficulty: f32 = archived.difficulty.into();
let skills_count = archived.skills.len();
```

**Impact on memory:**

| Approach | Memory per 100K Items | Selection Scan |
|----------|----------------------|----------------|
| Full deserialization (serde) | ~2 GB | ~500ms |
| Zero-copy (rkyv) | ~0 extra | ~100ms |

### Batch Size Limits

Large batch sizes consume more memory during selection due to candidate scoring:

```
Memory during selection ~ batch_size * 3 * sizeof(ScoredItem)
                       ~ batch_size * 3 * 200 bytes
```

For a batch of 1000: ~600 KB (negligible). For 100K: ~60 MB (still manageable).

### Memory Budget Guidelines

| Component | Typical Usage | Tunable |
|-----------|--------------|---------|
| sled page cache | 1 GB (configurable) | `SLED_CACHE_CAPACITY` |
| Tokio runtime | 50-100 MB | Number of worker threads |
| HTTP buffers | 10-50 MB | Concurrent connections |
| Selection working set | 1-100 MB | Batch size |
| Judge response buffers | 5-50 MB | Concurrent judge calls |
| **Total** | **1.5-2 GB** | |

## Profiling

### Enabling Trace Logging

```bash
# Full trace output (very verbose)
lmadapt-server --log-level trace

# Timing information for each endpoint
# Output includes:
# [TRACE] POST /select completed in 12ms (scored=100000, selected=32)
# [TRACE] IRT scoring: 8ms for 100000 items
# [TRACE] Constraint checking: 3ms for 96 candidates
# [TRACE] Family rotation: 1ms
```

### Timing Endpoints

The `/stats` endpoint provides timing information:

```bash
curl http://localhost:8080/stats | python -m json.tool
```

### Flame Graphs

For deep performance analysis, use `cargo-flamegraph`:

```bash
# Install
cargo install flamegraph

# Run with profiling
cargo flamegraph --bin lmadapt-server -- --db-path ./test.db

# Or attach to running process
sudo perf record -g -p $(pgrep lmadapt-server) -- sleep 30
perf script | stackcollapse-perf.pl | flamegraph.pl > flamegraph.svg
```

### tokio-console for Async Debugging

```bash
# Build with tokio-console support
RUSTFLAGS="--cfg tokio_unstable" cargo build --features console

# Run with console subscriber
TOKIO_CONSOLE=1 lmadapt-server --db-path ./test.db

# Connect tokio-console
tokio-console
```

## Benchmarking Setup

### Selection Benchmark

```rust
// benches/selection.rs
use criterion::{criterion_group, criterion_main, Criterion, BenchmarkId};
use lmadapt_store::LmadaptDb;
use lmadapt_select::SelectionPolicy;
use lmadapt_types::{CompetenceState, Item};

fn bench_selection(c: &mut Criterion) {
    let db = LmadaptDb::open_temp().unwrap();

    // Insert test items
    for i in 0..100_000 {
        let mut item = Item::new(
            format!("item_{:06}", i),
            format!("Question {}", i),
            vec!["math".to_string()],
        );
        item.difficulty = (i as f32 / 100_000.0) * 4.0 - 2.0;
        db.insert_item(&item).unwrap();
    }

    let policy = SelectionPolicy::default_policy().with_seed(42);
    let competence = CompetenceState::new("model".into(), "step-1000".into());

    let mut group = c.benchmark_group("selection");
    for batch_size in [32, 64, 128, 256, 512, 1024] {
        group.bench_with_input(
            BenchmarkId::from_parameter(batch_size),
            &batch_size,
            |b, &size| {
                b.iter(|| policy.select(&db, &competence, size).unwrap());
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_selection);
criterion_main!(benches);
```

### Running Benchmarks

```bash
# Run all benchmarks
cargo bench

# Run specific benchmark
cargo bench -- selection

# With HTML report
cargo bench -- --output-format=bencher
```

### Judge Benchmark

```bash
# Benchmark deterministic judges
cargo bench -- judge_verifier

# Benchmark with mock LLM (no network)
cargo bench -- judge_mock

# End-to-end with real LLM (slow, costly)
OPENAI_API_KEY=sk-... cargo bench -- judge_llm
```

### Full Pipeline Benchmark

```bash
# Simulate a training run with selection + judging
cargo bench -- pipeline

# Or use the demo script
time python demo.py --items 10000 --steps 100 --batch-size 32
```

## Horizontal Scaling Considerations

### Multiple Server Instances

Running multiple lmadapt-server instances requires careful coordination:

| Approach | Read Scaling | Write Scaling | Consistency |
|----------|-------------|---------------|-------------|
| Single instance | 1x | 1x | Strong |
| Read replicas (periodic snapshot) | Nx | 1x | Eventual |
| Sharded by skill | Nx | Nx | Per-shard strong |
| External DB (future) | Nx | Nx | Configurable |

### Shared Database Limitations

!!! danger "sled is Single-Writer"
    sled does not support multiple concurrent writers. If you need write scaling, use one of these approaches:

    1. **Single writer with read replicas:** One instance handles all writes, periodic snapshots serve reads
    2. **Skill-based sharding:** Partition items by skill across instances
    3. **Queue-based writes:** All instances send writes to a queue, single consumer writes to DB

### Read Replica Pattern

```
                    +------------------+
Training Worker --> | lmadapt (primary) | <-- writes
                    +------------------+
                           |
                     snapshot every 60s
                           |
                    +------------------+
Training Worker --> | lmadapt (replica) | <-- reads only
                    +------------------+
```

### When to Scale Horizontally

| Metric | Single Instance OK | Consider Scaling |
|--------|-------------------|-----------------|
| Concurrent training jobs | 1-4 | 5+ |
| Requests/sec | < 1000 | > 1000 |
| Item bank size | < 5M | > 5M |
| Judge throughput needed | < 500/min | > 500/min |

For most training workloads (1-4 concurrent jobs with < 1M items), a single well-tuned instance is sufficient.
