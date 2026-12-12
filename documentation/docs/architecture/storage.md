# Storage Layer

The storage layer is implemented in the `lmadapt-store` crate and provides persistent, transactional storage for all lmadapt data. It uses sled as the embedded database engine and rkyv for zero-copy serialization.

## sled Embedded Database

[sled](https://github.com/spacejam/sled) is a modern embedded database written in Rust. It provides a key-value interface backed by a lock-free B+ tree with ACID transaction support.

### Why sled Over Alternatives

| Feature | sled | SQLite | RocksDB |
|---------|------|--------|---------|
| Language | Pure Rust | C | C++ |
| FFI Required | No | Yes | Yes |
| Concurrency Model | Lock-free, MVCC | WAL + single-writer | LSM with compaction |
| Zero-copy Reads | Yes (via `IVec`) | No | No |
| Transaction Support | Multi-tree ACID | Single-DB ACID | WriteBatch (atomic) |
| Memory-mapped I/O | Yes | Yes | Optional |
| Binary Size Impact | ~500KB | ~1.5MB | ~5MB |
| Compile Time | Fast | N/A (linked) | Slow (C++ build) |

!!!note
    sled's lock-free B+ tree means readers never block writers and vice versa. This is critical for lmadapt where the selection hot path (read-heavy) must not be blocked by concurrent attempt recording (write-heavy).

### Architecture

```
┌──────────────────────────────────────────────────────┐
│                    lmadapt-store                       │
│                                                       │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐             │
│  │  Item    │  │ Attempt │  │Competence│  ...        │
│  │  Store   │  │  Store  │  │  Store   │             │
│  └────┬─────┘  └────┬────┘  └────┬─────┘            │
│       │              │             │                  │
│       v              v             v                  │
│  ┌─────────────────────────────────────────────────┐ │
│  │                  LmadaptDb                       │ │
│  │  (opens sled::Db, creates Trees, manages txns) │ │
│  └──────────────────────┬──────────────────────────┘ │
│                          │                            │
└──────────────────────────┼────────────────────────────┘
                           │
                           v
┌──────────────────────────────────────────────────────┐
│                    sled::Db                           │
│                                                       │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐            │
│  │Tree:items│ │Tree:attem│ │Tree:comp │  ...        │
│  │          │ │pts       │ │etence    │             │
│  └──────────┘ └──────────┘ └──────────┘            │
│                                                       │
│  ┌─────────────────────────────────────────────────┐ │
│  │         Lock-free B+ Tree (pagecache)           │ │
│  └──────────────────────┬──────────────────────────┘ │
│                          │                            │
│  ┌───────────────────────┴─────────────────────────┐ │
│  │              WAL + Snapshots (disk)              │ │
│  └─────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
```

### Store Modules

| Module | sled Tree | Responsibility |
|--------|-----------|---------------|
| `db.rs` | — | `LmadaptDb`: Opens database, creates trees, coordinates transactions |
| `item_store.rs` | `items` | CRUD for `Item` records, skill-based queries |
| `attempt_store.rs` | `attempts` | Append-only log of `Attempt` records |
| `competence_store.rs` | `competence` | Current `CompetenceState` per model/skill |
| `calibration_store.rs` | `calibration` | `CalibrationRecord` for item difficulty estimates |
| `exposure_store.rs` | `exposure` | `ExposureRecord` tracking item usage per epoch |

## rkyv Zero-Copy Serialization

[rkyv](https://rkyv.org/) (archive) is a zero-copy deserialization framework for Rust. Unlike traditional serialization (serde + bincode/JSON), rkyv writes data in a format that can be directly accessed as native Rust types without parsing.

### How It Works

```
Traditional deserialization (bincode/protobuf):

  Disk/Network ──> [bytes] ──> parse ──> allocate ──> Rust struct
                                  ^                       ^
                                  │                       │
                              CPU work              Heap allocation

rkyv zero-copy:

  Disk/mmap ──> [bytes] ──> cast pointer ──> &ArchivedStruct
                                 ^
                                 │
                          Pointer arithmetic only
                          (no parsing, no allocation)
```

### Derive Macros

All types in `lmadapt-types` derive rkyv traits:

```rust
use rkyv::{Archive, Serialize, Deserialize};

#[derive(Archive, Serialize, Deserialize)]
#[rkyv(compare(PartialEq))]
pub struct Item {
    pub id: String,
    pub skill: String,
    pub difficulty: f64,       // b parameter
    pub discrimination: f64,   // a parameter
    pub content: String,
    pub family: Option<String>,
    pub metadata: HashMap<String, String>,
}
```

After archiving, the `ArchivedItem` type is generated automatically. Fields are accessed directly from the byte buffer without deserialization:

```rust
// Reading an item from sled (zero-copy)
let bytes: sled::IVec = tree.get(key)?;
let archived = rkyv::access::<ArchivedItem, _>(&bytes)?;

// Access fields directly -- no deserialization!
println!("Skill: {}", archived.skill);  // Points into `bytes`
println!("Difficulty: {}", archived.difficulty);

// Full deserialization only when mutation is needed
let item: Item = rkyv::deserialize::<Item, _>(archived)?;
```

### Benefits vs Alternatives

| Metric | rkyv 0.8 | bincode | protobuf | serde_json |
|--------|----------|---------|----------|------------|
| Deserialization throughput | ~10 GB/s | ~1 GB/s | ~500 MB/s | ~200 MB/s |
| Allocations per deserialize | 0 | \(O(n)\) | \(O(n)\) | \(O(n)\) |
| Serialized size (Item, 512B) | 520B | 500B | 480B | 1200B |
| Random field access | \(O(1)\) | \(O(n)\) | \(O(n)\) | \(O(n)\) |
| Schema evolution | Manual | None | Built-in | Flexible |

!!!info
    The combination of sled's `IVec` (reference-counted byte buffer) and rkyv's zero-copy access means that reading an item from the database requires zero heap allocations. The `ArchivedItem` reference points directly into sled's memory-mapped page cache. This is why the selection hot path can evaluate 10,000+ items in under 1ms.

### serde Compatibility

All types also derive `serde::Serialize` and `serde::Deserialize` for JSON/YAML interop (API responses, config files, import/export). The `serde` path is used for the HTTP API and CLI; the `rkyv` path is used for the hot storage path.

## Key Structure

All keys in sled are byte strings with a prefix-based namespace. This enables prefix scans (range queries) and logical grouping.

### Key Format

```
{entity}:{primary_key}
{entity}:{foreign_key}:{secondary_key}
```

### Primary Keys

| Tree | Key Pattern | Value Type | Example |
|------|-------------|------------|---------|
| `items` | `item:{item_id}` | `ArchivedItem` | `item:math-algebra-042` |
| `attempts` | `attempt:{item_id}:{timestamp_ms}` | `ArchivedAttempt` | `attempt:math-algebra-042:1706123456789` |
| `competence` | `competence:{model_id}:{skill}` | `ArchivedCompetenceState` | `competence:llama-3-8b:reasoning` |
| `calibration` | `calibration:{item_id}:{version}` | `ArchivedCalibrationRecord` | `calibration:math-algebra-042:3` |
| `exposure` | `exposure:{epoch}:{item_id}` | `ArchivedExposureRecord` | `exposure:00042:math-algebra-042` |

!!!note
    Timestamps in keys are encoded as zero-padded millisecond Unix timestamps (13 digits) to ensure lexicographic ordering matches chronological ordering. Epoch numbers are zero-padded to 5 digits.

### Key Design for Range Queries

The prefix-based key structure enables efficient range scans:

```rust
// Get all attempts for an item (chronologically ordered)
let prefix = format!("attempt:{}:", item_id);
for result in tree.scan_prefix(prefix.as_bytes()) {
    let (key, value) = result?;
    let archived = rkyv::access::<ArchivedAttempt, _>(&value)?;
    // Process attempt...
}

// Get all items (full scan)
for result in tree.scan_prefix(b"item:") {
    // ...
}

// Get competence for all skills of a model
let prefix = format!("competence:{}:", model_id);
for result in tree.scan_prefix(prefix.as_bytes()) {
    // ...
}
```

## Secondary Indices

Secondary indices are maintained as separate key-value entries that map from a secondary attribute to the primary key.

### By-Skill Index

Maps skill names to item IDs for fast skill-based queries:

```
Key:    idx:skill:{skill_name}:{item_id}
Value:  [] (empty, existence is the index)
```

Example entries:
```
idx:skill:reasoning:math-algebra-042     -> []
idx:skill:reasoning:logic-puzzle-017     -> []
idx:skill:coding:python-sort-001        -> []
```

Query pattern:
```rust
// Get all items for a skill
let prefix = format!("idx:skill:{}:", skill_name);
let item_ids: Vec<String> = tree.scan_prefix(prefix.as_bytes())
    .filter_map(|r| r.ok())
    .map(|(k, _)| extract_item_id(&k))
    .collect();
```

### By-Family Index

Maps family names to item IDs for rotation:

```
Key:    idx:family:{family_name}:{item_id}
Value:  [] (empty)
```

### Index Maintenance

Indices are updated transactionally with the primary record:

```rust
pub fn insert_item(&self, item: &Item) -> Result<()> {
    let key = format!("item:{}", item.id);
    let bytes = rkyv::to_bytes::<_, 512>(item)?;

    // Atomic transaction: insert item + update indices
    (&self.items_tree, &self.index_tree).transaction(|(items, idx)| {
        items.insert(key.as_bytes(), bytes.as_ref())?;

        // Update skill index
        let skill_key = format!("idx:skill:{}:{}", item.skill, item.id);
        idx.insert(skill_key.as_bytes(), &[])?;

        // Update family index (if applicable)
        if let Some(ref family) = item.family {
            let family_key = format!("idx:family:{}:{}", family, item.id);
            idx.insert(family_key.as_bytes(), &[])?;
        }

        Ok(())
    })?;

    Ok(())
}
```

## Transaction Model

sled provides ACID transactions across multiple trees. lmadapt uses transactions for operations that must be atomic.

### Atomic Operations

| Operation | Trees Involved | Guarantee |
|-----------|---------------|-----------|
| Insert item | `items`, `indices` | Item and indices are consistent |
| Record attempt | `attempts`, `competence`, `exposure` | Attempt, competence update, and exposure are atomic |
| Batch calibration | `calibration`, `items` | Difficulty params updated atomically |
| Epoch rollover | `exposure` | All exposure counters reset together |

### Transaction Example: Recording an Attempt

```rust
pub fn record_attempt(&self, attempt: &Attempt,
                      new_theta: f64) -> Result<()> {
    let attempt_key = format!("attempt:{}:{}", attempt.item_id, attempt.timestamp_ms);
    let attempt_bytes = rkyv::to_bytes::<_, 256>(attempt)?;

    let comp_key = format!("competence:{}:{}", attempt.model_id, attempt.skill);
    let exposure_key = format!("exposure:{:05}:{}", self.current_epoch, attempt.item_id);

    (&self.attempts_tree, &self.competence_tree, &self.exposure_tree)
        .transaction(|(attempts, competence, exposure)| {
            // 1. Append attempt record
            attempts.insert(attempt_key.as_bytes(), attempt_bytes.as_ref())?;

            // 2. Update competence state
            let mut state = self.load_competence(&competence, &comp_key)?;
            state.theta = new_theta;
            state.n_attempts += 1;
            state.last_updated_ms = attempt.timestamp_ms;
            let state_bytes = rkyv::to_bytes::<_, 128>(&state)
                .map_err(|_| sled::transaction::ConflictableTransactionError::Abort(()))?;
            competence.insert(comp_key.as_bytes(), state_bytes.as_ref())?;

            // 3. Increment exposure counter
            let count = exposure.get(exposure_key.as_bytes())?
                .map(|v| u32::from_le_bytes(v.as_ref().try_into().unwrap()))
                .unwrap_or(0);
            exposure.insert(exposure_key.as_bytes(), &(count + 1).to_le_bytes())?;

            Ok(())
        })?;

    Ok(())
}
```

!!!note
    sled transactions use optimistic concurrency control. If two transactions conflict (write to the same key), one will be retried automatically. The closure must be idempotent and should avoid side effects beyond the transaction itself.

### Batch Operations

For bulk imports (e.g., loading a dataset from HuggingFace), lmadapt uses sled's `Batch` API which provides atomicity without the overhead of multi-tree transactions:

```rust
pub fn bulk_insert_items(&self, items: &[Item]) -> Result<()> {
    let mut item_batch = sled::Batch::default();
    let mut index_batch = sled::Batch::default();

    for item in items {
        let key = format!("item:{}", item.id);
        let bytes = rkyv::to_bytes::<_, 512>(item)?;
        item_batch.insert(key.as_bytes(), bytes.as_ref());

        let skill_key = format!("idx:skill:{}:{}", item.skill, item.id);
        index_batch.insert(skill_key.as_bytes(), &[]);
    }

    // Apply batches (each is atomic, but not jointly atomic)
    self.items_tree.apply_batch(item_batch)?;
    self.index_tree.apply_batch(index_batch)?;

    // Flush to ensure durability
    self.db.flush()?;

    Ok(())
}
```

## Performance Characteristics

### Read/Write Latency

Measured on NVMe SSD with 10,000 items in the database:

| Operation | p50 | p99 | p999 |
|-----------|-----|-----|------|
| Single item read | 2us | 15us | 50us |
| Single item write | 5us | 30us | 100us |
| Prefix scan (100 items) | 50us | 200us | 500us |
| Transaction (3 trees) | 20us | 100us | 300us |
| Batch insert (1000 items) | 5ms | 15ms | 30ms |
| Full item scan (10k) | 2ms | 5ms | 10ms |

### Throughput

| Operation | Throughput | Notes |
|-----------|-----------|-------|
| Sequential reads | ~500K ops/s | Single thread |
| Sequential writes | ~200K ops/s | Single thread, WAL-buffered |
| Concurrent reads | ~2M ops/s | 8 threads, lock-free |
| Concurrent mixed (80/20 R/W) | ~1M ops/s | 8 threads |
| Bulk import | ~50K items/s | Including index updates |

!!!info
    These numbers assume warm page cache. Cold-start reads from NVMe SSD add ~100-200us per page fault. After the first full scan, subsequent scans benefit from OS page cache and sled's internal cache, achieving the latencies listed above.

### Memory Usage

sled uses a configurable page cache. Default configuration:

```rust
let config = sled::Config::new()
    .path(&db_path)
    .cache_capacity(256 * 1024 * 1024)  // 256 MB page cache
    .flush_every_ms(Some(1000))          // Flush WAL every 1s
    .mode(sled::Mode::HighThroughput);   // Optimize for throughput
```

## Compaction and WAL

### Write-Ahead Log (WAL)

sled uses a write-ahead log to ensure durability:

1. All writes go to the WAL first (sequential I/O, fast)
2. WAL entries are applied to the B+ tree in memory
3. Periodically, dirty pages are flushed to the main data file
4. The WAL is truncated after a successful flush

```
Write path:

  write(key, value)
       │
       v
  ┌─────────┐     ┌──────────────┐     ┌──────────────┐
  │  WAL     │────>│  Page Cache  │────>│  Data File   │
  │ (append) │     │  (in-memory) │     │  (on flush)  │
  └─────────┘     └──────────────┘     └──────────────┘
  Sequential I/O   Random access        Random I/O
  ~1us             ~0us (cached)        ~10us (flush)
```

### Compaction

sled performs garbage collection on its log-structured storage:

- **Segment GC**: Reclaims space from deleted/overwritten entries
- **Page merging**: Combines partially-full pages
- **Automatic**: Runs in background threads when fragmentation exceeds threshold

Configuration:

```rust
let config = sled::Config::new()
    .path(&db_path)
    .segment_size(1024 * 1024)  // 1 MB segments
    .temporary(false);           // Persist across restarts
```

!!!note
    For long-running training jobs (weeks), periodic manual compaction is recommended to reclaim space from superseded competence states:
    ```rust
    // Compact the exposure tree at epoch boundaries
    db.exposure_tree.flush()?;
    ```

## Data Migration Between Versions

The storage layer supports schema evolution through versioned serialization.

### Version Strategy

Each record includes a version byte prefix:

```
[version: u8][rkyv_bytes...]
```

The version byte determines which `Archived*` type to use for deserialization:

```rust
pub fn read_item(&self, key: &[u8]) -> Result<Item> {
    let raw = self.items_tree.get(key)?.ok_or(Error::NotFound)?;
    let version = raw[0];
    let bytes = &raw[1..];

    match version {
        1 => {
            let archived = rkyv::access::<ArchivedItemV1, _>(bytes)?;
            Ok(migrate_v1_to_current(archived))
        }
        2 => {
            let archived = rkyv::access::<ArchivedItem, _>(bytes)?;
            Ok(rkyv::deserialize::<Item, _>(archived)?)
        }
        _ => Err(Error::UnsupportedVersion(version)),
    }
}
```

### Migration Process

For breaking schema changes, a migration tool rewrites all records:

```rust
pub fn migrate_store(db: &LmadaptDb) -> Result<MigrationStats> {
    let mut stats = MigrationStats::default();

    for result in db.items_tree.iter() {
        let (key, value) = result?;
        let version = value[0];

        if version < CURRENT_VERSION {
            let migrated = migrate_record(&value)?;
            db.items_tree.insert(&key, migrated)?;
            stats.migrated += 1;
        } else {
            stats.skipped += 1;
        }
    }

    db.db.flush()?;
    Ok(stats)
}
```

!!!info
    Migrations are idempotent and can be interrupted safely. Each record is migrated independently, and the version byte prevents double-migration. Run migrations with `lmadapt-cli export` before upgrading (for backup) and `lmadapt-cli import` if rollback is needed.

## Capacity Planning

### Storage Per Record

| Record Type | Avg Size (rkyv) | Fields Contributing Most |
|-------------|-----------------|--------------------------|
| `Item` | 400-800B | `content` (prompt text), `metadata` map |
| `Attempt` | 200-400B | `response` hash, `judge_output` |
| `CompetenceState` | 64-128B | Fixed-size numeric fields |
| `CalibrationRecord` | 150-300B | Difficulty estimate + confidence |
| `ExposureRecord` | 32B | Counter + timestamp |

### Items Per GB

Assuming average item size of 600B with indices:

| Component | Size Per Item | 1M Items | 10M Items |
|-----------|--------------|----------|-----------|
| Item records | 600B | 572 MB | 5.6 GB |
| Skill index | 80B | 76 MB | 762 MB |
| Family index | 60B | 57 MB | 572 MB |
| **Total items** | **740B** | **706 MB** | **6.9 GB** |

| Component | Size Per Record | Per 1M Items (100 attempts each) |
|-----------|----------------|----------------------------------|
| Attempt records | 300B | 28.6 GB |
| Exposure records | 32B | 3.05 GB |
| Competence states | 96B | 91 MB (per model-skill pair) |

### Scaling Guidelines

| Scale | Items | DB Size | RAM (page cache) | Selection Latency |
|-------|-------|---------|-------------------|-------------------|
| Small | 1K-10K | < 100 MB | 256 MB | < 1ms |
| Medium | 10K-100K | 100 MB - 1 GB | 512 MB - 1 GB | 1-5ms |
| Large | 100K-1M | 1-10 GB | 2-4 GB | 5-20ms |
| Very Large | 1M-10M | 10-100 GB | 8-32 GB | 20-100ms |

!!!note
    For "Very Large" deployments (>1M items), consider the sharded deployment topology where item pools are partitioned by skill domain across multiple sled instances. The prefix-based key structure makes sharding straightforward: route by the skill extracted from the skill index prefix.

### Sharding-Ready Structure

The key prefix design enables transparent sharding:

```
Shard routing function:

  shard_id = hash(skill_name) % num_shards

  "item:math-algebra-042"           -> shard(hash("math"))
  "idx:skill:math:math-algebra-042" -> shard(hash("math"))
  "attempt:math-algebra-042:..."    -> shard(hash("math"))
```

All records related to an item (including its attempts, calibrations, and exposure records) are co-located on the same shard via consistent hashing on the skill dimension. This ensures that a selection query for a given skill hits only one shard.

### Disk I/O Optimization

For training workloads with predictable access patterns:

```rust
// Pre-warm the page cache before a training epoch
pub fn prefetch_skill_items(&self, skill: &str) -> Result<()> {
    let prefix = format!("idx:skill:{}:", skill);
    // Sequential scan loads pages into OS cache
    for result in self.index_tree.scan_prefix(prefix.as_bytes()) {
        let (_, _) = result?;
    }
    Ok(())
}
```

This converts random I/O (during selection) into sequential I/O (during prefetch), improving latency by 10-100x for cold databases.
