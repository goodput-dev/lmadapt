# System Architecture Overview

lmadapt is an adaptive task selection system for LLM training, built on Item Response Theory (IRT). It dynamically selects training items matched to the current competence of a language model, maximizing learning efficiency in reinforcement learning from human feedback (RLHF) and related training paradigms.

## Crate Dependency Diagram

```
                         lmadapt-server
                        /      |       \
                       /       |        \
                      v        v         v
              lmadapt-select  lmadapt-judge  lmadapt-store
                    \          |          /
                     \         |         /
                      v        v        v
                       lmadapt-types
                            ^
                            |
                       lmadapt-cli
                       lmadapt-py
```

**Detailed dependency graph:**

```
lmadapt-server ──> lmadapt-select ──> lmadapt-types
       |                  |
       |                  └──────────> lmadapt-store ──> lmadapt-types
       |
       ├─────────> lmadapt-judge ───> lmadapt-types
       |                  |
       |                  └──────────> lmadapt-store ──> lmadapt-types
       |
       └─────────> lmadapt-store ───> lmadapt-types

lmadapt-cli ───> lmadapt-select ───> lmadapt-types
       |                |
       ├─────────> lmadapt-store ───> lmadapt-types
       |
       └─────────> lmadapt-judge ───> lmadapt-types

lmadapt-py ────> lmadapt-select ───> lmadapt-types
       |                |
       ├─────────> lmadapt-store ───> lmadapt-types
       |
       └─────────> lmadapt-judge ───> lmadapt-types
```

## Crate Responsibilities

| Crate | Lines | Role | Key Exports |
|-------|-------|------|-------------|
| `lmadapt-types` | ~1694 | Core data types and serialization | `Item`, `Attempt`, `JudgeDecision`, `CompetenceState`, `SkillEstimate`, `PolicyConfig`, `CalibrationRecord`, `ExposureRecord`, `ItemFamily` |
| `lmadapt-store` | — | Persistence via sled embedded DB | `LmadaptDb`, `ItemStore`, `AttemptStore`, `CompetenceStore`, `CalibrationStore`, `ExposureStore` |
| `lmadapt-select` | — | IRT-based selection algorithms | `IrtScorer`, `SelectionPolicy`, `Constraints` |
| `lmadapt-judge` | — | LLM judge backends and calibration | `JudgeBackend`, `VerifierJudge`, `EnsembleJudge`, `JudgeRegistry`, `Calibrator` |
| `lmadapt-server` | — | HTTP API server | Axum router, middleware, API handlers |
| `lmadapt-cli` | — | Command-line interface | `item`, `select`, `calibrate`, `export`, `import`, `stats` commands |
| `lmadapt-py` | — | Python bindings | PyO3 wrappers for store, select, judge |

## Data Flow: Training Cycle

A complete adaptive training cycle proceeds through the following stages:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TRAINING LOOP                                 │
│                                                                      │
│  ┌──────────┐    ┌───────────┐    ┌──────────┐    ┌─────────────┐  │
│  │  1. GET   │    │ 2. SELECT │    │ 3. TRAIN │    │ 4. JUDGE    │  │
│  │ COMPETENCE│───>│   ITEMS   │───>│  ON ITEM │───>│  RESPONSE   │  │
│  └──────────┘    └───────────┘    └──────────┘    └─────────────┘  │
│       ^                                                   |          │
│       |                                                   v          │
│  ┌──────────┐                                    ┌─────────────┐    │
│  │ 6. UPDATE│<───────────────────────────────────│ 5. RECORD   │    │
│  │ COMPETENCE│                                   │   ATTEMPT   │    │
│  └──────────┘                                    └─────────────┘    │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Step-by-step:**

1. **Retrieve competence state** -- The current model's ability estimates (\(\theta\) parameters) are loaded from the competence store, one per skill dimension.

2. **Select items** -- The `SelectionPolicy` scores all eligible items using the IRT information function, applies constraint penalties (exposure limits, coverage requirements), and returns the top-\(k\) batch. For DPO/preference training, a shadow batch of contrasting items is selected via knapsack heuristic.

3. **Train on item** -- The LLM generates a response to the selected item (prompt). This step occurs outside lmadapt, in the training framework (trl, OpenRLHF, Axolotl).

4. **Judge response** -- A `JudgeBackend` evaluates the response. This may be an LLM judge (OpenAI, Anthropic, vLLM), a verifier (for code/math), or an ensemble combining multiple judges.

5. **Record attempt** -- The `JudgeDecision` and metadata are persisted as an `Attempt` record, linked to both the item and the current competence state.

6. **Update competence** -- The competence estimator updates \(\theta\) using the observed outcome. The system uses an online Bayesian update:

\[
\theta_{t+1} = \theta_t + \frac{\eta}{I(\theta_t)} \cdot (x - p(\theta_t))
\]

where \(x \in \{0, 1\}\) is the outcome, \(p(\theta_t)\) is the predicted probability, and \(I(\theta_t)\) is Fisher information.

## Key Design Decisions

### Why Rust?

- **Performance**: Item scoring must evaluate thousands of items per selection cycle with sub-millisecond latency. Rust's zero-cost abstractions make this feasible without a GC pause budget.
- **Memory safety**: The store layer manages concurrent reads/writes; Rust's ownership model prevents data races at compile time.
- **Python interop**: PyO3 provides seamless Python bindings with minimal overhead, allowing direct integration with training frameworks.
- **Single binary deployment**: The server and CLI compile to static binaries with no runtime dependencies.

### Why sled?

- **Embedded**: No separate database process to manage. The DB lives in the same process as the application, eliminating network round-trips.
- **Concurrent**: Lock-free B+ tree supports concurrent readers and writers without external coordination.
- **Transactional**: ACID transactions across multiple trees enable atomic multi-record updates during competence state transitions.
- **Zero-config**: No schema migrations, no connection pooling, no configuration files. Open a path and start reading/writing.

!!!note
    sled was chosen over SQLite (no zero-copy, limited concurrency model) and RocksDB (heavier dependency, C++ FFI complexity, overkill for this access pattern).

### Why rkyv?

- **Zero-copy deserialization**: Archived data can be accessed directly from memory-mapped pages without parsing. This is critical for the item scoring hot path where thousands of items are evaluated per cycle.
- **Alignment-aware**: rkyv handles struct alignment automatically, enabling safe transmutation from raw bytes.
- **Schema evolution**: The `#[rkyv(compare(PartialEq))]` and versioning attributes support forward-compatible schema changes.

!!!info
    rkyv 0.8 achieves deserialization throughput of ~10 GB/s on modern hardware, compared to ~1 GB/s for bincode and ~200 MB/s for serde_json. For a typical `Item` struct (512 bytes), this means ~20M items/second deserialization with zero allocation.

### Why PyO3?

- **Native speed in Python**: Training frameworks (trl, OpenRLHF, Axolotl) are Python-based. PyO3 exposes Rust types as Python classes with zero-copy where possible.
- **GIL release**: Long-running operations (batch selection, DB queries) release the GIL, enabling true parallelism in multi-threaded training loops.
- **maturin build**: Single command (`maturin develop`) builds and installs the Python package with compiled Rust extensions.

## Deployment Topology Options

### Embedded Mode

```
┌─────────────────────────────────┐
│         Training Process         │
│                                  │
│  ┌──────────┐  ┌─────────────┐  │
│  │  Python   │  │   lmadapt   │  │
│  │ Training  │──│   (PyO3)    │  │
│  │  Loop     │  │             │  │
│  └──────────┘  └──────┬──────┘  │
│                        │         │
│                 ┌──────┴──────┐  │
│                 │  sled DB    │  │
│                 │  (on disk)  │  │
│                 └─────────────┘  │
└─────────────────────────────────┘
```

- Single process, no network overhead
- Ideal for single-GPU or single-node training
- Python bindings via `lmadapt-py`
- Lowest latency (~50us per selection)

### Client-Server Mode

```
┌──────────────┐         ┌──────────────────┐
│   Training   │  HTTP   │  lmadapt-server  │
│   Process    │────────>│                  │
│   (Python)   │         │  ┌────────────┐  │
└──────────────┘         │  │  sled DB   │  │
                         │  └────────────┘  │
┌──────────────┐         │                  │
│   Training   │  HTTP   │  ┌────────────┐  │
│   Process    │────────>│  │  Judges    │  │
│   (Python)   │         │  └────────────┘  │
└──────────────┘         └──────────────────┘
```

- Multiple training processes share one selection server
- Consistent competence state across workers
- REST API via Axum with tower-http middleware
- Suitable for multi-node training (e.g., DeepSpeed ZeRO)

### Distributed Mode (Future)

```
┌──────────┐    ┌──────────┐    ┌──────────┐
│  Worker   │    │  Worker   │    │  Worker   │
│  Node 1   │    │  Node 2   │    │  Node 3   │
└─────┬─────┘    └─────┬─────┘    └─────┬─────┘
      │                 │                 │
      v                 v                 v
┌─────────────────────────────────────────────┐
│            Load Balancer / Router            │
└─────────────────────────────────────────────┘
      │                 │                 │
      v                 v                 v
┌──────────┐    ┌──────────┐    ┌──────────┐
│  Select   │    │  Select   │    │  Judge   │
│  Shard 0  │    │  Shard 1  │    │  Pool    │
│  (sled)   │    │  (sled)   │    │          │
└──────────┘    └──────────┘    └──────────┘
```

- Item store sharded by skill domain
- Judge backends as a separate pool with load balancing
- Competence state replicated via CRDTs or consensus
- Designed for 100k+ item pools and multi-model training

!!!note
    The sharding-ready key structure in `lmadapt-store` (prefix-based keys with explicit separators) was designed to support this future topology without data migration.

## Build System

### Cargo Workspace

The project is organized as a Cargo workspace with the following structure:

```
lmadapt/
├── Cargo.toml              # Workspace root
├── crates/
│   ├── lmadapt-types/      # Core types
│   ├── lmadapt-store/      # Persistence
│   ├── lmadapt-select/     # Selection algorithms
│   ├── lmadapt-judge/      # Judge backends
│   ├── lmadapt-server/     # HTTP server
│   ├── lmadapt-cli/        # CLI
│   └── lmadapt-py/         # Python bindings
├── python/
│   └── lmadapt/            # Python package
│       ├── adapters/       # Training framework adapters
│       │   ├── trl.py
│       │   ├── openrlhf.py
│       │   └── axolotl.py
│       └── importers/
│           └── huggingface.py
└── documentation/
    └── docs/
```

### Key Dependencies

| Dependency | Version | Purpose |
|-----------|---------|---------|
| `rkyv` | 0.8 | Zero-copy serialization for store types |
| `sled` | 0.34 | Embedded transactional database |
| `tokio` | 1 | Async runtime for server and judge backends |
| `axum` | 0.7 | HTTP framework for the API server |
| `reqwest` | 0.12 | HTTP client for judge API calls |
| `pyo3` | 0.22 | Python bindings (Rust <-> Python FFI) |
| `clap` | 4 | CLI argument parsing |
| `serde` | 1 | JSON/YAML serialization for configs and API |
| `tower-http` | — | HTTP middleware (CORS, tracing, compression) |
| `maturin` | — | Build tool for PyO3 Python packages |

### Build Commands

```bash
# Build all Rust crates
cargo build --workspace

# Build in release mode
cargo build --workspace --release

# Run tests
cargo test --workspace

# Build Python package (development)
cd crates/lmadapt-py && maturin develop --release

# Build Python wheel for distribution
cd crates/lmadapt-py && maturin build --release

# Run the server
cargo run -p lmadapt-server -- --config config.toml

# Run CLI commands
cargo run -p lmadapt-cli -- item list
cargo run -p lmadapt-cli -- select --skill reasoning --batch-size 8
cargo run -p lmadapt-cli -- stats
```

### Feature Flags

The workspace uses feature flags to control optional functionality:

- `lmadapt-judge/openai` -- Enable OpenAI judge backend
- `lmadapt-judge/anthropic` -- Enable Anthropic judge backend
- `lmadapt-judge/vllm` -- Enable vLLM judge backend
- `lmadapt-server/tls` -- Enable TLS support
- `lmadapt-py/numpy` -- Enable NumPy array interop for batch operations
