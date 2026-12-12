# FAQ & Troubleshooting

## General

### What is lmadapt?

lmadapt is an adaptive task selection system for LLM training. It uses Item Response Theory (IRT) to select training tasks at the optimal difficulty for a model's current ability level -- maximizing learning efficiency by focusing on the model's "frontier" (tasks that are neither too easy nor too hard).

### Who is lmadapt for?

lmadapt is designed for ML engineers and researchers who:

- Train or fine-tune large language models using RLHF, DPO, or similar methods
- Want curriculum-aware training that adapts to model capability over time
- Need systematic evaluation and tracking of model competence across skills
- Use frameworks like TRL, OpenRLHF, or Axolotl

### What is the license?

lmadapt is currently in development. Check the repository `LICENSE` file for current licensing terms.

### What is the project status?

lmadapt is under active development. The core selection engine, judge system, and Python bindings are functional. APIs may change between versions.

---

## Installation

### Build errors with Rust compilation

**Symptom:** Compilation fails with errors about missing features or incompatible versions.

**Solution:**

```bash
# Ensure you have the correct Rust toolchain
rustup show  # Check current toolchain

# The project specifies a toolchain in rust-toolchain.toml
# Install it:
rustup update

# Clean and rebuild
cargo clean && cargo build --release
```

### Python version issues

**Symptom:** `pip install` fails or the module cannot be imported.

**Solution:** lmadapt requires Python 3.8+. Check your version:

```bash
python --version  # Must be 3.8+

# If using a virtual environment:
python -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release
```

### Missing system dependencies

**Symptom:** Linker errors or missing library errors during build.

**Solution:**

```bash
# Ubuntu/Debian
sudo apt-get install build-essential pkg-config libssl-dev

# macOS
xcode-select --install
brew install openssl

# Fedora/RHEL
sudo dnf install gcc pkg-config openssl-devel
```

### maturin build fails

**Symptom:** `maturin develop` or `maturin build` fails.

**Solution:**

```bash
# Install maturin
pip install maturin>=1.0

# Build from the correct directory
cd crates/lmadapt-py
maturin develop --release

# If pyo3 version conflicts:
pip install --upgrade pyo3-build-config
```

---

## Usage

### How do I choose difficulty values?

Difficulty values map to the IRT b-parameter, ranging from -5.0 to 5.0:

| Difficulty | Meaning | Example |
|-----------|---------|---------|
| -3.0 to -2.0 | Very easy | "What is 1+1?" |
| -1.0 to 0.0 | Easy | "Solve 3x + 5 = 20" |
| 0.0 to 1.0 | Medium | "Implement binary search" |
| 1.0 to 2.0 | Hard | "Prove the fundamental theorem of calculus" |
| 2.0 to 3.0 | Very hard | "Design a distributed consensus algorithm" |

!!! tip
    If unsure, start with difficulty 0.0 (medium) and use LLM calibration to get better estimates. The system adapts even with imperfect calibration.

### How many items do I need?

| Training Goal | Minimum Items | Recommended |
|--------------|--------------|-------------|
| Single skill, quick test | 50 | 200+ |
| Multi-skill curriculum | 200 per skill | 500+ per skill |
| Production training | 1,000+ | 5,000+ |
| Comprehensive coverage | 10,000+ | 50,000+ |

More items provide better adaptive selection (more choices at each difficulty level) and reduce overfitting risk.

### When should I recalibrate?

Recalibrate when:

- You have 20+ attempts per item and observed pass rates differ significantly from predicted
- You add a new model family with very different capabilities
- Item content has been updated
- Calibration coverage drops below 80%

```bash
# Check calibration status
lmadapt-cli calibrate --status

# Recalibrate items that are off
lmadapt-cli calibrate --uncalibrated-only --backend openai
```

---

## Selection

### Why am I getting empty selection results?

**Possible causes:**

1. **No active items:** All items have `active=false`
2. **All items at exposure cap:** Every item has been used too many times
3. **Skill filter too restrictive:** The requested skill has no items

**Solutions:**

```python
# Check item count
stats = store.stats()
print(f"Total items: {stats['items_count']}")

# Check active items
items = store.list_items(active_only=True)
print(f"Active items: {len(items)}")

# Reset exposure counts if needed
store.reset_exposure("monthly_window")
```

### Selection returns unexpected difficulty distribution

**Symptom:** Items are too easy or too hard for the model.

**Causes:**

- Competence estimate is wrong (model ability overestimated/underestimated)
- Frontier band too narrow or too wide
- Items not properly calibrated

**Solutions:**

```python
# Check current competence
competence = store.get_competence("my-model", "step-5000")
print(f"Abilities: {competence.abilities}")

# Adjust frontier band
policy = SelectionPolicy(
    frontier_band=(0.25, 0.75),  # Wider band = more variety
    mixture_frontier=0.5,         # Less aggressive frontier targeting
    mixture_easy=0.25,
    mixture_explore=0.25,
)

# Or reset competence to re-learn
store.reset_competence("my-model", "step-5000")
```

### Selection is slow (> 1s for typical batches)

**Possible causes:**

1. Very large item bank (> 1M items) with cold cache
2. Disk I/O bottleneck (HDD instead of SSD)
3. Too many items in active state

**Solutions:**

```bash
# Increase cache size
export SLED_CACHE_CAPACITY=4294967296  # 4 GB

# Deactivate items not needed
lmadapt-cli item update --skill deprecated_topic --active false

# Use SSD storage
# Ensure DB path is on SSD, not HDD

# Pre-warm cache on startup
curl http://localhost:8080/stats  # Triggers initial scan
```

---

## Judging

### LLM API errors (rate limits, timeouts)

**Symptom:** Judge calls fail with HTTP 429 or timeout errors.

**Solutions:**

```python
# Use a cheaper/faster model for bulk judging
judge_config = {
    "openai": {
        "model": "gpt-4o-mini",  # Faster, higher rate limits
    }
}

# Add retry logic in your training loop
import time

for attempt in range(3):
    try:
        result = judge.score(prompt, completion)
        break
    except Exception as e:
        if "rate_limit" in str(e).lower():
            time.sleep(2 ** attempt)  # Exponential backoff
        else:
            raise
```

!!! tip "Rate Limit Strategies"
    - Use `gpt-4o-mini` instead of `gpt-4o` (10x higher rate limits)
    - Self-host via vLLM for unlimited throughput
    - Use deterministic verifiers where possible (zero API cost)
    - Implement request queuing with backpressure

### Inconsistent judge scores

**Symptom:** The same prompt+completion gets different scores on repeated evaluation.

**Causes:** LLM judges are inherently stochastic. Small variations in scoring are expected.

**Solutions:**

1. **Use ensemble judging** for more stable scores:
   ```json
   {"ensemble": {"backends": ["openai", "anthropic"], "strategy": "average"}}
   ```

2. **Use deterministic judges** where possible:
   ```python
   # Exact match for items with clear answers
   judge.register_verifier("math_check", exact_match="42")
   ```

3. **Increase temperature to 0** in custom rubrics (reduces variance)

### Judge returns scores outside expected range

**Symptom:** Scores are always 0 or always 1, or rationale parsing fails.

**Solutions:**

- Check your custom rubric template for JSON formatting errors
- Ensure the rubric explicitly asks for a score between 0.0 and 1.0
- Verify the model you are using can follow structured output instructions
- Check logs for parsing errors: `--log-level debug`

---

## Database

### Permission errors when opening database

**Symptom:** `Error: Permission denied (os error 13)` when opening DB.

**Solutions:**

```bash
# Check file permissions
ls -la ./lmadapt.db/

# Fix permissions
chmod -R 755 ./lmadapt.db/
chown -R $(whoami) ./lmadapt.db/

# Or use a different path
lmadapt-server --db-path /tmp/lmadapt-test.db
```

### Database corruption recovery

**Symptom:** Server crashes on startup with "corruption detected" or similar sled errors.

**Solutions:**

```bash
# Option 1: Try to repair (sled has built-in recovery)
# Just restart -- sled will attempt recovery from the last valid snapshot

# Option 2: Restore from backup
cp -r /backup/lmadapt-20250115.db ./lmadapt.db

# Option 3: Re-import from export
lmadapt-cli import --format json --input items-backup.json --db-path ./new-lmadapt.db

# Option 4: Start fresh
rm -rf ./lmadapt.db
lmadapt-server --db-path ./lmadapt.db
```

!!! warning "Prevention"
    Always maintain backups. Use `lmadapt-cli export` regularly to create portable JSON backups that can survive any storage corruption.

### Migrating between versions

**Symptom:** DB format changed between lmadapt versions.

**Solution:**

```bash
# Export from old version
OLD_VERSION/lmadapt-cli export --format json --output migration.json

# Import into new version
NEW_VERSION/lmadapt-cli import --format json --input migration.json
```

The JSON export format is stable across versions and serves as the migration path.

---

## Integration

### TRL compatibility issues

**Symptom:** lmadapt adapter does not work with your TRL version.

**Solution:**

```python
# Check TRL version compatibility
import trl
print(trl.__version__)  # lmadapt supports TRL >= 0.7.0

# Use the TRL adapter
from lmadapt.adapters.trl import LmadaptTRLCallback

trainer = PPOTrainer(
    model=model,
    # ... other args
    callbacks=[LmadaptTRLCallback(store=store, model_id="my-model")],
)
```

!!! note
    If using TRL < 0.7.0, you may need to manually integrate using the base lmadapt API instead of the adapter.

### OpenRLHF version issues

**Symptom:** Reward endpoint format mismatch with OpenRLHF.

**Solution:** The `/reward` endpoint follows the OpenRLHF reward model server protocol. Ensure version compatibility:

```python
# OpenRLHF expects the reward endpoint at POST /reward
# Verify the endpoint is accessible
import requests
resp = requests.post("http://localhost:8080/reward", json={
    "prompts": ["test prompt"],
    "completions": ["test completion"],
})
print(resp.json())  # Should return {"rewards": [0.X]}
```

### Axolotl format issues

**Symptom:** Dataset format does not match Axolotl expectations.

**Solution:**

```python
from lmadapt.adapters.axolotl import export_for_axolotl

# Export items in Axolotl-compatible format
export_for_axolotl(
    store=store,
    output_path="./training_data.jsonl",
    model_id="my-model",
    checkpoint="step-5000",
    batch_size=1000,
)
```

The Axolotl adapter handles format conversion (instruction/input/output fields).

---

## Performance

### High memory usage

**Symptom:** Server uses more memory than expected.

**Solutions:**

```bash
# Reduce sled cache
export SLED_CACHE_CAPACITY=536870912  # 512 MB

# Check for memory leaks (increasing over time)
# Monitor RSS over time:
watch -n 5 'ps -o rss= -p $(pgrep lmadapt-server) | awk "{print \$1/1024 \"MB\"}"'

# Set container memory limits
docker run --memory=2g lmadapt-server:latest
```

**Expected memory usage:**

| Component | Typical | Maximum |
|-----------|---------|---------|
| sled cache | 1 GB | Configurable |
| Tokio runtime | 50 MB | 200 MB |
| HTTP handling | 20 MB | 100 MB |
| **Total** | **~1.1 GB** | **~2 GB** |

### Slow startup

**Symptom:** Server takes > 10s to start.

**Causes:**

1. Large database on slow storage
2. Database recovery after unclean shutdown
3. Large number of trees being opened

**Solutions:**

```bash
# Use SSD storage
# Move DB to fast storage:
mv /hdd/lmadapt.db /ssd/lmadapt.db

# Reduce DB size (compact after deletes)
lmadapt-cli db compact

# Accept slower startup, reduce cache for faster open
export SLED_CACHE_CAPACITY=268435456  # 256 MB (loads less into cache)
```

### Large database files

**Symptom:** DB directory is much larger than expected for the item count.

**Causes:** sled uses append-only logs that grow over time. Deleted items still occupy space until compaction.

**Solutions:**

```bash
# Check actual vs logical size
lmadapt-cli stats
# Compare size_on_disk with item count * avg item size

# Compact the database
lmadapt-cli db compact

# If DB is still too large, export and re-import
lmadapt-cli export --format json --output data.json
rm -rf ./lmadapt.db
lmadapt-cli import --format json --input data.json
```

!!! info "Space Amplification"
    sled may use 2-5x the logical data size on disk due to its append-only log structure. This is normal. Periodic compaction (automatic or manual) reclaims space.
