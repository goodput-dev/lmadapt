# Installation

This guide covers all the ways to install and run lmadapt, whether you need the Python library, the CLI tool, the REST server, or a Docker deployment.

---

## Quick Install (Recommended)

The fastest way to get everything set up:

```bash
git clone https://github.com/lmadapt/lmadapt.git
cd lmadapt
./install.sh
```

The install script will:

- Detect your OS (Linux/macOS)
- Check for Rust and offer to install via rustup if missing
- Build the CLI and server binaries
- Install Python bindings
- Verify the installation

**Options:**

| Flag | Description |
|------|-------------|
| `--help` | Show usage information |
| `--python-only` | Skip CLI/server build, install Python bindings only |
| `--skip-rust-install` | Don't prompt to install Rust (fail if missing) |
| `-v, --verbose` | Show detailed build output |

---

## Python Package

### From PyPI

The simplest way to install the Python library (no Rust required):

```bash
pip install lmadapt
```

#### Optional Extras

lmadapt provides optional dependency groups for framework integrations and development:

=== "TRL Integration"

    ```bash
    pip install lmadapt[trl]
    ```

    Includes `trl`, `transformers`, `peft`, and `datasets` for Hugging Face TRL-based training.

=== "Axolotl Integration"

    ```bash
    pip install lmadapt[axolotl]
    ```

    Includes `axolotl` and its dependencies for Axolotl-based fine-tuning.

=== "Development"

    ```bash
    pip install lmadapt[dev]
    ```

    Includes `pytest`, `mypy`, `ruff`, `maturin`, and other development tools.

=== "All Extras"

    ```bash
    pip install lmadapt[trl,axolotl,dev]
    ```

### From Source (with Maturin)

Building from source requires a Rust toolchain. This is the best option if you want to contribute or need the latest unreleased changes.

```bash
# Clone the repository
git clone https://github.com/lmadapt/lmadapt.git
cd lmadapt

# Install maturin (the Rust-Python build tool)
pip install maturin

# Build and install in development mode
cd crates/lmadapt-py
maturin develop --release
```

!!! tip "Development mode"
    Use `maturin develop` (without `--release`) for faster builds during development. The `--release` flag enables optimizations that significantly improve selection performance on large item stores.

---

## CLI and Server (from Source)

The CLI tool and REST server are standalone Rust binaries. Build them with Cargo:

```bash
# Clone the repository (if not already done)
git clone https://github.com/lmadapt/lmadapt.git
cd lmadapt

# Build all binaries in release mode
cargo build --release
```

After building, the binaries are located at:

- `target/release/lmadapt-cli` -- Command-line interface
- `target/release/lmadapt-server` -- HTTP REST server

You can install them system-wide:

```bash
cargo install --path crates/lmadapt-cli
cargo install --path crates/lmadapt-server
```

---

## Pre-built Binaries

Pre-built binaries are available on the [GitHub Releases](https://github.com/lmadapt/lmadapt/releases) page for:

- Linux x86_64 (glibc 2.17+)
- Linux aarch64
- macOS x86_64
- macOS aarch64 (Apple Silicon)

Download and extract:

```bash
# Example: Linux x86_64
curl -L https://github.com/lmadapt/lmadapt/releases/latest/download/lmadapt-x86_64-unknown-linux-gnu.tar.gz | tar xz

# Move to a directory on your PATH
sudo mv lmadapt-cli lmadapt-server /usr/local/bin/
```

---

## Docker

### Pull the Image

```bash
docker pull lmadapt/lmadapt:latest
```

### Run the Server

```bash
docker run -d \
  --name lmadapt-server \
  -p 8400:8400 \
  -v lmadapt-data:/data \
  lmadapt/lmadapt:latest \
  serve --bind 0.0.0.0:8400 --db /data/lmadapt.db
```

### Run the CLI

```bash
docker run --rm \
  -v lmadapt-data:/data \
  lmadapt/lmadapt:latest \
  cli --db /data/lmadapt.db stats
```

### Docker Compose

For a production-ready deployment with persistent storage and automatic restarts:

```yaml
# docker-compose.yml
version: "3.8"

services:
  lmadapt:
    image: lmadapt/lmadapt:latest
    command: serve --bind 0.0.0.0:8400 --db /data/lmadapt.db
    ports:
      - "8400:8400"
    volumes:
      - lmadapt-data:/data
    environment:
      - RUST_LOG=info
      - LMADAPT_JUDGE_OPENAI_API_KEY=${OPENAI_API_KEY:-}
      - LMADAPT_JUDGE_ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY:-}
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8400/health"]
      interval: 30s
      timeout: 5s
      retries: 3

volumes:
  lmadapt-data:
```

Start with:

```bash
docker compose up -d
```

!!! note "Environment variables"
    Create a `.env` file alongside your `docker-compose.yml` to set API keys for judge backends without exposing them in the compose file.

---

## System Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.8+ | 3.10+ |
| Rust (for building) | 1.75+ | latest stable |
| RAM | 512 MB | 4 GB+ (scales with item store size) |
| Disk | 100 MB (binaries) | 1 GB+ (for large item databases) |
| OS | Linux (glibc 2.17+), macOS 11+ | Linux x86_64 |

!!! warning "Rust requirement"
    A Rust toolchain is only needed if building from source. The `pip install lmadapt` package ships pre-compiled wheels and does not require Rust.

---

## Verifying Installation

### Python Library

```python
import lmadapt

# Check version
print(lmadapt.__version__)

# Quick smoke test: create a temporary store
store = lmadapt.ItemStore.open_temp()
print(f"Store created: {store.count_items()} items")
```

### CLI

```bash
lmadapt-cli --version
```

Expected output:

```
lmadapt-cli 0.1.0
```

### Server Health Check

Start the server, then verify:

```bash
# Start the server
lmadapt-server serve --bind 127.0.0.1:8400 --db ./lmadapt.db &

# Check health
curl http://127.0.0.1:8400/health
```

Expected response:

```json
{"status": "ok", "version": "0.1.0"}
```

---

## Troubleshooting

### Missing Rust Toolchain

**Symptom:** Building from source fails with `rustc not found` or `cargo: command not found`.

**Fix:** Install Rust via [rustup](https://rustup.rs/):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# Verify
rustc --version  # Should be 1.75+
```

### Missing Python Headers

**Symptom:** `maturin develop` fails with errors about `Python.h` not found.

**Fix:** Install the Python development headers for your system:

=== "Ubuntu/Debian"

    ```bash
    sudo apt install python3-dev
    ```

=== "Fedora/RHEL"

    ```bash
    sudo dnf install python3-devel
    ```

=== "macOS"

    ```bash
    # Usually included with Xcode CLI tools
    xcode-select --install
    ```

### Import Errors

**Symptom:** `ImportError: cannot import name 'ItemStore' from 'lmadapt'` or similar.

**Possible causes and fixes:**

1. **Wrong Python environment:** Ensure you installed lmadapt in the active environment.

    ```bash
    # Check which Python is active
    which python
    pip show lmadapt
    ```

2. **Stale build:** If building from source, rebuild after pulling changes.

    ```bash
    cd crates/lmadapt-py
    maturin develop --release
    ```

3. **Architecture mismatch:** On Apple Silicon Macs, ensure your Python and Rust targets match (both arm64 or both x86_64).

    ```bash
    python -c "import platform; print(platform.machine())"
    rustc --print target-list | grep apple
    ```

### Database Permission Errors

**Symptom:** `IOError: Failed to open database: Permission denied` or sled lock errors.

**Possible causes and fixes:**

1. **Directory does not exist:** lmadapt will create the database file but not parent directories.

    ```bash
    mkdir -p /path/to/parent/directory
    ```

2. **File locked by another process:** Only one process can open a sled database at a time. Check for other lmadapt processes:

    ```bash
    # Check for processes holding the lock
    lsof +D /path/to/database/directory
    ```

3. **Docker volume permissions:** When using Docker, ensure the container user has write access to the mounted volume.

    ```bash
    # Fix ownership (use the UID your container runs as)
    sudo chown -R 1000:1000 /path/to/host/volume
    ```

!!! tip "Use `open_temp()` for testing"
    If you just want to experiment without dealing with file paths and permissions, use `ItemStore.open_temp()` to create an ephemeral in-memory database.
