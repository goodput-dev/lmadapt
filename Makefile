# lmadapt dev convenience targets.
# Run `make help` to see available commands.

.PHONY: help check lint test fmt fmt-check clippy audit deny doc \
        py-lint py-test py-build pre-commit ci all clean \
        smoke sweep-smoke-dry sweep-smoke skyharness-test \
        grpo-smoke grpo-deps panel-smoke panel

help: ## Show this help message.
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# ───── Rust ───────────────────────────────────────────────────────────────

check: ## Quick `cargo check` across the workspace.
	cargo check --workspace --all-targets

fmt: ## Apply rustfmt across the workspace.
	cargo fmt --all

fmt-check: ## Fail if rustfmt would change anything.
	cargo fmt --all -- --check

clippy: ## Strict clippy across the workspace (-D warnings).
	cargo clippy --workspace --all-targets -- -D warnings

test: ## Run all Rust unit and integration tests.
	cargo test --workspace --all-targets

doc: ## Build rustdoc with warnings as errors.
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items

audit: ## Check the dependency tree against the RustSec advisory DB.
	cargo audit

deny: ## Run cargo-deny checks (advisories, licenses, bans, sources).
	cargo deny check

# ───── Python ─────────────────────────────────────────────────────────────

py-build: ## Build the maturin extension into the active venv (release).
	cd crates/lmadapt-py && maturin develop --release

py-lint: ## Run ruff and mypy strict on the Python package.
	cd crates/lmadapt-py && ruff check python tests && ruff format --check python tests
	cd crates/lmadapt-py && mypy --strict python/lmadapt

py-test: ## Run pytest with coverage.
	cd crates/lmadapt-py && pytest tests --cov=python/lmadapt --cov-report=term-missing

# ───── Combined ───────────────────────────────────────────────────────────

lint: fmt-check clippy py-lint ## Run all lint checks (formatters + clippy + ruff + mypy).

ci: fmt-check clippy test doc audit deny py-lint py-test ## Reproduce the full CI gate locally.

pre-commit: ## Run pre-commit on all files.
	pre-commit run --all-files

all: lint test py-test ## Lint + test (Rust + Python).

clean: ## Remove cargo build artifacts.
	cargo clean

# ───── Experiments ────────────────────────────────────────────────────────
#
# The smoke runner exercises the lmadapt closed loop without any GPU
# or vast.ai spend (pure synthetic). The sweep-smoke targets drive
# the full Skyharness orchestrator end-to-end — `dry` against the
# MockProvisioner, the bare target against a real vast.ai instance
# (requires VAST_API_KEY).

smoke: ## Run scripts/run_smoke.py locally — no GPU, no vast.ai, ~1s.
	@if [ -z "$$VIRTUAL_ENV" ]; then \
		echo "[smoke] activate a venv with maturin develop first; see crates/lmadapt-py/README.md"; \
		exit 1; \
	fi
	python scripts/run_smoke.py --rounds 20 --bank-size 200 --batch-size 16 --verbose

sweep-smoke-dry: ## Run sweep.smoke.yaml against MockProvisioner — no vast.ai spend.
	cd python/skyharness && skyharness run sweep.smoke.yaml --dry-run

sweep-smoke: ## Run sweep.smoke.yaml against a real vast.ai instance (requires VAST_API_KEY).
	@if [ -z "$$VAST_API_KEY" ]; then \
		echo "[sweep-smoke] set VAST_API_KEY in your environment first"; \
		exit 1; \
	fi
	cd python/skyharness && skyharness run sweep.smoke.yaml

skyharness-test: ## Run the skyharness pytest suite (~0.5s).
	cd python/skyharness && pytest tests -q

grpo-deps: ## Install torch/transformers/trl/accelerate into the active venv (~3GB download).
	@if [ -z "$$VIRTUAL_ENV" ]; then \
		echo "[grpo-deps] activate a venv first"; \
		exit 1; \
	fi
	pip install "torch>=2.4" "transformers>=4.46" "trl>=0.13" "accelerate>=1.0" "datasets>=3"

grpo-smoke: ## Run scripts/run_grpo.py in --smoke mode (tiny-gpt2, 5 steps).
	@if [ -z "$$VIRTUAL_ENV" ]; then \
		echo "[grpo-smoke] activate a venv first; run `make grpo-deps` once"; \
		exit 1; \
	fi
	python scripts/run_grpo.py --smoke --output-dir runs/grpo-smoke

panel-smoke: ## Drive the Paper-1 calibration panel against Ollama Cloud (--bank-limit 10).
	@if [ -z "$$VIRTUAL_ENV" ]; then \
		echo "[panel-smoke] activate a venv first"; \
		exit 1; \
	fi
	@if [ -z "$$OLLAMA_API_KEY" ]; then \
		echo "[panel-smoke] set OLLAMA_API_KEY (see ollama.com/api keys)"; \
		exit 1; \
	fi
	python scripts/run_panel.py panels/paper1-panel.yaml \
		--bank-limit 10 --max-rows 300 \
		--output runs/panel-smoke/panel-trace.jsonl \
		--db-path runs/panel-smoke/panel.db

panel: ## Drive the full Paper-1 calibration panel (NO --bank-limit; expensive!).
	@if [ -z "$$VIRTUAL_ENV" ]; then \
		echo "[panel] activate a venv first"; \
		exit 1; \
	fi
	@if [ -z "$$OLLAMA_API_KEY" ]; then \
		echo "[panel] set OLLAMA_API_KEY"; \
		exit 1; \
	fi
	python scripts/run_panel.py panels/paper1-panel.yaml \
		--output runs/panel/panel-trace.jsonl \
		--db-path runs/panel/panel.db \
		--auto-calibrate
