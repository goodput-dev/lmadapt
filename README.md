<div align="center">

# lmadapt

**Spend training steps where your model can still learn: pick the tasks it gets right 30-70% of the time, and track what it has mastered as it trains.**

[![CI](https://github.com/goodput-dev/lmadapt/actions/workflows/ci.yml/badge.svg)](https://github.com/goodput-dev/lmadapt/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

[Website](https://goodput.dev) · [Docs](documentation/docs/) · [Quickstart](#quickstart-in-60-seconds) · [Part of Goodput OSS](https://github.com/goodput-dev)

</div>

> **lmadapt is an earlier Goodput project.** Its adaptive task selection is being carried into [lmdistill](https://github.com/goodput-dev/lmdistill) as the curriculum stage; this repository is kept as an archive. New work should go to lmdistill.

lmadapt keeps an item bank of prompts with Item Response Theory (2PL) difficulty and discrimination parameters, estimates a model's ability per skill from its attempts, and selects each batch from the model's learning frontier. It is a Rust workspace with a Python package (PyO3), a CLI and an HTTP server, plus adapters for TRL, OpenRLHF and Axolotl.

## Why lmadapt

- **Stop training on items that teach nothing:** items the model always solves give no gradient and items it never solves give noise; the frontier policy fills most of each batch with items in a configurable success band (default 30-70%).
- **Know what the model can do per skill:** competence is tracked per skill as an ability estimate with posterior variance, updated from judged attempts.
- **Calibrate the bank from real models:** `lmadapt-cli calibrate-mmle` fits item (a, b) parameters jointly from a panel of model attempts (Bock-Aitkin EM).
- **Keep evaluation honest:** probe and held-out items are tracked separately, and `lmadapt-cli validate-no-leak` exits non-zero if one was used in a training cycle.
- **Use it from the trainer you already run:** a TRL dataset and callback, an OpenRLHF remote reward server, and Axolotl dataset export.

## Quickstart in 60 seconds

Requires Rust (stable) and Python 3.10-3.13 (PyO3 0.22 does not support 3.14 yet).

```bash
git clone https://github.com/goodput-dev/lmadapt.git
cd lmadapt

# CLI: import a few items, then select a batch for a model checkpoint
cargo build --release -p lmadapt-cli
cat > /tmp/items.jsonl <<'EOF'
{"item_id": "add_001", "prompt": "What is 2 + 2?", "skills": ["arithmetic"], "difficulty": -1.5}
{"item_id": "mul_001", "prompt": "What is 17 * 23?", "skills": ["arithmetic"], "difficulty": 0.0}
{"item_id": "int_001", "prompt": "Integrate x * e^x dx.", "skills": ["calculus"], "difficulty": 1.5}
EOF
./target/release/lmadapt-cli --db-path /tmp/lmadapt.db import --input /tmp/items.jsonl
./target/release/lmadapt-cli --db-path /tmp/lmadapt.db select --model-id demo --checkpoint-id step-0 --batch-size 2 --seed 7
```

Python bindings, then an end-to-end loop (select, judge, refit ability) on synthetic items with known parameters, no GPU or API keys:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install "maturin>=1.4,<2.0"
(cd crates/lmadapt-py && maturin develop --release)
python scripts/run_smoke.py --rounds 5
```

What you get (CLI, then the tail of the smoke run):

```text
Found 3 items to import
Imported 3 items
Selected 2 items (frontier: 1, easy: 0, explore: 1)
mul_001
int_001

[smoke] PASS: mean |err| over last quarter = 0.103 ≤ tolerance 0.300
{
  "policy": "frontier-mixture",
  "bank_size": 200,
  "batch_size": 16,
  "rounds": 5,
  "final_theta_hat": 0.5856314301490784,
  "final_theta_variance": 0.031112732365727425,
  ...
}
```

## Features

| Area | What exists |
|---|---|
| Item bank | sled-backed store of items, attempts, competence, exposure and calibration (`lmadapt-store`) |
| IRT | 2PL response model, per-skill ability fitting, joint MMLE calibration with item-fit diagnostics (`lmadapt-types`) |
| Selection | Frontier mixture (frontier / easy / explore), plus random, fixed curriculum, AdaRFT, PCL and VCRL baselines; exposure caps and constraints; reproducible with a seed (`lmadapt-select`) |
| Judges | OpenAI, Anthropic, vLLM, Ollama and mock backends; regex/exact-match verifiers; ensembles; judge calibration (`lmadapt-judge`) |
| Interfaces | Python package `lmadapt`, CLI `lmadapt-cli` (import, export, select, stats, item, calibrate, calibrate-mmle, validate-no-leak), HTTP server `lmadapt-server` |
| Integrations | TRL dataset and callback, OpenRLHF remote reward, Axolotl export, Hugging Face dataset importers |
| Experiments | `python/skyharness`: preemption-safe sweep orchestration for cloud GPU runs; `panels/`: calibration panel definitions |

Planned work is tracked in [ROADMAP.md](ROADMAP.md).

## How it fits

lmadapt is part of Goodput OSS. Each tool stands on its own; they work best together.

| tool | what it does | site |
|---|---|---|
| **[ultrallm](https://github.com/goodput-dev/ultrallm)** | Run every LLM provider behind one gateway your security team will approve: OpenAI-compatible, virtual keys, budgets, caching, guardrails, tamper-evident audit and signed builds. | [ultrallm.goodput.dev](https://ultrallm.goodput.dev) |
| **[LMStore](https://github.com/goodput-dev/lmstore)** | See what your models actually did: store every trace over OTLP and query it with **LMQL**, a query language built for LLM traces. | [lmstore.goodput.dev](https://lmstore.goodput.dev) |
| **[simllm](https://github.com/goodput-dev/simllm)** | Test your LLM stack without paying for tokens: a synthetic provider with realistic streaming, latency, refusals and errors, fully offline. | [simllm.goodput.dev](https://simllm.goodput.dev) |
| **[lmdistill](https://github.com/goodput-dev/lmdistill)** | Research automated distillation end to end: find the workloads worth distilling, generate data from a teacher, train a student and check it before it ships. | [lmdistill.goodput.dev](https://lmdistill.goodput.dev) |
| **[route-switch](https://github.com/goodput-dev/route-switch)** | Route across providers and let prompts improve themselves: an OpenAI-compatible router with MIPROv2 prompt optimisation and per-route analytics. | [route-switch.goodput.dev](https://route-switch.goodput.dev) |
| **[goodput](https://github.com/goodput-dev/goodput)** | Drive Goodput from your terminal or scripts: workloads, receipts, guards, estimates and chat. | [docs.goodput.dev](https://docs.goodput.dev) |

lmadapt's selection and calibration are becoming the curriculum stage of lmdistill: choosing which teacher-generated examples a student trains on next.

## Docs and configuration

- User guide: [documentation/docs/](documentation/docs/) (installation, concepts, CLI, Python API, REST API, integrations)
- Design notes: [docs/](docs/) (architecture, data model, selection, judging, evaluation, operations)

## Development

`make ci` reproduces the CI gate locally (fmt, clippy `-D warnings`, tests, rustdoc, cargo-audit, cargo-deny, ruff, mypy, pytest). Run `make help` for the other targets.

## Contributing, security, licence

This repository is archived in spirit: send changes to lmdistill instead. Report security issues privately to dev@goodput.dev.

Licence: MIT, © Goodput. See [LICENSE](LICENSE).
