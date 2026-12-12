# Integration tests

Cargo discovers per-crate integration tests under `crates/<crate>/tests/`, not at the workspace root. So the actual integration tests live next to the crates that own the public APIs they exercise:

| Test | Location | Covers |
|---|---|---|
| Reproducibility (same seed → identical selection) | `crates/lmadapt-select/tests/integration_reproducibility.rs` | Single-process, cross-process, and JSONL-trace determinism. |

This directory is a signpost only; do not put `*.rs` files here — they will not be picked up by `cargo test`.

To run all integration tests:

```sh
cargo test --workspace --tests
```

Or a specific suite:

```sh
cargo test -p lmadapt-select --test integration_reproducibility
```
