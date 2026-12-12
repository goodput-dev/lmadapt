# lmadapt — Python bindings

PyO3 + maturin bindings for the lmadapt Rust core. See the top-level
[`README.md`](../../README.md) and the [docs site](../../documentation/)
for the full project description.

## Quick install (development)

```sh
python -m venv .venv && source .venv/bin/activate
pip install maturin
cd crates/lmadapt-py && maturin develop --release
```

After this, `import lmadapt` resolves to the freshly built extension.
