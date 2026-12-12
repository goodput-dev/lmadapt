//! Public API surface of the lmadapt server.
//!
//! Exposes [`http`], [`state`], and [`config`] so integration tests under
//! `crates/lmadapt-server/tests/` can drive the handlers directly without
//! standing up a real network listener. The binary entry point lives in
//! `src/main.rs` and re-uses the same modules.

pub mod config;
pub mod http;
pub mod state;
