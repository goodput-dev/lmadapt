//! Selection algorithms for lmadapt.
//!
//! This crate provides IRT-based scoring, selection policies, and constraint
//! enforcement for adaptive item selection.
//!
//! ## Key Components
//!
//! - [`IrtScorer`]: Computes predicted success probabilities and information functions
//! - [`SelectionPolicy`]: Implements frontier + coverage + mixture selection strategy
//! - [`Constraints`]: Enforces exposure caps and coverage targets

pub mod constraints;
pub mod policies;
pub mod policy;
pub mod scorer;
pub mod trace;

pub use constraints::Constraints;
pub use policies::{
    build_policy, AdaRftPolicy, FixedCurriculumPolicy, PclPolicy, Policy, RandomPolicy, VcrlPolicy,
};
pub use policy::{SelectionPolicy, SelectionResult};
pub use scorer::IrtScorer;
pub use trace::{InMemoryTraceSink, JsonlFileTraceSink, SelectionTraceRecord, TraceSink};

use thiserror::Error;

/// Selection error type.
#[derive(Error, Debug)]
pub enum SelectError {
    #[error("store error: {0}")]
    Store(#[from] lmadapt_store::StoreError),

    #[error("type error: {0}")]
    Type(#[from] lmadapt_types::TypeError),

    #[error("no eligible items: {0}")]
    NoEligibleItems(String),

    #[error("configuration error: {0}")]
    Configuration(String),
}

/// Selection result type alias.
pub type Result<T> = std::result::Result<T, SelectError>;
