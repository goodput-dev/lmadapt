//! Pluggable judge backends for lmadapt.
//!
//! This crate provides the JudgeBackend trait and implementations for various
//! LLM providers (OpenAI, Anthropic, vLLM) as well as deterministic verifiers.
//!
//! ## Key Components
//!
//! - [`JudgeBackend`]: Trait for judge implementations
//! - [`MockJudge`]: Testing backend with configurable responses
//! - [`VerifierJudge`]: Deterministic checks (regex, exact match)
//! - [`EnsembleJudge`]: Aggregates decisions from multiple judges
//! - [`JudgeRegistry`]: Factory for creating judges from configuration
//! - [`Calibrator`]: LLM-based difficulty estimation and skill classification

pub mod backends;
pub mod calibrator;
pub mod ensemble;
pub mod registry;
pub mod traits;
pub mod verifier;

pub use backends::{AnthropicJudge, MockJudge, OpenAIJudge, VllmJudge};
pub use calibrator::{CalibrationResult, Calibrator, DifficultyEstimate, SkillClassification};
pub use ensemble::EnsembleJudge;
pub use registry::JudgeRegistry;
pub use traits::JudgeBackend;
pub use verifier::VerifierJudge;

use thiserror::Error;

/// Judge error type.
#[derive(Error, Debug)]
pub enum JudgeError {
    #[error("API error: {0}")]
    Api(String),

    #[error("network error: {0}")]
    Network(#[from] reqwest::Error),

    #[error("parsing error: {0}")]
    Parsing(String),

    #[error("configuration error: {0}")]
    Configuration(String),

    #[error("type error: {0}")]
    Type(#[from] lmadapt_types::TypeError),

    #[error("timeout")]
    Timeout,
}

/// Judge result type alias.
pub type Result<T> = std::result::Result<T, JudgeError>;
