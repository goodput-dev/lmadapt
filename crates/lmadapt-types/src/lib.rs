//! Core data types for lmadapt with zero-copy serialization via rkyv.
//!
//! This crate defines all the fundamental types used across lmadapt:
//! - [`Item`]: A task/prompt with metadata
//! - [`Attempt`]: A model's response to an item
//! - [`JudgeDecision`]: Structured output from the judge layer
//! - [`CompetenceState`]: Per-skill ability estimates with uncertainty
//! - [`PolicyConfig`]: Selection policy parameters
//! - [`CalibrationRecord`]: Item calibration data
//! - [`ExposureRecord`]: Exposure tracking for caps

pub mod attempt;
pub mod calibration;
pub mod competence;
pub mod exposure;
pub mod irt;
pub mod item;
pub mod mmle;
pub mod policy;

pub use attempt::{
    ArchivedAttempt, ArchivedDecision, ArchivedJudgeDecision, Attempt, Decision, JudgeDecision,
};
pub use calibration::{ArchivedCalibrationRecord, CalibrationRecord};
pub use competence::{
    ArchivedCompetenceState, ArchivedSkillEstimate, CompetenceState, SkillEstimate,
};
pub use exposure::{ArchivedExposureRecord, ExposureRecord};
pub use irt::{
    fit_theta_map_2pl, logit_clamped, predict_2pl, sigmoid, FitStatus, Response2pl, LOGIT_CLAMP_EPS,
};
pub use item::{
    ArchivedEvalType, ArchivedItem, ArchivedItemFamily, ArchivedItemFormat, ArchivedItemSplit,
    EvalType, Item, ItemFamily, ItemFormat, ItemSplit, ItemUpdate,
};
pub use mmle::{
    compute_diagnostics_2pl, fit_mmle_2pl, ItemDiagnostics, MmleConfig, MmleResult, ResponseRow,
};
pub use policy::{ArchivedMixture, ArchivedPolicyConfig, Mixture, PolicyConfig};

/// Error types for lmadapt-types
#[derive(Debug, thiserror::Error)]
pub enum TypeError {
    #[error("validation error: {0}")]
    Validation(String),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("deserialization error: {0}")]
    Deserialization(String),
}

pub type Result<T> = std::result::Result<T, TypeError>;
