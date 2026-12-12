//! Storage layer for lmadapt using sled.
//!
//! This crate provides persistent storage for items, attempts, competence states,
//! calibration records, and exposure tracking using sled as the embedded database.
//!
//! ## Design Principles
//!
//! - **Zero-Copy Access**: Uses rkyv's archived types directly from sled bytes
//! - **Secondary Indices**: Prefix-based keys for efficient queries
//! - **ACID Transactions**: Batch operations are atomic
//! - **Sharding Ready**: Key structure supports future sharding

pub mod attempt_store;
pub mod calibration_store;
pub mod competence_store;
pub mod db;
pub mod exposure_store;
pub mod item_store;

pub use attempt_store::AttemptLeak;
pub use db::LmadaptDb;

use thiserror::Error;

/// Store-level error type.
#[derive(Error, Debug)]
pub enum StoreError {
    #[error("sled error: {0}")]
    Sled(#[from] sled::Error),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("deserialization error: {0}")]
    Deserialization(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("validation error: {0}")]
    Validation(String),

    #[error("type error: {0}")]
    Type(#[from] lmadapt_types::TypeError),
}

/// Store result type alias.
pub type Result<T> = std::result::Result<T, StoreError>;
