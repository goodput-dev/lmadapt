//! CalibrationRecord for tracking item parameter estimation.

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

use crate::{Result, TypeError};

/// Tracks item calibration across checkpoints.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct CalibrationRecord {
    /// Reference to the item
    pub item_id: String,

    /// Estimated difficulty (IRT b parameter)
    pub difficulty: f32,

    /// Estimated discrimination (IRT a parameter)
    pub discrimination: f32,

    /// Number of attempts used in calibration
    pub support: u32,

    /// Standard error of difficulty estimate
    pub difficulty_se: f32,

    /// Standard error of discrimination estimate
    pub discrimination_se: f32,

    /// Unix timestamp of last update
    pub last_updated: i64,
}

impl CalibrationRecord {
    /// Create a new calibration record with default values
    pub fn new(item_id: String) -> Self {
        Self {
            item_id,
            difficulty: 0.0,
            discrimination: 1.0,
            support: 0,
            difficulty_se: f32::MAX,
            discrimination_se: f32::MAX,
            last_updated: chrono::Utc::now().timestamp(),
        }
    }

    /// Create from estimated parameters
    pub fn from_estimates(
        item_id: String,
        difficulty: f32,
        discrimination: f32,
        support: u32,
        difficulty_se: f32,
        discrimination_se: f32,
    ) -> Self {
        Self {
            item_id,
            difficulty,
            discrimination,
            support,
            difficulty_se,
            discrimination_se,
            last_updated: chrono::Utc::now().timestamp(),
        }
    }

    /// Check if calibration is reliable (enough support and low SE)
    pub fn is_reliable(&self, min_support: u32, max_se: f32) -> bool {
        self.support >= min_support
            && self.difficulty_se <= max_se
            && self.discrimination_se <= max_se
    }

    /// Validate the calibration record
    pub fn validate(&self) -> Result<()> {
        if self.item_id.is_empty() {
            return Err(TypeError::Validation("item_id is required".to_string()));
        }
        if self.discrimination <= 0.0 {
            return Err(TypeError::Validation(
                "discrimination must be positive".to_string(),
            ));
        }
        if self.difficulty_se < 0.0 || self.discrimination_se < 0.0 {
            return Err(TypeError::Validation(
                "standard errors must be non-negative".to_string(),
            ));
        }
        Ok(())
    }

    /// Serialize to rkyv bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|v| v.to_vec())
            .map_err(|e| TypeError::Serialization(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calibration_record_creation() {
        let record =
            CalibrationRecord::from_estimates("item_001".to_string(), 0.5, 1.2, 100, 0.1, 0.15);

        assert_eq!(record.item_id, "item_001");
        assert_eq!(record.difficulty, 0.5);
        assert_eq!(record.discrimination, 1.2);
        assert!(record.is_reliable(50, 0.2));
        assert!(!record.is_reliable(200, 0.2));
    }

    #[test]
    fn test_calibration_validation() {
        let mut record = CalibrationRecord::new("item_001".to_string());
        assert!(record.validate().is_ok());

        record.discrimination = 0.0;
        assert!(record.validate().is_err());
    }

    #[test]
    fn test_calibration_serialization_roundtrip() {
        let record =
            CalibrationRecord::from_estimates("item_001".to_string(), 0.5, 1.2, 100, 0.1, 0.15);

        let bytes = record.to_bytes().unwrap();
        let archived =
            rkyv::access::<ArchivedCalibrationRecord, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.item_id.as_str(), "item_001");
        assert_eq!(archived.difficulty, 0.5);
    }
}
