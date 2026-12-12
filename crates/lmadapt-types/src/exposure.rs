//! ExposureRecord for tracking item usage and enforcing caps.

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

use crate::{Result, TypeError};

/// Tracks exposure count for items and families within a time window.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct ExposureRecord {
    /// Reference to the item
    pub item_id: String,

    /// Optional reference to the item family
    pub family_id: Option<String>,

    /// Number of times this item was selected
    pub exposures: u32,

    /// Time window for this count (e.g., "2025-01" for monthly)
    pub window: String,

    /// Unix timestamp of first exposure in window
    pub first_exposure: i64,

    /// Unix timestamp of last exposure in window
    pub last_exposure: i64,
}

impl ExposureRecord {
    /// Create a new exposure record
    pub fn new(item_id: String, family_id: Option<String>, window: String) -> Self {
        let now = chrono::Utc::now().timestamp();
        Self {
            item_id,
            family_id,
            exposures: 0,
            window,
            first_exposure: now,
            last_exposure: now,
        }
    }

    /// Increment the exposure count
    pub fn increment(&mut self) {
        self.exposures += 1;
        self.last_exposure = chrono::Utc::now().timestamp();
    }

    /// Check if the item has exceeded the exposure cap
    pub fn exceeds_cap(&self, cap: u32) -> bool {
        self.exposures >= cap
    }

    /// Get exposure rate (exposures per day since first exposure)
    pub fn daily_rate(&self) -> f32 {
        let duration_secs = (self.last_exposure - self.first_exposure).max(1) as f32;
        let duration_days = duration_secs / 86400.0;
        self.exposures as f32 / duration_days.max(1.0)
    }

    /// Validate the exposure record
    pub fn validate(&self) -> Result<()> {
        if self.item_id.is_empty() {
            return Err(TypeError::Validation("item_id is required".to_string()));
        }
        if self.window.is_empty() {
            return Err(TypeError::Validation("window is required".to_string()));
        }
        Ok(())
    }

    /// Serialize to rkyv bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|v| v.to_vec())
            .map_err(|e| TypeError::Serialization(e.to_string()))
    }

    /// Generate the storage key for this record
    pub fn storage_key(&self) -> String {
        format!("{}:{}", self.item_id, self.window)
    }

    /// Generate a window string for the current month
    pub fn current_month_window() -> String {
        chrono::Utc::now().format("%Y-%m").to_string()
    }

    /// Generate a window string for the current week
    pub fn current_week_window() -> String {
        let now = chrono::Utc::now();
        format!("{}-W{:02}", now.format("%Y"), now.format("%W"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exposure_record_creation() {
        let record = ExposureRecord::new(
            "item_001".to_string(),
            Some("family_001".to_string()),
            "2025-01".to_string(),
        );

        assert_eq!(record.exposures, 0);
        assert!(!record.exceeds_cap(100));
    }

    #[test]
    fn test_exposure_increment() {
        let mut record = ExposureRecord::new("item_001".to_string(), None, "2025-01".to_string());

        record.increment();
        record.increment();
        record.increment();

        assert_eq!(record.exposures, 3);
    }

    #[test]
    fn test_exposure_cap() {
        let mut record = ExposureRecord::new("item_001".to_string(), None, "2025-01".to_string());

        for _ in 0..100 {
            record.increment();
        }

        assert!(record.exceeds_cap(100));
        assert!(!record.exceeds_cap(101));
    }

    #[test]
    fn test_storage_key() {
        let record = ExposureRecord::new("item_001".to_string(), None, "2025-01".to_string());

        assert_eq!(record.storage_key(), "item_001:2025-01");
    }

    #[test]
    fn test_serialization_roundtrip() {
        let mut record = ExposureRecord::new(
            "item_001".to_string(),
            Some("family_001".to_string()),
            "2025-01".to_string(),
        );
        record.increment();

        let bytes = record.to_bytes().unwrap();
        let archived = rkyv::access::<ArchivedExposureRecord, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.item_id.as_str(), "item_001");
        assert_eq!(archived.exposures, 1);
    }
}
