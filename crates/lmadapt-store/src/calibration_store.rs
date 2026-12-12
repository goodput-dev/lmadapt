//! Calibration record storage operations.

use lmadapt_types::{ArchivedCalibrationRecord, CalibrationRecord};
use rkyv::rancor;

use crate::{LmadaptDb, Result, StoreError};

impl LmadaptDb {
    /// Insert or update a calibration record.
    pub fn insert_calibration(&self, record: &CalibrationRecord) -> Result<()> {
        record.validate().map_err(StoreError::Type)?;

        let bytes = record.to_bytes().map_err(StoreError::Type)?;
        self.calibration
            .insert(record.item_id.as_bytes(), bytes.as_slice())?;
        Ok(())
    }

    /// Get calibration record by item ID.
    pub fn get_calibration(&self, item_id: &str) -> Result<Option<sled::IVec>> {
        Ok(self.calibration.get(item_id.as_bytes())?)
    }

    /// Get calibration record and deserialize to owned CalibrationRecord.
    pub fn get_calibration_owned(&self, item_id: &str) -> Result<Option<CalibrationRecord>> {
        match self.calibration.get(item_id.as_bytes())? {
            Some(bytes) => {
                let archived = rkyv::access::<ArchivedCalibrationRecord, rancor::Error>(&bytes)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                let record: CalibrationRecord =
                    rkyv::deserialize::<CalibrationRecord, rancor::Error>(archived)
                        .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                Ok(Some(record))
            }
            None => Ok(None),
        }
    }

    /// Delete calibration record.
    pub fn delete_calibration(&self, item_id: &str) -> Result<bool> {
        Ok(self.calibration.remove(item_id.as_bytes())?.is_some())
    }

    /// Get or create calibration record with default values.
    pub fn get_or_create_calibration(&self, item_id: &str) -> Result<CalibrationRecord> {
        match self.get_calibration_owned(item_id)? {
            Some(record) => Ok(record),
            None => {
                let record = CalibrationRecord::new(item_id.to_string());
                self.insert_calibration(&record)?;
                Ok(record)
            }
        }
    }

    /// Update calibration from new estimates.
    pub fn update_calibration(
        &self,
        item_id: &str,
        difficulty: f32,
        discrimination: f32,
        support: u32,
        difficulty_se: f32,
        discrimination_se: f32,
    ) -> Result<()> {
        let record = CalibrationRecord::from_estimates(
            item_id.to_string(),
            difficulty,
            discrimination,
            support,
            difficulty_se,
            discrimination_se,
        );
        self.insert_calibration(&record)
    }

    /// Get all calibration records for items with reliable estimates.
    pub fn reliable_calibrations(&self, min_support: u32, max_se: f32) -> Result<Vec<String>> {
        let mut item_ids = Vec::new();

        for result in self.calibration.iter() {
            let (key, value) = result?;
            if let Ok(record) = rkyv::access::<ArchivedCalibrationRecord, rancor::Error>(&value) {
                if record.support >= min_support
                    && record.difficulty_se <= max_se
                    && record.discrimination_se <= max_se
                {
                    item_ids.push(String::from_utf8_lossy(&key).to_string());
                }
            }
        }

        Ok(item_ids)
    }

    /// Get difficulty for an item (returns default if not calibrated).
    pub fn get_difficulty(&self, item_id: &str) -> Result<f32> {
        match self.get_calibration_owned(item_id)? {
            Some(record) => Ok(record.difficulty),
            None => Ok(0.0), // Default difficulty
        }
    }

    /// Get discrimination for an item (returns default if not calibrated).
    pub fn get_discrimination(&self, item_id: &str) -> Result<f32> {
        match self.get_calibration_owned(item_id)? {
            Some(record) => Ok(record.discrimination),
            None => Ok(1.0), // Default discrimination
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_get_calibration() {
        let db = LmadaptDb::open_temp().unwrap();

        let record =
            CalibrationRecord::from_estimates("item_001".to_string(), 0.5, 1.2, 100, 0.1, 0.15);

        db.insert_calibration(&record).unwrap();

        let retrieved = db.get_calibration_owned("item_001").unwrap().unwrap();
        assert_eq!(retrieved.item_id, "item_001");
        assert_eq!(retrieved.difficulty, 0.5);
        assert_eq!(retrieved.discrimination, 1.2);
    }

    #[test]
    fn test_get_or_create() {
        let db = LmadaptDb::open_temp().unwrap();

        // First call creates with defaults
        let record = db.get_or_create_calibration("item_001").unwrap();
        assert_eq!(record.item_id, "item_001");
        assert_eq!(record.difficulty, 0.0);
        assert_eq!(record.discrimination, 1.0);

        // Update
        db.update_calibration("item_001", 0.5, 1.2, 100, 0.1, 0.15)
            .unwrap();

        // Second call retrieves updated
        let record = db.get_or_create_calibration("item_001").unwrap();
        assert_eq!(record.difficulty, 0.5);
    }

    #[test]
    fn test_reliable_calibrations() {
        let db = LmadaptDb::open_temp().unwrap();

        // Reliable
        db.insert_calibration(&CalibrationRecord::from_estimates(
            "item_001".to_string(),
            0.5,
            1.2,
            100,
            0.1,
            0.1,
        ))
        .unwrap();

        // Not enough support
        db.insert_calibration(&CalibrationRecord::from_estimates(
            "item_002".to_string(),
            0.5,
            1.2,
            10,
            0.1,
            0.1,
        ))
        .unwrap();

        // High SE
        db.insert_calibration(&CalibrationRecord::from_estimates(
            "item_003".to_string(),
            0.5,
            1.2,
            100,
            0.5,
            0.1,
        ))
        .unwrap();

        let reliable = db.reliable_calibrations(50, 0.2).unwrap();
        assert_eq!(reliable.len(), 1);
        assert_eq!(reliable[0], "item_001");
    }

    #[test]
    fn test_get_difficulty_default() {
        let db = LmadaptDb::open_temp().unwrap();

        // No calibration exists
        let difficulty = db.get_difficulty("item_001").unwrap();
        assert_eq!(difficulty, 0.0);

        // After calibration
        db.update_calibration("item_001", 0.5, 1.2, 100, 0.1, 0.15)
            .unwrap();
        let difficulty = db.get_difficulty("item_001").unwrap();
        assert_eq!(difficulty, 0.5);
    }
}
