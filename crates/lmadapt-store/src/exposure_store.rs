//! Exposure record storage operations.

use lmadapt_types::{ArchivedExposureRecord, ExposureRecord};
use rkyv::rancor;

use crate::{LmadaptDb, Result, StoreError};

impl LmadaptDb {
    /// Insert or update an exposure record.
    pub fn insert_exposure(&self, record: &ExposureRecord) -> Result<()> {
        record.validate().map_err(StoreError::Type)?;

        let bytes = record.to_bytes().map_err(StoreError::Type)?;
        let key = record.storage_key();

        self.exposure.insert(key.as_bytes(), bytes.as_slice())?;
        Ok(())
    }

    /// Get exposure record by item ID and window.
    pub fn get_exposure(&self, item_id: &str, window: &str) -> Result<Option<sled::IVec>> {
        let key = format!("{}:{}", item_id, window);
        Ok(self.exposure.get(key.as_bytes())?)
    }

    /// Get exposure record and deserialize to owned ExposureRecord.
    pub fn get_exposure_owned(
        &self,
        item_id: &str,
        window: &str,
    ) -> Result<Option<ExposureRecord>> {
        let key = format!("{}:{}", item_id, window);
        match self.exposure.get(key.as_bytes())? {
            Some(bytes) => {
                let archived = rkyv::access::<ArchivedExposureRecord, rancor::Error>(&bytes)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                let record: ExposureRecord =
                    rkyv::deserialize::<ExposureRecord, rancor::Error>(archived)
                        .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                Ok(Some(record))
            }
            None => Ok(None),
        }
    }

    /// Get or create an exposure record for the current month.
    pub fn get_or_create_monthly_exposure(
        &self,
        item_id: &str,
        family_id: Option<String>,
    ) -> Result<ExposureRecord> {
        let window = ExposureRecord::current_month_window();
        self.get_or_create_exposure(item_id, family_id, &window)
    }

    /// Get or create an exposure record.
    pub fn get_or_create_exposure(
        &self,
        item_id: &str,
        family_id: Option<String>,
        window: &str,
    ) -> Result<ExposureRecord> {
        match self.get_exposure_owned(item_id, window)? {
            Some(record) => Ok(record),
            None => {
                let record =
                    ExposureRecord::new(item_id.to_string(), family_id, window.to_string());
                self.insert_exposure(&record)?;
                Ok(record)
            }
        }
    }

    /// Increment exposure count for an item.
    pub fn increment_exposure(&self, item_id: &str, window: &str) -> Result<u32> {
        let key = format!("{}:{}", item_id, window);

        // Get existing record or create new one
        let mut record = match self.get_exposure_owned(item_id, window)? {
            Some(r) => r,
            None => ExposureRecord::new(item_id.to_string(), None, window.to_string()),
        };

        record.increment();
        let new_count = record.exposures;

        let bytes = record.to_bytes().map_err(StoreError::Type)?;
        self.exposure.insert(key.as_bytes(), bytes.as_slice())?;

        Ok(new_count)
    }

    /// Increment exposure for the current month.
    pub fn increment_monthly_exposure(&self, item_id: &str) -> Result<u32> {
        let window = ExposureRecord::current_month_window();
        self.increment_exposure(item_id, &window)
    }

    /// Check if an item has exceeded its exposure cap for a window.
    pub fn exceeds_cap(&self, item_id: &str, window: &str, cap: u32) -> Result<bool> {
        match self.get_exposure_owned(item_id, window)? {
            Some(record) => Ok(record.exceeds_cap(cap)),
            None => Ok(false),
        }
    }

    /// Get exposure count for an item in a window.
    pub fn get_exposure_count(&self, item_id: &str, window: &str) -> Result<u32> {
        match self.get_exposure_owned(item_id, window)? {
            Some(record) => Ok(record.exposures),
            None => Ok(0),
        }
    }

    /// Get all exposure records for an item (across all windows).
    pub fn exposures_for_item(&self, item_id: &str) -> Result<Vec<ExposureRecord>> {
        let prefix = format!("{}:", item_id);
        let mut records = Vec::new();

        for result in self.exposure.scan_prefix(prefix.as_bytes()) {
            let (_key, value) = result?;
            if let Ok(archived) = rkyv::access::<ArchivedExposureRecord, rancor::Error>(&value) {
                if let Ok(record) = rkyv::deserialize::<ExposureRecord, rancor::Error>(archived) {
                    records.push(record);
                }
            }
        }

        Ok(records)
    }

    /// Get total exposures for an item across all windows.
    pub fn total_exposures(&self, item_id: &str) -> Result<u32> {
        let records = self.exposures_for_item(item_id)?;
        Ok(records.iter().map(|r| r.exposures).sum())
    }

    /// Delete exposure record.
    pub fn delete_exposure(&self, item_id: &str, window: &str) -> Result<bool> {
        let key = format!("{}:{}", item_id, window);
        Ok(self.exposure.remove(key.as_bytes())?.is_some())
    }

    /// Get items that are below their exposure cap for a window.
    pub fn items_below_cap(&self, window: &str, cap: u32) -> Result<Vec<String>> {
        let suffix = format!(":{}", window);
        let mut item_ids = Vec::new();

        for result in self.exposure.iter() {
            let (key, value) = result?;
            let key_str = String::from_utf8_lossy(&key);

            if key_str.ends_with(&suffix) {
                if let Ok(record) = rkyv::access::<ArchivedExposureRecord, rancor::Error>(&value) {
                    if record.exposures < cap {
                        item_ids.push(record.item_id.as_str().to_string());
                    }
                }
            }
        }

        Ok(item_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_get_exposure() {
        let db = LmadaptDb::open_temp().unwrap();

        let record = ExposureRecord::new(
            "item_001".to_string(),
            Some("family_A".to_string()),
            "2025-01".to_string(),
        );

        db.insert_exposure(&record).unwrap();

        let retrieved = db
            .get_exposure_owned("item_001", "2025-01")
            .unwrap()
            .unwrap();
        assert_eq!(retrieved.item_id, "item_001");
        assert_eq!(retrieved.exposures, 0);
    }

    #[test]
    fn test_increment_exposure() {
        let db = LmadaptDb::open_temp().unwrap();

        let count1 = db.increment_exposure("item_001", "2025-01").unwrap();
        assert_eq!(count1, 1);

        let count2 = db.increment_exposure("item_001", "2025-01").unwrap();
        assert_eq!(count2, 2);

        let count3 = db.increment_exposure("item_001", "2025-01").unwrap();
        assert_eq!(count3, 3);
    }

    #[test]
    fn test_exceeds_cap() {
        let db = LmadaptDb::open_temp().unwrap();

        for _ in 0..10 {
            db.increment_exposure("item_001", "2025-01").unwrap();
        }

        assert!(!db.exceeds_cap("item_001", "2025-01", 11).unwrap());
        assert!(db.exceeds_cap("item_001", "2025-01", 10).unwrap());
        assert!(db.exceeds_cap("item_001", "2025-01", 5).unwrap());
    }

    #[test]
    fn test_exposures_for_item() {
        let db = LmadaptDb::open_temp().unwrap();

        db.increment_exposure("item_001", "2025-01").unwrap();
        db.increment_exposure("item_001", "2025-01").unwrap();
        db.increment_exposure("item_001", "2025-02").unwrap();

        let records = db.exposures_for_item("item_001").unwrap();
        assert_eq!(records.len(), 2);

        let total = db.total_exposures("item_001").unwrap();
        assert_eq!(total, 3);
    }

    #[test]
    fn test_get_or_create() {
        let db = LmadaptDb::open_temp().unwrap();

        // First call creates
        let record = db
            .get_or_create_exposure("item_001", Some("family_A".to_string()), "2025-01")
            .unwrap();
        assert_eq!(record.exposures, 0);

        // Increment
        db.increment_exposure("item_001", "2025-01").unwrap();

        // Second call retrieves
        let record = db
            .get_or_create_exposure("item_001", Some("family_A".to_string()), "2025-01")
            .unwrap();
        assert_eq!(record.exposures, 1);
    }
}
