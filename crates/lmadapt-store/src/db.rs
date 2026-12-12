//! Main database struct with all sled trees.

use std::path::Path;

use crate::Result;

/// Main database handle containing all sled trees.
///
/// ## Tree Organization
///
/// - `items`: item_id -> Item (rkyv bytes)
/// - `items_by_skill`: skill:item_id -> () (index)
/// - `items_by_family`: family_id:item_id -> () (index)
/// - `attempts`: attempt_id -> Attempt (rkyv bytes)
/// - `attempts_by_item`: item_id:attempt_id -> () (index)
/// - `attempts_by_model`: model_id:checkpoint_id:attempt_id -> () (index)
/// - `competence`: model_id:checkpoint_id -> CompetenceState (rkyv bytes)
/// - `exposure`: item_id:window -> ExposureRecord (rkyv bytes)
/// - `calibration`: item_id -> CalibrationRecord (rkyv bytes)
pub struct LmadaptDb {
    #[allow(dead_code)]
    pub(crate) db: sled::Db,

    // Item storage
    pub(crate) items: sled::Tree,
    pub(crate) items_by_skill: sled::Tree,
    pub(crate) items_by_family: sled::Tree,

    // Attempt storage
    pub(crate) attempts: sled::Tree,
    pub(crate) attempts_by_item: sled::Tree,
    pub(crate) attempts_by_model: sled::Tree,

    // Model state storage
    pub(crate) competence: sled::Tree,

    // Usage tracking
    pub(crate) exposure: sled::Tree,

    // Item calibration
    pub(crate) calibration: sled::Tree,
}

// sled types do not implement Debug; we surface the open trees by name so
// the type still satisfies `missing_debug_implementations`.
impl std::fmt::Debug for LmadaptDb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LmadaptDb")
            .field("trees", &self.db.tree_names().len())
            .finish_non_exhaustive()
    }
}

impl LmadaptDb {
    /// Open or create a database at the given path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db = sled::open(path)?;

        Ok(Self {
            items: db.open_tree("items")?,
            items_by_skill: db.open_tree("items_by_skill")?,
            items_by_family: db.open_tree("items_by_family")?,
            attempts: db.open_tree("attempts")?,
            attempts_by_item: db.open_tree("attempts_by_item")?,
            attempts_by_model: db.open_tree("attempts_by_model")?,
            competence: db.open_tree("competence")?,
            exposure: db.open_tree("exposure")?,
            calibration: db.open_tree("calibration")?,
            db,
        })
    }

    /// Open a temporary in-memory database (useful for testing).
    pub fn open_temp() -> Result<Self> {
        let db = sled::Config::new().temporary(true).open()?;

        Ok(Self {
            items: db.open_tree("items")?,
            items_by_skill: db.open_tree("items_by_skill")?,
            items_by_family: db.open_tree("items_by_family")?,
            attempts: db.open_tree("attempts")?,
            attempts_by_item: db.open_tree("attempts_by_item")?,
            attempts_by_model: db.open_tree("attempts_by_model")?,
            competence: db.open_tree("competence")?,
            exposure: db.open_tree("exposure")?,
            calibration: db.open_tree("calibration")?,
            db,
        })
    }

    /// Flush all pending writes to disk.
    pub fn flush(&self) -> Result<()> {
        self.db.flush()?;
        Ok(())
    }

    /// Get database statistics.
    pub fn stats(&self) -> DbStats {
        DbStats {
            items_count: self.items.len(),
            attempts_count: self.attempts.len(),
            competence_count: self.competence.len(),
            exposure_count: self.exposure.len(),
            calibration_count: self.calibration.len(),
            size_on_disk: self.db.size_on_disk().unwrap_or(0),
        }
    }
}

/// Database statistics.
#[derive(Debug, Clone)]
pub struct DbStats {
    pub items_count: usize,
    pub attempts_count: usize,
    pub competence_count: usize,
    pub exposure_count: usize,
    pub calibration_count: usize,
    pub size_on_disk: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_temp() {
        let db = LmadaptDb::open_temp().unwrap();
        let stats = db.stats();
        assert_eq!(stats.items_count, 0);
        assert_eq!(stats.attempts_count, 0);
    }
}
