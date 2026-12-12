//! Python wrapper for ItemStore.

use std::sync::Arc;

use pyo3::exceptions::PyIOError;
use pyo3::prelude::*;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{Attempt, CompetenceState, Item, ItemUpdate};

use crate::types::{PyAttempt, PyCompetenceState, PyItem, PyItemUpdate};

/// Python wrapper for the lmadapt database.
#[pyclass(name = "ItemStore")]
pub struct PyItemStore {
    inner: Arc<LmadaptDb>,
}

#[pymethods]
impl PyItemStore {
    /// Open a database at the given path.
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        let db = LmadaptDb::open(path)
            .map_err(|e| PyIOError::new_err(format!("Failed to open database: {}", e)))?;
        Ok(Self {
            inner: Arc::new(db),
        })
    }

    /// Open a temporary in-memory database.
    #[staticmethod]
    fn open_temp() -> PyResult<Self> {
        let db = LmadaptDb::open_temp()
            .map_err(|e| PyIOError::new_err(format!("Failed to open temp database: {}", e)))?;
        Ok(Self {
            inner: Arc::new(db),
        })
    }

    /// Insert an item into the store.
    fn insert_item(&self, item: PyItem) -> PyResult<()> {
        let rust_item: Item = item.into();
        self.inner
            .insert_item(&rust_item)
            .map_err(|e| PyIOError::new_err(format!("Failed to insert item: {}", e)))
    }

    /// Get an item by ID.
    fn get_item(&self, item_id: &str) -> PyResult<Option<PyItem>> {
        self.inner
            .get_item_owned(item_id)
            .map(|opt| opt.map(PyItem::from))
            .map_err(|e| PyIOError::new_err(format!("Failed to get item: {}", e)))
    }

    /// Delete an item by ID.
    fn delete_item(&self, item_id: &str) -> PyResult<bool> {
        self.inner
            .delete_item(item_id)
            .map_err(|e| PyIOError::new_err(format!("Failed to delete item: {}", e)))
    }

    /// Update an item with partial changes.
    /// Returns the updated item if successful, or None if the item doesn't exist.
    #[pyo3(signature = (item_id, update, updated_by=None))]
    fn update_item(
        &self,
        item_id: &str,
        update: PyItemUpdate,
        updated_by: Option<&str>,
    ) -> PyResult<Option<PyItem>> {
        let rust_update: ItemUpdate = update.into();
        self.inner
            .update_item(item_id, &rust_update, updated_by)
            .map(|opt| opt.map(PyItem::from))
            .map_err(|e| PyIOError::new_err(format!("Failed to update item: {}", e)))
    }

    /// Get all item IDs for a skill.
    fn items_by_skill(&self, skill: &str) -> PyResult<Vec<String>> {
        self.inner
            .items_by_skill(skill)
            .map_err(|e| PyIOError::new_err(format!("Failed to query items: {}", e)))
    }

    /// Get all item IDs for a family.
    fn items_by_family(&self, family_id: &str) -> PyResult<Vec<String>> {
        self.inner
            .items_by_family(family_id)
            .map_err(|e| PyIOError::new_err(format!("Failed to query items: {}", e)))
    }

    /// Get all active item IDs.
    fn active_items(&self) -> PyResult<Vec<String>> {
        self.inner
            .active_items()
            .map_err(|e| PyIOError::new_err(format!("Failed to query items: {}", e)))
    }

    /// Count items in the store.
    fn count_items(&self) -> usize {
        self.inner.count_items()
    }

    /// Insert an attempt.
    fn insert_attempt(&self, attempt: PyAttempt) -> PyResult<()> {
        let rust_attempt: Attempt = attempt.into();
        self.inner
            .insert_attempt(&rust_attempt)
            .map_err(|e| PyIOError::new_err(format!("Failed to insert attempt: {}", e)))
    }

    /// Get an attempt by ID.
    fn get_attempt(&self, attempt_id: &str) -> PyResult<Option<PyAttempt>> {
        self.inner
            .get_attempt_owned(attempt_id)
            .map(|opt| opt.map(PyAttempt::from))
            .map_err(|e| PyIOError::new_err(format!("Failed to get attempt: {}", e)))
    }

    /// Get all attempt IDs for an item.
    fn attempts_by_item(&self, item_id: &str) -> PyResult<Vec<String>> {
        self.inner
            .attempts_by_item(item_id)
            .map_err(|e| PyIOError::new_err(format!("Failed to query attempts: {}", e)))
    }

    /// Get attempts for an item.
    fn get_attempts_for_item(&self, item_id: &str) -> PyResult<Vec<PyAttempt>> {
        self.inner
            .get_attempts_for_item(item_id)
            .map(|attempts| attempts.into_iter().map(PyAttempt::from).collect())
            .map_err(|e| PyIOError::new_err(format!("Failed to get attempts: {}", e)))
    }

    /// Calculate pass rate for an item.
    fn pass_rate_for_item(&self, item_id: &str) -> PyResult<Option<f32>> {
        self.inner
            .pass_rate_for_item(item_id)
            .map_err(|e| PyIOError::new_err(format!("Failed to calculate pass rate: {}", e)))
    }

    /// Count attempts.
    fn count_attempts(&self) -> usize {
        self.inner.count_attempts()
    }

    /// Get or create competence state.
    fn get_competence(&self, model_id: &str, checkpoint_id: &str) -> PyResult<PyCompetenceState> {
        self.inner
            .get_or_create_competence(model_id, checkpoint_id)
            .map(PyCompetenceState::from)
            .map_err(|e| PyIOError::new_err(format!("Failed to get competence: {}", e)))
    }

    /// Save competence state.
    fn save_competence(&self, state: PyCompetenceState) -> PyResult<()> {
        let rust_state: CompetenceState = state.into();
        self.inner
            .insert_competence(&rust_state)
            .map_err(|e| PyIOError::new_err(format!("Failed to save competence: {}", e)))
    }

    /// Update a skill estimate.
    fn update_skill(
        &self,
        model_id: &str,
        checkpoint_id: &str,
        skill: &str,
        mean: f32,
        variance: f32,
        n_attempts: u32,
    ) -> PyResult<()> {
        self.inner
            .update_skill(
                model_id,
                checkpoint_id,
                skill.to_string(),
                mean,
                variance,
                n_attempts,
            )
            .map_err(|e| PyIOError::new_err(format!("Failed to update skill: {}", e)))
    }

    /// Get all checkpoints for a model.
    fn checkpoints_for_model(&self, model_id: &str) -> PyResult<Vec<String>> {
        self.inner
            .checkpoints_for_model(model_id)
            .map_err(|e| PyIOError::new_err(format!("Failed to get checkpoints: {}", e)))
    }

    /// Get all models.
    fn all_models(&self) -> PyResult<Vec<String>> {
        self.inner
            .all_models()
            .map_err(|e| PyIOError::new_err(format!("Failed to get models: {}", e)))
    }

    /// Get exposure count for an item in a window.
    fn get_exposure_count(&self, item_id: &str, window: &str) -> PyResult<u32> {
        self.inner
            .get_exposure_count(item_id, window)
            .map_err(|e| PyIOError::new_err(format!("Failed to get exposure: {}", e)))
    }

    /// Increment exposure for an item.
    fn increment_exposure(&self, item_id: &str, window: &str) -> PyResult<u32> {
        self.inner
            .increment_exposure(item_id, window)
            .map_err(|e| PyIOError::new_err(format!("Failed to increment exposure: {}", e)))
    }

    /// Get total exposures for an item.
    fn total_exposures(&self, item_id: &str) -> PyResult<u32> {
        self.inner
            .total_exposures(item_id)
            .map_err(|e| PyIOError::new_err(format!("Failed to get exposures: {}", e)))
    }

    /// Flush pending writes to disk.
    fn flush(&self) -> PyResult<()> {
        self.inner
            .flush()
            .map_err(|e| PyIOError::new_err(format!("Failed to flush: {}", e)))
    }

    /// Get database statistics.
    fn stats(&self) -> PyResult<PyDbStats> {
        let stats = self.inner.stats();
        Ok(PyDbStats {
            items_count: stats.items_count,
            attempts_count: stats.attempts_count,
            competence_count: stats.competence_count,
            exposure_count: stats.exposure_count,
            calibration_count: stats.calibration_count,
            size_on_disk: stats.size_on_disk,
        })
    }

    fn __repr__(&self) -> String {
        let stats = self.inner.stats();
        format!(
            "ItemStore(items={}, attempts={}, size={}KB)",
            stats.items_count,
            stats.attempts_count,
            stats.size_on_disk / 1024
        )
    }
}

impl PyItemStore {
    pub fn inner(&self) -> Arc<LmadaptDb> {
        self.inner.clone()
    }
}

/// Database statistics.
#[pyclass(name = "DbStats")]
pub struct PyDbStats {
    #[pyo3(get)]
    pub items_count: usize,

    #[pyo3(get)]
    pub attempts_count: usize,

    #[pyo3(get)]
    pub competence_count: usize,

    #[pyo3(get)]
    pub exposure_count: usize,

    #[pyo3(get)]
    pub calibration_count: usize,

    #[pyo3(get)]
    pub size_on_disk: u64,
}

#[pymethods]
impl PyDbStats {
    fn __repr__(&self) -> String {
        format!(
            "DbStats(items={}, attempts={}, size={}KB)",
            self.items_count,
            self.attempts_count,
            self.size_on_disk / 1024
        )
    }
}
