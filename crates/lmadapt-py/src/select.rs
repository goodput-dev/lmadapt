//! Python wrapper for SelectionPolicy.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use lmadapt_select::{SelectionPolicy, SelectionResult};
use lmadapt_types::{CompetenceState, Mixture, PolicyConfig};

use crate::store::PyItemStore;
use crate::types::PyCompetenceState;

/// Python wrapper for SelectionPolicy.
#[pyclass(name = "SelectionPolicy")]
#[derive(Clone)]
pub struct PySelectionPolicy {
    inner: SelectionPolicy,
}

#[pymethods]
impl PySelectionPolicy {
    /// Create a new selection policy with default settings.
    #[new]
    #[pyo3(signature = (policy_id="default", frontier_low=0.3, frontier_high=0.7))]
    fn new(policy_id: &str, frontier_low: f32, frontier_high: f32) -> Self {
        let config = PolicyConfig::new(policy_id.to_string())
            .with_frontier_band(frontier_low, frontier_high);

        Self {
            inner: SelectionPolicy::new(config),
        }
    }

    /// Create a default policy.
    #[staticmethod]
    fn default_policy() -> Self {
        Self {
            inner: SelectionPolicy::default_policy(),
        }
    }

    /// Set the mixture weights.
    fn with_mixture(&self, frontier: f32, easy: f32, explore: f32) -> Self {
        let mut policy = self.clone();
        policy.inner.config.mixture = Mixture::new(frontier, easy, explore);
        policy
    }

    /// Set a random seed for reproducibility.
    fn with_seed(&self, seed: u64) -> Self {
        Self {
            inner: self.inner.clone().with_seed(seed),
        }
    }

    /// Set the exposure cap.
    fn with_exposure_cap(&self, cap: u32) -> Self {
        let mut policy = self.clone();
        policy.inner.constraints.exposure_cap = cap;
        policy
    }

    /// Set max items from same family.
    fn with_max_family_items(&self, max: u32) -> Self {
        let mut policy = self.clone();
        policy.inner.constraints.max_family_items = max;
        policy
    }

    /// Select a batch of items.
    fn select(
        &self,
        store: &PyItemStore,
        competence: &PyCompetenceState,
        batch_size: usize,
    ) -> PyResult<PySelectionResult> {
        let rust_competence: CompetenceState = competence.clone().into();

        let result = self
            .inner
            .select(&store.inner(), &rust_competence, batch_size)
            .map_err(|e| PyRuntimeError::new_err(format!("Selection failed: {}", e)))?;

        Ok(PySelectionResult::from(result))
    }

    /// Get the frontier band.
    #[getter]
    fn frontier_band(&self) -> (f32, f32) {
        self.inner.config.frontier_band
    }

    /// Get the mixture weights.
    #[getter]
    fn mixture(&self) -> (f32, f32, f32) {
        let m = &self.inner.config.mixture;
        (m.frontier, m.easy, m.explore)
    }

    fn __repr__(&self) -> String {
        format!(
            "SelectionPolicy(frontier={:?}, mixture=({:.1}, {:.1}, {:.1}))",
            self.inner.config.frontier_band,
            self.inner.config.mixture.frontier,
            self.inner.config.mixture.easy,
            self.inner.config.mixture.explore
        )
    }
}

/// Result of a selection operation.
#[pyclass(name = "SelectionResult")]
pub struct PySelectionResult {
    #[pyo3(get)]
    pub item_ids: Vec<String>,

    #[pyo3(get)]
    pub frontier_count: usize,

    #[pyo3(get)]
    pub easy_count: usize,

    #[pyo3(get)]
    pub explore_count: usize,

    skill_distribution: std::collections::HashMap<String, usize>,
}

#[pymethods]
impl PySelectionResult {
    /// Get the number of items selected.
    fn count(&self) -> usize {
        self.item_ids.len()
    }

    /// Check if selection is empty.
    fn is_empty(&self) -> bool {
        self.item_ids.is_empty()
    }

    /// Get skill distribution as a dict.
    fn skill_counts(&self) -> std::collections::HashMap<String, usize> {
        self.skill_distribution.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "SelectionResult(count={}, frontier={}, easy={}, explore={})",
            self.item_ids.len(),
            self.frontier_count,
            self.easy_count,
            self.explore_count
        )
    }

    fn __len__(&self) -> usize {
        self.item_ids.len()
    }
}

impl From<SelectionResult> for PySelectionResult {
    fn from(result: SelectionResult) -> Self {
        Self {
            item_ids: result.item_ids,
            frontier_count: result.frontier_count,
            easy_count: result.easy_count,
            explore_count: result.explore_count,
            skill_distribution: result.skill_distribution,
        }
    }
}
