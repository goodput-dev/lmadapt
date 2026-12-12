//! Python bindings for lmadapt.
//!
//! This crate provides PyO3-based bindings for using lmadapt from Python.

mod judge;
mod select;
mod store;
mod types;

use pyo3::prelude::*;

use judge::PyJudgeRegistry;
use select::{PySelectionPolicy, PySelectionResult};
use store::{PyDbStats, PyItemStore};
use types::{PyAttempt, PyCompetenceState, PyItem, PyItemUpdate, PyJudgeDecision, PySkillEstimate};

/// Native Python module for lmadapt.
#[pymodule]
fn _lmadapt_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // Types
    m.add_class::<PyItem>()?;
    m.add_class::<PyItemUpdate>()?;
    m.add_class::<PyAttempt>()?;
    m.add_class::<PyCompetenceState>()?;
    m.add_class::<PyJudgeDecision>()?;
    m.add_class::<PySkillEstimate>()?;

    // Store
    m.add_class::<PyItemStore>()?;
    m.add_class::<PyDbStats>()?;

    // Selection
    m.add_class::<PySelectionPolicy>()?;
    m.add_class::<PySelectionResult>()?;

    // Judge
    m.add_class::<PyJudgeRegistry>()?;

    Ok(())
}
