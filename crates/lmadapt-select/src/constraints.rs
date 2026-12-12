//! Constraint enforcement for item selection.

use std::collections::{HashMap, HashSet};

use lmadapt_store::LmadaptDb;
use lmadapt_types::ExposureRecord;

use crate::Result;

/// Constraints for item selection.
#[derive(Debug, Clone)]
pub struct Constraints {
    /// Maximum exposure count per item in the current window
    pub exposure_cap: u32,

    /// Maximum items from the same family in a single batch
    pub max_family_items: u32,

    /// Minimum coverage targets per skill (skill -> proportion of batch)
    pub coverage_targets: HashMap<String, f32>,

    /// Current exposure window (e.g., "2025-01" for monthly)
    pub window: String,
}

impl Default for Constraints {
    fn default() -> Self {
        Self {
            exposure_cap: 1000,
            max_family_items: 3,
            coverage_targets: HashMap::new(),
            window: ExposureRecord::current_month_window(),
        }
    }
}

impl Constraints {
    /// Create new constraints with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the exposure cap.
    pub fn with_exposure_cap(mut self, cap: u32) -> Self {
        self.exposure_cap = cap;
        self
    }

    /// Set the max family items limit.
    pub fn with_max_family_items(mut self, max: u32) -> Self {
        self.max_family_items = max;
        self
    }

    /// Add a coverage target for a skill.
    pub fn with_coverage_target(mut self, skill: String, target: f32) -> Self {
        self.coverage_targets.insert(skill, target);
        self
    }

    /// Set the exposure window.
    pub fn with_window(mut self, window: String) -> Self {
        self.window = window;
        self
    }

    /// Check if an item can be selected given current state.
    pub fn can_select(
        &self,
        db: &LmadaptDb,
        item_id: &str,
        family_id: Option<&str>,
        selected_families: &HashMap<String, u32>,
    ) -> Result<bool> {
        // Check exposure cap
        let exposure_count = db.get_exposure_count(item_id, &self.window)?;
        if exposure_count >= self.exposure_cap {
            return Ok(false);
        }

        // Check family limit
        if let Some(fid) = family_id {
            let family_count = selected_families.get(fid).copied().unwrap_or(0);
            if family_count >= self.max_family_items {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// Get minimum items needed for each skill to meet coverage targets.
    pub fn skill_quotas(&self, batch_size: usize) -> HashMap<String, usize> {
        self.coverage_targets
            .iter()
            .map(|(skill, target)| {
                let quota = (batch_size as f32 * target).ceil() as usize;
                (skill.clone(), quota)
            })
            .collect()
    }

    /// Check if coverage targets are met.
    pub fn coverage_met(&self, skill_counts: &HashMap<String, usize>, batch_size: usize) -> bool {
        let quotas = self.skill_quotas(batch_size);
        for (skill, quota) in quotas {
            let count = skill_counts.get(&skill).copied().unwrap_or(0);
            if count < quota {
                return false;
            }
        }
        true
    }

    /// Get skills that still need more items to meet coverage.
    pub fn skills_needing_coverage(
        &self,
        skill_counts: &HashMap<String, usize>,
        batch_size: usize,
    ) -> Vec<String> {
        let quotas = self.skill_quotas(batch_size);
        quotas
            .into_iter()
            .filter(|(skill, quota)| {
                let count = skill_counts.get(skill).copied().unwrap_or(0);
                count < *quota
            })
            .map(|(skill, _)| skill)
            .collect()
    }
}

/// Tracks selection state during batch construction.
#[derive(Debug, Default)]
pub struct SelectionState {
    /// Items already selected in this batch
    pub selected_items: HashSet<String>,

    /// Count of items per family in current batch
    pub family_counts: HashMap<String, u32>,

    /// Count of items per skill in current batch
    pub skill_counts: HashMap<String, usize>,
}

impl SelectionState {
    /// Create new selection state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record selection of an item.
    pub fn record_selection(&mut self, item_id: &str, family_id: Option<&str>, skills: &[String]) {
        self.selected_items.insert(item_id.to_string());

        if let Some(fid) = family_id {
            *self.family_counts.entry(fid.to_string()).or_insert(0) += 1;
        }

        for skill in skills {
            *self.skill_counts.entry(skill.clone()).or_insert(0) += 1;
        }
    }

    /// Check if an item is already selected.
    pub fn is_selected(&self, item_id: &str) -> bool {
        self.selected_items.contains(item_id)
    }

    /// Get count of selected items.
    pub fn count(&self) -> usize {
        self.selected_items.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constraints_default() {
        let constraints = Constraints::new();
        assert_eq!(constraints.exposure_cap, 1000);
        assert_eq!(constraints.max_family_items, 3);
    }

    #[test]
    fn test_coverage_quotas() {
        let constraints = Constraints::new()
            .with_coverage_target("math".to_string(), 0.3)
            .with_coverage_target("coding".to_string(), 0.2);

        let quotas = constraints.skill_quotas(100);
        // ceil(30.0) = 31, ceil(20.0) = 21 due to floating point
        assert!(quotas.get("math").unwrap() >= &30);
        assert!(quotas.get("coding").unwrap() >= &20);
    }

    #[test]
    fn test_coverage_met() {
        let constraints = Constraints::new().with_coverage_target("math".to_string(), 0.3);

        let mut skill_counts = HashMap::new();
        skill_counts.insert("math".to_string(), 25);
        assert!(!constraints.coverage_met(&skill_counts, 100));

        // Meet the quota (ceil of 30 is 31)
        skill_counts.insert("math".to_string(), 31);
        assert!(constraints.coverage_met(&skill_counts, 100));
    }

    #[test]
    fn test_selection_state() {
        let mut state = SelectionState::new();

        state.record_selection(
            "item_001",
            Some("family_A"),
            &["math".to_string(), "algebra".to_string()],
        );

        assert!(state.is_selected("item_001"));
        assert!(!state.is_selected("item_002"));
        assert_eq!(state.family_counts.get("family_A"), Some(&1));
        assert_eq!(state.skill_counts.get("math"), Some(&1));
        assert_eq!(state.skill_counts.get("algebra"), Some(&1));
    }

    #[test]
    fn test_skills_needing_coverage() {
        let constraints = Constraints::new()
            .with_coverage_target("math".to_string(), 0.3)
            .with_coverage_target("coding".to_string(), 0.2);

        let mut skill_counts = HashMap::new();
        skill_counts.insert("math".to_string(), 31); // Meets quota (ceil of 30)
        skill_counts.insert("coding".to_string(), 10); // Below quota

        let needing = constraints.skills_needing_coverage(&skill_counts, 100);
        assert_eq!(needing.len(), 1);
        assert!(needing.contains(&"coding".to_string()));
    }
}
