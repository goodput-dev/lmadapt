//! Attempt storage operations.

use lmadapt_types::{ArchivedAttempt, Attempt};
use rkyv::rancor;

use crate::{LmadaptDb, Result, StoreError};

impl LmadaptDb {
    /// Insert an attempt.
    ///
    /// Also updates secondary indices for item and model lookups.
    pub fn insert_attempt(&self, attempt: &Attempt) -> Result<()> {
        attempt.validate().map_err(StoreError::Type)?;

        let bytes = attempt.to_bytes().map_err(StoreError::Type)?;
        let key = attempt.attempt_id.as_bytes();

        self.attempts.insert(key, bytes.as_slice())?;

        // Update item index
        let item_index_key = format!("{}:{}", attempt.item_id, attempt.attempt_id);
        self.attempts_by_item
            .insert(item_index_key.as_bytes(), &[])?;

        // Update model index
        let model_index_key = format!(
            "{}:{}:{}",
            attempt.model_id, attempt.checkpoint_id, attempt.attempt_id
        );
        self.attempts_by_model
            .insert(model_index_key.as_bytes(), &[])?;

        Ok(())
    }

    /// Get an attempt by ID.
    pub fn get_attempt(&self, attempt_id: &str) -> Result<Option<sled::IVec>> {
        Ok(self.attempts.get(attempt_id.as_bytes())?)
    }

    /// Get an attempt by ID and deserialize to owned Attempt.
    pub fn get_attempt_owned(&self, attempt_id: &str) -> Result<Option<Attempt>> {
        match self.attempts.get(attempt_id.as_bytes())? {
            Some(bytes) => {
                let archived = rkyv::access::<ArchivedAttempt, rancor::Error>(&bytes)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                let attempt: Attempt = rkyv::deserialize::<Attempt, rancor::Error>(archived)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                Ok(Some(attempt))
            }
            None => Ok(None),
        }
    }

    /// Delete an attempt by ID.
    pub fn delete_attempt(&self, attempt_id: &str) -> Result<bool> {
        let key = attempt_id.as_bytes();

        if let Some(old_bytes) = self.attempts.get(key)? {
            if let Ok(old_attempt) = rkyv::access::<ArchivedAttempt, rancor::Error>(&old_bytes) {
                // Remove item index
                let item_index_key = format!("{}:{}", old_attempt.item_id.as_str(), attempt_id);
                self.attempts_by_item.remove(item_index_key.as_bytes())?;

                // Remove model index
                let model_index_key = format!(
                    "{}:{}:{}",
                    old_attempt.model_id.as_str(),
                    old_attempt.checkpoint_id.as_str(),
                    attempt_id
                );
                self.attempts_by_model.remove(model_index_key.as_bytes())?;
            }
            self.attempts.remove(key)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Get all attempt IDs for an item.
    pub fn attempts_by_item(&self, item_id: &str) -> Result<Vec<String>> {
        let prefix = format!("{}:", item_id);
        let mut attempt_ids = Vec::new();

        for result in self.attempts_by_item.scan_prefix(prefix.as_bytes()) {
            let (key, _) = result?;
            if let Some(attempt_id) = String::from_utf8_lossy(&key)
                .strip_prefix(&prefix)
                .map(|s| s.to_string())
            {
                attempt_ids.push(attempt_id);
            }
        }

        Ok(attempt_ids)
    }

    /// Distinct `(model_id, checkpoint_id)` keys that appear in the
    /// attempts table. Unlike `LmadaptDb::all_models`, this looks at
    /// the secondary attempts-by-model index — useful for the
    /// calibration-panel flow where we have Attempts but no
    /// CompetenceState yet.
    pub fn panel_keys_from_attempts(&self) -> Result<Vec<(String, String)>> {
        use std::collections::BTreeSet;
        let mut keys: BTreeSet<(String, String)> = BTreeSet::new();
        for result in self.attempts_by_model.iter() {
            let (key_bytes, _) = result?;
            let key = String::from_utf8_lossy(&key_bytes);
            // Key shape: model_id:checkpoint_id:attempt_id
            let mut parts = key.splitn(3, ':');
            if let (Some(m), Some(c)) = (parts.next(), parts.next()) {
                keys.insert((m.to_string(), c.to_string()));
            }
        }
        Ok(keys.into_iter().collect())
    }

    /// Get all attempt IDs for a model checkpoint.
    pub fn attempts_by_model(&self, model_id: &str, checkpoint_id: &str) -> Result<Vec<String>> {
        let prefix = format!("{}:{}:", model_id, checkpoint_id);
        let mut attempt_ids = Vec::new();

        for result in self.attempts_by_model.scan_prefix(prefix.as_bytes()) {
            let (key, _) = result?;
            if let Some(attempt_id) = String::from_utf8_lossy(&key)
                .strip_prefix(&prefix)
                .map(|s| s.to_string())
            {
                attempt_ids.push(attempt_id);
            }
        }

        Ok(attempt_ids)
    }

    /// Get attempts for an item and deserialize them.
    pub fn get_attempts_for_item(&self, item_id: &str) -> Result<Vec<Attempt>> {
        let attempt_ids = self.attempts_by_item(item_id)?;
        let mut attempts = Vec::with_capacity(attempt_ids.len());

        for attempt_id in attempt_ids {
            if let Some(attempt) = self.get_attempt_owned(&attempt_id)? {
                attempts.push(attempt);
            }
        }

        Ok(attempts)
    }

    /// Count attempts for an item.
    pub fn count_attempts_for_item(&self, item_id: &str) -> Result<usize> {
        let prefix = format!("{}:", item_id);
        Ok(self.attempts_by_item.scan_prefix(prefix.as_bytes()).count())
    }

    /// Count total attempts.
    pub fn count_attempts(&self) -> usize {
        self.attempts.len()
    }

    /// Calculate pass rate for an item.
    pub fn pass_rate_for_item(&self, item_id: &str) -> Result<Option<f32>> {
        let attempts = self.get_attempts_for_item(item_id)?;
        if attempts.is_empty() {
            return Ok(None);
        }

        let pass_count = attempts.iter().filter(|a| a.passed()).count();
        Ok(Some(pass_count as f32 / attempts.len() as f32))
    }

    /// Batch insert attempts.
    pub fn insert_attempts(&self, attempts: &[Attempt]) -> Result<usize> {
        let mut count = 0;
        for attempt in attempts {
            self.insert_attempt(attempt)?;
            count += 1;
        }
        Ok(count)
    }

    /// Audit: detect probe / heldout item attempts logged under a
    /// training cycle.
    ///
    /// Returns the list of [`AttemptLeak`] records — each one a
    /// `(cycle_id, item_id, attempt_id, item_split)` tuple — where a
    /// non-`Train` item appears in an attempt whose `cycle_id` does not
    /// start with `eval-`. Used by `lmadapt-cli validate-no-leak` and by
    /// the reproducibility-test integration suite.
    ///
    /// An empty return means the audit passed: every probe-item attempt
    /// has either no cycle_id (legacy data) or a cycle_id explicitly
    /// flagged as an evaluation cycle.
    pub fn audit_probe_leak(&self) -> Result<Vec<AttemptLeak>> {
        use lmadapt_types::{ArchivedItem, ItemSplit};

        let mut leaks = Vec::new();

        for kv in self.attempts.iter() {
            let (_key, attempt_bytes) = kv?;
            let archived_attempt =
                rkyv::access::<ArchivedAttempt, rancor::Error>(&attempt_bytes)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
            let attempt = rkyv::deserialize::<Attempt, rancor::Error>(archived_attempt)
                .map_err(|e| StoreError::Deserialization(e.to_string()))?;

            let item_bytes = match self.items.get(attempt.item_id.as_bytes())? {
                Some(b) => b,
                // Attempt references a missing item — surface separately
                // via the validate pipeline; for split-leak purposes we
                // can't classify it, so skip.
                None => continue,
            };
            let item = rkyv::access::<ArchivedItem, rancor::Error>(&item_bytes)
                .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
            let split = rkyv::deserialize::<ItemSplit, rancor::Error>(&item.split)
                .map_err(|e| StoreError::Deserialization(e.to_string()))?;

            if !split.is_eval() {
                continue;
            }

            // Probe / Heldout item. Allowed only inside an eval cycle.
            let cycle_label = attempt.cycle_id.as_deref().unwrap_or("");
            if !cycle_label.starts_with("eval-") {
                leaks.push(AttemptLeak {
                    attempt_id: attempt.attempt_id.clone(),
                    item_id: attempt.item_id.clone(),
                    cycle_id: attempt.cycle_id.clone(),
                    item_split: split,
                });
            }
        }

        Ok(leaks)
    }
}

/// One record of an evaluation-probe attempt that was logged under a
/// training cycle (or no cycle). Produced by
/// [`LmadaptDb::audit_probe_leak`].
#[derive(Debug, Clone)]
pub struct AttemptLeak {
    pub attempt_id: String,
    pub item_id: String,
    pub cycle_id: Option<String>,
    pub item_split: lmadapt_types::ItemSplit,
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::JudgeDecision;

    fn create_test_attempt(id: &str, item_id: &str, pass: bool) -> Attempt {
        Attempt::new(
            id.to_string(),
            item_id.to_string(),
            "llama-3".to_string(),
            "step-1000".to_string(),
            "test output".to_string(),
            if pass {
                JudgeDecision::pass(1.0, 1.0)
            } else {
                JudgeDecision::fail(0.0, 1.0)
            },
        )
    }

    #[test]
    fn test_insert_and_get_attempt() {
        let db = LmadaptDb::open_temp().unwrap();
        let attempt = create_test_attempt("attempt_001", "item_001", true);

        db.insert_attempt(&attempt).unwrap();

        let retrieved = db.get_attempt_owned("attempt_001").unwrap().unwrap();
        assert_eq!(retrieved.attempt_id, "attempt_001");
        assert_eq!(retrieved.item_id, "item_001");
        assert!(retrieved.passed());
    }

    #[test]
    fn test_attempts_by_item() {
        let db = LmadaptDb::open_temp().unwrap();

        db.insert_attempt(&create_test_attempt("attempt_001", "item_001", true))
            .unwrap();
        db.insert_attempt(&create_test_attempt("attempt_002", "item_001", false))
            .unwrap();
        db.insert_attempt(&create_test_attempt("attempt_003", "item_002", true))
            .unwrap();

        let item1_attempts = db.attempts_by_item("item_001").unwrap();
        assert_eq!(item1_attempts.len(), 2);

        let item2_attempts = db.attempts_by_item("item_002").unwrap();
        assert_eq!(item2_attempts.len(), 1);
    }

    #[test]
    fn test_attempts_by_model() {
        let db = LmadaptDb::open_temp().unwrap();

        db.insert_attempt(&create_test_attempt("attempt_001", "item_001", true))
            .unwrap();
        db.insert_attempt(&create_test_attempt("attempt_002", "item_002", true))
            .unwrap();

        let attempts = db.attempts_by_model("llama-3", "step-1000").unwrap();
        assert_eq!(attempts.len(), 2);
    }

    #[test]
    fn test_pass_rate() {
        let db = LmadaptDb::open_temp().unwrap();

        db.insert_attempt(&create_test_attempt("attempt_001", "item_001", true))
            .unwrap();
        db.insert_attempt(&create_test_attempt("attempt_002", "item_001", true))
            .unwrap();
        db.insert_attempt(&create_test_attempt("attempt_003", "item_001", false))
            .unwrap();

        let pass_rate = db.pass_rate_for_item("item_001").unwrap().unwrap();
        assert!((pass_rate - 0.6667).abs() < 0.01);
    }

    #[test]
    fn test_delete_attempt() {
        let db = LmadaptDb::open_temp().unwrap();
        let attempt = create_test_attempt("attempt_001", "item_001", true);

        db.insert_attempt(&attempt).unwrap();
        assert!(db.get_attempt("attempt_001").unwrap().is_some());

        db.delete_attempt("attempt_001").unwrap();
        assert!(db.get_attempt("attempt_001").unwrap().is_none());

        // Indices should also be removed
        let item_attempts = db.attempts_by_item("item_001").unwrap();
        assert!(item_attempts.is_empty());
    }
}
