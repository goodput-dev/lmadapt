//! Competence state storage operations.

use lmadapt_types::{ArchivedCompetenceState, CompetenceState};
use rkyv::rancor;

use crate::{LmadaptDb, Result, StoreError};

impl LmadaptDb {
    /// Insert or update a competence state.
    pub fn insert_competence(&self, state: &CompetenceState) -> Result<()> {
        state.validate().map_err(StoreError::Type)?;

        let bytes = state.to_bytes().map_err(StoreError::Type)?;
        let key = state.storage_key();

        self.competence.insert(key.as_bytes(), bytes.as_slice())?;
        Ok(())
    }

    /// Get competence state by model and checkpoint.
    pub fn get_competence(
        &self,
        model_id: &str,
        checkpoint_id: &str,
    ) -> Result<Option<sled::IVec>> {
        let key = format!("{}:{}", model_id, checkpoint_id);
        Ok(self.competence.get(key.as_bytes())?)
    }

    /// Get competence state and deserialize to owned CompetenceState.
    pub fn get_competence_owned(
        &self,
        model_id: &str,
        checkpoint_id: &str,
    ) -> Result<Option<CompetenceState>> {
        let key = format!("{}:{}", model_id, checkpoint_id);
        match self.competence.get(key.as_bytes())? {
            Some(bytes) => {
                let archived = rkyv::access::<ArchivedCompetenceState, rancor::Error>(&bytes)
                    .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                let state: CompetenceState =
                    rkyv::deserialize::<CompetenceState, rancor::Error>(archived)
                        .map_err(|e: rancor::Error| StoreError::Deserialization(e.to_string()))?;
                Ok(Some(state))
            }
            None => Ok(None),
        }
    }

    /// Get or create a competence state.
    ///
    /// Returns existing state or creates a new empty one.
    pub fn get_or_create_competence(
        &self,
        model_id: &str,
        checkpoint_id: &str,
    ) -> Result<CompetenceState> {
        match self.get_competence_owned(model_id, checkpoint_id)? {
            Some(state) => Ok(state),
            None => {
                let state = CompetenceState::new(model_id.to_string(), checkpoint_id.to_string());
                self.insert_competence(&state)?;
                Ok(state)
            }
        }
    }

    /// Delete competence state.
    pub fn delete_competence(&self, model_id: &str, checkpoint_id: &str) -> Result<bool> {
        let key = format!("{}:{}", model_id, checkpoint_id);
        Ok(self.competence.remove(key.as_bytes())?.is_some())
    }

    /// Get all checkpoints for a model.
    pub fn checkpoints_for_model(&self, model_id: &str) -> Result<Vec<String>> {
        let prefix = format!("{}:", model_id);
        let mut checkpoints = Vec::new();

        for result in self.competence.scan_prefix(prefix.as_bytes()) {
            let (key, _) = result?;
            if let Some(checkpoint_id) = String::from_utf8_lossy(&key)
                .strip_prefix(&prefix)
                .map(|s| s.to_string())
            {
                checkpoints.push(checkpoint_id);
            }
        }

        Ok(checkpoints)
    }

    /// Get all model IDs.
    pub fn all_models(&self) -> Result<Vec<String>> {
        let mut models = std::collections::HashSet::new();

        for result in self.competence.iter() {
            let (key, _) = result?;
            let key_str = String::from_utf8_lossy(&key);
            if let Some(model_id) = key_str.split(':').next() {
                models.insert(model_id.to_string());
            }
        }

        Ok(models.into_iter().collect())
    }

    /// Update a skill estimate in a competence state.
    pub fn update_skill(
        &self,
        model_id: &str,
        checkpoint_id: &str,
        skill: String,
        mean: f32,
        variance: f32,
        n_attempts: u32,
    ) -> Result<()> {
        let mut state = self.get_or_create_competence(model_id, checkpoint_id)?;
        state.update_skill(skill, mean, variance, n_attempts);
        self.insert_competence(&state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_get_competence() {
        let db = LmadaptDb::open_temp().unwrap();

        let mut state = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());
        state.update_skill("math".to_string(), 0.5, 0.2, 100);

        db.insert_competence(&state).unwrap();

        let retrieved = db
            .get_competence_owned("llama-3", "step-1000")
            .unwrap()
            .unwrap();
        assert_eq!(retrieved.model_id, "llama-3");
        assert_eq!(retrieved.get_ability("math"), 0.5);
    }

    #[test]
    fn test_get_or_create() {
        let db = LmadaptDb::open_temp().unwrap();

        // First call creates
        let state1 = db.get_or_create_competence("llama-3", "step-1000").unwrap();
        assert_eq!(state1.model_id, "llama-3");
        assert!(state1.skills.is_empty());

        // Update and save
        db.update_skill("llama-3", "step-1000", "math".to_string(), 0.5, 0.2, 100)
            .unwrap();

        // Second call retrieves
        let state2 = db.get_or_create_competence("llama-3", "step-1000").unwrap();
        assert_eq!(state2.get_ability("math"), 0.5);
    }

    #[test]
    fn test_checkpoints_for_model() {
        let db = LmadaptDb::open_temp().unwrap();

        db.insert_competence(&CompetenceState::new(
            "llama-3".to_string(),
            "step-1000".to_string(),
        ))
        .unwrap();
        db.insert_competence(&CompetenceState::new(
            "llama-3".to_string(),
            "step-2000".to_string(),
        ))
        .unwrap();
        db.insert_competence(&CompetenceState::new(
            "mistral".to_string(),
            "step-500".to_string(),
        ))
        .unwrap();

        let checkpoints = db.checkpoints_for_model("llama-3").unwrap();
        assert_eq!(checkpoints.len(), 2);
    }

    #[test]
    fn test_all_models() {
        let db = LmadaptDb::open_temp().unwrap();

        db.insert_competence(&CompetenceState::new(
            "llama-3".to_string(),
            "step-1000".to_string(),
        ))
        .unwrap();
        db.insert_competence(&CompetenceState::new(
            "mistral".to_string(),
            "step-500".to_string(),
        ))
        .unwrap();

        let models = db.all_models().unwrap();
        assert_eq!(models.len(), 2);
    }
}
