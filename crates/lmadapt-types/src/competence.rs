//! CompetenceState and SkillEstimate types for tracking model abilities.

use std::collections::HashMap;

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

use crate::irt::{fit_theta_map_2pl, FitStatus, Response2pl};
use crate::{Attempt, Item, Result, TypeError};

/// Per-skill ability and uncertainty for a model or checkpoint.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct CompetenceState {
    /// Identifier for the model
    pub model_id: String,

    /// Checkpoint/version of the model
    pub checkpoint_id: String,

    /// Per-skill ability estimates
    pub skills: Vec<SkillEstimate>,

    /// Unix timestamp of last update
    pub last_updated: i64,
}

impl CompetenceState {
    /// Create a new empty competence state
    pub fn new(model_id: String, checkpoint_id: String) -> Self {
        Self {
            model_id,
            checkpoint_id,
            skills: vec![],
            last_updated: chrono::Utc::now().timestamp(),
        }
    }

    /// Get the ability estimate for a skill
    pub fn get_skill(&self, skill: &str) -> Option<&SkillEstimate> {
        self.skills.iter().find(|s| s.skill == skill)
    }

    /// Get the mean ability for a skill, defaulting to 0.0 if not found
    pub fn get_ability(&self, skill: &str) -> f32 {
        self.get_skill(skill).map(|s| s.mean).unwrap_or(0.0)
    }

    /// Get the variance for a skill, defaulting to 1.0 (high uncertainty) if not found
    pub fn get_variance(&self, skill: &str) -> f32 {
        self.get_skill(skill).map(|s| s.variance).unwrap_or(1.0)
    }

    /// Update or insert a skill estimate.
    ///
    /// Prefer [`Self::fit_theta_for_skill`] for the closed-loop training
    /// case — it derives `(mean, variance, n_attempts)` from real
    /// `Attempt`s via the 2PL MAP estimator instead of taking them on
    /// trust. This manual setter is retained for tests, the synthetic
    /// demo, and one-shot calibration imports.
    pub fn update_skill(&mut self, skill: String, mean: f32, variance: f32, n_attempts: u32) {
        if let Some(existing) = self.skills.iter_mut().find(|s| s.skill == skill) {
            existing.mean = mean;
            existing.variance = variance;
            existing.n_attempts = n_attempts;
        } else {
            self.skills.push(SkillEstimate {
                skill,
                mean,
                variance,
                n_attempts,
            });
        }
        self.last_updated = chrono::Utc::now().timestamp();
    }

    /// Re-estimate this model's ability on `skill` from observed attempts.
    ///
    /// For every [`Attempt`] whose [`Item`] is tagged with `skill`, the
    /// item's calibrated `(a, b)` IRT parameters are paired with the
    /// attempt's binary outcome (Pass → 1, otherwise → 0). The MAP
    /// estimator [`fit_theta_map_2pl`] then updates the corresponding
    /// [`SkillEstimate`] under a Gaussian prior `N(prior_mean, prior_var)`.
    /// Items not found in `items` or whose `discrimination ≤ 0` are
    /// silently skipped.
    ///
    /// This is the entry point that closes the train → judge → competence
    /// loop in the RLVR adapters (see P0 #4 in `ROADMAP.md`).
    ///
    /// # Returns
    ///
    /// The status returned by [`fit_theta_map_2pl`]:
    /// - `Converged` — `self` was updated with the new estimate.
    /// - `MaxIterReached` — `self` was updated; consider raising `max_iter`.
    /// - `NoResponses` — no matching attempts; `self` is left unchanged
    ///   except for `last_updated`.
    pub fn fit_theta_for_skill(
        &mut self,
        skill: &str,
        attempts: &[Attempt],
        items: &[Item],
        prior_mean: f32,
        prior_var: f32,
    ) -> FitStatus {
        // Index items by id once so the inner loop is O(attempts) not
        // O(attempts × items).
        let item_index: HashMap<&str, &Item> =
            items.iter().map(|i| (i.item_id.as_str(), i)).collect();

        let responses: Vec<Response2pl> = attempts
            .iter()
            .filter_map(|a| {
                let item = item_index.get(a.item_id.as_str())?;
                if !item.skills.iter().any(|s| s == skill) {
                    return None;
                }
                Some(Response2pl {
                    a: item.discrimination,
                    b: item.difficulty,
                    y: if a.passed() { 1.0 } else { 0.0 },
                })
            })
            .collect();

        let (estimate, status) =
            fit_theta_map_2pl(&responses, skill, prior_mean, prior_var, 50, 1e-4);

        // Only persist the new estimate when we had at least one matching
        // response; otherwise leave the existing skill estimate intact and
        // just bump last_updated to record that we tried.
        if !matches!(status, FitStatus::NoResponses) {
            self.update_skill(
                estimate.skill,
                estimate.mean,
                estimate.variance,
                estimate.n_attempts,
            );
        } else {
            self.last_updated = chrono::Utc::now().timestamp();
        }

        status
    }

    /// Get all skill names
    pub fn skill_names(&self) -> Vec<&str> {
        self.skills.iter().map(|s| s.skill.as_str()).collect()
    }

    /// Validate the competence state
    pub fn validate(&self) -> Result<()> {
        if self.model_id.is_empty() {
            return Err(TypeError::Validation("model_id is required".to_string()));
        }
        if self.checkpoint_id.is_empty() {
            return Err(TypeError::Validation(
                "checkpoint_id is required".to_string(),
            ));
        }
        for skill in &self.skills {
            skill.validate()?;
        }
        Ok(())
    }

    /// Serialize to rkyv bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|v| v.to_vec())
            .map_err(|e| TypeError::Serialization(e.to_string()))
    }

    /// Compute the composite key for storage
    pub fn storage_key(&self) -> String {
        format!("{}:{}", self.model_id, self.checkpoint_id)
    }
}

/// Ability estimate for a single skill.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct SkillEstimate {
    /// Name of the skill
    pub skill: String,

    /// Mean ability estimate (on IRT scale, typically -3 to +3)
    pub mean: f32,

    /// Variance of the estimate (uncertainty)
    pub variance: f32,

    /// Number of attempts used to compute this estimate
    pub n_attempts: u32,
}

impl SkillEstimate {
    /// Create a new skill estimate
    pub fn new(skill: String, mean: f32, variance: f32, n_attempts: u32) -> Self {
        Self {
            skill,
            mean,
            variance,
            n_attempts,
        }
    }

    /// Create a prior (uninformative) skill estimate
    pub fn prior(skill: String) -> Self {
        Self {
            skill,
            mean: 0.0,
            variance: 1.0,
            n_attempts: 0,
        }
    }

    /// Validate the skill estimate
    pub fn validate(&self) -> Result<()> {
        if self.skill.is_empty() {
            return Err(TypeError::Validation("skill name is required".to_string()));
        }
        if self.variance < 0.0 {
            return Err(TypeError::Validation(
                "variance must be non-negative".to_string(),
            ));
        }
        Ok(())
    }

    /// Standard deviation of the estimate
    pub fn std_dev(&self) -> f32 {
        self.variance.sqrt()
    }

    /// 95% confidence interval
    pub fn confidence_interval_95(&self) -> (f32, f32) {
        let margin = 1.96 * self.std_dev();
        (self.mean - margin, self.mean + margin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_competence_state_creation() {
        let mut state = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());

        state.update_skill("reasoning".to_string(), 0.5, 0.2, 100);
        state.update_skill("coding".to_string(), 0.3, 0.3, 50);

        assert_eq!(state.get_ability("reasoning"), 0.5);
        assert_eq!(state.get_ability("coding"), 0.3);
        assert_eq!(state.get_ability("unknown"), 0.0);
        assert_eq!(state.get_variance("unknown"), 1.0);
    }

    #[test]
    fn test_skill_estimate_confidence_interval() {
        let skill = SkillEstimate::new("math".to_string(), 0.5, 0.25, 100);

        let (low, high) = skill.confidence_interval_95();
        assert!(low < 0.5);
        assert!(high > 0.5);
        assert!((low - -0.48).abs() < 0.1);
        assert!((high - 1.48).abs() < 0.1);
    }

    #[test]
    fn test_competence_serialization_roundtrip() {
        let mut state = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());
        state.update_skill("reasoning".to_string(), 0.5, 0.2, 100);

        let bytes = state.to_bytes().unwrap();
        let archived =
            rkyv::access::<ArchivedCompetenceState, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.model_id.as_str(), "llama-3");
        assert_eq!(archived.skills.len(), 1);
        assert_eq!(archived.skills[0].mean, 0.5);
    }

    #[test]
    fn test_storage_key() {
        let state = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());
        assert_eq!(state.storage_key(), "llama-3:step-1000");
    }

    // ------------------------------------------------------------------
    // Closed-loop fit_theta_for_skill tests. Exercise the full
    // Attempt → Item → CompetenceState path that the RLVR training
    // loop will rely on (see P0 #4 in ROADMAP.md).
    // ------------------------------------------------------------------

    use crate::attempt::JudgeDecision;
    use crate::irt::{predict_2pl, FitStatus};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Build an Item with given (skill, b, a).
    fn make_item(id: &str, skill: &str, b: f32, a: f32) -> Item {
        let mut item = Item::new(
            id.to_string(),
            format!("prompt for {id}"),
            vec![skill.to_string()],
        );
        item.difficulty = b;
        item.discrimination = a;
        item
    }

    /// Build an Attempt with a Pass/Fail outcome (decision drives `passed()`).
    fn make_attempt(id: &str, item_id: &str, passed: bool) -> Attempt {
        let judge = if passed {
            JudgeDecision::pass(1.0, 1.0)
        } else {
            JudgeDecision::fail(0.0, 1.0)
        };
        Attempt::new(
            id.to_string(),
            item_id.to_string(),
            "test-model".to_string(),
            "test-ckpt".to_string(),
            "out".to_string(),
            judge,
        )
    }

    #[test]
    fn test_fit_theta_for_skill_recovers_true_theta() {
        // Synthetic ground truth: θ_true = +0.8 on the math skill.
        let theta_true: f32 = 0.8;
        let skill = "math";
        let mut rng = StdRng::seed_from_u64(7);

        // 200 items at varied difficulty and discrimination.
        let mut items = Vec::with_capacity(200);
        for i in 0..200u32 {
            let b = -2.5 + (i as f32) * 5.0 / 200.0;
            let a = 0.6 + ((i % 7) as f32) * 0.15;
            items.push(make_item(&format!("math-{i:04}"), skill, b, a));
        }

        // Sample binary outcomes from the 2PL true distribution.
        let attempts: Vec<Attempt> = items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let p = predict_2pl(theta_true, item.discrimination, item.difficulty);
                let passed = rng.gen::<f32>() < p;
                make_attempt(&format!("a-{i:04}"), &item.item_id, passed)
            })
            .collect();

        let mut state = CompetenceState::new("model".to_string(), "step-0".to_string());
        let status = state.fit_theta_for_skill(skill, &attempts, &items, 0.0, 1.0);

        assert_eq!(status, FitStatus::Converged);
        let estimate = state.get_skill(skill).expect("skill should be updated");
        assert!(
            (estimate.mean - theta_true).abs() < 0.2,
            "θ̂ = {:.3}, θ_true = {:.3}",
            estimate.mean,
            theta_true
        );
        assert!(estimate.variance > 0.0 && estimate.variance < 1.0);
        assert_eq!(estimate.n_attempts, 200);
    }

    #[test]
    fn test_fit_theta_for_skill_filters_by_skill() {
        // Two skills, two skills' worth of items, but only the math attempts
        // should drive the math theta.
        let items = vec![
            make_item("m1", "math", -1.0, 1.0),
            make_item("m2", "math", 0.0, 1.0),
            make_item("c1", "code", 1.5, 1.0),
            make_item("c2", "code", 2.0, 1.0),
        ];
        let attempts = vec![
            make_attempt("a1", "m1", true),
            make_attempt("a2", "m2", true),
            make_attempt("a3", "c1", false),
            make_attempt("a4", "c2", false),
        ];

        let mut state = CompetenceState::new("model".to_string(), "step-0".to_string());
        state.fit_theta_for_skill("math", &attempts, &items, 0.0, 1.0);

        let math = state.get_skill("math").expect("math skill present");
        assert_eq!(
            math.n_attempts, 2,
            "fit_theta should only have used the two math attempts"
        );
        // Code should not have been touched.
        assert!(state.get_skill("code").is_none());
    }

    #[test]
    fn test_fit_theta_for_skill_no_responses_leaves_estimate_intact() {
        let items = vec![make_item("m1", "math", 0.0, 1.0)];
        // Attempt references an item we did not provide → silently skipped.
        let attempts = vec![make_attempt("a1", "missing", true)];

        let mut state = CompetenceState::new("model".to_string(), "step-0".to_string());
        state.update_skill("math".to_string(), 0.3, 0.1, 50);
        let before = state.get_skill("math").cloned().unwrap();

        let status = state.fit_theta_for_skill("math", &attempts, &items, 0.0, 1.0);

        assert_eq!(status, FitStatus::NoResponses);
        let after = state.get_skill("math").unwrap();
        assert_eq!(before.mean, after.mean);
        assert_eq!(before.variance, after.variance);
        assert_eq!(before.n_attempts, after.n_attempts);
    }
}
