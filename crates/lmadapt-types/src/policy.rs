//! PolicyConfig and Mixture types for selection policy parameters.

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

use crate::{Result, TypeError};

/// Selection policy parameters stored for reproducibility.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct PolicyConfig {
    /// Unique identifier for this policy configuration
    pub policy_id: String,

    /// Frontier band for optimal learning (e.g., [0.3, 0.7])
    /// Items with predicted success probability in this range are preferred
    pub frontier_band: (f32, f32),

    /// Mixture weights for selection strategy
    pub mixture: Mixture,

    /// Per-skill minimum coverage targets (skill -> proportion)
    pub coverage_targets: Vec<(String, f32)>,

    /// Maximum exposure ratio per item (e.g., 0.02 = 2% of batch)
    pub max_exposure_ratio: f32,

    /// Maximum items from same family in a batch
    pub max_family_items: u32,

    /// Weight for information gain in scoring
    pub info_weight: f32,

    /// Weight for frontier preference in scoring
    pub frontier_weight: f32,
}

impl PolicyConfig {
    /// Create a default policy configuration
    pub fn default_policy() -> Self {
        Self {
            policy_id: "default".to_string(),
            frontier_band: (0.3, 0.7),
            mixture: Mixture::default(),
            coverage_targets: vec![],
            max_exposure_ratio: 0.02,
            max_family_items: 3,
            info_weight: 1.0,
            frontier_weight: 1.0,
        }
    }

    /// Create a new policy with custom ID
    pub fn new(policy_id: String) -> Self {
        Self {
            policy_id,
            ..Self::default_policy()
        }
    }

    /// Set the frontier band
    pub fn with_frontier_band(mut self, low: f32, high: f32) -> Self {
        self.frontier_band = (low, high);
        self
    }

    /// Set the mixture weights
    pub fn with_mixture(mut self, mixture: Mixture) -> Self {
        self.mixture = mixture;
        self
    }

    /// Add a coverage target
    pub fn with_coverage_target(mut self, skill: String, target: f32) -> Self {
        self.coverage_targets.push((skill, target));
        self
    }

    /// Check if a probability is within the frontier band
    pub fn in_frontier(&self, p: f32) -> bool {
        p >= self.frontier_band.0 && p <= self.frontier_band.1
    }

    /// Get coverage target for a skill (default 0.0 if not specified)
    pub fn get_coverage_target(&self, skill: &str) -> f32 {
        self.coverage_targets
            .iter()
            .find(|(s, _)| s == skill)
            .map(|(_, t)| *t)
            .unwrap_or(0.0)
    }

    /// Validate the policy configuration
    pub fn validate(&self) -> Result<()> {
        if self.policy_id.is_empty() {
            return Err(TypeError::Validation("policy_id is required".to_string()));
        }
        if self.frontier_band.0 >= self.frontier_band.1 {
            return Err(TypeError::Validation(
                "frontier_band low must be less than high".to_string(),
            ));
        }
        if self.frontier_band.0 < 0.0 || self.frontier_band.1 > 1.0 {
            return Err(TypeError::Validation(
                "frontier_band must be within [0, 1]".to_string(),
            ));
        }
        self.mixture.validate()?;
        if self.max_exposure_ratio <= 0.0 || self.max_exposure_ratio > 1.0 {
            return Err(TypeError::Validation(
                "max_exposure_ratio must be in (0, 1]".to_string(),
            ));
        }
        for (skill, target) in &self.coverage_targets {
            if skill.is_empty() {
                return Err(TypeError::Validation(
                    "coverage target skill cannot be empty".to_string(),
                ));
            }
            if *target < 0.0 || *target > 1.0 {
                return Err(TypeError::Validation(
                    "coverage target must be in [0, 1]".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Serialize to rkyv bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|v| v.to_vec())
            .map_err(|e| TypeError::Serialization(e.to_string()))
    }
}

/// Mixture weights for selection strategy.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct Mixture {
    /// Proportion of items from the frontier band (max learning)
    pub frontier: f32,

    /// Proportion of easy items (stabilization, prevent forgetting)
    pub easy: f32,

    /// Proportion of exploration items (undersampled skills, high disagreement)
    pub explore: f32,
}

impl Mixture {
    /// Create a new mixture with custom weights
    pub fn new(frontier: f32, easy: f32, explore: f32) -> Self {
        Self {
            frontier,
            easy,
            explore,
        }
    }

    /// Normalize weights to sum to 1.0
    pub fn normalize(&mut self) {
        let total = self.frontier + self.easy + self.explore;
        if total > 0.0 {
            self.frontier /= total;
            self.easy /= total;
            self.explore /= total;
        }
    }

    /// Validate the mixture weights
    pub fn validate(&self) -> Result<()> {
        if self.frontier < 0.0 || self.easy < 0.0 || self.explore < 0.0 {
            return Err(TypeError::Validation(
                "mixture weights must be non-negative".to_string(),
            ));
        }
        let total = self.frontier + self.easy + self.explore;
        if (total - 1.0).abs() > 0.01 {
            return Err(TypeError::Validation(
                "mixture weights must sum to 1.0".to_string(),
            ));
        }
        Ok(())
    }

    /// Get counts for each component given batch size
    pub fn split_batch(&self, batch_size: usize) -> (usize, usize, usize) {
        let n_frontier = (batch_size as f32 * self.frontier).round() as usize;
        let n_easy = (batch_size as f32 * self.easy).round() as usize;
        let n_explore = batch_size.saturating_sub(n_frontier).saturating_sub(n_easy);
        (n_frontier, n_easy, n_explore)
    }
}

impl Default for Mixture {
    fn default() -> Self {
        Self {
            frontier: 0.6,
            easy: 0.2,
            explore: 0.2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_policy_config_creation() {
        let policy = PolicyConfig::default_policy()
            .with_frontier_band(0.25, 0.75)
            .with_coverage_target("reasoning".to_string(), 0.3);

        assert_eq!(policy.frontier_band, (0.25, 0.75));
        assert!(policy.in_frontier(0.5));
        assert!(!policy.in_frontier(0.1));
        assert_eq!(policy.get_coverage_target("reasoning"), 0.3);
        assert_eq!(policy.get_coverage_target("unknown"), 0.0);
    }

    #[test]
    fn test_mixture_split_batch() {
        let mixture = Mixture::default(); // 0.6, 0.2, 0.2

        let (frontier, easy, explore) = mixture.split_batch(100);
        assert_eq!(frontier, 60);
        assert_eq!(easy, 20);
        assert_eq!(explore, 20);
    }

    #[test]
    fn test_mixture_validation() {
        let valid = Mixture::new(0.6, 0.2, 0.2);
        assert!(valid.validate().is_ok());

        let invalid = Mixture::new(0.5, 0.5, 0.5);
        assert!(invalid.validate().is_err());

        let negative = Mixture::new(-0.1, 0.6, 0.5);
        assert!(negative.validate().is_err());
    }

    #[test]
    fn test_policy_validation() {
        let valid = PolicyConfig::default_policy();
        assert!(valid.validate().is_ok());

        let mut invalid = PolicyConfig::default_policy();
        invalid.frontier_band = (0.7, 0.3); // low > high
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn test_serialization_roundtrip() {
        let policy = PolicyConfig::default_policy().with_coverage_target("math".to_string(), 0.25);

        let bytes = policy.to_bytes().unwrap();
        let archived = rkyv::access::<ArchivedPolicyConfig, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.policy_id.as_str(), "default");
        assert_eq!(archived.frontier_band.0, 0.3);
        assert_eq!(archived.coverage_targets.len(), 1);
    }
}
