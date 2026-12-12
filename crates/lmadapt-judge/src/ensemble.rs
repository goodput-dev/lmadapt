//! Ensemble judge that aggregates multiple backends.

use std::sync::Arc;

use async_trait::async_trait;
use lmadapt_types::{Decision, JudgeDecision};

use crate::traits::JudgeBackend;
use crate::Result;

/// Aggregation strategy for ensemble decisions.
#[derive(Debug, Clone, Copy, Default)]
pub enum AggregationStrategy {
    /// Majority vote on decision (pass/fail)
    #[default]
    MajorityVote,

    /// Unanimous agreement required for pass
    Unanimous,

    /// Average all scores
    AverageScore,

    /// Take maximum score (optimistic)
    MaxScore,

    /// Take minimum score (pessimistic)
    MinScore,

    /// Weighted average based on confidence
    WeightedByConfidence,
}

/// Ensemble judge that combines decisions from multiple backends.
#[derive(Clone)]
pub struct EnsembleJudge {
    backends: Vec<Arc<dyn JudgeBackend>>,
    strategy: AggregationStrategy,
}

impl std::fmt::Debug for EnsembleJudge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnsembleJudge")
            .field("backends", &self.backends.len())
            .field("strategy", &self.strategy)
            .finish()
    }
}

impl EnsembleJudge {
    /// Create a new ensemble with the given backends.
    pub fn new(backends: Vec<Arc<dyn JudgeBackend>>) -> Self {
        Self {
            backends,
            strategy: AggregationStrategy::MajorityVote,
        }
    }

    /// Set the aggregation strategy.
    pub fn with_strategy(mut self, strategy: AggregationStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Add a backend to the ensemble.
    pub fn add_backend(&mut self, backend: Arc<dyn JudgeBackend>) {
        self.backends.push(backend);
    }

    fn aggregate(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        if decisions.is_empty() {
            return JudgeDecision::fail(0.0, 0.0);
        }

        match self.strategy {
            AggregationStrategy::MajorityVote => self.majority_vote(decisions),
            AggregationStrategy::Unanimous => self.unanimous(decisions),
            AggregationStrategy::AverageScore => self.average_score(decisions),
            AggregationStrategy::MaxScore => self.max_score(decisions),
            AggregationStrategy::MinScore => self.min_score(decisions),
            AggregationStrategy::WeightedByConfidence => self.weighted_average(decisions),
        }
    }

    fn majority_vote(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        let pass_count = decisions
            .iter()
            .filter(|d| matches!(d.decision, Decision::Pass))
            .count();

        let fail_count = decisions
            .iter()
            .filter(|d| matches!(d.decision, Decision::Fail))
            .count();

        let avg_score: f32 =
            decisions.iter().map(|d| d.score).sum::<f32>() / decisions.len() as f32;
        let avg_confidence: f32 =
            decisions.iter().map(|d| d.confidence).sum::<f32>() / decisions.len() as f32;

        if pass_count > fail_count {
            JudgeDecision::pass(avg_score, avg_confidence)
        } else if fail_count > pass_count {
            JudgeDecision::fail(avg_score, avg_confidence)
        } else {
            JudgeDecision::partial(avg_score, avg_confidence)
        }
    }

    fn unanimous(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        let all_pass = decisions
            .iter()
            .all(|d| matches!(d.decision, Decision::Pass));

        let avg_score: f32 =
            decisions.iter().map(|d| d.score).sum::<f32>() / decisions.len() as f32;
        let min_confidence: f32 = decisions
            .iter()
            .map(|d| d.confidence)
            .fold(f32::MAX, f32::min);

        if all_pass {
            JudgeDecision::pass(avg_score, min_confidence)
        } else {
            JudgeDecision::fail(avg_score, min_confidence)
        }
    }

    fn average_score(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        let avg_score: f32 =
            decisions.iter().map(|d| d.score).sum::<f32>() / decisions.len() as f32;
        let avg_confidence: f32 =
            decisions.iter().map(|d| d.confidence).sum::<f32>() / decisions.len() as f32;

        if avg_score >= 0.5 {
            JudgeDecision::pass(avg_score, avg_confidence)
        } else {
            JudgeDecision::fail(avg_score, avg_confidence)
        }
    }

    fn max_score(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        let max = decisions
            .iter()
            .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap())
            .unwrap();

        max.clone()
    }

    fn min_score(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        let min = decisions
            .iter()
            .min_by(|a, b| a.score.partial_cmp(&b.score).unwrap())
            .unwrap();

        min.clone()
    }

    fn weighted_average(&self, decisions: &[JudgeDecision]) -> JudgeDecision {
        let total_confidence: f32 = decisions.iter().map(|d| d.confidence).sum();

        if total_confidence == 0.0 {
            return self.average_score(decisions);
        }

        let weighted_score: f32 = decisions
            .iter()
            .map(|d| d.score * d.confidence)
            .sum::<f32>()
            / total_confidence;

        let avg_confidence = total_confidence / decisions.len() as f32;

        if weighted_score >= 0.5 {
            JudgeDecision::pass(weighted_score, avg_confidence)
        } else {
            JudgeDecision::fail(weighted_score, avg_confidence)
        }
    }
}

#[async_trait]
impl JudgeBackend for EnsembleJudge {
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision> {
        let mut decisions = Vec::with_capacity(self.backends.len());

        for backend in &self.backends {
            match backend.score(prompt, completion).await {
                Ok(decision) => decisions.push(decision),
                Err(e) => {
                    tracing::warn!("Backend {} failed: {}", backend.name(), e);
                    // Continue with other backends
                }
            }
        }

        if decisions.is_empty() {
            return Ok(
                JudgeDecision::fail(0.0, 0.0).with_rationale("All backends failed".to_string())
            );
        }

        Ok(self.aggregate(&decisions))
    }

    fn name(&self) -> &'static str {
        "ensemble"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::MockJudge;

    #[tokio::test]
    async fn test_majority_vote() {
        let ensemble = EnsembleJudge::new(vec![
            Arc::new(MockJudge::always_pass()),
            Arc::new(MockJudge::always_pass()),
            Arc::new(MockJudge::always_fail()),
        ]);

        let result = ensemble.score("Q", "A").await.unwrap();
        assert_eq!(result.decision, Decision::Pass);
    }

    #[tokio::test]
    async fn test_unanimous() {
        let ensemble = EnsembleJudge::new(vec![
            Arc::new(MockJudge::always_pass()),
            Arc::new(MockJudge::always_pass()),
            Arc::new(MockJudge::always_fail()),
        ])
        .with_strategy(AggregationStrategy::Unanimous);

        let result = ensemble.score("Q", "A").await.unwrap();
        assert_eq!(result.decision, Decision::Fail);
    }

    #[tokio::test]
    async fn test_average_score() {
        let ensemble = EnsembleJudge::new(vec![
            Arc::new(MockJudge::new().with_score(0.8)),
            Arc::new(MockJudge::new().with_score(0.6)),
        ])
        .with_strategy(AggregationStrategy::AverageScore);

        let result = ensemble.score("Q", "A").await.unwrap();
        assert!((result.score - 0.7).abs() < 0.01);
    }
}
