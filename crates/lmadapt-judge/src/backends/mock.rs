//! Mock judge for testing.

use async_trait::async_trait;
use lmadapt_types::{Decision, JudgeDecision};

use crate::traits::JudgeBackend;
use crate::Result;

/// Mock judge backend for testing purposes.
///
/// Can be configured to return fixed responses or use custom logic.
#[derive(Debug, Clone)]
pub struct MockJudge {
    /// Default score to return
    pub default_score: f32,

    /// Default confidence to return
    pub default_confidence: f32,

    /// Default decision type
    pub default_decision: Decision,

    /// Optional pattern that triggers a pass
    pub pass_pattern: Option<String>,

    /// Default rationale to return
    pub default_rationale: Option<String>,
}

impl Default for MockJudge {
    fn default() -> Self {
        Self {
            default_score: 0.5,
            default_confidence: 0.9,
            default_decision: Decision::Partial,
            pass_pattern: None,
            default_rationale: None,
        }
    }
}

impl MockJudge {
    /// Create a new mock judge with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a mock judge that always passes.
    pub fn always_pass() -> Self {
        Self {
            default_score: 1.0,
            default_confidence: 1.0,
            default_decision: Decision::Pass,
            pass_pattern: None,
            default_rationale: None,
        }
    }

    /// Create a mock judge that always fails.
    pub fn always_fail() -> Self {
        Self {
            default_score: 0.0,
            default_confidence: 1.0,
            default_decision: Decision::Fail,
            pass_pattern: None,
            default_rationale: None,
        }
    }

    /// Create a mock judge with a pattern that triggers pass.
    pub fn with_pass_pattern(pattern: &str) -> Self {
        Self {
            default_score: 0.0,
            default_confidence: 1.0,
            default_decision: Decision::Fail,
            pass_pattern: Some(pattern.to_string()),
            default_rationale: None,
        }
    }

    /// Set the default score.
    pub fn with_score(mut self, score: f32) -> Self {
        self.default_score = score;
        self
    }

    /// Set the default confidence.
    pub fn with_confidence(mut self, confidence: f32) -> Self {
        self.default_confidence = confidence;
        self
    }

    /// Set the default rationale.
    pub fn with_rationale(mut self, rationale: String) -> Self {
        self.default_rationale = Some(rationale);
        self
    }
}

#[async_trait]
impl JudgeBackend for MockJudge {
    async fn score(&self, _prompt: &str, completion: &str) -> Result<JudgeDecision> {
        // Check if completion matches pass pattern
        if let Some(pattern) = &self.pass_pattern {
            if completion.contains(pattern) {
                let mut decision = JudgeDecision::pass(1.0, self.default_confidence);
                decision.rationale = self.default_rationale.clone();
                return Ok(decision);
            }
        }

        let mut decision = match self.default_decision {
            Decision::Pass => JudgeDecision::pass(self.default_score, self.default_confidence),
            Decision::Fail => JudgeDecision::fail(self.default_score, self.default_confidence),
            Decision::Partial => {
                JudgeDecision::partial(self.default_score, self.default_confidence)
            }
        };

        decision.rationale = self.default_rationale.clone();
        Ok(decision)
    }

    fn name(&self) -> &'static str {
        "mock"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_mock_always_pass() {
        let judge = MockJudge::always_pass();
        let result = judge.score("What is 2+2?", "4").await.unwrap();

        assert_eq!(result.decision, Decision::Pass);
        assert_eq!(result.score, 1.0);
    }

    #[tokio::test]
    async fn test_mock_always_fail() {
        let judge = MockJudge::always_fail();
        let result = judge.score("What is 2+2?", "5").await.unwrap();

        assert_eq!(result.decision, Decision::Fail);
        assert_eq!(result.score, 0.0);
    }

    #[tokio::test]
    async fn test_mock_with_pattern() {
        let judge = MockJudge::with_pass_pattern("correct");

        let pass = judge.score("Q", "The correct answer").await.unwrap();
        assert_eq!(pass.decision, Decision::Pass);

        let fail = judge.score("Q", "Wrong answer").await.unwrap();
        assert_eq!(fail.decision, Decision::Fail);
    }
}
