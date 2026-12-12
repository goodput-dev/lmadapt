//! Attempt and JudgeDecision types for model responses and scoring.

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

use crate::{Result, TypeError};

/// One model response to one item.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct Attempt {
    /// Unique identifier for this attempt
    pub attempt_id: String,

    /// Reference to the item being attempted
    pub item_id: String,

    /// Identifier for the model
    pub model_id: String,

    /// Checkpoint/version of the model
    pub checkpoint_id: String,

    /// The model's output/response
    pub output: String,

    /// Structured decision from the judge
    pub judge_decision: JudgeDecision,

    /// Unix timestamp of the attempt
    pub timestamp: i64,

    /// Optional cycle ID for batch tracking
    pub cycle_id: Option<String>,
}

impl Attempt {
    /// Create a new attempt
    pub fn new(
        attempt_id: String,
        item_id: String,
        model_id: String,
        checkpoint_id: String,
        output: String,
        judge_decision: JudgeDecision,
    ) -> Self {
        Self {
            attempt_id,
            item_id,
            model_id,
            checkpoint_id,
            output,
            judge_decision,
            timestamp: chrono::Utc::now().timestamp(),
            cycle_id: None,
        }
    }

    /// Validate the attempt
    pub fn validate(&self) -> Result<()> {
        if self.attempt_id.is_empty() {
            return Err(TypeError::Validation("attempt_id is required".to_string()));
        }
        if self.item_id.is_empty() {
            return Err(TypeError::Validation("item_id is required".to_string()));
        }
        if self.model_id.is_empty() {
            return Err(TypeError::Validation("model_id is required".to_string()));
        }
        self.judge_decision.validate()?;
        Ok(())
    }

    /// Serialize to rkyv bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|v| v.to_vec())
            .map_err(|e| TypeError::Serialization(e.to_string()))
    }

    /// Check if this attempt passed
    pub fn passed(&self) -> bool {
        matches!(self.judge_decision.decision, Decision::Pass)
    }

    /// Get the score
    pub fn score(&self) -> f32 {
        self.judge_decision.score
    }
}

/// Structured output from the judge layer.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct JudgeDecision {
    /// High-level decision
    pub decision: Decision,

    /// Numeric score (0.0 to 1.0)
    pub score: f32,

    /// Confidence in the decision (0.0 to 1.0)
    pub confidence: f32,

    /// Optional explanation of the decision
    pub rationale: Option<String>,

    /// Additional signals from sub-judges (e.g., "unit_tests" -> 0.8)
    pub signals: Vec<(String, f32)>,
}

impl JudgeDecision {
    /// Create a new passing decision
    pub fn pass(score: f32, confidence: f32) -> Self {
        Self {
            decision: Decision::Pass,
            score,
            confidence,
            rationale: None,
            signals: vec![],
        }
    }

    /// Create a new failing decision
    pub fn fail(score: f32, confidence: f32) -> Self {
        Self {
            decision: Decision::Fail,
            score,
            confidence,
            rationale: None,
            signals: vec![],
        }
    }

    /// Create a partial decision
    pub fn partial(score: f32, confidence: f32) -> Self {
        Self {
            decision: Decision::Partial,
            score,
            confidence,
            rationale: None,
            signals: vec![],
        }
    }

    /// Add a rationale
    pub fn with_rationale(mut self, rationale: String) -> Self {
        self.rationale = Some(rationale);
        self
    }

    /// Add a signal
    pub fn with_signal(mut self, name: String, value: f32) -> Self {
        self.signals.push((name, value));
        self
    }

    /// Validate the decision
    pub fn validate(&self) -> Result<()> {
        if self.score < 0.0 || self.score > 1.0 {
            return Err(TypeError::Validation(
                "score must be between 0 and 1".to_string(),
            ));
        }
        if self.confidence < 0.0 || self.confidence > 1.0 {
            return Err(TypeError::Validation(
                "confidence must be between 0 and 1".to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for JudgeDecision {
    fn default() -> Self {
        Self {
            decision: Decision::Fail,
            score: 0.0,
            confidence: 0.0,
            rationale: None,
            signals: vec![],
        }
    }
}

/// High-level decision outcome
#[derive(
    Archive,
    Deserialize,
    Serialize,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub enum Decision {
    /// Response fully meets criteria
    Pass,
    /// Response does not meet criteria
    #[default]
    Fail,
    /// Response partially meets criteria
    Partial,
}

impl std::fmt::Display for Decision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Decision::Pass => write!(f, "pass"),
            Decision::Fail => write!(f, "fail"),
            Decision::Partial => write!(f, "partial"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_judge_decision_creation() {
        let decision = JudgeDecision::pass(0.95, 0.9)
            .with_rationale("Correct answer".to_string())
            .with_signal("grammar".to_string(), 0.98);

        assert_eq!(decision.decision, Decision::Pass);
        assert_eq!(decision.score, 0.95);
        assert!(decision.rationale.is_some());
        assert_eq!(decision.signals.len(), 1);
    }

    #[test]
    fn test_attempt_creation() {
        let attempt = Attempt::new(
            "attempt_001".to_string(),
            "item_001".to_string(),
            "llama-3".to_string(),
            "step-1000".to_string(),
            "4".to_string(),
            JudgeDecision::pass(1.0, 1.0),
        );

        assert!(attempt.passed());
        assert_eq!(attempt.score(), 1.0);
        assert!(attempt.validate().is_ok());
    }

    #[test]
    fn test_attempt_serialization_roundtrip() {
        let attempt = Attempt::new(
            "attempt_001".to_string(),
            "item_001".to_string(),
            "llama-3".to_string(),
            "step-1000".to_string(),
            "The answer is 4".to_string(),
            JudgeDecision::pass(0.95, 0.9),
        );

        let bytes = attempt.to_bytes().unwrap();
        let archived = rkyv::access::<ArchivedAttempt, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.attempt_id.as_str(), "attempt_001");
        assert_eq!(archived.item_id.as_str(), "item_001");
        assert_eq!(archived.judge_decision.score, 0.95);
    }

    #[test]
    fn test_decision_validation() {
        let mut decision = JudgeDecision::pass(0.5, 0.5);
        assert!(decision.validate().is_ok());

        decision.score = 1.5;
        assert!(decision.validate().is_err());

        decision.score = 0.5;
        decision.confidence = -0.1;
        assert!(decision.validate().is_err());
    }
}
