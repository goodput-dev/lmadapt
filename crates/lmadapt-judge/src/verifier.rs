//! Deterministic verifier judge.

use async_trait::async_trait;
use lmadapt_types::JudgeDecision;

use crate::traits::JudgeBackend;
use crate::Result;

/// Deterministic verifier for programmatic evaluation.
///
/// Supports exact match, contains, regex patterns, and custom functions.
#[derive(Debug, Clone)]
pub struct VerifierJudge {
    /// Verification strategy
    strategy: VerifyStrategy,
}

/// Strategy for verification.
#[derive(Debug, Clone)]
pub enum VerifyStrategy {
    /// Exact match (case-sensitive)
    ExactMatch(String),

    /// Exact match (case-insensitive)
    ExactMatchIgnoreCase(String),

    /// Contains substring
    Contains(String),

    /// Contains any of the given substrings
    ContainsAny(Vec<String>),

    /// Contains all of the given substrings
    ContainsAll(Vec<String>),

    /// Regex pattern match
    Regex(String),

    /// Always pass (for testing)
    AlwaysPass,

    /// Always fail (for testing)
    AlwaysFail,
}

impl VerifierJudge {
    /// Create a verifier with exact match.
    pub fn exact_match(expected: &str) -> Self {
        Self {
            strategy: VerifyStrategy::ExactMatch(expected.to_string()),
        }
    }

    /// Create a verifier with case-insensitive exact match.
    pub fn exact_match_ignore_case(expected: &str) -> Self {
        Self {
            strategy: VerifyStrategy::ExactMatchIgnoreCase(expected.to_lowercase()),
        }
    }

    /// Create a verifier that checks for substring.
    pub fn contains(substring: &str) -> Self {
        Self {
            strategy: VerifyStrategy::Contains(substring.to_string()),
        }
    }

    /// Create a verifier that checks for any of the substrings.
    pub fn contains_any(substrings: Vec<String>) -> Self {
        Self {
            strategy: VerifyStrategy::ContainsAny(substrings),
        }
    }

    /// Create a verifier that checks for all substrings.
    pub fn contains_all(substrings: Vec<String>) -> Self {
        Self {
            strategy: VerifyStrategy::ContainsAll(substrings),
        }
    }

    /// Create a verifier with regex pattern.
    pub fn regex(pattern: &str) -> Self {
        Self {
            strategy: VerifyStrategy::Regex(pattern.to_string()),
        }
    }

    /// Create a verifier that always passes.
    pub fn always_pass() -> Self {
        Self {
            strategy: VerifyStrategy::AlwaysPass,
        }
    }

    /// Create a verifier that always fails.
    pub fn always_fail() -> Self {
        Self {
            strategy: VerifyStrategy::AlwaysFail,
        }
    }

    fn verify(&self, completion: &str) -> bool {
        match &self.strategy {
            VerifyStrategy::ExactMatch(expected) => completion.trim() == expected,
            VerifyStrategy::ExactMatchIgnoreCase(expected) => {
                completion.trim().to_lowercase() == *expected
            }
            VerifyStrategy::Contains(substring) => completion.contains(substring),
            VerifyStrategy::ContainsAny(substrings) => {
                substrings.iter().any(|s| completion.contains(s))
            }
            VerifyStrategy::ContainsAll(substrings) => {
                substrings.iter().all(|s| completion.contains(s))
            }
            VerifyStrategy::Regex(pattern) => regex::Regex::new(pattern)
                .map(|re| re.is_match(completion))
                .unwrap_or(false),
            VerifyStrategy::AlwaysPass => true,
            VerifyStrategy::AlwaysFail => false,
        }
    }
}

#[async_trait]
impl JudgeBackend for VerifierJudge {
    async fn score(&self, _prompt: &str, completion: &str) -> Result<JudgeDecision> {
        let passed = self.verify(completion);

        Ok(if passed {
            JudgeDecision::pass(1.0, 1.0)
        } else {
            JudgeDecision::fail(0.0, 1.0)
        })
    }

    fn name(&self) -> &'static str {
        "verifier"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::Decision;

    #[tokio::test]
    async fn test_exact_match() {
        let judge = VerifierJudge::exact_match("42");

        let pass = judge.score("Q", "42").await.unwrap();
        assert_eq!(pass.decision, Decision::Pass);

        let fail = judge.score("Q", "43").await.unwrap();
        assert_eq!(fail.decision, Decision::Fail);
    }

    #[tokio::test]
    async fn test_exact_match_ignore_case() {
        let judge = VerifierJudge::exact_match_ignore_case("Yes");

        let pass = judge.score("Q", "yes").await.unwrap();
        assert_eq!(pass.decision, Decision::Pass);

        let pass2 = judge.score("Q", "YES").await.unwrap();
        assert_eq!(pass2.decision, Decision::Pass);
    }

    #[tokio::test]
    async fn test_contains() {
        let judge = VerifierJudge::contains("answer is 42");

        let pass = judge
            .score("Q", "The answer is 42, as expected.")
            .await
            .unwrap();
        assert_eq!(pass.decision, Decision::Pass);

        let fail = judge.score("Q", "The answer is 43.").await.unwrap();
        assert_eq!(fail.decision, Decision::Fail);
    }

    #[tokio::test]
    async fn test_contains_any() {
        let judge = VerifierJudge::contains_any(vec!["correct".to_string(), "right".to_string()]);

        let pass1 = judge.score("Q", "That is correct!").await.unwrap();
        assert_eq!(pass1.decision, Decision::Pass);

        let pass2 = judge.score("Q", "You are right!").await.unwrap();
        assert_eq!(pass2.decision, Decision::Pass);

        let fail = judge.score("Q", "Wrong answer").await.unwrap();
        assert_eq!(fail.decision, Decision::Fail);
    }

    #[tokio::test]
    async fn test_regex() {
        let judge = VerifierJudge::regex(r"\b\d+\b");

        let pass = judge.score("Q", "The answer is 42").await.unwrap();
        assert_eq!(pass.decision, Decision::Pass);

        let fail = judge.score("Q", "No numbers here").await.unwrap();
        assert_eq!(fail.decision, Decision::Fail);
    }
}
