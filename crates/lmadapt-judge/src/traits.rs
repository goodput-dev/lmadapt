//! JudgeBackend trait definition.

use async_trait::async_trait;
use lmadapt_types::JudgeDecision;

use crate::Result;

/// Trait for judge backend implementations.
///
/// Judges evaluate model responses and produce structured decisions.
#[async_trait]
pub trait JudgeBackend: Send + Sync {
    /// Score a single (prompt, completion) pair.
    ///
    /// # Arguments
    /// * `prompt` - The original prompt/question
    /// * `completion` - The model's response
    ///
    /// # Returns
    /// A JudgeDecision with score, confidence, and optional rationale
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision>;

    /// Score a batch of (prompt, completion) pairs.
    ///
    /// Default implementation calls score() sequentially.
    /// Backends can override for more efficient batching.
    async fn score_batch(&self, pairs: &[(String, String)]) -> Result<Vec<JudgeDecision>> {
        let mut results = Vec::with_capacity(pairs.len());
        for (prompt, completion) in pairs {
            results.push(self.score(prompt, completion).await?);
        }
        Ok(results)
    }

    /// Backend name for logging and metrics.
    fn name(&self) -> &'static str;

    /// Check if the backend is healthy/available.
    async fn health_check(&self) -> Result<bool> {
        Ok(true)
    }
}
