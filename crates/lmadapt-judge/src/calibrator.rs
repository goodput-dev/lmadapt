//! Calibrator for estimating item difficulty and classifying skills using LLM.
//!
//! The Calibrator uses LLM judges to:
//! - Estimate the difficulty of items on a 0-1 scale
//! - Classify items into skill categories from a provided taxonomy
//!
//! ## Example
//!
//! ```no_run
//! use lmadapt_judge::{Calibrator, OpenAIJudge};
//! use lmadapt_types::Item;
//! use std::sync::Arc;
//!
//! # async fn example() -> lmadapt_judge::Result<()> {
//! let judge = Arc::new(OpenAIJudge::new("api-key".to_string(), "gpt-4o-mini".to_string()));
//! let calibrator = Calibrator::new(judge);
//!
//! let item = Item::new(
//!     "test".to_string(),
//!     "What is 2 + 2?".to_string(),
//!     vec!["math".to_string()],
//! );
//! let estimate = calibrator.estimate_difficulty(&item).await?;
//!
//! println!("Difficulty: {:.2}", estimate.difficulty);
//! println!("Confidence: {:.2}", estimate.confidence);
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::traits::JudgeBackend;
use crate::{JudgeError, Result};
use lmadapt_types::Item;

/// Result of difficulty estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifficultyEstimate {
    /// Estimated difficulty (0.0 = easy, 1.0 = hard)
    pub difficulty: f32,
    /// LLM's confidence in the estimate (0.0 to 1.0)
    pub confidence: f32,
    /// Explanation of the rating
    pub rationale: String,
    /// Sub-scores for individual factors
    pub factors: HashMap<String, f32>,
}

impl Default for DifficultyEstimate {
    fn default() -> Self {
        Self {
            difficulty: 0.5,
            confidence: 0.5,
            rationale: String::new(),
            factors: HashMap::new(),
        }
    }
}

/// Result of skill classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillClassification {
    /// Classified skills
    pub skills: Vec<String>,
    /// Explanation of the classification
    pub rationale: String,
    /// Confidence per skill
    pub confidence: HashMap<String, f32>,
}

/// Result of batch calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationResult {
    /// Item ID
    pub item_id: String,
    /// Difficulty estimate (if requested)
    pub difficulty: Option<DifficultyEstimate>,
    /// Skill classification (if requested)
    pub skills: Option<SkillClassification>,
    /// Whether calibration was successful
    pub success: bool,
    /// Error message if failed
    pub error: Option<String>,
}

/// Prompt template for difficulty estimation.
const DIFFICULTY_PROMPT: &str = r#"You are an expert at evaluating the difficulty of educational tasks for large language models.

Given the following task, estimate its difficulty on a scale from 0.0 (trivial) to 1.0 (extremely challenging).

Consider these factors:
1. **Cognitive Complexity** (0-1): How many reasoning steps are required?
2. **Domain Knowledge** (0-1): How much specialized knowledge is needed?
3. **Problem Size** (0-1): How complex is the input/output?
4. **Mistake Likelihood** (0-1): How likely is a capable model to make errors?

Task:
{prompt}

Respond in JSON format only, no other text:
{{
  "difficulty": 0.XX,
  "confidence": 0.XX,
  "rationale": "Brief explanation",
  "factors": {{
    "cognitive_complexity": 0.XX,
    "domain_knowledge": 0.XX,
    "problem_size": 0.XX,
    "mistake_likelihood": 0.XX
  }}
}}"#;

/// Prompt template for skill classification.
const SKILL_PROMPT: &str = r#"You are an expert at categorizing educational tasks.

Given the following task and a taxonomy of skills, select ALL applicable skills from the taxonomy.
Only select skills that are directly tested by this task.

Task:
{prompt}

Available skills (select from these only):
{taxonomy}

Respond in JSON format only, no other text:
{{
  "skills": ["skill1", "skill2"],
  "rationale": "Brief explanation of why these skills apply"
}}"#;

/// Calibrator for estimating item difficulty and classifying skills.
pub struct Calibrator {
    judge: Arc<dyn JudgeBackend>,
}

impl std::fmt::Debug for Calibrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Calibrator").finish_non_exhaustive()
    }
}

impl Calibrator {
    /// Create a new Calibrator with the given judge backend.
    pub fn new(judge: Arc<dyn JudgeBackend>) -> Self {
        Self { judge }
    }

    /// Estimate the difficulty of an item using LLM.
    ///
    /// Returns difficulty on a 0-1 scale with confidence and rationale.
    pub async fn estimate_difficulty(&self, item: &Item) -> Result<DifficultyEstimate> {
        let prompt = DIFFICULTY_PROMPT.replace("{prompt}", &item.prompt);

        // Use the judge to get a response - we're using the score method
        // and parsing the rationale as our JSON response
        let result = self.judge.score(&prompt, "").await?;

        // Parse the JSON from the rationale
        if let Some(rationale) = &result.rationale {
            self.parse_difficulty_response(rationale)
        } else {
            // Fallback: use the score as difficulty
            Ok(DifficultyEstimate {
                difficulty: result.score,
                confidence: result.confidence,
                rationale: String::new(),
                factors: HashMap::new(),
            })
        }
    }

    /// Classify an item into skill categories from a taxonomy.
    ///
    /// Only returns skills that are in the provided taxonomy.
    pub async fn classify_skills(
        &self,
        item: &Item,
        taxonomy: &[String],
    ) -> Result<SkillClassification> {
        let taxonomy_str = taxonomy
            .iter()
            .map(|s| format!("- {}", s))
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = SKILL_PROMPT
            .replace("{prompt}", &item.prompt)
            .replace("{taxonomy}", &taxonomy_str);

        let result = self.judge.score(&prompt, "").await?;

        if let Some(rationale) = &result.rationale {
            self.parse_skills_response(rationale, taxonomy)
        } else {
            Ok(SkillClassification {
                skills: vec![],
                rationale: String::new(),
                confidence: HashMap::new(),
            })
        }
    }

    /// Calibrate a batch of items for efficiency.
    ///
    /// Processes items in parallel where possible.
    pub async fn calibrate_batch(
        &self,
        items: &[Item],
        estimate_difficulty: bool,
        taxonomy: Option<&[String]>,
    ) -> Result<Vec<CalibrationResult>> {
        let mut results = Vec::with_capacity(items.len());

        // Process sequentially for now - could be parallelized with tokio::spawn
        for item in items {
            let mut result = CalibrationResult {
                item_id: item.item_id.clone(),
                difficulty: None,
                skills: None,
                success: true,
                error: None,
            };

            // Estimate difficulty if requested
            if estimate_difficulty {
                match self.estimate_difficulty(item).await {
                    Ok(estimate) => result.difficulty = Some(estimate),
                    Err(e) => {
                        result.success = false;
                        result.error = Some(format!("Difficulty estimation failed: {}", e));
                    }
                }
            }

            // Classify skills if taxonomy provided
            if let Some(tax) = taxonomy {
                match self.classify_skills(item, tax).await {
                    Ok(classification) => result.skills = Some(classification),
                    Err(e) => {
                        result.success = false;
                        if let Some(err) = &mut result.error {
                            err.push_str(&format!("; Skill classification failed: {}", e));
                        } else {
                            result.error = Some(format!("Skill classification failed: {}", e));
                        }
                    }
                }
            }

            results.push(result);
        }

        Ok(results)
    }

    /// Parse the difficulty estimation response JSON.
    fn parse_difficulty_response(&self, response: &str) -> Result<DifficultyEstimate> {
        // Try to extract JSON from the response
        let json_str = self.extract_json(response);

        #[derive(Deserialize)]
        struct DifficultyResponse {
            difficulty: f32,
            confidence: Option<f32>,
            rationale: Option<String>,
            factors: Option<HashMap<String, f32>>,
        }

        let parsed: DifficultyResponse = serde_json::from_str(&json_str).map_err(|e| {
            JudgeError::Parsing(format!("Failed to parse difficulty response: {}", e))
        })?;

        Ok(DifficultyEstimate {
            difficulty: parsed.difficulty.clamp(0.0, 1.0),
            confidence: parsed.confidence.unwrap_or(0.5).clamp(0.0, 1.0),
            rationale: parsed.rationale.unwrap_or_default(),
            factors: parsed.factors.unwrap_or_default(),
        })
    }

    /// Parse the skill classification response JSON.
    fn parse_skills_response(
        &self,
        response: &str,
        taxonomy: &[String],
    ) -> Result<SkillClassification> {
        let json_str = self.extract_json(response);

        #[derive(Deserialize)]
        struct SkillsResponse {
            skills: Vec<String>,
            rationale: Option<String>,
        }

        let parsed: SkillsResponse = serde_json::from_str(&json_str)
            .map_err(|e| JudgeError::Parsing(format!("Failed to parse skills response: {}", e)))?;

        // Filter to only include valid skills from taxonomy
        let valid_skills: Vec<String> = parsed
            .skills
            .into_iter()
            .filter(|s| taxonomy.contains(s))
            .collect();

        Ok(SkillClassification {
            skills: valid_skills,
            rationale: parsed.rationale.unwrap_or_default(),
            confidence: HashMap::new(),
        })
    }

    /// Extract JSON from a response that might have extra text.
    fn extract_json(&self, response: &str) -> String {
        // Try to find JSON object boundaries
        if let Some(start) = response.find('{') {
            if let Some(end) = response.rfind('}') {
                if end >= start {
                    return response[start..=end].to_string();
                }
            }
        }
        response.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockJudge;

    #[tokio::test]
    async fn test_estimate_difficulty_parsing() {
        // Create a mock judge that returns a JSON response in rationale
        let judge = MockJudge::new().with_rationale(
            r#"{"difficulty": 0.7, "confidence": 0.85, "rationale": "Complex problem", "factors": {"cognitive_complexity": 0.8}}"#
                .to_string(),
        );

        let calibrator = Calibrator::new(Arc::new(judge));
        let item = Item::new(
            "test".to_string(),
            "What is the integral of sin(x)?".to_string(),
            vec!["math".to_string()],
        );

        let result = calibrator.estimate_difficulty(&item).await.unwrap();

        assert!((result.difficulty - 0.7).abs() < 0.01);
        assert!((result.confidence - 0.85).abs() < 0.01);
        assert_eq!(result.rationale, "Complex problem");
    }

    #[tokio::test]
    async fn test_classify_skills_parsing() {
        let judge = MockJudge::new().with_rationale(
            r#"{"skills": ["algebra", "calculus"], "rationale": "Requires both skills"}"#
                .to_string(),
        );

        let calibrator = Calibrator::new(Arc::new(judge));
        let item = Item::new(
            "test".to_string(),
            "Find the derivative".to_string(),
            vec![],
        );
        let taxonomy = vec![
            "algebra".to_string(),
            "calculus".to_string(),
            "geometry".to_string(),
        ];

        let result = calibrator.classify_skills(&item, &taxonomy).await.unwrap();

        assert_eq!(result.skills, vec!["algebra", "calculus"]);
    }

    #[tokio::test]
    async fn test_classify_skills_filters_invalid() {
        let judge = MockJudge::new().with_rationale(
            r#"{"skills": ["algebra", "invalid_skill", "calculus"], "rationale": "Test"}"#
                .to_string(),
        );

        let calibrator = Calibrator::new(Arc::new(judge));
        let item = Item::new(
            "test".to_string(),
            "Find the derivative".to_string(),
            vec![],
        );
        let taxonomy = vec!["algebra".to_string(), "calculus".to_string()];

        let result = calibrator.classify_skills(&item, &taxonomy).await.unwrap();

        // Should only include valid skills
        assert_eq!(result.skills, vec!["algebra", "calculus"]);
        assert!(!result.skills.contains(&"invalid_skill".to_string()));
    }
}
