//! Anthropic Claude judge backend.

use async_trait::async_trait;
use lmadapt_types::{Decision, JudgeDecision};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::traits::JudgeBackend;
use crate::{JudgeError, Result};

/// Anthropic Claude-based judge.
#[derive(Debug, Clone)]
pub struct AnthropicJudge {
    client: Client,
    api_key: String,
    model: String,
    rubric_template: String,
    base_url: String,
}

impl AnthropicJudge {
    /// Create a new Anthropic judge.
    pub fn new(api_key: String, model: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            model,
            rubric_template: DEFAULT_RUBRIC.to_string(),
            base_url: "https://api.anthropic.com/v1".to_string(),
        }
    }

    /// Create from environment variable.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .map_err(|_| JudgeError::Configuration("ANTHROPIC_API_KEY not set".to_string()))?;

        Ok(Self::new(api_key, "claude-3-5-haiku-20241022".to_string()))
    }

    /// Set a custom rubric template.
    pub fn with_rubric(mut self, rubric: String) -> Self {
        self.rubric_template = rubric;
        self
    }

    /// Set a custom base URL.
    pub fn with_base_url(mut self, url: String) -> Self {
        self.base_url = url;
        self
    }

    fn build_prompt(&self, prompt: &str, completion: &str) -> String {
        self.rubric_template
            .replace("{prompt}", prompt)
            .replace("{completion}", completion)
    }
}

#[async_trait]
impl JudgeBackend for AnthropicJudge {
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision> {
        let rubric_prompt = self.build_prompt(prompt, completion);

        let request = MessagesRequest {
            model: self.model.clone(),
            max_tokens: 1024,
            messages: vec![MessageContent {
                role: "user".to_string(),
                content: rubric_prompt,
            }],
        };

        let response = self
            .client
            .post(format!("{}/messages", self.base_url))
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(JudgeError::Api(format!(
                "Anthropic API error: {}",
                error_text
            )));
        }

        let messages_response: MessagesResponse = response.json().await.map_err(|e| {
            JudgeError::Parsing(format!("Failed to parse Anthropic response: {}", e))
        })?;

        let content = messages_response
            .content
            .first()
            .map(|c| c.text.clone())
            .unwrap_or_default();

        parse_judge_response(&content)
    }

    fn name(&self) -> &'static str {
        "anthropic"
    }
}

/// Parse JSON response from LLM into JudgeDecision.
fn parse_judge_response(content: &str) -> Result<JudgeDecision> {
    // Try to extract JSON from the response (may be wrapped in markdown)
    let json_content = extract_json(content);

    let parsed: JudgeResponse = serde_json::from_str(&json_content).map_err(|e| {
        JudgeError::Parsing(format!(
            "Failed to parse judge JSON: {} - content: {}",
            e, content
        ))
    })?;

    let decision = match parsed.decision.to_lowercase().as_str() {
        "pass" | "correct" | "yes" => Decision::Pass,
        "fail" | "incorrect" | "no" => Decision::Fail,
        _ => Decision::Partial,
    };

    let score = parsed.score.unwrap_or(match decision {
        Decision::Pass => 1.0,
        Decision::Fail => 0.0,
        Decision::Partial => 0.5,
    });

    let confidence = parsed.confidence.unwrap_or(0.9);

    let mut judge_decision = match decision {
        Decision::Pass => JudgeDecision::pass(score, confidence),
        Decision::Fail => JudgeDecision::fail(score, confidence),
        Decision::Partial => JudgeDecision::partial(score, confidence),
    };

    if let Some(rationale) = parsed.rationale {
        judge_decision = judge_decision.with_rationale(rationale);
    }

    Ok(judge_decision)
}

/// Extract JSON from potentially markdown-wrapped content.
fn extract_json(content: &str) -> String {
    // Try to find JSON block
    if let Some(start) = content.find('{') {
        if let Some(end) = content.rfind('}') {
            return content[start..=end].to_string();
        }
    }
    content.to_string()
}

#[derive(Serialize)]
struct MessagesRequest {
    model: String,
    max_tokens: u32,
    messages: Vec<MessageContent>,
}

#[derive(Serialize)]
struct MessageContent {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct MessagesResponse {
    content: Vec<ContentBlock>,
}

#[derive(Deserialize)]
struct ContentBlock {
    text: String,
}

#[derive(Deserialize)]
struct JudgeResponse {
    decision: String,
    score: Option<f32>,
    confidence: Option<f32>,
    rationale: Option<String>,
}

const DEFAULT_RUBRIC: &str = r#"You are an expert evaluator. Assess the following response to the given prompt.

## Prompt
{prompt}

## Response
{completion}

## Instructions
Evaluate whether the response correctly answers the prompt. Provide your assessment as JSON only (no markdown):

{"decision": "pass" or "fail" or "partial", "score": 0.0 to 1.0, "confidence": 0.0 to 1.0, "rationale": "Brief explanation"}"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_json() {
        let wrapped = r#"Here is the assessment:
```json
{"decision": "pass", "score": 0.95}
```"#;
        let extracted = extract_json(wrapped);
        assert!(extracted.contains("decision"));
    }

    #[test]
    fn test_parse_judge_response() {
        let json = r#"{"decision": "pass", "score": 0.95, "confidence": 0.9}"#;
        let result = parse_judge_response(json).unwrap();

        assert_eq!(result.decision, Decision::Pass);
    }
}
