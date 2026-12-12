//! OpenAI judge backend.

use async_trait::async_trait;
use lmadapt_types::{Decision, JudgeDecision};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::traits::JudgeBackend;
use crate::{JudgeError, Result};

/// OpenAI-based judge using GPT-4 or similar models.
#[derive(Debug, Clone)]
pub struct OpenAIJudge {
    client: Client,
    api_key: String,
    model: String,
    rubric_template: String,
    base_url: String,
}

impl OpenAIJudge {
    /// Create a new OpenAI judge.
    pub fn new(api_key: String, model: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            model,
            rubric_template: DEFAULT_RUBRIC.to_string(),
            base_url: "https://api.openai.com/v1".to_string(),
        }
    }

    /// Create from environment variable.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| JudgeError::Configuration("OPENAI_API_KEY not set".to_string()))?;

        Ok(Self::new(api_key, "gpt-4o-mini".to_string()))
    }

    /// Set a custom rubric template.
    pub fn with_rubric(mut self, rubric: String) -> Self {
        self.rubric_template = rubric;
        self
    }

    /// Set a custom base URL (for proxies or compatible APIs).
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
impl JudgeBackend for OpenAIJudge {
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision> {
        let rubric_prompt = self.build_prompt(prompt, completion);

        let request = ChatRequest {
            model: self.model.clone(),
            messages: vec![Message {
                role: "user".to_string(),
                content: rubric_prompt,
            }],
            response_format: Some(ResponseFormat {
                r#type: "json_object".to_string(),
            }),
            temperature: Some(0.0),
        };

        let response = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(JudgeError::Api(format!("OpenAI API error: {}", error_text)));
        }

        let chat_response: ChatResponse = response
            .json()
            .await
            .map_err(|e| JudgeError::Parsing(format!("Failed to parse OpenAI response: {}", e)))?;

        let content = chat_response
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .unwrap_or_default();

        parse_judge_response(&content)
    }

    fn name(&self) -> &'static str {
        "openai"
    }

    async fn health_check(&self) -> Result<bool> {
        // Simple health check by listing models
        let response = self
            .client
            .get(format!("{}/models", self.base_url))
            .bearer_auth(&self.api_key)
            .send()
            .await?;

        Ok(response.status().is_success())
    }
}

/// Parse JSON response from LLM into JudgeDecision.
fn parse_judge_response(content: &str) -> Result<JudgeDecision> {
    let parsed: JudgeResponse = serde_json::from_str(content).map_err(|e| {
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

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ResponseFormat {
    r#type: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
}

#[derive(Deserialize)]
struct ResponseMessage {
    content: String,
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
Evaluate whether the response correctly answers the prompt. Provide your assessment as JSON:

```json
{
  "decision": "pass" or "fail" or "partial",
  "score": 0.0 to 1.0,
  "confidence": 0.0 to 1.0,
  "rationale": "Brief explanation"
}
```"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_judge_response() {
        let json = r#"{"decision": "pass", "score": 0.95, "confidence": 0.9, "rationale": "Correct answer"}"#;
        let result = parse_judge_response(json).unwrap();

        assert_eq!(result.decision, Decision::Pass);
        assert!((result.score - 0.95).abs() < 0.01);
        assert!(result.rationale.is_some());
    }

    #[test]
    fn test_parse_minimal_response() {
        let json = r#"{"decision": "fail"}"#;
        let result = parse_judge_response(json).unwrap();

        assert_eq!(result.decision, Decision::Fail);
        assert_eq!(result.score, 0.0); // Default for fail
    }
}
