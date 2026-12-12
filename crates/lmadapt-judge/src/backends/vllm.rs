//! vLLM local server judge backend.

use async_trait::async_trait;
use lmadapt_types::{Decision, JudgeDecision};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::traits::JudgeBackend;
use crate::{JudgeError, Result};

/// vLLM-based judge for local model serving.
///
/// Uses the OpenAI-compatible API provided by vLLM.
#[derive(Debug, Clone)]
pub struct VllmJudge {
    client: Client,
    endpoint: String,
    model: String,
    rubric_template: String,
}

impl VllmJudge {
    /// Create a new vLLM judge.
    pub fn new(endpoint: String, model: String) -> Self {
        Self {
            client: Client::new(),
            endpoint,
            model,
            rubric_template: DEFAULT_RUBRIC.to_string(),
        }
    }

    /// Create with default local endpoint.
    pub fn local(model: String) -> Self {
        Self::new("http://localhost:8000".to_string(), model)
    }

    /// Set a custom rubric template.
    pub fn with_rubric(mut self, rubric: String) -> Self {
        self.rubric_template = rubric;
        self
    }

    fn build_prompt(&self, prompt: &str, completion: &str) -> String {
        self.rubric_template
            .replace("{prompt}", prompt)
            .replace("{completion}", completion)
    }
}

#[async_trait]
impl JudgeBackend for VllmJudge {
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision> {
        let rubric_prompt = self.build_prompt(prompt, completion);

        let request = ChatRequest {
            model: self.model.clone(),
            messages: vec![Message {
                role: "user".to_string(),
                content: rubric_prompt,
            }],
            temperature: Some(0.0),
            max_tokens: Some(512),
        };

        let response = self
            .client
            .post(format!("{}/v1/chat/completions", self.endpoint))
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(JudgeError::Api(format!("vLLM API error: {}", error_text)));
        }

        let chat_response: ChatResponse = response
            .json()
            .await
            .map_err(|e| JudgeError::Parsing(format!("Failed to parse vLLM response: {}", e)))?;

        let content = chat_response
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .unwrap_or_default();

        parse_judge_response(&content)
    }

    fn name(&self) -> &'static str {
        "vllm"
    }

    async fn health_check(&self) -> Result<bool> {
        let response = self
            .client
            .get(format!("{}/health", self.endpoint))
            .send()
            .await?;

        Ok(response.status().is_success())
    }
}

/// Parse JSON response from LLM into JudgeDecision.
fn parse_judge_response(content: &str) -> Result<JudgeDecision> {
    // Try to extract JSON from the response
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
    if let Some(start) = content.find('{') {
        if let Some(end) = content.rfind('}') {
            return content[start..=end].to_string();
        }
    }
    content.to_string()
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

#[derive(Serialize)]
struct Message {
    role: String,
    content: String,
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

const DEFAULT_RUBRIC: &str = r#"You are an expert evaluator. Assess the following response.

## Prompt
{prompt}

## Response
{completion}

## Instructions
Respond with JSON only:
{"decision": "pass" or "fail", "score": 0.0 to 1.0, "confidence": 0.0 to 1.0, "rationale": "explanation"}"#;
