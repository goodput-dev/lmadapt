//! Ollama Cloud judge backend.
//!
//! Hits `POST {base_url}/chat` with Bearer-token auth against the
//! Ollama Cloud REST API (or a local Ollama daemon when
//! `with_base_url("http://localhost:11434/api")` is set). This is the
//! Paper-1 calibration-panel provider — see
//! `memory/ollama-cloud-panel-provider.md` for the rationale.
//!
//! Ollama's request schema is close-enough to OpenAI's that the
//! rubric prompt and JSON-mode parsing logic mirror
//! [`crate::backends::OpenAIJudge`]; the differences are:
//!
//! - endpoint is `/chat` (not `/chat/completions`);
//! - response shape: `{ "message": { "content": "…" }, "done": …, … }`
//!   rather than OpenAI's `choices: [{ message: { content } }]`;
//! - JSON-mode is requested via `format: "json"` (a top-level field)
//!   rather than `response_format: { type: "json_object" }`;
//! - streaming is opt-in via `"stream": true`; we always disable it.

use async_trait::async_trait;
use lmadapt_types::{Decision, JudgeDecision};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::traits::JudgeBackend;
use crate::{JudgeError, Result};

/// Default system prompt template borrowed from OpenAIJudge.
const DEFAULT_RUBRIC: &str = r#"You are an expert judge evaluating a model's response.

Score this response on a 0.0 to 1.0 scale based on correctness, then return JSON only:

{
  "decision": "pass" | "fail" | "partial",
  "score": 0.0 to 1.0,
  "confidence": 0.0 to 1.0,
  "rationale": "brief explanation"
}

Task:
{prompt}

Response:
{completion}
"#;

const DEFAULT_BASE_URL: &str = "https://ollama.com/api";

/// Ollama Cloud (or local Ollama) judge.
#[derive(Debug, Clone)]
pub struct OllamaJudge {
    client: Client,
    api_key: String,
    model: String,
    rubric_template: String,
    base_url: String,
}

impl OllamaJudge {
    /// Build a new Ollama Cloud judge.
    ///
    /// `model` is the Ollama-side model identifier — e.g. `"qwen2.5:7b"`,
    /// `"llama3.1:70b"`, `"deepseek-r1:8b"`. See
    /// `https://ollama.com/library` for the catalogue.
    pub fn new(api_key: String, model: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            model,
            rubric_template: DEFAULT_RUBRIC.to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
        }
    }

    /// Read `OLLAMA_API_KEY` from the environment and default to the
    /// small Qwen2.5 model — cheapest cold start for the panel.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OLLAMA_API_KEY")
            .map_err(|_| JudgeError::Configuration("OLLAMA_API_KEY not set".to_string()))?;
        Ok(Self::new(api_key, "qwen2.5:7b".to_string()))
    }

    /// Override the rubric prompt template. `{prompt}` and `{completion}`
    /// are substituted at request time.
    pub fn with_rubric(mut self, rubric: String) -> Self {
        self.rubric_template = rubric;
        self
    }

    /// Override the base URL. Useful for hitting a local Ollama
    /// daemon (`http://localhost:11434/api`) during tests.
    pub fn with_base_url(mut self, url: String) -> Self {
        self.base_url = url.trim_end_matches('/').to_string();
        self
    }

    fn build_prompt(&self, prompt: &str, completion: &str) -> String {
        self.rubric_template
            .replace("{prompt}", prompt)
            .replace("{completion}", completion)
    }
}

#[async_trait]
impl JudgeBackend for OllamaJudge {
    async fn score(&self, prompt: &str, completion: &str) -> Result<JudgeDecision> {
        let rubric_prompt = self.build_prompt(prompt, completion);

        let request = ChatRequest {
            model: self.model.clone(),
            messages: vec![Message {
                role: "user".to_string(),
                content: rubric_prompt,
            }],
            format: Some("json".to_string()),
            stream: false,
            options: Some(Options { temperature: 0.0 }),
        };

        let response = self
            .client
            .post(format!("{}/chat", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_default();
            return Err(JudgeError::Api(format!(
                "Ollama API error ({status}): {error_text}"
            )));
        }

        let chat_response: ChatResponse = response
            .json()
            .await
            .map_err(|e| JudgeError::Parsing(format!("Failed to parse Ollama response: {e}")))?;

        parse_judge_response(&chat_response.message.content)
    }

    fn name(&self) -> &'static str {
        "ollama"
    }

    async fn health_check(&self) -> Result<bool> {
        // Ollama Cloud has /api/tags listing the available models;
        // local Ollama exposes the same. A 200 is enough to confirm
        // auth + reachability.
        let response = self
            .client
            .get(format!("{}/tags", self.base_url))
            .bearer_auth(&self.api_key)
            .send()
            .await?;
        Ok(response.status().is_success())
    }
}

fn parse_judge_response(content: &str) -> Result<JudgeDecision> {
    let parsed: JudgeResponse = serde_json::from_str(content).map_err(|e| {
        JudgeError::Parsing(format!(
            "Failed to parse Ollama judge JSON: {e} - content: {content}"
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
    format: Option<String>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<Options>,
}

#[derive(Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct Options {
    temperature: f32,
}

#[derive(Deserialize)]
struct ChatResponse {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_pass_response() {
        let json = r#"{"decision":"pass","score":0.95,"confidence":0.9,"rationale":"correct"}"#;
        let decision = parse_judge_response(json).unwrap();
        assert!(matches!(decision.decision, Decision::Pass));
        assert!((decision.score - 0.95).abs() < 1e-6);
        assert_eq!(decision.rationale.as_deref(), Some("correct"));
    }

    #[test]
    fn parses_minimal_response_with_defaults() {
        let json = r#"{"decision":"fail"}"#;
        let decision = parse_judge_response(json).unwrap();
        assert!(matches!(decision.decision, Decision::Fail));
        assert_eq!(decision.score, 0.0);
        assert!((decision.confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn falls_back_to_partial_on_unknown_label() {
        let json = r#"{"decision":"maybe","score":0.4}"#;
        let decision = parse_judge_response(json).unwrap();
        assert!(matches!(decision.decision, Decision::Partial));
        assert!((decision.score - 0.4).abs() < 1e-6);
    }

    #[test]
    fn rejects_garbage_payload() {
        let err = parse_judge_response("not json at all").unwrap_err();
        assert!(matches!(err, JudgeError::Parsing(_)));
    }

    #[test]
    fn with_base_url_strips_trailing_slash() {
        let judge = OllamaJudge::new("key".into(), "qwen2.5:7b".into())
            .with_base_url("http://localhost:11434/api/".into());
        assert_eq!(judge.base_url, "http://localhost:11434/api");
    }

    // Note: `from_env` is exercised end-to-end by the panel driver
    // tests (scripts/test_run_panel.py) under a real / fake env;
    // we don't unit-test it here to avoid mutating the process
    // environment (which would require unsafe blocks under the
    // workspace's unsafe_code = "warn" lint).
}
