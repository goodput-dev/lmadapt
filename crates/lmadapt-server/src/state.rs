//! Shared application state.

use std::sync::Arc;

use lmadapt_judge::registry::JudgeConfig;
use lmadapt_judge::JudgeRegistry;
use lmadapt_select::SelectionPolicy;
use lmadapt_store::LmadaptDb;
use lmadapt_types::{Mixture, PolicyConfig};

use crate::config::{JudgeConfigWrapper, SelectionConfig, ServerConfig};

/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    /// The database.
    pub db: Arc<LmadaptDb>,

    /// The selection policy.
    pub policy: Arc<SelectionPolicy>,

    /// The judge registry.
    pub judge: Arc<JudgeRegistry>,
}

impl AppState {
    /// Create application state from configuration.
    pub fn from_config(config: &ServerConfig) -> Result<Self, Box<dyn std::error::Error>> {
        // Open database
        let db = LmadaptDb::open(&config.database.path)?;

        // Create selection policy
        let policy = create_selection_policy(&config.selection);

        // Create judge registry
        let judge = create_judge_registry(&config.judge)?;

        Ok(Self {
            db: Arc::new(db),
            policy: Arc::new(policy),
            judge: Arc::new(judge),
        })
    }
}

fn create_selection_policy(config: &SelectionConfig) -> SelectionPolicy {
    let policy_config = PolicyConfig::new("default".to_string())
        .with_frontier_band(config.frontier_low, config.frontier_high)
        .with_mixture(Mixture::new(
            config.mixture_frontier,
            config.mixture_easy,
            config.mixture_explore,
        ));

    SelectionPolicy::new(policy_config)
}

fn create_judge_registry(
    config: &JudgeConfigWrapper,
) -> Result<JudgeRegistry, lmadapt_judge::JudgeError> {
    let mut judge_config = JudgeConfig {
        default: config.default.clone(),
        ..JudgeConfig::default()
    };

    if let Some(openai) = &config.openai {
        judge_config.openai = Some(lmadapt_judge::registry::OpenAIConfig {
            api_key: openai.api_key.clone(),
            model: openai
                .model
                .clone()
                .unwrap_or_else(|| "gpt-4o-mini".to_string()),
            base_url: openai.base_url.clone(),
            rubric: None,
        });
    }

    if let Some(anthropic) = &config.anthropic {
        judge_config.anthropic = Some(lmadapt_judge::registry::AnthropicConfig {
            api_key: anthropic.api_key.clone(),
            model: anthropic
                .model
                .clone()
                .unwrap_or_else(|| "claude-3-5-haiku-20241022".to_string()),
            rubric: None,
        });
    }

    if let Some(vllm) = &config.vllm {
        judge_config.vllm = Some(lmadapt_judge::registry::VllmConfig {
            endpoint: vllm.endpoint.clone(),
            model: vllm.model.clone(),
            rubric: None,
        });
    }

    if let Some(ollama) = &config.ollama {
        judge_config.ollama = Some(lmadapt_judge::registry::OllamaConfig {
            api_key: ollama.api_key.clone(),
            model: ollama
                .model
                .clone()
                .unwrap_or_else(|| "qwen2.5:7b".to_string()),
            base_url: ollama.base_url.clone(),
            rubric: None,
        });
    }

    if let Some(mock) = &config.mock {
        judge_config.mock = Some(lmadapt_judge::registry::MockConfig {
            always_pass: mock.always_pass.unwrap_or(false),
            score: mock.score,
            pass_pattern: None,
        });
    }

    // If no backends configured, use mock
    if judge_config.openai.is_none()
        && judge_config.anthropic.is_none()
        && judge_config.vllm.is_none()
        && judge_config.ollama.is_none()
        && judge_config.mock.is_none()
    {
        judge_config.mock = Some(lmadapt_judge::registry::MockConfig {
            always_pass: false,
            score: Some(0.5),
            pass_pattern: None,
        });
        judge_config.default = "mock".to_string();
    }

    JudgeRegistry::from_config(&judge_config)
}
