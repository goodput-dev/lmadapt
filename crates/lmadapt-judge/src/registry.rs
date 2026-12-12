//! Judge registry for creating judges from configuration.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::backends::{AnthropicJudge, MockJudge, OllamaJudge, OpenAIJudge, VllmJudge};
use crate::ensemble::{AggregationStrategy, EnsembleJudge};
use crate::traits::JudgeBackend;
use crate::verifier::VerifierJudge;
use crate::{JudgeError, Result};

/// Configuration for the judge registry.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JudgeConfig {
    /// Default backend to use
    #[serde(default)]
    pub default: String,

    /// OpenAI configuration
    pub openai: Option<OpenAIConfig>,

    /// Anthropic configuration
    pub anthropic: Option<AnthropicConfig>,

    /// vLLM configuration
    pub vllm: Option<VllmConfig>,

    /// Ollama Cloud (or local Ollama) configuration. The Paper-1
    /// calibration panel uses this provider (see
    /// `memory/ollama-cloud-panel-provider.md`).
    pub ollama: Option<OllamaConfig>,

    /// Mock configuration (for testing)
    pub mock: Option<MockConfig>,

    /// Ensemble configuration
    pub ensemble: Option<EnsembleConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIConfig {
    /// API key (can use env var)
    pub api_key: Option<String>,
    /// Model to use
    #[serde(default = "default_openai_model")]
    pub model: String,
    /// Custom base URL
    pub base_url: Option<String>,
    /// Custom rubric template
    pub rubric: Option<String>,
}

fn default_openai_model() -> String {
    "gpt-4o-mini".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicConfig {
    /// API key (can use env var)
    pub api_key: Option<String>,
    /// Model to use
    #[serde(default = "default_anthropic_model")]
    pub model: String,
    /// Custom rubric template
    pub rubric: Option<String>,
}

fn default_anthropic_model() -> String {
    "claude-3-5-haiku-20241022".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VllmConfig {
    /// Endpoint URL
    #[serde(default = "default_vllm_endpoint")]
    pub endpoint: String,
    /// Model name
    pub model: String,
    /// Custom rubric template
    pub rubric: Option<String>,
}

fn default_vllm_endpoint() -> String {
    "http://localhost:8000".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaConfig {
    /// API key. Falls back to the `OLLAMA_API_KEY` env var if None.
    /// Local Ollama daemons typically run unauthenticated — pass the
    /// empty string in that case.
    pub api_key: Option<String>,
    /// Ollama-side model identifier (e.g. `qwen2.5:7b`,
    /// `llama3.1:70b`, `deepseek-r1:8b`).
    #[serde(default = "default_ollama_model")]
    pub model: String,
    /// Custom base URL. Default: `https://ollama.com/api`. Set to
    /// `http://localhost:11434/api` for a local daemon.
    pub base_url: Option<String>,
    /// Custom rubric template.
    pub rubric: Option<String>,
}

fn default_ollama_model() -> String {
    "qwen2.5:7b".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MockConfig {
    /// Whether to always pass
    #[serde(default)]
    pub always_pass: bool,
    /// Default score
    pub score: Option<f32>,
    /// Pattern to match for pass
    pub pass_pattern: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsembleConfig {
    /// Backends to include in ensemble
    pub backends: Vec<String>,
    /// Aggregation strategy
    #[serde(default)]
    pub strategy: String,
}

/// Registry for managing judge backends.
pub struct JudgeRegistry {
    backends: HashMap<String, Arc<dyn JudgeBackend>>,
    default: String,
}

impl std::fmt::Debug for JudgeRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.backends.keys().map(String::as_str).collect();
        f.debug_struct("JudgeRegistry")
            .field("backends", &names)
            .field("default", &self.default)
            .finish()
    }
}

impl JudgeRegistry {
    /// Create a registry from configuration.
    pub fn from_config(config: &JudgeConfig) -> Result<Self> {
        let mut backends: HashMap<String, Arc<dyn JudgeBackend>> = HashMap::new();

        // Create OpenAI backend if configured
        if let Some(openai_config) = &config.openai {
            let api_key = openai_config
                .api_key
                .clone()
                .or_else(|| std::env::var("OPENAI_API_KEY").ok())
                .ok_or_else(|| {
                    JudgeError::Configuration("OpenAI API key not provided".to_string())
                })?;

            let mut judge = OpenAIJudge::new(api_key, openai_config.model.clone());

            if let Some(base_url) = &openai_config.base_url {
                judge = judge.with_base_url(base_url.clone());
            }
            if let Some(rubric) = &openai_config.rubric {
                judge = judge.with_rubric(rubric.clone());
            }

            backends.insert("openai".to_string(), Arc::new(judge));
        }

        // Create Anthropic backend if configured
        if let Some(anthropic_config) = &config.anthropic {
            let api_key = anthropic_config
                .api_key
                .clone()
                .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
                .ok_or_else(|| {
                    JudgeError::Configuration("Anthropic API key not provided".to_string())
                })?;

            let mut judge = AnthropicJudge::new(api_key, anthropic_config.model.clone());

            if let Some(rubric) = &anthropic_config.rubric {
                judge = judge.with_rubric(rubric.clone());
            }

            backends.insert("anthropic".to_string(), Arc::new(judge));
        }

        // Create vLLM backend if configured
        if let Some(vllm_config) = &config.vllm {
            let mut judge = VllmJudge::new(vllm_config.endpoint.clone(), vllm_config.model.clone());

            if let Some(rubric) = &vllm_config.rubric {
                judge = judge.with_rubric(rubric.clone());
            }

            backends.insert("vllm".to_string(), Arc::new(judge));
        }

        // Create Ollama backend if configured. Falls back to the
        // OLLAMA_API_KEY env var for the cloud path; an empty key is
        // tolerated for local daemons (the request just omits the
        // Authorization header value, which the Ollama daemon
        // ignores).
        if let Some(ollama_config) = &config.ollama {
            let api_key = ollama_config
                .api_key
                .clone()
                .or_else(|| std::env::var("OLLAMA_API_KEY").ok())
                .unwrap_or_default();

            let mut judge = OllamaJudge::new(api_key, ollama_config.model.clone());
            if let Some(base_url) = &ollama_config.base_url {
                judge = judge.with_base_url(base_url.clone());
            }
            if let Some(rubric) = &ollama_config.rubric {
                judge = judge.with_rubric(rubric.clone());
            }
            backends.insert("ollama".to_string(), Arc::new(judge));
        }

        // Create mock backend if configured
        if let Some(mock_config) = &config.mock {
            let judge = if mock_config.always_pass {
                MockJudge::always_pass()
            } else if let Some(pattern) = &mock_config.pass_pattern {
                MockJudge::with_pass_pattern(pattern)
            } else {
                let mut j = MockJudge::new();
                if let Some(score) = mock_config.score {
                    j = j.with_score(score);
                }
                j
            };

            backends.insert("mock".to_string(), Arc::new(judge));
        }

        // Create ensemble if configured
        if let Some(ensemble_config) = &config.ensemble {
            let ensemble_backends: Vec<Arc<dyn JudgeBackend>> = ensemble_config
                .backends
                .iter()
                .filter_map(|name| backends.get(name).cloned())
                .collect();

            if !ensemble_backends.is_empty() {
                let strategy = match ensemble_config.strategy.as_str() {
                    "unanimous" => AggregationStrategy::Unanimous,
                    "average" => AggregationStrategy::AverageScore,
                    "max" => AggregationStrategy::MaxScore,
                    "min" => AggregationStrategy::MinScore,
                    "weighted" => AggregationStrategy::WeightedByConfidence,
                    _ => AggregationStrategy::MajorityVote,
                };

                let ensemble = EnsembleJudge::new(ensemble_backends).with_strategy(strategy);
                backends.insert("ensemble".to_string(), Arc::new(ensemble));
            }
        }

        // Determine default
        let default = if !config.default.is_empty() && backends.contains_key(&config.default) {
            config.default.clone()
        } else if backends.contains_key("openai") {
            "openai".to_string()
        } else if backends.contains_key("anthropic") {
            "anthropic".to_string()
        } else if backends.contains_key("vllm") {
            "vllm".to_string()
        } else if backends.contains_key("mock") {
            "mock".to_string()
        } else {
            return Err(JudgeError::Configuration(
                "No judge backends configured".to_string(),
            ));
        };

        Ok(Self { backends, default })
    }

    /// Create a registry with just a mock backend (for testing).
    pub fn mock() -> Self {
        let mut backends: HashMap<String, Arc<dyn JudgeBackend>> = HashMap::new();
        backends.insert("mock".to_string(), Arc::new(MockJudge::new()));

        Self {
            backends,
            default: "mock".to_string(),
        }
    }

    /// Get a backend by name.
    pub fn get(&self, name: Option<&str>) -> Option<Arc<dyn JudgeBackend>> {
        let key = name.unwrap_or(&self.default);
        self.backends.get(key).cloned()
    }

    /// Get the default backend.
    pub fn default_backend(&self) -> Arc<dyn JudgeBackend> {
        self.backends.get(&self.default).cloned().unwrap()
    }

    /// List available backend names.
    pub fn available_backends(&self) -> Vec<&str> {
        self.backends.keys().map(|s| s.as_str()).collect()
    }

    /// Register a custom backend.
    pub fn register(&mut self, name: &str, backend: Arc<dyn JudgeBackend>) {
        self.backends.insert(name.to_string(), backend);
    }

    /// Register a verifier backend.
    pub fn register_verifier(&mut self, name: &str, verifier: VerifierJudge) {
        self.backends.insert(name.to_string(), Arc::new(verifier));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mock_registry() {
        let registry = JudgeRegistry::mock();
        assert!(registry.get(Some("mock")).is_some());
        assert_eq!(registry.default, "mock");
    }

    #[test]
    fn test_from_config_mock() {
        let config = JudgeConfig {
            default: "mock".to_string(),
            mock: Some(MockConfig {
                always_pass: true,
                score: None,
                pass_pattern: None,
            }),
            ..Default::default()
        };

        let registry = JudgeRegistry::from_config(&config).unwrap();
        assert!(registry.get(Some("mock")).is_some());
    }

    #[test]
    fn test_register_verifier() {
        let mut registry = JudgeRegistry::mock();
        registry.register_verifier("exact_42", VerifierJudge::exact_match("42"));

        assert!(registry.get(Some("exact_42")).is_some());
    }
}
