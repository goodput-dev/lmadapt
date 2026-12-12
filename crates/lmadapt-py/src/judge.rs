//! Python wrapper for JudgeRegistry.

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use lmadapt_judge::registry::{
    AnthropicConfig, EnsembleConfig, JudgeConfig, MockConfig, OpenAIConfig, VllmConfig,
};
use lmadapt_judge::JudgeRegistry;

use crate::types::PyJudgeDecision;

/// Python wrapper for JudgeRegistry.
#[pyclass(name = "JudgeRegistry")]
pub struct PyJudgeRegistry {
    inner: JudgeRegistry,
    runtime: Arc<tokio::runtime::Runtime>,
}

#[pymethods]
impl PyJudgeRegistry {
    /// Create a mock registry for testing.
    #[staticmethod]
    fn mock() -> PyResult<Self> {
        let runtime = tokio::runtime::Runtime::new()
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {}", e)))?;

        Ok(Self {
            inner: JudgeRegistry::mock(),
            runtime: Arc::new(runtime),
        })
    }

    /// Create a registry from configuration.
    ///
    /// Config dictionary keys:
    /// - default: str - Default backend name
    /// - openai: dict - OpenAI configuration
    /// - anthropic: dict - Anthropic configuration
    /// - vllm: dict - vLLM configuration
    /// - mock: dict - Mock configuration
    /// - ensemble: dict - Ensemble configuration
    #[staticmethod]
    #[pyo3(signature = (config=None))]
    fn from_config(config: Option<HashMap<String, PyObject>>, py: Python<'_>) -> PyResult<Self> {
        let runtime = tokio::runtime::Runtime::new()
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {}", e)))?;

        let judge_config = if let Some(cfg) = config {
            parse_judge_config(cfg, py)?
        } else {
            // Default to mock for testing
            JudgeConfig {
                default: "mock".to_string(),
                mock: Some(MockConfig {
                    always_pass: false,
                    score: Some(0.5),
                    pass_pattern: None,
                }),
                ..Default::default()
            }
        };

        let registry = JudgeRegistry::from_config(&judge_config)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create registry: {}", e)))?;

        Ok(Self {
            inner: registry,
            runtime: Arc::new(runtime),
        })
    }

    /// Score a prompt/completion pair.
    #[pyo3(signature = (prompt, completion, backend=None))]
    fn score(
        &self,
        prompt: &str,
        completion: &str,
        backend: Option<&str>,
    ) -> PyResult<PyJudgeDecision> {
        let judge = self
            .inner
            .get(backend)
            .ok_or_else(|| PyRuntimeError::new_err("Backend not found"))?;

        let prompt = prompt.to_string();
        let completion = completion.to_string();

        let result = self
            .runtime
            .block_on(async move { judge.score(&prompt, &completion).await });

        result
            .map(PyJudgeDecision::from)
            .map_err(|e| PyRuntimeError::new_err(format!("Scoring failed: {}", e)))
    }

    /// Score multiple prompt/completion pairs.
    #[pyo3(signature = (pairs, backend=None))]
    fn score_batch(
        &self,
        pairs: Vec<(String, String)>,
        backend: Option<&str>,
    ) -> PyResult<Vec<PyJudgeDecision>> {
        let judge = self
            .inner
            .get(backend)
            .ok_or_else(|| PyRuntimeError::new_err("Backend not found"))?;

        let result = self
            .runtime
            .block_on(async move { judge.score_batch(&pairs).await });

        result
            .map(|decisions| decisions.into_iter().map(PyJudgeDecision::from).collect())
            .map_err(|e| PyRuntimeError::new_err(format!("Batch scoring failed: {}", e)))
    }

    /// List available backend names.
    fn available_backends(&self) -> Vec<String> {
        self.inner
            .available_backends()
            .into_iter()
            .map(|s| s.to_string())
            .collect()
    }

    /// Check if a backend is healthy.
    #[pyo3(signature = (backend=None))]
    fn health_check(&self, backend: Option<&str>) -> PyResult<bool> {
        let judge = self
            .inner
            .get(backend)
            .ok_or_else(|| PyRuntimeError::new_err("Backend not found"))?;

        let result = self
            .runtime
            .block_on(async move { judge.health_check().await });

        result.map_err(|e| PyRuntimeError::new_err(format!("Health check failed: {}", e)))
    }

    fn __repr__(&self) -> String {
        format!("JudgeRegistry(backends={:?})", self.available_backends())
    }
}

/// Parse Python config dictionary into JudgeConfig.
fn parse_judge_config(config: HashMap<String, PyObject>, py: Python<'_>) -> PyResult<JudgeConfig> {
    let mut judge_config = JudgeConfig::default();

    if let Some(default) = config.get("default") {
        judge_config.default = default.extract::<String>(py)?;
    }

    if let Some(openai) = config.get("openai") {
        let openai_dict: HashMap<String, PyObject> = openai.extract(py)?;
        judge_config.openai = Some(OpenAIConfig {
            api_key: openai_dict
                .get("api_key")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
            model: openai_dict
                .get("model")
                .map(|v| v.extract::<String>(py))
                .transpose()?
                .unwrap_or_else(|| "gpt-4o-mini".to_string()),
            base_url: openai_dict
                .get("base_url")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
            rubric: openai_dict
                .get("rubric")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
        });
    }

    if let Some(anthropic) = config.get("anthropic") {
        let anthropic_dict: HashMap<String, PyObject> = anthropic.extract(py)?;
        judge_config.anthropic = Some(AnthropicConfig {
            api_key: anthropic_dict
                .get("api_key")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
            model: anthropic_dict
                .get("model")
                .map(|v| v.extract::<String>(py))
                .transpose()?
                .unwrap_or_else(|| "claude-3-5-haiku-20241022".to_string()),
            rubric: anthropic_dict
                .get("rubric")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
        });
    }

    if let Some(vllm) = config.get("vllm") {
        let vllm_dict: HashMap<String, PyObject> = vllm.extract(py)?;
        judge_config.vllm = Some(VllmConfig {
            endpoint: vllm_dict
                .get("endpoint")
                .map(|v| v.extract::<String>(py))
                .transpose()?
                .unwrap_or_else(|| "http://localhost:8000".to_string()),
            model: vllm_dict
                .get("model")
                .map(|v| v.extract::<String>(py))
                .transpose()?
                .unwrap_or_else(|| "default".to_string()),
            rubric: vllm_dict
                .get("rubric")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
        });
    }

    if let Some(mock) = config.get("mock") {
        let mock_dict: HashMap<String, PyObject> = mock.extract(py)?;
        judge_config.mock = Some(MockConfig {
            always_pass: mock_dict
                .get("always_pass")
                .map(|v| v.extract::<bool>(py))
                .transpose()?
                .unwrap_or(false),
            score: mock_dict
                .get("score")
                .map(|v| v.extract::<f32>(py))
                .transpose()?,
            pass_pattern: mock_dict
                .get("pass_pattern")
                .map(|v| v.extract::<String>(py))
                .transpose()?,
        });
    }

    if let Some(ensemble) = config.get("ensemble") {
        let ensemble_dict: HashMap<String, PyObject> = ensemble.extract(py)?;
        judge_config.ensemble = Some(EnsembleConfig {
            backends: ensemble_dict
                .get("backends")
                .map(|v| v.extract::<Vec<String>>(py))
                .transpose()?
                .unwrap_or_default(),
            strategy: ensemble_dict
                .get("strategy")
                .map(|v| v.extract::<String>(py))
                .transpose()?
                .unwrap_or_else(|| "majority".to_string()),
        });
    }

    Ok(judge_config)
}
