//! Server configuration.

use std::path::PathBuf;

use clap::Parser;
use serde::{Deserialize, Serialize};

/// Command line arguments for the server.
#[derive(Parser, Debug)]
#[command(name = "lmadapt-server")]
#[command(about = "NNG and HTTP server for lmadapt")]
pub struct Args {
    /// Path to the database directory.
    #[arg(short, long, default_value = "./lmadapt.db")]
    pub db_path: PathBuf,

    /// HTTP server address.
    #[arg(long, default_value = "0.0.0.0:8080")]
    pub http_addr: String,

    /// Path to configuration file.
    #[arg(short, long)]
    pub config: Option<PathBuf>,

    /// Log level (trace, debug, info, warn, error).
    #[arg(long, default_value = "info")]
    pub log_level: String,

    /// Enable CORS for all origins.
    #[arg(long, default_value = "false")]
    pub cors: bool,
}

/// Server configuration loaded from file or defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ServerConfig {
    /// HTTP server configuration.
    #[serde(default)]
    pub http: HttpConfig,

    /// Database configuration.
    #[serde(default)]
    pub database: DatabaseConfig,

    /// Selection policy configuration.
    #[serde(default)]
    pub selection: SelectionConfig,

    /// Judge configuration.
    #[serde(default)]
    pub judge: JudgeConfigWrapper,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpConfig {
    /// Server address.
    #[serde(default = "default_http_addr")]
    pub address: String,

    /// Enable CORS.
    #[serde(default)]
    pub cors: bool,

    /// Request timeout in seconds.
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

fn default_http_addr() -> String {
    "0.0.0.0:8080".to_string()
}

fn default_timeout() -> u64 {
    30
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            address: default_http_addr(),
            cors: false,
            timeout_secs: default_timeout(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatabaseConfig {
    /// Database path.
    #[serde(default = "default_db_path")]
    pub path: String,
}

fn default_db_path() -> String {
    "./lmadapt.db".to_string()
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            path: default_db_path(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionConfig {
    /// Frontier band low threshold.
    #[serde(default = "default_frontier_low")]
    pub frontier_low: f32,

    /// Frontier band high threshold.
    #[serde(default = "default_frontier_high")]
    pub frontier_high: f32,

    /// Mixture: frontier weight.
    #[serde(default = "default_mixture_frontier")]
    pub mixture_frontier: f32,

    /// Mixture: easy weight.
    #[serde(default = "default_mixture_easy")]
    pub mixture_easy: f32,

    /// Mixture: explore weight.
    #[serde(default = "default_mixture_explore")]
    pub mixture_explore: f32,
}

fn default_frontier_low() -> f32 {
    0.3
}

fn default_frontier_high() -> f32 {
    0.7
}

fn default_mixture_frontier() -> f32 {
    0.6
}

fn default_mixture_easy() -> f32 {
    0.2
}

fn default_mixture_explore() -> f32 {
    0.2
}

impl Default for SelectionConfig {
    fn default() -> Self {
        Self {
            frontier_low: default_frontier_low(),
            frontier_high: default_frontier_high(),
            mixture_frontier: default_mixture_frontier(),
            mixture_easy: default_mixture_easy(),
            mixture_explore: default_mixture_explore(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JudgeConfigWrapper {
    /// Default backend to use.
    #[serde(default)]
    pub default: String,

    /// OpenAI configuration.
    pub openai: Option<OpenAIJudgeConfig>,

    /// Anthropic configuration.
    pub anthropic: Option<AnthropicJudgeConfig>,

    /// vLLM configuration.
    pub vllm: Option<VllmJudgeConfig>,

    /// Ollama Cloud (or local Ollama) configuration. This is the
    /// Paper-1 calibration-panel provider.
    pub ollama: Option<OllamaJudgeConfig>,

    /// Mock configuration.
    pub mock: Option<MockJudgeConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIJudgeConfig {
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub base_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicJudgeConfig {
    pub api_key: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VllmJudgeConfig {
    pub endpoint: String,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaJudgeConfig {
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub base_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MockJudgeConfig {
    pub always_pass: Option<bool>,
    pub score: Option<f32>,
}

impl ServerConfig {
    /// Load configuration from a file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, std::io::Error> {
        let content = std::fs::read_to_string(path)?;
        serde_json::from_str(&content)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
    }

    /// Merge with command line arguments.
    pub fn merge_with_args(&mut self, args: &Args) {
        self.http.address = args.http_addr.clone();
        self.http.cors = args.cors;
        self.database.path = args.db_path.to_string_lossy().to_string();
    }
}
