//! Calibrate command - estimate item difficulty using LLM judges.

use clap::Args;
use lmadapt_judge::registry::{
    AnthropicConfig, JudgeConfig, OllamaConfig, OpenAIConfig, VllmConfig,
};
use lmadapt_judge::{Calibrator, JudgeRegistry};
use lmadapt_store::LmadaptDb;
use lmadapt_types::{logit_clamped, ItemUpdate, LOGIT_CLAMP_EPS};

#[derive(Args)]
pub struct CalibrateArgs {
    /// Backend to use for calibration (openai, anthropic, vllm)
    #[arg(short, long, default_value = "openai")]
    backend: String,

    /// Filter items by skill
    #[arg(long)]
    skill: Option<String>,

    /// Specific item IDs to calibrate (comma-separated)
    #[arg(long, value_delimiter = ',')]
    items: Option<Vec<String>>,

    /// Maximum number of items to calibrate
    #[arg(long)]
    limit: Option<usize>,

    /// Only calibrate items without existing difficulty estimates
    #[arg(long)]
    uncalibrated_only: bool,

    /// Show calibration status instead of running calibration
    #[arg(long)]
    status: bool,

    /// Dry run - show what would be calibrated without making changes
    #[arg(long)]
    dry_run: bool,

    /// OpenAI API key (or set OPENAI_API_KEY env var)
    #[arg(long)]
    openai_api_key: Option<String>,

    /// Anthropic API key (or set ANTHROPIC_API_KEY env var)
    #[arg(long)]
    anthropic_api_key: Option<String>,

    /// vLLM endpoint URL
    #[arg(long, default_value = "http://localhost:8000")]
    vllm_endpoint: String,

    /// Model to use for calibration
    #[arg(long)]
    model: Option<String>,

    /// Skill taxonomy for classification (comma-separated)
    #[arg(long, value_delimiter = ',')]
    taxonomy: Option<Vec<String>>,

    /// Also classify skills using LLM
    #[arg(long)]
    classify_skills: bool,
}

pub fn run(db: LmadaptDb, args: CalibrateArgs) -> Result<(), Box<dyn std::error::Error>> {
    // If status flag is set, show calibration status
    if args.status {
        return show_status(&db);
    }

    // Build judge configuration
    let config = build_judge_config(&args)?;
    let registry = JudgeRegistry::from_config(&config)?;

    // Get the backend
    let backend = registry
        .get(Some(&args.backend))
        .ok_or_else(|| format!("Backend '{}' not configured", args.backend))?;

    let calibrator = Calibrator::new(backend);

    // Collect items to calibrate
    let items = collect_items(&db, &args)?;

    if items.is_empty() {
        println!("No items to calibrate.");
        return Ok(());
    }

    println!("Found {} items to calibrate", items.len());

    if args.dry_run {
        println!("\nDry run - would calibrate:");
        for item in items.iter().take(20) {
            println!(
                "  - {} (current difficulty: {:.2})",
                item.item_id, item.difficulty
            );
        }
        if items.len() > 20 {
            println!("  ... and {} more", items.len() - 20);
        }
        return Ok(());
    }

    // Run calibration
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async { run_calibration(&db, &calibrator, items, &args).await })
}

fn show_status(db: &LmadaptDb) -> Result<(), Box<dyn std::error::Error>> {
    let stats = db.stats();

    // Count items by calibration state
    let mut calibrated = 0;
    let mut uncalibrated = 0;
    let mut total_difficulty = 0.0f32;

    // Iterate through all items to count calibration states
    let all_item_ids = db.all_item_ids()?;
    for item_id in &all_item_ids {
        if let Some(item) = db.get_item_owned(item_id)? {
            // Consider items with non-zero difficulty as calibrated
            // (This is a heuristic - could be improved with explicit calibration tracking)
            if item.difficulty.abs() > 0.001
                || item
                    .created_by
                    .as_ref()
                    .map(|s: &String| s.contains("calibrat"))
                    .unwrap_or(false)
            {
                calibrated += 1;
                total_difficulty += item.difficulty;
            } else {
                uncalibrated += 1;
            }
        }
    }

    println!("Calibration Status");
    println!("==================");
    println!();
    println!("Total items:     {}", stats.items_count);
    println!(
        "Calibrated:      {} ({:.1}%)",
        calibrated,
        100.0 * calibrated as f64 / stats.items_count.max(1) as f64
    );
    println!("Uncalibrated:    {}", uncalibrated);
    if calibrated > 0 {
        println!(
            "Avg difficulty:  {:.3}",
            total_difficulty / calibrated as f32
        );
    }

    Ok(())
}

fn build_judge_config(args: &CalibrateArgs) -> Result<JudgeConfig, Box<dyn std::error::Error>> {
    let mut config = JudgeConfig {
        default: args.backend.clone(),
        ..JudgeConfig::default()
    };

    match args.backend.as_str() {
        "openai" => {
            config.openai = Some(OpenAIConfig {
                api_key: args
                    .openai_api_key
                    .clone()
                    .or_else(|| std::env::var("OPENAI_API_KEY").ok()),
                model: args
                    .model
                    .clone()
                    .unwrap_or_else(|| "gpt-4o-mini".to_string()),
                base_url: None,
                rubric: None,
            });
        }
        "anthropic" => {
            config.anthropic = Some(AnthropicConfig {
                api_key: args
                    .anthropic_api_key
                    .clone()
                    .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok()),
                model: args
                    .model
                    .clone()
                    .unwrap_or_else(|| "claude-3-5-haiku-20241022".to_string()),
                rubric: None,
            });
        }
        "vllm" => {
            config.vllm = Some(VllmConfig {
                endpoint: args.vllm_endpoint.clone(),
                model: args
                    .model
                    .clone()
                    .ok_or("--model is required for vLLM backend")?,
                rubric: None,
            });
        }
        "ollama" => {
            // OLLAMA_API_KEY is consumed inside JudgeRegistry::from_config
            // — passing api_key=None here lets the env var win. Pass an
            // explicit empty string via OLLAMA_API_KEY="" for a local
            // daemon.
            config.ollama = Some(OllamaConfig {
                api_key: None,
                model: args
                    .model
                    .clone()
                    .unwrap_or_else(|| "qwen2.5:7b".to_string()),
                base_url: None,
                rubric: None,
            });
        }
        _ => {
            return Err(format!("Unknown backend: {}", args.backend).into());
        }
    }

    Ok(config)
}

fn collect_items(
    db: &LmadaptDb,
    args: &CalibrateArgs,
) -> Result<Vec<lmadapt_types::Item>, Box<dyn std::error::Error>> {
    let mut items = Vec::new();

    // If specific items are requested
    if let Some(item_ids) = &args.items {
        for item_id in item_ids {
            if let Some(item) = db.get_item_owned(item_id)? {
                items.push(item);
            } else {
                eprintln!("Warning: Item '{}' not found", item_id);
            }
        }
    } else if let Some(skill) = &args.skill {
        // Filter by skill
        let item_ids = db.items_by_skill(skill)?;
        for item_id in item_ids {
            if let Some(item) = db.get_item_owned(&item_id)? {
                items.push(item);
            }
        }
    } else {
        // All items
        let item_ids = db.all_item_ids()?;
        for item_id in item_ids {
            if let Some(item) = db.get_item_owned(&item_id)? {
                items.push(item);
            }
        }
    }

    // Filter uncalibrated only
    if args.uncalibrated_only {
        items.retain(|item| {
            item.difficulty.abs() < 0.001
                && !item
                    .created_by
                    .as_ref()
                    .map(|s: &String| s.contains("calibrat"))
                    .unwrap_or(false)
        });
    }

    // Apply limit
    if let Some(limit) = args.limit {
        items.truncate(limit);
    }

    Ok(items)
}

async fn run_calibration(
    db: &LmadaptDb,
    calibrator: &Calibrator,
    items: Vec<lmadapt_types::Item>,
    args: &CalibrateArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    let total = items.len();
    let mut calibrated = 0;
    let mut failed = 0;
    let mut total_difficulty = 0.0f32;

    println!("\nCalibrating {} items...\n", total);

    for (idx, item) in items.iter().enumerate() {
        print!("[{}/{}] {} ... ", idx + 1, total, item.item_id);

        // Estimate difficulty. The Calibrator returns a probability-scale
        // rating in [0, 1] ("perceived hardness"); Item.difficulty is the
        // IRT `b` parameter on the logit scale, so we apply a clamped
        // logit transform here. This is a *cold-start prior* on b — ENEM
        // (arXiv:2602.06631) shows LLM zero-shot rating is unreliable as
        // an absolute estimator and should be replaced by response-based
        // MMLE as soon as attempts are available.
        match calibrator.estimate_difficulty(item).await {
            Ok(estimate) => {
                let b = logit_clamped(estimate.difficulty, LOGIT_CLAMP_EPS);
                let mut update = ItemUpdate {
                    difficulty: Some(b),
                    ..ItemUpdate::default()
                };

                // Optionally classify skills
                if args.classify_skills {
                    if let Some(taxonomy) = &args.taxonomy {
                        match calibrator.classify_skills(item, taxonomy).await {
                            Ok(classification) => {
                                if !classification.skills.is_empty() {
                                    update.skills = Some(classification.skills);
                                }
                            }
                            Err(e) => {
                                eprintln!("skill classification failed: {}", e);
                            }
                        }
                    }
                }

                // Apply update
                match db.update_item(&item.item_id, &update, Some("calibrator")) {
                    Ok(_) => {
                        println!(
                            "difficulty={:.2} (confidence={:.2})",
                            estimate.difficulty, estimate.confidence
                        );
                        calibrated += 1;
                        total_difficulty += estimate.difficulty;
                    }
                    Err(e) => {
                        println!("failed to save: {}", e);
                        failed += 1;
                    }
                }
            }
            Err(e) => {
                println!("failed: {}", e);
                failed += 1;
            }
        }
    }

    println!("\nCalibration Complete");
    println!("====================");
    println!("Calibrated: {}/{}", calibrated, total);
    println!("Failed:     {}", failed);
    if calibrated > 0 {
        println!(
            "Avg difficulty: {:.3}",
            total_difficulty / calibrated as f32
        );
    }

    Ok(())
}
