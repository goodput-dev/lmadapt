//! Select command - select items for a model.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::Args;

use lmadapt_select::{
    AdaRftPolicy, FixedCurriculumPolicy, PclPolicy, Policy, RandomPolicy, SelectionPolicy,
    VcrlPolicy,
};
use lmadapt_store::LmadaptDb;
use lmadapt_types::{Mixture, PolicyConfig};

#[derive(Args)]
pub struct SelectArgs {
    /// Model ID
    #[arg(short, long)]
    pub model_id: String,

    /// Checkpoint ID
    #[arg(short, long)]
    pub checkpoint_id: String,

    /// Batch size
    #[arg(short, long, default_value = "100")]
    pub batch_size: usize,

    /// Selection policy. Recognised values: `frontier-mixture` (the
    /// default IRT-based policy), `frontier` (alias), `random`
    /// (uniform baseline), `fixed-curriculum` (easy-to-hard by
    /// difficulty), `adarft` (arXiv:2504.05520), `vcrl`
    /// (arXiv:2509.19803), `pcl` (arXiv:2510.01135). Anything else
    /// is rejected at parse time.
    #[arg(long, default_value = "frontier-mixture")]
    pub policy: String,

    /// Output file (optional, prints to stdout if not specified)
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Output format (ids, prompts, json)
    #[arg(short, long, default_value = "ids")]
    pub format: String,

    /// Frontier band low threshold (frontier-mixture policy only)
    #[arg(long, default_value = "0.3")]
    pub frontier_low: f32,

    /// Frontier band high threshold (frontier-mixture policy only)
    #[arg(long, default_value = "0.7")]
    pub frontier_high: f32,

    /// Mixture: frontier weight (frontier-mixture policy only)
    #[arg(long, default_value = "0.6")]
    pub mixture_frontier: f32,

    /// Mixture: easy weight (frontier-mixture policy only)
    #[arg(long, default_value = "0.2")]
    pub mixture_easy: f32,

    /// Mixture: explore weight (frontier-mixture policy only)
    #[arg(long, default_value = "0.2")]
    pub mixture_explore: f32,

    /// Random seed for reproducibility
    #[arg(long)]
    pub seed: Option<u64>,
}

pub fn run(db: LmadaptDb, args: SelectArgs) -> Result<(), Box<dyn std::error::Error>> {
    // Get or create competence state
    let competence = db.get_or_create_competence(&args.model_id, &args.checkpoint_id)?;

    // Build the chosen policy. Frontier-mixture parameters only have
    // an effect on the frontier policies — `random` ignores them
    // (deliberately: the simplest baseline is the simplest).
    let policy: Box<dyn Policy> = match args.policy.as_str() {
        "frontier-mixture" | "frontier" => {
            let config = PolicyConfig::new("cli".to_string())
                .with_frontier_band(args.frontier_low, args.frontier_high)
                .with_mixture(Mixture::new(
                    args.mixture_frontier,
                    args.mixture_easy,
                    args.mixture_explore,
                ));
            let mut p = SelectionPolicy::new(config);
            if let Some(seed) = args.seed {
                p = p.with_seed(seed);
            }
            Box::new(p)
        }
        "random" => {
            let mut p = RandomPolicy::new();
            if let Some(seed) = args.seed {
                p = p.with_seed(seed);
            }
            Box::new(p)
        }
        "fixed-curriculum" | "fixed" => Box::new(FixedCurriculumPolicy::new()),
        "adarft" => {
            let mut p = AdaRftPolicy::new();
            if let Some(seed) = args.seed {
                p = p.with_seed(seed);
            }
            Box::new(p)
        }
        "vcrl" => {
            let mut p = VcrlPolicy::new();
            if let Some(seed) = args.seed {
                p = p.with_seed(seed);
            }
            Box::new(p)
        }
        "pcl" => {
            let mut p = PclPolicy::new();
            if let Some(seed) = args.seed {
                p = p.with_seed(seed);
            }
            Box::new(p)
        }
        other => {
            return Err(format!(
                "unknown --policy {other:?}; expected one of: \
                 frontier-mixture, frontier, random, fixed-curriculum, adarft, vcrl, pcl"
            )
            .into());
        }
    };

    // Run selection through the trait object.
    let result = policy.select(&db, &competence, args.batch_size)?;

    eprintln!(
        "Selected {} items (frontier: {}, easy: {}, explore: {})",
        result.item_ids.len(),
        result.frontier_count,
        result.easy_count,
        result.explore_count
    );

    // Format output
    let output: Box<dyn Write> = if let Some(path) = &args.output {
        Box::new(BufWriter::new(File::create(path)?))
    } else {
        Box::new(std::io::stdout())
    };

    let mut writer = output;

    match args.format.as_str() {
        "ids" => {
            for id in &result.item_ids {
                writeln!(writer, "{}", id)?;
            }
        }
        "prompts" => {
            for id in &result.item_ids {
                if let Some(item) = db.get_item_owned(id)? {
                    writeln!(writer, "{}", item.prompt)?;
                }
            }
        }
        "json" => {
            let mut items = Vec::new();
            for id in &result.item_ids {
                if let Some(item) = db.get_item_owned(id)? {
                    items.push(serde_json::json!({
                        "item_id": item.item_id,
                        "prompt": item.prompt,
                        "skills": item.skills,
                        "difficulty": item.difficulty,
                    }));
                }
            }
            serde_json::to_writer_pretty(&mut writer, &items)?;
            writeln!(writer)?;
        }
        _ => {
            return Err(format!("Unknown format: {}", args.format).into());
        }
    }

    if let Some(path) = &args.output {
        eprintln!("Output written to {:?}", path);
    }

    Ok(())
}
