//! CLI tool for lmadapt.
//!
//! This binary provides commands for importing items, exporting to framework
//! formats, running selection, and managing the database.
//!
//! ## Commands
//!
//! - `import` - Import items from JSON/JSONL files
//! - `export` - Export items to various formats
//! - `select` - Select items for a model
//! - `stats` - Show database statistics
//! - `item` - Item CRUD operations
//! - `calibrate` - Estimate item difficulty using LLM judges

mod commands;

use clap::{Parser, Subcommand};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use commands::{calibrate, calibrate_mmle, export, import, item, select, stats, validate};

#[derive(Parser)]
#[command(name = "lmadapt")]
#[command(version, about = "Adaptive task selection for LLM training")]
struct Cli {
    /// Database path
    #[arg(short, long, default_value = "./lmadapt.db")]
    db_path: String,

    /// Log level (trace, debug, info, warn, error)
    #[arg(long, default_value = "warn")]
    log_level: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Import items from a file
    Import(import::ImportArgs),

    /// Export items to a file
    Export(export::ExportArgs),

    /// Select items for a model
    Select(select::SelectArgs),

    /// Show database statistics
    Stats(stats::StatsArgs),

    /// Item CRUD operations
    Item(item::ItemArgs),

    /// Calibrate item difficulty using LLM judges
    Calibrate(calibrate::CalibrateArgs),

    /// Joint MMLE calibration of (a, b) from panel attempts
    /// (Bock-Aitkin EM on the response matrix).
    CalibrateMmle(calibrate_mmle::CalibrateMmleArgs),

    /// Audit attempts for evaluation-probe contamination.
    /// Exits non-zero if any Probe/Heldout item was logged under a
    /// non-eval cycle.
    ValidateNoLeak(validate::ValidateNoLeakArgs),
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    // Initialize logging
    let log_level = match cli.log_level.as_str() {
        "trace" => tracing::Level::TRACE,
        "debug" => tracing::Level::DEBUG,
        "info" => tracing::Level::INFO,
        "error" => tracing::Level::ERROR,
        _ => tracing::Level::WARN,
    };

    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer().with_target(false))
        .with(tracing_subscriber::filter::LevelFilter::from_level(
            log_level,
        ))
        .init();

    // Open database
    let db = lmadapt_store::LmadaptDb::open(&cli.db_path)?;

    match cli.command {
        Commands::Import(args) => import::run(db, args),
        Commands::Export(args) => export::run(db, args),
        Commands::Select(args) => select::run(db, args),
        Commands::Stats(args) => stats::run(db, args),
        Commands::Item(args) => item::run(db, args),
        Commands::Calibrate(args) => calibrate::run(db, args),
        Commands::CalibrateMmle(args) => calibrate_mmle::run(db, args),
        Commands::ValidateNoLeak(args) => validate::run(db, args),
    }
}
