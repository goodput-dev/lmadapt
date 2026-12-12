//! Stats command - show database statistics.

use clap::Args;

use lmadapt_store::LmadaptDb;

#[derive(Args)]
pub struct StatsArgs {
    /// Show detailed breakdown
    #[arg(long)]
    pub detailed: bool,
}

pub fn run(db: LmadaptDb, args: StatsArgs) -> Result<(), Box<dyn std::error::Error>> {
    let stats = db.stats();

    println!("Database Statistics");
    println!("==================");
    println!();
    println!("Items:       {}", stats.items_count);
    println!("Attempts:    {}", stats.attempts_count);
    println!("Competence:  {}", stats.competence_count);
    println!("Exposures:   {}", stats.exposure_count);
    println!("Calibration: {}", stats.calibration_count);
    println!();
    println!("Size on disk: {} KB", stats.size_on_disk / 1024);

    if args.detailed {
        println!();
        println!("Detailed Breakdown");
        println!("-----------------");

        // Show skill distribution
        let active_items = db.active_items()?;
        println!();
        println!("Active items: {}", active_items.len());

        // Show model list
        let models = db.all_models()?;
        if !models.is_empty() {
            println!();
            println!("Models tracked:");
            for model in &models {
                let checkpoints = db.checkpoints_for_model(model)?;
                println!("  - {} ({} checkpoints)", model, checkpoints.len());
            }
        }
    }

    Ok(())
}
