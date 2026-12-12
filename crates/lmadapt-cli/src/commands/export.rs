//! Export command - export items to various formats.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use serde::Serialize;

use lmadapt_store::LmadaptDb;

#[derive(Args)]
pub struct ExportArgs {
    /// Output file path
    #[arg(short, long)]
    pub output: PathBuf,

    /// Output format
    #[arg(short, long, default_value = "jsonl")]
    pub format: ExportFormat,

    /// Filter by skill
    #[arg(long)]
    pub skill: Option<String>,

    /// Only include active items
    #[arg(long)]
    pub active_only: bool,

    /// Maximum number of items to export
    #[arg(long)]
    pub limit: Option<usize>,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum ExportFormat {
    /// JSON array
    Json,
    /// JSONL (one JSON object per line)
    Jsonl,
    /// Alpaca instruction format
    Alpaca,
    /// ShareGPT conversation format
    Sharegpt,
}

#[derive(Serialize)]
struct ExportItem {
    item_id: String,
    prompt: String,
    skills: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    family_id: Option<String>,
    difficulty: f32,
    discrimination: f32,
    format: String,
    eval_type: String,
    exposure_cap: u32,
    active: bool,
}

#[derive(Serialize)]
struct AlpacaItem {
    instruction: String,
    input: String,
    output: String,
}

#[derive(Serialize)]
struct SharegptItem {
    id: String,
    conversations: Vec<SharegptMessage>,
}

#[derive(Serialize)]
struct SharegptMessage {
    from: String,
    value: String,
}

pub fn run(db: LmadaptDb, args: ExportArgs) -> Result<(), Box<dyn std::error::Error>> {
    // Get item IDs to export
    let item_ids: Vec<String> = if let Some(skill) = &args.skill {
        db.items_by_skill(skill)?
    } else if args.active_only {
        db.active_items()?
    } else {
        // Get all items by iterating
        let mut ids = Vec::new();
        for id in db.all_item_ids()? {
            ids.push(id);
        }
        ids
    };

    let item_ids: Vec<String> = if let Some(limit) = args.limit {
        item_ids.into_iter().take(limit).collect()
    } else {
        item_ids
    };

    println!("Exporting {} items", item_ids.len());

    let file = File::create(&args.output)?;
    let mut writer = BufWriter::new(file);

    match args.format {
        ExportFormat::Json | ExportFormat::Jsonl => {
            let mut items = Vec::new();

            for item_id in &item_ids {
                if let Some(item) = db.get_item_owned(item_id)? {
                    items.push(ExportItem {
                        item_id: item.item_id,
                        prompt: item.prompt,
                        skills: item.skills,
                        family_id: item.family_id,
                        difficulty: item.difficulty,
                        discrimination: item.discrimination,
                        format: format!("{:?}", item.format).to_lowercase(),
                        eval_type: format!("{:?}", item.eval_type).to_lowercase(),
                        exposure_cap: item.exposure_cap,
                        active: item.active,
                    });
                }
            }

            match args.format {
                ExportFormat::Json => {
                    serde_json::to_writer_pretty(&mut writer, &items)?;
                }
                ExportFormat::Jsonl => {
                    for item in items {
                        serde_json::to_writer(&mut writer, &item)?;
                        writeln!(writer)?;
                    }
                }
                _ => unreachable!(),
            }
        }
        ExportFormat::Alpaca => {
            let mut items = Vec::new();

            for item_id in &item_ids {
                if let Some(item) = db.get_item_owned(item_id)? {
                    items.push(AlpacaItem {
                        instruction: item.prompt,
                        input: String::new(),
                        output: String::new(),
                    });
                }
            }

            serde_json::to_writer_pretty(&mut writer, &items)?;
        }
        ExportFormat::Sharegpt => {
            let mut items = Vec::new();

            for item_id in &item_ids {
                if let Some(item) = db.get_item_owned(item_id)? {
                    items.push(SharegptItem {
                        id: item.item_id,
                        conversations: vec![
                            SharegptMessage {
                                from: "human".to_string(),
                                value: item.prompt,
                            },
                            SharegptMessage {
                                from: "gpt".to_string(),
                                value: String::new(),
                            },
                        ],
                    });
                }
            }

            serde_json::to_writer_pretty(&mut writer, &items)?;
        }
    }

    writer.flush()?;
    println!("Exported to {:?}", args.output);

    Ok(())
}
