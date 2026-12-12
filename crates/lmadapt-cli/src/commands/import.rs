//! Import command - import items from JSON/JSONL files.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use serde::Deserialize;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{EvalType, Item, ItemFormat};

#[derive(Args)]
pub struct ImportArgs {
    /// Input file path
    #[arg(short, long)]
    pub input: PathBuf,

    /// Input format
    #[arg(short, long, default_value = "jsonl")]
    pub format: InputFormat,

    /// Dry run (don't actually import)
    #[arg(long)]
    pub dry_run: bool,

    /// Skip items with errors
    #[arg(long)]
    pub skip_errors: bool,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum InputFormat {
    /// JSON array of items
    Json,
    /// JSONL (one JSON object per line)
    Jsonl,
}

#[derive(Debug, Deserialize)]
struct ImportItem {
    item_id: String,
    prompt: String,
    skills: Vec<String>,
    #[serde(default)]
    family_id: Option<String>,
    #[serde(default)]
    difficulty: f32,
    #[serde(default = "default_discrimination")]
    discrimination: f32,
    #[serde(default = "default_format")]
    format: String,
    #[serde(default = "default_eval_type")]
    eval_type: String,
    #[serde(default = "default_exposure_cap")]
    exposure_cap: u32,
    #[serde(default = "default_active")]
    active: bool,
}

fn default_discrimination() -> f32 {
    1.0
}

fn default_format() -> String {
    "free_form".to_string()
}

fn default_eval_type() -> String {
    "llm_rubric".to_string()
}

fn default_exposure_cap() -> u32 {
    1000
}

fn default_active() -> bool {
    true
}

impl From<ImportItem> for Item {
    fn from(import: ImportItem) -> Self {
        let format = match import.format.as_str() {
            "short_answer" => ItemFormat::ShortAnswer,
            "multiple_choice" => ItemFormat::MultipleChoice,
            "code" => ItemFormat::Code,
            _ => ItemFormat::FreeForm,
        };

        let eval_type = match import.eval_type.as_str() {
            "unit_test" => EvalType::UnitTest,
            "exact_match" => EvalType::ExactMatch,
            "ensemble" => EvalType::Ensemble,
            _ => EvalType::LlmRubric,
        };

        let mut item = Item::new(import.item_id, import.prompt, import.skills);
        item.family_id = import.family_id;
        item.difficulty = import.difficulty;
        item.discrimination = import.discrimination;
        item.format = format;
        item.eval_type = eval_type;
        item.exposure_cap = import.exposure_cap;
        item.active = import.active;
        item
    }
}

pub fn run(db: LmadaptDb, args: ImportArgs) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::open(&args.input)?;
    let reader = BufReader::new(file);

    let items: Vec<ImportItem> = match args.format {
        InputFormat::Json => serde_json::from_reader(reader)?,
        InputFormat::Jsonl => {
            let mut items = Vec::new();
            for (line_num, line) in reader.lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<ImportItem>(&line) {
                    Ok(item) => items.push(item),
                    Err(e) => {
                        if args.skip_errors {
                            eprintln!("Warning: Skipping line {}: {}", line_num + 1, e);
                        } else {
                            return Err(format!("Error on line {}: {}", line_num + 1, e).into());
                        }
                    }
                }
            }
            items
        }
    };

    println!("Found {} items to import", items.len());

    if args.dry_run {
        println!("Dry run - not importing");
        for item in items.iter().take(5) {
            println!("  - {} (skills: {:?})", item.item_id, item.skills);
        }
        if items.len() > 5 {
            println!("  ... and {} more", items.len() - 5);
        }
        return Ok(());
    }

    let mut imported = 0;
    let mut errors = 0;

    for import_item in items {
        let item = Item::from(import_item);
        match db.insert_item(&item) {
            Ok(_) => imported += 1,
            Err(e) => {
                if args.skip_errors {
                    eprintln!("Warning: Failed to import {}: {}", item.item_id, e);
                    errors += 1;
                } else {
                    return Err(format!("Failed to import {}: {}", item.item_id, e).into());
                }
            }
        }
    }

    println!("Imported {} items", imported);
    if errors > 0 {
        println!("Skipped {} items due to errors", errors);
    }

    Ok(())
}
