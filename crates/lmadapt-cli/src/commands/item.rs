//! Item command - CRUD operations for items.

use clap::{Args, Subcommand};

use lmadapt_store::LmadaptDb;
use lmadapt_types::{EvalType, Item, ItemFormat, ItemUpdate};

#[derive(Args)]
pub struct ItemArgs {
    #[command(subcommand)]
    pub command: ItemCommand,
}

#[derive(Subcommand)]
pub enum ItemCommand {
    /// Get an item by ID
    Get {
        /// Item ID
        item_id: String,
    },

    /// Add a new item
    Add {
        /// Item ID
        #[arg(long)]
        item_id: String,

        /// Item prompt
        #[arg(long)]
        prompt: String,

        /// Item skills (comma-separated)
        #[arg(long)]
        skills: String,

        /// Difficulty
        #[arg(long, default_value = "0.0")]
        difficulty: f32,

        /// Discrimination
        #[arg(long, default_value = "1.0")]
        discrimination: f32,
    },

    /// Delete an item
    Delete {
        /// Item ID
        item_id: String,
    },

    /// Update an item
    Update {
        /// Item ID
        item_id: String,

        /// New skills (comma-separated, replaces existing)
        #[arg(long)]
        skills: Option<String>,

        /// New difficulty
        #[arg(long)]
        difficulty: Option<f32>,

        /// New discrimination
        #[arg(long)]
        discrimination: Option<f32>,

        /// Set active status
        #[arg(long)]
        active: Option<bool>,

        /// Set source/origin
        #[arg(long)]
        source: Option<String>,

        /// Set license
        #[arg(long)]
        license: Option<String>,

        /// New prompt text
        #[arg(long)]
        prompt: Option<String>,

        /// Who is making this update (for audit trail)
        #[arg(long)]
        updated_by: Option<String>,
    },

    /// List items
    List {
        /// Filter by skill
        #[arg(long)]
        skill: Option<String>,

        /// Maximum number to list
        #[arg(long, default_value = "20")]
        limit: usize,
    },
}

pub fn run(db: LmadaptDb, args: ItemArgs) -> Result<(), Box<dyn std::error::Error>> {
    match args.command {
        ItemCommand::Get { item_id } => {
            match db.get_item_owned(&item_id)? {
                Some(item) => {
                    println!("Item: {}", item.item_id);
                    println!("Version: {}", item.version);
                    println!("Prompt: {}", item.prompt);
                    println!("Skills: {:?}", item.skills);
                    println!("Difficulty: {:.2}", item.difficulty);
                    println!("Discrimination: {:.2}", item.discrimination);
                    println!("Format: {:?}", item.format);
                    println!("Eval Type: {:?}", item.eval_type);
                    println!("Active: {}", item.active);

                    // Authorship info
                    if let Some(source) = &item.source {
                        println!("Source: {}", source);
                    }
                    if let Some(created_by) = &item.created_by {
                        println!("Created By: {}", created_by);
                    }
                    if let Some(updated_by) = &item.updated_by {
                        println!("Updated By: {}", updated_by);
                    }
                    if let Some(license) = &item.license {
                        println!("License: {}", license);
                    }
                    println!("Created At: {}", format_timestamp(item.created_at));
                    if let Some(updated_at) = item.updated_at {
                        println!("Updated At: {}", format_timestamp(updated_at));
                    }
                    if !item.metadata.is_empty() {
                        println!("Metadata:");
                        for (key, value) in &item.metadata {
                            println!("  {}: {}", key, value);
                        }
                    }

                    // Show attempts
                    let attempts = db.attempts_by_item(&item_id)?;
                    if !attempts.is_empty() {
                        println!();
                        println!("Attempts: {}", attempts.len());
                        if let Some(pass_rate) = db.pass_rate_for_item(&item_id)? {
                            println!("Pass Rate: {:.1}%", pass_rate * 100.0);
                        }
                    }
                }
                None => {
                    eprintln!("Item not found: {}", item_id);
                    std::process::exit(1);
                }
            }
        }

        ItemCommand::Add {
            item_id,
            prompt,
            skills,
            difficulty,
            discrimination,
        } => {
            let skills: Vec<String> = skills.split(',').map(|s| s.trim().to_string()).collect();

            let mut item = Item::new(item_id.clone(), prompt, skills);
            item.difficulty = difficulty;
            item.discrimination = discrimination;
            item.format = ItemFormat::FreeForm;
            item.eval_type = EvalType::LlmRubric;

            db.insert_item(&item)?;
            println!("Created item: {}", item_id);
        }

        ItemCommand::Delete { item_id } => {
            if db.delete_item(&item_id)? {
                println!("Deleted item: {}", item_id);
            } else {
                eprintln!("Item not found: {}", item_id);
                std::process::exit(1);
            }
        }

        ItemCommand::Update {
            item_id,
            skills,
            difficulty,
            discrimination,
            active,
            source,
            license,
            prompt,
            updated_by,
        } => {
            // Build the update
            let mut update = ItemUpdate::new();

            if let Some(skills_str) = skills {
                update.skills = Some(
                    skills_str
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .collect(),
                );
            }
            update.difficulty = difficulty;
            update.discrimination = discrimination;
            update.active = active;
            update.source = source;
            update.license = license;
            update.prompt = prompt;

            let updated_by_ref = updated_by.as_deref();

            match db.update_item(&item_id, &update, updated_by_ref)? {
                Some(item) => {
                    println!("Updated item: {}", item.item_id);
                    println!("Version: previous -> {}", item.version);
                    if let Some(updated_at) = item.updated_at {
                        println!("Updated At: {}", format_timestamp(updated_at));
                    }
                    if let Some(updated_by) = &item.updated_by {
                        println!("Updated By: {}", updated_by);
                    }
                }
                None => {
                    eprintln!("Item not found: {}", item_id);
                    std::process::exit(1);
                }
            }
        }

        ItemCommand::List { skill, limit } => {
            let item_ids: Vec<String> = if let Some(skill) = skill {
                db.items_by_skill(&skill)?
            } else {
                db.active_items()?
            };

            let count = item_ids.len();
            println!("Found {} items", count);
            println!();

            for item_id in item_ids.iter().take(limit) {
                if let Some(item) = db.get_item_owned(item_id)? {
                    println!(
                        "{}: {} (skills: {:?}, difficulty: {:.2})",
                        item.item_id,
                        truncate(&item.prompt, 50),
                        item.skills,
                        item.difficulty
                    );
                }
            }

            if count > limit {
                println!();
                println!("... and {} more (use --limit to see more)", count - limit);
            }
        }
    }

    Ok(())
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}

fn format_timestamp(ts: i64) -> String {
    use chrono::{DateTime, Utc};
    DateTime::<Utc>::from_timestamp(ts, 0)
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S UTC").to_string())
        .unwrap_or_else(|| ts.to_string())
}
