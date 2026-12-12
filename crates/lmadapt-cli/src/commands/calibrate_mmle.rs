//! `lmadapt calibrate-mmle` — Bock-Aitkin MMLE calibration over the
//! panel of attempts recorded in the DB.
//!
//! Pulls every distinct (model_id, checkpoint_id) into a "panel"
//! (one row per model-checkpoint), assembles a sparse `M × J`
//! response matrix using `mask` for missing entries, fits the 2PL
//! item parameters via [`lmadapt_types::fit_mmle_2pl`], and writes
//! the new `(a_j, b_j)` back into each `Item`. A convergence summary
//! plus a per-item before/after JSONL trace are emitted so reviewers
//! can audit the calibration step in isolation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::Args;
use lmadapt_store::LmadaptDb;
use lmadapt_types::{compute_diagnostics_2pl, fit_mmle_2pl, ItemUpdate, MmleConfig, ResponseRow};
use serde::Serialize;

#[derive(Args)]
pub struct CalibrateMmleArgs {
    /// Filter to a specific model id; defaults to "all models in the
    /// attempts table".
    #[arg(long)]
    pub model: Option<String>,

    /// Cycle-id filter: include only attempts whose cycle_id matches
    /// this prefix. Useful for restricting calibration to evaluation
    /// runs (`--cycle-prefix eval-`) or to a single training cycle.
    #[arg(long)]
    pub cycle_prefix: Option<String>,

    /// Optional output path for the per-item JSONL convergence trace.
    /// Defaults to `${db_path}/calibration-mmle.jsonl`.
    #[arg(long)]
    pub trace_path: Option<PathBuf>,

    /// Dry run: fit MMLE and report results without writing
    /// `(a, b)` back to the `Item` records.
    #[arg(long)]
    pub dry_run: bool,

    /// Cap the maximum number of items to calibrate (for smoke
    /// testing). 0 means no cap.
    #[arg(long, default_value_t = 0)]
    pub max_items: usize,

    /// Override the default 41 quadrature nodes.
    #[arg(long)]
    pub quadrature: Option<usize>,
}

#[derive(Debug, Serialize)]
struct ItemTraceRecord<'a> {
    item_id: &'a str,
    a_before: f32,
    a_after: f32,
    b_before: f32,
    b_after: f32,
    panel_pass_rate: f32,
    panel_n: u32,
    // Diagnostics from compute_diagnostics_2pl. NaN when the panel
    // size is too small or the information matrix is singular —
    // surfaced as null in JSON for review tools to skip.
    se_a: Option<f32>,
    se_b: Option<f32>,
    ci95_a_lo: Option<f32>,
    ci95_a_hi: Option<f32>,
    ci95_b_lo: Option<f32>,
    ci95_b_hi: Option<f32>,
    outfit_mnsq: Option<f32>,
    infit_mnsq: Option<f32>,
    n_obs: u32,
    /// True when fitted (a, b) sit against the MMLE config clamps —
    /// signals an item the panel cannot discriminate on (everyone
    /// passes / everyone fails).
    at_boundary: bool,
    flagged: bool,
}

#[derive(Debug, Serialize)]
struct CalibrationSummary<'a> {
    db_path: &'a str,
    panel_size: usize,
    item_count: usize,
    em_iterations: usize,
    converged: bool,
    final_log_likelihood: f32,
    items_updated: usize,
    items_skipped: usize,
    avg_panel_pass_rate: f32,
    items_flagged: usize,
    median_outfit_mnsq: Option<f32>,
}

fn finite_or_none(x: f32) -> Option<f32> {
    if x.is_finite() {
        Some(x)
    } else {
        None
    }
}

pub fn run(db: LmadaptDb, args: CalibrateMmleArgs) -> Result<(), Box<dyn std::error::Error>> {
    // ---------------------------------------------------------------
    // 1. Build the panel: distinct (model_id, checkpoint_id) keys
    //    that appear in the attempts table.
    // ---------------------------------------------------------------
    // Pull panel keys directly from the attempts index — works
    // whether the models have a persisted CompetenceState or not.
    // The calibration-panel flow only writes Attempts, so this is
    // the only way to find the panel without a separate scan.
    let mut panel: Vec<(String, String)> = db.panel_keys_from_attempts()?;
    if let Some(m) = &args.model {
        panel.retain(|(model_id, _)| model_id == m);
    }
    if panel.is_empty() {
        eprintln!("✗ no (model_id, checkpoint_id) keys found in attempts; nothing to calibrate");
        return Ok(());
    }

    // ---------------------------------------------------------------
    // 2. Choose the item universe: anything that appears in at least
    //    one attempt under the panel. Cap to args.max_items if asked.
    // ---------------------------------------------------------------
    let mut item_set: BTreeSet<String> = BTreeSet::new();
    for (model_id, checkpoint_id) in &panel {
        for aid in db.attempts_by_model(model_id, checkpoint_id)? {
            if let Some(attempt) = db.get_attempt_owned(&aid)? {
                if let Some(prefix) = &args.cycle_prefix {
                    if !attempt
                        .cycle_id
                        .as_deref()
                        .unwrap_or("")
                        .starts_with(prefix)
                    {
                        continue;
                    }
                }
                item_set.insert(attempt.item_id);
            }
        }
    }
    let mut item_ids: Vec<String> = item_set.into_iter().collect();
    if args.max_items > 0 {
        item_ids.truncate(args.max_items);
    }
    if item_ids.is_empty() {
        eprintln!("✗ no items found in attempts under the chosen panel/filter");
        return Ok(());
    }

    // ---------------------------------------------------------------
    // 3. Build the (M × J) response matrix, masking unattempted cells.
    // ---------------------------------------------------------------
    let item_index: BTreeMap<&str, usize> = item_ids
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();

    let mut rows: Vec<ResponseRow> = panel
        .iter()
        .map(|_| ResponseRow {
            responses: vec![0u8; item_ids.len()],
            mask: vec![false; item_ids.len()],
        })
        .collect();

    let mut total_observed = 0_usize;
    for (mi, (model_id, checkpoint_id)) in panel.iter().enumerate() {
        for aid in db.attempts_by_model(model_id, checkpoint_id)? {
            let Some(attempt) = db.get_attempt_owned(&aid)? else {
                continue;
            };
            if let Some(prefix) = &args.cycle_prefix {
                if !attempt
                    .cycle_id
                    .as_deref()
                    .unwrap_or("")
                    .starts_with(prefix)
                {
                    continue;
                }
            }
            if let Some(&ji) = item_index.get(attempt.item_id.as_str()) {
                rows[mi].responses[ji] = u8::from(attempt.passed());
                rows[mi].mask[ji] = true;
                total_observed += 1;
            }
        }
    }

    // Drop rows with zero observations — Bock-Aitkin's E-step
    // degenerates on rows with no information.
    rows.retain(|r| r.mask.iter().any(|&b| b));
    if rows.is_empty() {
        eprintln!("✗ every panel row was empty after filtering; nothing to calibrate");
        return Ok(());
    }

    eprintln!(
        "→ calibrating {} items × {} panel rows ({} observed cells)",
        item_ids.len(),
        rows.len(),
        total_observed,
    );

    // ---------------------------------------------------------------
    // 4. Snapshot before-state for the trace, then fit.
    // ---------------------------------------------------------------
    let before: Vec<(f32, f32)> = item_ids
        .iter()
        .map(|id| {
            db.get_item_owned(id)
                .ok()
                .flatten()
                .map(|it| (it.discrimination, it.difficulty))
                .unwrap_or((1.0, 0.0))
        })
        .collect();
    let initial_a: Vec<f32> = before.iter().map(|(a, _)| *a).collect();
    let initial_b: Vec<f32> = before.iter().map(|(_, b)| *b).collect();

    let cfg = MmleConfig {
        num_quadrature: args.quadrature.unwrap_or(41),
        // Item.validate() rejects discrimination > 3 and difficulty
        // outside [-5, 5]. Keep the MMLE clamps inside those bounds
        // so the write-back at the end of this command can't fail
        // validation on a corner-case row.
        a_max: 3.0,
        b_min: -5.0,
        b_max: 5.0,
        ..MmleConfig::default()
    };
    let result = fit_mmle_2pl(&rows, Some(&initial_a), Some(&initial_b), &cfg);
    let diagnostics = compute_diagnostics_2pl(&rows, &result, &cfg);

    // ---------------------------------------------------------------
    // 5. Write the trace and (unless dry-run) the new (a, b).
    // ---------------------------------------------------------------
    let trace_path: PathBuf = args
        .trace_path
        .clone()
        .unwrap_or_else(|| PathBuf::from("calibration-mmle.jsonl"));
    let trace_file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&trace_path)?;
    let mut trace = BufWriter::new(trace_file);

    let mut updated = 0_usize;
    let mut skipped = 0_usize;
    let mut total_pass_rate = 0.0_f32;
    let n_rows = rows.len() as f32;

    for (ji, item_id) in item_ids.iter().enumerate() {
        let (a_before, b_before) = before[ji];
        let a_after = result.a[ji];
        let b_after = result.b[ji];

        let (hits, seen) = rows.iter().fold((0.0_f32, 0.0_f32), |(h, s), row| {
            if row.mask[ji] {
                (h + row.responses[ji] as f32, s + 1.0)
            } else {
                (h, s)
            }
        });
        let pass_rate = if seen > 0.0 { hits / seen } else { 0.0 };
        total_pass_rate += pass_rate;

        let diag = diagnostics.get(ji);
        let record = ItemTraceRecord {
            item_id,
            a_before,
            a_after,
            b_before,
            b_after,
            panel_pass_rate: pass_rate,
            panel_n: seen as u32,
            se_a: diag.and_then(|d| finite_or_none(d.se_a)),
            se_b: diag.and_then(|d| finite_or_none(d.se_b)),
            ci95_a_lo: diag.and_then(|d| finite_or_none(d.ci95_a.0)),
            ci95_a_hi: diag.and_then(|d| finite_or_none(d.ci95_a.1)),
            ci95_b_lo: diag.and_then(|d| finite_or_none(d.ci95_b.0)),
            ci95_b_hi: diag.and_then(|d| finite_or_none(d.ci95_b.1)),
            outfit_mnsq: diag.and_then(|d| finite_or_none(d.outfit_mnsq)),
            infit_mnsq: diag.and_then(|d| finite_or_none(d.infit_mnsq)),
            n_obs: diag.map(|d| d.n_obs).unwrap_or(0),
            at_boundary: diag.map(|d| d.at_boundary).unwrap_or(false),
            flagged: diag.map(|d| d.is_flagged()).unwrap_or(true),
        };
        writeln!(trace, "{}", serde_json::to_string(&record)?)?;

        if !args.dry_run {
            let update = ItemUpdate {
                discrimination: Some(a_after),
                difficulty: Some(b_after),
                ..ItemUpdate::default()
            };
            match db.update_item(item_id, &update, Some("calibrate-mmle"))? {
                Some(_) => updated += 1,
                None => skipped += 1,
            }
        }
    }
    trace.flush()?;

    // ---------------------------------------------------------------
    // 6. Summary.
    // ---------------------------------------------------------------
    let avg_pass = if n_rows > 0.0 {
        total_pass_rate / item_ids.len() as f32
    } else {
        0.0
    };
    let items_flagged = diagnostics.iter().filter(|d| d.is_flagged()).count();
    let median_outfit = {
        let mut xs: Vec<f32> = diagnostics
            .iter()
            .map(|d| d.outfit_mnsq)
            .filter(|x| x.is_finite())
            .collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if xs.is_empty() {
            None
        } else {
            Some(xs[xs.len() / 2])
        }
    };
    let summary = CalibrationSummary {
        db_path: trace_path.to_str().unwrap_or("(non-utf8)"),
        panel_size: rows.len(),
        item_count: item_ids.len(),
        em_iterations: result.iterations,
        converged: result.converged,
        final_log_likelihood: result.log_likelihood,
        items_updated: updated,
        items_skipped: skipped,
        avg_panel_pass_rate: avg_pass,
        items_flagged,
        median_outfit_mnsq: median_outfit,
    };
    println!("{}", serde_json::to_string_pretty(&summary)?);

    if !result.converged {
        eprintln!(
            "⚠ MMLE did not converge within {} EM iterations; (a, b) estimates may be unstable",
            result.iterations,
        );
    }

    Ok(())
}
