//! `lmadapt validate-no-leak` — audit attempts for evaluation-probe
//! contamination. Closes P0 #3 in ROADMAP.md.
//!
//! Reviewers will check this. Reports each probe / heldout item that
//! has been logged as an attempt under a non-evaluation cycle (or no
//! cycle at all). Exits with a non-zero status when any leak is found
//! so it can run in CI as a pre-flight check before any training run.

use clap::Args;
use lmadapt_store::LmadaptDb;

#[derive(Args)]
pub struct ValidateNoLeakArgs {
    /// Print the first N offending records (default: 20). 0 means "all".
    #[arg(long, default_value_t = 20)]
    pub limit: usize,

    /// Exit code on failure. Useful for tuning CI behaviour (e.g. 1 to
    /// fail the build, 2 to distinguish from generic errors).
    #[arg(long, default_value_t = 1)]
    pub fail_exit_code: i32,
}

pub fn run(db: LmadaptDb, args: ValidateNoLeakArgs) -> Result<(), Box<dyn std::error::Error>> {
    let leaks = db.audit_probe_leak()?;

    if leaks.is_empty() {
        println!("✓ no probe-set leaks detected");
        println!("  ({} attempts audited)", db.count_attempts());
        return Ok(());
    }

    eprintln!(
        "✗ probe-set leak: {} attempts on Probe/Heldout items found under non-eval cycles",
        leaks.len()
    );
    eprintln!();
    eprintln!(
        "Showing {}{}",
        if args.limit == 0 {
            leaks.len()
        } else {
            args.limit.min(leaks.len())
        },
        if args.limit == 0 || args.limit >= leaks.len() {
            ""
        } else {
            " (use --limit 0 to show all)"
        }
    );
    eprintln!();

    let n = if args.limit == 0 {
        leaks.len()
    } else {
        args.limit
    };
    for leak in leaks.iter().take(n) {
        eprintln!(
            "  attempt={} item={} split={:?} cycle={:?}",
            leak.attempt_id, leak.item_id, leak.item_split, leak.cycle_id
        );
    }

    eprintln!();
    eprintln!("Anti-contamination policy violation. Either:");
    eprintln!("  - mark these attempts with a cycle_id starting with 'eval-' if they are");
    eprintln!("    genuinely evaluation runs that were mis-tagged, or");
    eprintln!("  - rebuild the training data without these items, or");
    eprintln!("  - reclassify the items as ItemSplit::Train if they should not be probes.");

    std::process::exit(args.fail_exit_code);
}
