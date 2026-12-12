//! Probe-set isolation: P0 #3 in ROADMAP.md.
//!
//! Two reviewer-facing safety claims are enforced here:
//!
//! 1. `SelectionPolicy::select` never returns items whose `split` is
//!    `Probe` or `Heldout`, regardless of policy configuration or
//!    competence state.
//! 2. `LmadaptDb::audit_probe_leak` correctly distinguishes
//!    contamination (probe attempts under a training-style cycle_id)
//!    from sanctioned use (probe attempts under an `eval-*` cycle_id).
//!
//! Without these tests the anti-contamination policy described in
//! `docs/evaluation.md` lives only as prose and reviewers will (rightly)
//! reject any empirical claim derived from probe-evaluation comparisons.

use lmadapt_select::SelectionPolicy;
use lmadapt_store::LmadaptDb;
use lmadapt_types::{Attempt, CompetenceState, Item, ItemSplit, JudgeDecision};

fn make_item(id: &str, skill: &str, split: ItemSplit) -> Item {
    let mut item = Item::new(
        id.to_string(),
        format!("prompt for {id}"),
        vec![skill.to_string()],
    );
    item.split = split;
    item.difficulty = 0.0;
    item.discrimination = 1.0;
    item
}

fn build_mixed_bank(db: &LmadaptDb) {
    // 10 train, 5 probe, 5 heldout.
    for i in 0..10u32 {
        db.insert_item(&make_item(
            &format!("train-{i:02}"),
            "math",
            ItemSplit::Train,
        ))
        .unwrap();
    }
    for i in 0..5u32 {
        db.insert_item(&make_item(
            &format!("probe-{i:02}"),
            "math",
            ItemSplit::Probe,
        ))
        .unwrap();
    }
    for i in 0..5u32 {
        db.insert_item(&make_item(
            &format!("heldout-{i:02}"),
            "math",
            ItemSplit::Heldout,
        ))
        .unwrap();
    }
}

#[test]
fn select_skips_probe_and_heldout_items() {
    let db = LmadaptDb::open_temp().unwrap();
    build_mixed_bank(&db);
    let competence = CompetenceState::new("m".to_string(), "step-0".to_string());
    let policy = SelectionPolicy::default_policy().with_seed(1);

    // Ask for more than the train-pool size; selection must still cap at
    // the 10 train items and never reach probe/heldout.
    let result = policy.select(&db, &competence, 20).unwrap();

    assert!(
        result.item_ids.len() <= 10,
        "selection returned {} items but only 10 are Train",
        result.item_ids.len()
    );
    for id in &result.item_ids {
        assert!(
            id.starts_with("train-"),
            "non-Train item appeared in selection: {}",
            id
        );
    }
}

#[test]
fn audit_probe_leak_flags_probe_attempts_under_training_cycle() {
    let db = LmadaptDb::open_temp().unwrap();
    build_mixed_bank(&db);

    // Sanctioned: probe attempt under an eval cycle. Must not be flagged.
    let mut sanctioned = Attempt::new(
        "att-eval-0".to_string(),
        "probe-00".to_string(),
        "m".to_string(),
        "step-0".to_string(),
        "ok".to_string(),
        JudgeDecision::pass(1.0, 1.0),
    );
    sanctioned.cycle_id = Some("eval-2026-06-01".to_string());
    db.insert_attempt(&sanctioned).unwrap();

    // Leak: probe attempt under a training cycle. Must be flagged.
    let mut leak1 = Attempt::new(
        "att-leak-0".to_string(),
        "probe-01".to_string(),
        "m".to_string(),
        "step-0".to_string(),
        "ok".to_string(),
        JudgeDecision::pass(1.0, 1.0),
    );
    leak1.cycle_id = Some("training-2026-06-01".to_string());
    db.insert_attempt(&leak1).unwrap();

    // Leak: heldout attempt with no cycle_id at all. Must be flagged.
    let leak2 = Attempt::new(
        "att-leak-1".to_string(),
        "heldout-02".to_string(),
        "m".to_string(),
        "step-0".to_string(),
        "ok".to_string(),
        JudgeDecision::pass(1.0, 1.0),
    );
    db.insert_attempt(&leak2).unwrap();

    // Train attempt under a training cycle. Must not be flagged.
    let mut clean = Attempt::new(
        "att-clean-0".to_string(),
        "train-00".to_string(),
        "m".to_string(),
        "step-0".to_string(),
        "ok".to_string(),
        JudgeDecision::pass(1.0, 1.0),
    );
    clean.cycle_id = Some("training-2026-06-01".to_string());
    db.insert_attempt(&clean).unwrap();

    let leaks = db.audit_probe_leak().unwrap();
    assert_eq!(
        leaks.len(),
        2,
        "expected 2 leak records, got {}: {:?}",
        leaks.len(),
        leaks
    );
    let ids: Vec<&str> = leaks.iter().map(|l| l.attempt_id.as_str()).collect();
    assert!(ids.contains(&"att-leak-0"));
    assert!(ids.contains(&"att-leak-1"));
    assert!(!ids.contains(&"att-eval-0"));
    assert!(!ids.contains(&"att-clean-0"));
}

#[test]
fn select_returns_no_eligible_when_only_probes_active() {
    let db = LmadaptDb::open_temp().unwrap();
    // Only probe items.
    for i in 0..5u32 {
        db.insert_item(&make_item(
            &format!("probe-{i:02}"),
            "math",
            ItemSplit::Probe,
        ))
        .unwrap();
    }
    let competence = CompetenceState::new("m".to_string(), "step-0".to_string());
    let policy = SelectionPolicy::default_policy().with_seed(1);

    let err = policy.select(&db, &competence, 5).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("No active items") || msg.contains("no eligible") || msg.contains("eligible"),
        "expected 'no eligible items' error, got: {msg}"
    );
}
