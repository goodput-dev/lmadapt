//! End-to-end reproducibility test: same seed + same DB + same policy →
//! byte-identical SelectionResult. P0 #7 in ROADMAP.md.
//!
//! Reviewers will want to see this test passing in CI before they accept
//! any empirical claim about lmadapt's selection behaviour. Without it,
//! the entire Paper 1 sample-efficiency story is unfalsifiable: a 1.5×
//! claim is meaningless if a repeated run with the same configuration
//! produces a different batch.
//!
//! The test exercises three reproducibility properties:
//!
//! 1. **Single-process determinism.** Two back-to-back `select()` calls
//!    on the same policy and DB produce identical item_id vectors.
//! 2. **Cross-process determinism.** A DB persisted to disk, closed,
//!    reopened, and selected from produces the same item_id vector as
//!    the original.
//! 3. **Trace determinism.** The per-decision JSONL trace produced by a
//!    seeded select() call has matching (item_id, selected, p, score,
//!    category) tuples across repeated runs — the batch_id and
//!    timestamp are the only fields that vary.

use std::sync::Arc;

use lmadapt_select::{
    InMemoryTraceSink, JsonlFileTraceSink, SelectionPolicy, SelectionTraceRecord,
};
use lmadapt_store::LmadaptDb;
use lmadapt_types::{CompetenceState, Item};

/// Build a fixed test bank: 30 items spread across three skills and a
/// difficulty range that ensures all three IRT categories
/// (easy / frontier / hard) are populated.
fn build_test_bank(db: &LmadaptDb) {
    for i in 0..30u32 {
        let difficulty = -2.5 + (i as f32) * 5.0 / 30.0;
        let skill = match i % 3 {
            0 => "math",
            1 => "code",
            _ => "reasoning",
        };
        let mut item = Item::new(
            format!("item-{i:03}"),
            format!("prompt for item {i}"),
            vec![skill.to_string()],
        );
        item.difficulty = difficulty;
        item.discrimination = 0.8 + (i % 5) as f32 * 0.15;
        db.insert_item(&item).expect("insert_item");
    }
}

/// Two back-to-back `select()` calls on the same seeded policy must
/// return identical item-id vectors. This is the most basic form of
/// reproducibility — if this fails, no other determinism claim is
/// trustworthy.
#[test]
fn same_seed_same_db_yields_identical_selection() {
    let db = LmadaptDb::open_temp().expect("open_temp");
    build_test_bank(&db);
    let competence = CompetenceState::new("repro-model".to_string(), "step-0".to_string());

    let policy = SelectionPolicy::default_policy().with_seed(2026);

    let result_a = policy.select(&db, &competence, 8).expect("select a");
    let result_b = policy.select(&db, &competence, 8).expect("select b");

    assert_eq!(
        result_a.item_ids, result_b.item_ids,
        "two back-to-back selects with the same seed produced different batches"
    );
    assert_eq!(result_a.frontier_count, result_b.frontier_count);
    assert_eq!(result_a.easy_count, result_b.easy_count);
    assert_eq!(result_a.explore_count, result_b.explore_count);
    // batch_id should differ (UUID v4 generates a new value per call)
    // — this confirms the call boundary is observable, not that anything
    // about the selection itself drifted.
    assert_ne!(result_a.batch_id, result_b.batch_id);
}

/// Persist a DB to disk, close it, reopen, and confirm selection still
/// produces the same item-id vector. This guards against any subtle
/// dependency on insertion ordering, sled iteration cursors, or
/// in-memory caches that would break reproducibility across processes.
#[test]
fn cross_process_open_close_preserves_selection() {
    let tmpdir = tempfile::tempdir().expect("tempdir");
    let path = tmpdir.path().join("db");

    // First open: build the bank, run a baseline select, drop the DB.
    let baseline_ids = {
        let db = LmadaptDb::open(&path).expect("open");
        build_test_bank(&db);
        let competence = CompetenceState::new("repro-model".to_string(), "step-0".to_string());
        let policy = SelectionPolicy::default_policy().with_seed(2026);
        policy.select(&db, &competence, 8).expect("select").item_ids
        // db dropped here, releasing the sled lock
    };

    // Second open: reopen the same path, select again with the same seed.
    let reopened_ids = {
        let db = LmadaptDb::open(&path).expect("reopen");
        let competence = CompetenceState::new("repro-model".to_string(), "step-0".to_string());
        let policy = SelectionPolicy::default_policy().with_seed(2026);
        policy.select(&db, &competence, 8).expect("select").item_ids
    };

    assert_eq!(
        baseline_ids, reopened_ids,
        "selection drifted across DB close/reopen — sled iteration order or insertion order is non-deterministic"
    );
}

/// The per-decision trace records produced by a seeded select() are
/// stable in (item_id, selected, probability, score, category) across
/// repeated runs. batch_id and timestamp are excluded because they are
/// expected to vary; everything else must match exactly.
#[test]
fn seeded_trace_is_stable_across_runs() {
    let db = LmadaptDb::open_temp().expect("open_temp");
    build_test_bank(&db);
    let competence = CompetenceState::new("repro-model".to_string(), "step-0".to_string());

    fn run_once(
        db: &LmadaptDb,
        competence: &CompetenceState,
        seed: u64,
    ) -> Vec<SelectionTraceRecord> {
        let sink = Arc::new(InMemoryTraceSink::new());
        let policy = SelectionPolicy::default_policy()
            .with_seed(seed)
            .with_trace_sink(sink.clone());
        let _ = policy.select(db, competence, 8).expect("select");
        sink.records()
    }

    let recs_a = run_once(&db, &competence, 314);
    let recs_b = run_once(&db, &competence, 314);

    assert_eq!(
        recs_a.len(),
        recs_b.len(),
        "trace length differs across runs"
    );
    assert!(
        !recs_a.is_empty(),
        "empty trace — policy did not see the bank"
    );

    for (a, b) in recs_a.iter().zip(recs_b.iter()) {
        assert_eq!(a.item_id, b.item_id, "trace item_id order differs");
        assert_eq!(
            a.selected, b.selected,
            "selection differs for {}",
            a.item_id
        );
        assert_eq!(a.probability, b.probability, "p differs for {}", a.item_id);
        assert_eq!(a.score, b.score, "score differs for {}", a.item_id);
        assert_eq!(a.category, b.category, "category differs for {}", a.item_id);
        assert_eq!(a.skills, b.skills);
        assert_eq!(a.rng_seed, Some(314));
    }
}

/// Trace records written to disk round-trip as a stable JSONL artifact:
/// `cat trace.jsonl | jq .` should produce the same field values as
/// the in-memory records (modulo batch_id / timestamp). This guards
/// against accidental serialisation changes that would break offline
/// ablation pipelines.
#[test]
fn seeded_jsonl_trace_round_trips_to_disk() {
    let db = LmadaptDb::open_temp().expect("open_temp");
    build_test_bank(&db);
    let competence = CompetenceState::new("repro-model".to_string(), "step-0".to_string());

    let tmpdir = tempfile::tempdir().expect("tempdir");
    let trace_path = tmpdir.path().join("trace.jsonl");

    let file_sink = Arc::new(JsonlFileTraceSink::open(&trace_path).expect("open trace"));
    let memory_sink = Arc::new(InMemoryTraceSink::new());

    // Tee: run twice, once writing to disk and once to memory, with the
    // same seed. Cleaner than wrapping a tee-sink for this test scope.
    let policy_a = SelectionPolicy::default_policy()
        .with_seed(2026)
        .with_trace_sink(file_sink.clone());
    let _ = policy_a.select(&db, &competence, 8).expect("select a");
    file_sink.flush_for_test();

    let policy_b = SelectionPolicy::default_policy()
        .with_seed(2026)
        .with_trace_sink(memory_sink.clone());
    let _ = policy_b.select(&db, &competence, 8).expect("select b");

    // Re-read the JSONL file and parse it as records.
    let content = std::fs::read_to_string(&trace_path).expect("read trace.jsonl");
    let parsed: Vec<SelectionTraceRecord> = content
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).expect("parse trace line"))
        .collect();

    let mem_recs = memory_sink.records();
    assert_eq!(parsed.len(), mem_recs.len());

    for (disk, mem) in parsed.iter().zip(mem_recs.iter()) {
        assert_eq!(disk.item_id, mem.item_id);
        assert_eq!(disk.selected, mem.selected);
        assert_eq!(disk.probability, mem.probability);
        assert_eq!(disk.score, mem.score);
        assert_eq!(disk.category, mem.category);
        assert_eq!(disk.rng_seed, mem.rng_seed);
    }
}

// Small extension trait so the integration test can flush the disk sink
// without depending on TraceSink::flush taking &mut self — keep the
// production API immutable.
trait FlushForTest {
    fn flush_for_test(&self);
}

impl FlushForTest for JsonlFileTraceSink {
    fn flush_for_test(&self) {
        use lmadapt_select::TraceSink;
        TraceSink::flush(self);
    }
}
