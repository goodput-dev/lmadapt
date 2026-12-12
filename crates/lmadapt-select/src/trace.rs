//! Selection-decision trace: a structured JSONL record per scored item.
//!
//! Every call to [`SelectionPolicy::select`](crate::SelectionPolicy::select)
//! can emit one [`SelectionTraceRecord`] per scored candidate to a sink — a
//! file, an in-memory buffer, or `tracing` spans. This is the auditing
//! foundation for:
//!
//! - Paper 1 ablations (which items did the policy *consider*, with what
//!   `p` and `score`, and why was each accepted or rejected?).
//! - Reviewer-facing reproducibility (same seed + same bank ⇒ identical
//!   trace bytes; the integration test in `tests/` will assert that).
//! - Paper 3's sliding-window `a_i` decay detector (item-level signals
//!   need item-level records).
//!
//! The records are intentionally rich — much wider than the
//! `SelectionResult.item_ids` output — because the *non-selected* items
//! are just as informative as the selected ones for ablation analysis.

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// One record per scored candidate item in a single `select()` call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionTraceRecord {
    /// Stable batch identifier (UUID v4); all records in the same
    /// `select()` call share this.
    pub batch_id: String,
    /// Unix timestamp at the start of the `select()` call.
    pub timestamp: i64,
    /// Seed the policy used. None means `from_entropy`.
    pub rng_seed: Option<u64>,
    /// Model checkpoint key (`model_id:checkpoint_id`) at selection time.
    pub competence_key: String,

    pub item_id: String,
    pub family_id: Option<String>,
    pub skills: Vec<String>,

    /// IRT 2PL predicted success probability for this item under the
    /// model's current θ. The value the old code threw away at
    /// `policy.rs:307` and the linchpin of every ablation.
    pub probability: f32,
    /// Composite score `w_info · info(p) + w_frontier · frontier(p)`.
    pub score: f32,
    /// Frontier band in effect for this call, surfaced for sanity checks.
    pub frontier_band: (f32, f32),
    /// Category: "frontier" | "easy" | "hard".
    pub category: String,

    /// Whether the item ended up in the final batch.
    pub selected: bool,
    /// Human-readable reason for rejection, if any:
    /// "not_in_quota_partition" | "duplicate" | "constraint" |
    /// "partition_full" | None when selected.
    pub reject_reason: Option<String>,
}

/// Sink that consumes selection-trace records.
///
/// Implementations should be cheap on a per-record basis — the policy will
/// call [`Self::record`] tens to thousands of times per `select()` call.
pub trait TraceSink: Send + Sync + std::fmt::Debug {
    /// Push a single record. Implementations may buffer; callers should
    /// invoke [`Self::flush`] before assuming records are durable.
    fn record(&self, record: &SelectionTraceRecord);

    /// Flush any buffered records. Default is a no-op for sinks that
    /// don't buffer.
    fn flush(&self) {}
}

/// In-memory sink — useful for tests and small ablation runs.
#[derive(Debug, Default, Clone)]
pub struct InMemoryTraceSink {
    records: Arc<Mutex<Vec<SelectionTraceRecord>>>,
}

impl InMemoryTraceSink {
    pub fn new() -> Self {
        Self::default()
    }

    /// Snapshot of all records collected so far.
    pub fn records(&self) -> Vec<SelectionTraceRecord> {
        self.records.lock().expect("trace sink poisoned").clone()
    }

    /// Number of records collected.
    pub fn len(&self) -> usize {
        self.records.lock().expect("trace sink poisoned").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl TraceSink for InMemoryTraceSink {
    fn record(&self, record: &SelectionTraceRecord) {
        self.records
            .lock()
            .expect("trace sink poisoned")
            .push(record.clone());
    }
}

/// JSONL file sink. Appends one record per line, flushing on every write
/// to keep records durable across crashes.
#[derive(Debug)]
pub struct JsonlFileTraceSink {
    path: PathBuf,
    writer: Mutex<BufWriter<std::fs::File>>,
}

impl JsonlFileTraceSink {
    /// Open the file in append mode, creating it if necessary. The parent
    /// directory must already exist.
    pub fn open(path: impl Into<PathBuf>) -> std::io::Result<Self> {
        let path = path.into();
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            writer: Mutex::new(BufWriter::new(file)),
        })
    }

    pub fn path(&self) -> &PathBuf {
        &self.path
    }
}

impl TraceSink for JsonlFileTraceSink {
    fn record(&self, record: &SelectionTraceRecord) {
        // Serialization failure here means a malformed record; we log via
        // `tracing` rather than panicking so an in-flight training run is
        // not brought down by an audit-log issue.
        let line = match serde_json::to_string(record) {
            Ok(s) => s,
            Err(err) => {
                tracing::error!(
                    target: "lmadapt::select::trace",
                    error = %err,
                    "failed to serialise SelectionTraceRecord"
                );
                return;
            }
        };
        let mut writer = self.writer.lock().expect("trace writer poisoned");
        if let Err(err) = writeln!(writer, "{}", line) {
            tracing::error!(
                target: "lmadapt::select::trace",
                error = %err,
                "failed to write SelectionTraceRecord"
            );
        }
    }

    fn flush(&self) {
        if let Ok(mut writer) = self.writer.lock() {
            let _ = writer.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(item_id: &str, selected: bool) -> SelectionTraceRecord {
        SelectionTraceRecord {
            batch_id: "test-batch".to_string(),
            timestamp: 1_700_000_000,
            rng_seed: Some(42),
            competence_key: "model:step-0".to_string(),
            item_id: item_id.to_string(),
            family_id: None,
            skills: vec!["math".to_string()],
            probability: 0.5,
            score: 0.25,
            frontier_band: (0.3, 0.7),
            category: "frontier".to_string(),
            selected,
            reject_reason: if selected {
                None
            } else {
                Some("partition_full".to_string())
            },
        }
    }

    #[test]
    fn in_memory_sink_records_in_order() {
        let sink = InMemoryTraceSink::new();
        sink.record(&sample_record("a", true));
        sink.record(&sample_record("b", false));
        let records = sink.records();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].item_id, "a");
        assert_eq!(records[1].item_id, "b");
        assert!(records[0].selected);
        assert!(!records[1].selected);
    }

    #[test]
    fn jsonl_sink_round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");

        let sink = JsonlFileTraceSink::open(&path).unwrap();
        sink.record(&sample_record("a", true));
        sink.record(&sample_record("b", false));
        sink.flush();

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.trim().split('\n').collect();
        assert_eq!(lines.len(), 2);

        let parsed: Vec<SelectionTraceRecord> = lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        assert_eq!(parsed[0].item_id, "a");
        assert_eq!(parsed[1].item_id, "b");
        assert!(parsed[0].selected);
        assert!(!parsed[1].selected);
    }
}
