//! VCRL — variance-based curriculum (a Paper 1 baseline).
//!
//! Implementation of
//!
//! > *VCRL: Variance-based Curriculum Reinforcement Learning for Large
//! > Language Models* (arXiv:2509.19803, 2025).
//!
//! Maintains a per-item running estimate of the *variance* of recent
//! rollout rewards on that prompt and selects the prompts whose
//! variance is highest. For binary outcomes, variance is maximised at
//! pass-rate = 0.5 — the same statistical sweet spot as the IRT
//! frontier band, but reached without any item-parameter model.
//!
//! Stateful: per-item Welford-style accumulator behind a `Mutex`.
//! Cold-start items get assigned a high variance (`1.0`) so they
//! enter the rotation until evidence accumulates.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{ArchivedItem, ArchivedItemSplit, Attempt, CompetenceState};
use rand::prelude::*;
use rkyv::rancor;

use crate::constraints::{Constraints, SelectionState};
use crate::policies::Policy;
use crate::policy::SelectionResult;
use crate::trace::TraceSink;
use crate::{Result, SelectError};

/// (item_id, family_id, skills, score, n_observations) — see the
/// matching alias in `adarft.rs` for rationale.
type ScoredCandidate = (String, Option<String>, Vec<String>, f32, u32);

#[derive(Debug, Clone, Copy)]
struct WelfordCell {
    mean: f32,
    m2: f32,
    n: u32,
}

impl WelfordCell {
    fn update(&mut self, x: f32) {
        self.n = self.n.saturating_add(1);
        let delta = x - self.mean;
        self.mean += delta / self.n as f32;
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    fn variance(&self) -> Option<f32> {
        if self.n < 2 {
            None
        } else {
            Some(self.m2 / (self.n as f32 - 1.0))
        }
    }
}

#[derive(Debug)]
pub struct VcrlPolicy {
    pub constraints: Constraints,
    pub seed: Option<u64>,
    pub trace_sink: Option<Arc<dyn TraceSink>>,
    /// Cold-start variance for items with fewer than 2 observations.
    /// 1.0 puts unobserved items at the very top of the sort.
    pub cold_start_variance: f32,
    cells: Mutex<HashMap<String, WelfordCell>>,
}

impl Default for VcrlPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl VcrlPolicy {
    pub fn new() -> Self {
        Self {
            constraints: Constraints::new(),
            seed: None,
            trace_sink: None,
            cold_start_variance: 1.0,
            cells: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    fn variance_for(&self, item_id: &str) -> (f32, u32) {
        let cells = self.cells.lock().expect("VcrlPolicy cells poisoned");
        match cells.get(item_id) {
            Some(c) => (c.variance().unwrap_or(self.cold_start_variance), c.n),
            None => (self.cold_start_variance, 0),
        }
    }
}

impl Policy for VcrlPolicy {
    fn name(&self) -> &'static str {
        "vcrl"
    }

    fn select(
        &self,
        db: &LmadaptDb,
        competence: &CompetenceState,
        batch_size: usize,
    ) -> Result<SelectionResult> {
        let mut rng = match self.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        let mut candidates: Vec<ScoredCandidate> = Vec::new();
        for result in db.iter_items() {
            let (item_id, bytes) = result?;
            let item = rkyv::access::<ArchivedItem, rancor::Error>(&bytes).map_err(
                |e: rancor::Error| lmadapt_store::StoreError::Deserialization(e.to_string()),
            )?;
            if !item.active || !matches!(item.split, ArchivedItemSplit::Train) {
                continue;
            }
            let (variance, n) = self.variance_for(&item_id);
            let family_id = item.family_id.as_ref().map(|s| s.to_string());
            let skills: Vec<String> = item.skills.iter().map(|s| s.to_string()).collect();
            candidates.push((item_id, family_id, skills, variance, n));
        }
        if candidates.is_empty() {
            return Err(SelectError::NoEligibleItems(
                "VcrlPolicy: no active Train items".to_string(),
            ));
        }

        // Sort by variance descending; ties broken by item_id for
        // deterministic ordering. Within the cold-start group (all at
        // self.cold_start_variance), shuffle so different items get a
        // chance under repeated calls — the seed provides
        // reproducibility.
        candidates.shuffle(&mut rng);
        candidates.sort_by(|a, b| {
            b.3.partial_cmp(&a.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut state = SelectionState::new();
        let mut selected: Vec<String> = Vec::with_capacity(batch_size);
        let batch_id = uuid::Uuid::new_v4().to_string();

        for (item_id, family_id, skills, _v, _n) in &candidates {
            if selected.len() >= batch_size {
                break;
            }
            if state.is_selected(item_id) {
                continue;
            }
            if !self.constraints.can_select(
                db,
                item_id,
                family_id.as_deref(),
                &state.family_counts,
            )? {
                continue;
            }
            selected.push(item_id.clone());
            state.record_selection(item_id, family_id.as_deref(), skills);
        }

        if let Some(sink) = &self.trace_sink {
            let competence_key = format!("{}:{}", competence.model_id, competence.checkpoint_id);
            let timestamp = chrono::Utc::now().timestamp();
            for (item_id, family_id, skills, variance, _n) in &candidates {
                let was_selected = state.is_selected(item_id);
                let record = crate::trace::SelectionTraceRecord {
                    batch_id: batch_id.clone(),
                    timestamp,
                    rng_seed: self.seed,
                    competence_key: competence_key.clone(),
                    item_id: item_id.clone(),
                    family_id: family_id.clone(),
                    skills: skills.clone(),
                    probability: f32::NAN,
                    score: *variance,
                    frontier_band: (f32::NAN, f32::NAN),
                    category: "variance".to_string(),
                    selected: was_selected,
                    reject_reason: if was_selected {
                        None
                    } else {
                        Some("not_selected".to_string())
                    },
                };
                sink.record(&record);
            }
            sink.flush();
        }

        Ok(SelectionResult {
            item_ids: selected,
            batch_id,
            skill_distribution: state.skill_counts,
            frontier_count: 0,
            easy_count: 0,
            explore_count: 0,
        })
    }

    fn set_trace_sink(&mut self, sink: Arc<dyn TraceSink>) {
        self.trace_sink = Some(sink);
    }

    fn observe_attempts(&self, attempts: &[Attempt]) {
        let mut cells = self.cells.lock().expect("VcrlPolicy cells poisoned");
        for a in attempts {
            let reward = if a.passed() { 1.0_f32 } else { 0.0 };
            let cell = cells.entry(a.item_id.clone()).or_insert(WelfordCell {
                mean: 0.0,
                m2: 0.0,
                n: 0,
            });
            cell.update(reward);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::{Item, ItemSplit, JudgeDecision};

    fn att(item_id: &str, passed: bool) -> Attempt {
        let judge = if passed {
            JudgeDecision::pass(1.0, 1.0)
        } else {
            JudgeDecision::fail(0.0, 1.0)
        };
        Attempt::new(
            format!("a-{item_id}-{}", uuid::Uuid::new_v4()),
            item_id.to_string(),
            "m".to_string(),
            "step-0".to_string(),
            "out".to_string(),
            judge,
        )
    }

    fn build_bank() -> LmadaptDb {
        let db = LmadaptDb::open_temp().unwrap();
        for i in 0..6u32 {
            let mut it = Item::new(
                format!("train-{i:02}"),
                "p".to_string(),
                vec!["math".to_string()],
            );
            it.split = ItemSplit::Train;
            db.insert_item(&it).unwrap();
        }
        db
    }

    #[test]
    fn vcrl_variance_grows_with_mixed_outcomes() {
        let p = VcrlPolicy::new();
        for _ in 0..10 {
            p.observe_attempts(&[att("train-00", true), att("train-00", false)]);
        }
        let (var, n) = p.variance_for("train-00");
        assert!(n >= 2);
        // Binary 0/1 sample variance with even mix → ~0.25 - 0.5
        assert!(var > 0.2 && var < 1.0, "var = {var}");
    }

    #[test]
    fn vcrl_prefers_high_variance_items() {
        let db = build_bank();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let policy = VcrlPolicy::new().with_seed(7);

        // train-00 gets only successes → variance 0.
        for _ in 0..20 {
            policy.observe_attempts(&[att("train-00", true)]);
        }
        // train-01 gets mixed outcomes → high variance.
        for i in 0..20 {
            policy.observe_attempts(&[att("train-01", i % 2 == 0)]);
        }
        // Other items remain cold-start (variance = 1.0).
        // train-00 (var 0) should come last among observed items.
        let result = policy.select(&db, &comp, 6).unwrap();
        let last = result.item_ids.last().unwrap();
        assert_eq!(last, "train-00", "{:?}", result.item_ids);
    }
}
