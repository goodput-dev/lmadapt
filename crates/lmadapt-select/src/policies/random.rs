//! Uniform random selection from active Train items.
//!
//! Simplest baseline for Paper 1's head-to-head story: no IRT, no
//! competence, no frontier band. Just draws `batch_size` items
//! uniformly at random from the pool of items that satisfy
//!
//! - `item.active`
//! - `item.split == ItemSplit::Train` (probe isolation, P0 #3)
//! - all configured [`Constraints`]
//!
//! The exposure / family caps are intentionally still honoured —
//! "random" here means "no scoring", not "no constraints". The
//! constraints define the universe; the policy chooses uniformly
//! from it.

use std::sync::Arc;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{ArchivedItem, ArchivedItemSplit, CompetenceState};
use rand::prelude::*;
use rkyv::rancor;

use crate::constraints::{Constraints, SelectionState};
use crate::policies::Policy;
use crate::policy::SelectionResult;
use crate::trace::TraceSink;
use crate::{Result, SelectError};

/// Baseline: uniform random selection from active Train items.
#[derive(Debug)]
pub struct RandomPolicy {
    pub constraints: Constraints,
    pub seed: Option<u64>,
    pub trace_sink: Option<Arc<dyn TraceSink>>,
}

impl Default for RandomPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomPolicy {
    pub fn new() -> Self {
        Self {
            constraints: Constraints::new(),
            seed: None,
            trace_sink: None,
        }
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub fn with_constraints(mut self, constraints: Constraints) -> Self {
        self.constraints = constraints;
        self
    }
}

impl Policy for RandomPolicy {
    fn name(&self) -> &'static str {
        "random"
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

        // Gather (item_id, family_id, skills) for every item that
        // passes the active + Train filter. This is the same
        // filtering as SelectionPolicy::score_all_items but without
        // the IRT scoring.
        let mut candidates: Vec<(String, Option<String>, Vec<String>)> = Vec::new();
        for result in db.iter_items() {
            let (item_id, bytes) = result?;
            let item = rkyv::access::<ArchivedItem, rancor::Error>(&bytes).map_err(
                |e: rancor::Error| lmadapt_store::StoreError::Deserialization(e.to_string()),
            )?;
            if !item.active {
                continue;
            }
            if !matches!(item.split, ArchivedItemSplit::Train) {
                continue;
            }
            let family_id = item.family_id.as_ref().map(|s| s.to_string());
            let skills: Vec<String> = item.skills.iter().map(|s| s.to_string()).collect();
            candidates.push((item_id, family_id, skills));
        }

        if candidates.is_empty() {
            return Err(SelectError::NoEligibleItems(
                "RandomPolicy: no active Train items".to_string(),
            ));
        }

        candidates.shuffle(&mut rng);

        let mut state = SelectionState::new();
        let mut selected: Vec<String> = Vec::with_capacity(batch_size);
        let batch_id = uuid::Uuid::new_v4().to_string();

        for (item_id, family_id, skills) in candidates.iter() {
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

        // Emit a minimal trace record per scored candidate. Score and
        // probability are not meaningful for RandomPolicy, so we
        // record `score = 0.0`, `probability = NaN`, and tag the
        // category as "random".
        if let Some(sink) = &self.trace_sink {
            let competence_key = format!("{}:{}", competence.model_id, competence.checkpoint_id);
            let timestamp = chrono::Utc::now().timestamp();
            for (item_id, family_id, skills) in &candidates {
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
                    score: 0.0,
                    frontier_band: (f32::NAN, f32::NAN),
                    category: "random".to_string(),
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::{Item, ItemSplit};

    fn build_bank() -> LmadaptDb {
        let db = LmadaptDb::open_temp().unwrap();
        for i in 0..20u32 {
            let split = if i < 15 {
                ItemSplit::Train
            } else {
                ItemSplit::Probe
            };
            let mut item = Item::new(
                format!("item-{i:02}"),
                format!("p {i}"),
                vec!["math".to_string()],
            );
            item.split = split;
            db.insert_item(&item).unwrap();
        }
        db
    }

    #[test]
    fn random_policy_is_deterministic_under_seed() {
        let db = build_bank();
        let competence = CompetenceState::new("m".into(), "step-0".into());
        let p = RandomPolicy::new().with_seed(7);
        let a = p.select(&db, &competence, 5).unwrap();
        let b = p.select(&db, &competence, 5).unwrap();
        assert_eq!(a.item_ids, b.item_ids);
    }

    #[test]
    fn random_policy_skips_probe_items() {
        let db = build_bank();
        let competence = CompetenceState::new("m".into(), "step-0".into());
        let p = RandomPolicy::new().with_seed(7);
        let result = p.select(&db, &competence, 50).unwrap();
        // 15 train items exist; selection caps at 15.
        assert!(result.item_ids.len() <= 15);
        for id in &result.item_ids {
            let n = id.trim_start_matches("item-").parse::<u32>().unwrap();
            assert!(n < 15, "selected probe item {id}");
        }
    }

    #[test]
    fn random_policy_returns_no_eligible_when_empty() {
        let db = LmadaptDb::open_temp().unwrap();
        let competence = CompetenceState::new("m".into(), "step-0".into());
        let p = RandomPolicy::new().with_seed(7);
        let err = p.select(&db, &competence, 5).unwrap_err();
        assert!(matches!(err, SelectError::NoEligibleItems(_)));
    }
}
