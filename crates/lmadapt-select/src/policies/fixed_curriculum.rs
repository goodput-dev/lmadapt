//! Easy-to-hard deterministic curriculum (a Paper 1 baseline).
//!
//! Sorts active Train items by `item.difficulty` (IRT `b` on the
//! logit scale) ascending, then picks the next `batch_size` items
//! that pass the constraint gate. Stateless: the schedule depends
//! only on the item bank, not on past attempts. Cited in
//! ROADMAP.md as the "naive curriculum" baseline against which the
//! IRT frontier-mixture story has to demonstrate sample-efficiency
//! gains.

use std::sync::Arc;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{ArchivedItem, ArchivedItemSplit, CompetenceState};
use rkyv::rancor;

use crate::constraints::{Constraints, SelectionState};
use crate::policies::Policy;
use crate::policy::SelectionResult;
use crate::trace::TraceSink;
use crate::{Result, SelectError};

#[derive(Debug)]
pub struct FixedCurriculumPolicy {
    pub constraints: Constraints,
    pub trace_sink: Option<Arc<dyn TraceSink>>,
}

impl Default for FixedCurriculumPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl FixedCurriculumPolicy {
    pub fn new() -> Self {
        Self {
            constraints: Constraints::new(),
            trace_sink: None,
        }
    }

    pub fn with_constraints(mut self, constraints: Constraints) -> Self {
        self.constraints = constraints;
        self
    }
}

impl Policy for FixedCurriculumPolicy {
    fn name(&self) -> &'static str {
        "fixed-curriculum"
    }

    fn select(
        &self,
        db: &LmadaptDb,
        competence: &CompetenceState,
        batch_size: usize,
    ) -> Result<SelectionResult> {
        // Gather (id, family, skills, difficulty) then sort ascending.
        let mut candidates: Vec<(String, Option<String>, Vec<String>, f32)> = Vec::new();
        for result in db.iter_items() {
            let (item_id, bytes) = result?;
            let item = rkyv::access::<ArchivedItem, rancor::Error>(&bytes).map_err(
                |e: rancor::Error| lmadapt_store::StoreError::Deserialization(e.to_string()),
            )?;
            if !item.active || !matches!(item.split, ArchivedItemSplit::Train) {
                continue;
            }
            let family_id = item.family_id.as_ref().map(|s| s.to_string());
            let skills: Vec<String> = item.skills.iter().map(|s| s.to_string()).collect();
            let difficulty: f32 = item.difficulty.into();
            candidates.push((item_id, family_id, skills, difficulty));
        }

        if candidates.is_empty() {
            return Err(SelectError::NoEligibleItems(
                "FixedCurriculumPolicy: no active Train items".to_string(),
            ));
        }
        // Stable sort by difficulty ascending; ties broken by item_id
        // so the order is deterministic across runs.
        candidates.sort_by(|a, b| {
            a.3.partial_cmp(&b.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut state = SelectionState::new();
        let mut selected: Vec<String> = Vec::with_capacity(batch_size);
        let batch_id = uuid::Uuid::new_v4().to_string();

        for (item_id, family_id, skills, _difficulty) in &candidates {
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
            for (item_id, family_id, skills, _difficulty) in &candidates {
                let was_selected = state.is_selected(item_id);
                let record = crate::trace::SelectionTraceRecord {
                    batch_id: batch_id.clone(),
                    timestamp,
                    rng_seed: None,
                    competence_key: competence_key.clone(),
                    item_id: item_id.clone(),
                    family_id: family_id.clone(),
                    skills: skills.clone(),
                    probability: f32::NAN,
                    score: 0.0,
                    frontier_band: (f32::NAN, f32::NAN),
                    category: "easy-to-hard".to_string(),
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
        // Difficulties: 0 -> -2.0, 1 -> -1.5, ..., 8 -> +2.0; plus 2 probes.
        for i in 0..9u32 {
            let mut item = Item::new(
                format!("train-{i:02}"),
                format!("p {i}"),
                vec!["math".to_string()],
            );
            item.split = ItemSplit::Train;
            item.difficulty = -2.0 + (i as f32) * 0.5;
            db.insert_item(&item).unwrap();
        }
        for i in 0..2u32 {
            let mut item = Item::new(
                format!("probe-{i:02}"),
                format!("p probe-{i}"),
                vec!["math".to_string()],
            );
            item.split = ItemSplit::Probe;
            item.difficulty = -3.0;
            db.insert_item(&item).unwrap();
        }
        db
    }

    #[test]
    fn fixed_curriculum_returns_easiest_first() {
        let db = build_bank();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let policy = FixedCurriculumPolicy::new();
        let result = policy.select(&db, &comp, 3).unwrap();
        assert_eq!(
            result.item_ids,
            vec![
                "train-00".to_string(),
                "train-01".to_string(),
                "train-02".to_string()
            ],
        );
    }

    #[test]
    fn fixed_curriculum_skips_probes() {
        let db = build_bank();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let policy = FixedCurriculumPolicy::new();
        let result = policy.select(&db, &comp, 20).unwrap();
        assert!(result.item_ids.len() <= 9);
        for id in &result.item_ids {
            assert!(id.starts_with("train-"));
        }
    }

    #[test]
    fn fixed_curriculum_is_deterministic_across_runs() {
        let db = build_bank();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let policy = FixedCurriculumPolicy::new();
        let a = policy.select(&db, &comp, 5).unwrap();
        let b = policy.select(&db, &comp, 5).unwrap();
        assert_eq!(a.item_ids, b.item_ids);
    }
}
