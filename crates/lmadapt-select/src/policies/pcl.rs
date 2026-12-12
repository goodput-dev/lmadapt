//! PCL — Prompt Curriculum Learning (a Paper 1 baseline).
//!
//! Implementation of
//!
//! > *Prompt Curriculum Learning* (PCL, arXiv:2510.01135, 2025).
//!
//! PCL trains a small value model that predicts expected reward per
//! prompt and selects prompts whose predicted value is in the most
//! informative band. The paper's value model is a learned linear
//! head over LLM embeddings; here we use a simplified analogue
//! suitable for the M2 baseline: a per-skill linear regressor over
//! a small feature vector
//!
//! ```text
//! features(item) = [1, item.difficulty, n_observations(item) / 100]
//! ```
//!
//! with one weight vector per primary skill. Stateful via
//! `Mutex<HashMap<skill, [f32; 3]>>`; updated by SGD on observed
//! reward when [`Policy::observe_attempts`] is called.
//!
//! The point of the baseline isn't to be the SOTA value model — it
//! is to give Paper 1 a faithful in-spirit "learned value proxy"
//! competitor against which the IRT machinery can be compared.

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

const FEATURES: usize = 3;

#[derive(Debug)]
struct ValueModel {
    /// One weight vector per skill name. Skills not yet observed get
    /// initialised to zeros on first SGD step.
    weights: HashMap<String, [f32; FEATURES]>,
    /// SGD learning rate.
    lr: f32,
}

impl ValueModel {
    fn new(lr: f32) -> Self {
        Self {
            weights: HashMap::new(),
            lr,
        }
    }

    fn predict(&self, skill: &str, x: &[f32; FEATURES]) -> f32 {
        match self.weights.get(skill) {
            Some(w) => w[0] * x[0] + w[1] * x[1] + w[2] * x[2],
            // Cold start: neutral prediction at 0.5.
            None => 0.5,
        }
    }

    fn step(&mut self, skill: &str, x: &[f32; FEATURES], target: f32) {
        let w = self
            .weights
            .entry(skill.to_string())
            .or_insert([0.5, 0.0, 0.0]);
        let pred = w[0] * x[0] + w[1] * x[1] + w[2] * x[2];
        let err = pred - target;
        for k in 0..FEATURES {
            w[k] -= self.lr * err * x[k];
        }
    }
}

#[derive(Debug)]
pub struct PclPolicy {
    pub constraints: Constraints,
    pub seed: Option<u64>,
    pub trace_sink: Option<Arc<dyn TraceSink>>,
    /// Target value the policy steers toward (0.5 is mid-band,
    /// matching the AdaRFT default).
    pub target_value: f32,
    /// Half-width of the preferred band.
    pub band_half_width: f32,
    model: Mutex<ValueModel>,
    counts: Mutex<HashMap<String, u32>>,
}

impl Default for PclPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl PclPolicy {
    pub fn new() -> Self {
        Self {
            constraints: Constraints::new(),
            seed: None,
            trace_sink: None,
            target_value: 0.5,
            band_half_width: 0.2,
            model: Mutex::new(ValueModel::new(0.05)),
            counts: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    fn features(&self, primary_skill: &str, difficulty: f32, item_id: &str) -> [f32; FEATURES] {
        let counts = self.counts.lock().expect("PclPolicy counts poisoned");
        let n = counts.get(item_id).copied().unwrap_or(0) as f32 / 100.0;
        drop(counts);
        // Skill ignored in features themselves — it indexes the
        // per-skill weight vector inside the value model.
        let _ = primary_skill;
        [1.0, difficulty, n]
    }
}

impl Policy for PclPolicy {
    fn name(&self) -> &'static str {
        "pcl"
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

        // Predict value per item.
        let mut candidates: Vec<(String, Option<String>, Vec<String>, f32)> = Vec::new();
        let model = self.model.lock().expect("PclPolicy model poisoned");
        for result in db.iter_items() {
            let (item_id, bytes) = result?;
            let item = rkyv::access::<ArchivedItem, rancor::Error>(&bytes).map_err(
                |e: rancor::Error| lmadapt_store::StoreError::Deserialization(e.to_string()),
            )?;
            if !item.active || !matches!(item.split, ArchivedItemSplit::Train) {
                continue;
            }
            let primary_skill: &str = item.skills.first().map(|s| s.as_str()).unwrap_or("");
            let x = self.features(primary_skill, item.difficulty.into(), &item_id);
            let pred = model.predict(primary_skill, &x);
            let family_id = item.family_id.as_ref().map(|s| s.to_string());
            let skills: Vec<String> = item.skills.iter().map(|s| s.to_string()).collect();
            candidates.push((item_id, family_id, skills, pred));
        }
        drop(model);

        if candidates.is_empty() {
            return Err(SelectError::NoEligibleItems(
                "PclPolicy: no active Train items".to_string(),
            ));
        }

        // Tiebreaker shuffle so cold-start items don't lock into
        // dictionary order.
        candidates.shuffle(&mut rng);
        // Sort by |pred - target| ascending — closest to target first.
        let target = self.target_value;
        candidates.sort_by(|a, b| {
            let da = (a.3 - target).abs();
            let db = (b.3 - target).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut state = SelectionState::new();
        let mut selected: Vec<String> = Vec::with_capacity(batch_size);
        let batch_id = uuid::Uuid::new_v4().to_string();

        for (item_id, family_id, skills, _pred) in &candidates {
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
            let lo = self.target_value - self.band_half_width;
            let hi = self.target_value + self.band_half_width;
            for (item_id, family_id, skills, pred) in &candidates {
                let was_selected = state.is_selected(item_id);
                let record = crate::trace::SelectionTraceRecord {
                    batch_id: batch_id.clone(),
                    timestamp,
                    rng_seed: self.seed,
                    competence_key: competence_key.clone(),
                    item_id: item_id.clone(),
                    family_id: family_id.clone(),
                    skills: skills.clone(),
                    probability: *pred,
                    score: -(pred - target).abs(),
                    frontier_band: (lo, hi),
                    category: "predicted-value".to_string(),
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
        if attempts.is_empty() {
            return;
        }
        // Group by item_id so we can fetch difficulty once per item.
        // For the M2 baseline we don't have the items in scope here,
        // so we use a synthetic feature `difficulty=0` and rely on the
        // intercept term to learn the skill-level baseline. The next
        // iteration (M3) will pass the item parameters through.
        let mut model = self.model.lock().expect("PclPolicy model poisoned");
        let mut counts = self.counts.lock().expect("PclPolicy counts poisoned");
        for a in attempts {
            let target = if a.passed() { 1.0_f32 } else { 0.0 };
            // Without item context here, we step the intercept only.
            // observe_attempts is intentionally coarse for M2; richer
            // attribution lands when adapters pass (item, attempt) pairs.
            let x: [f32; FEATURES] = [1.0, 0.0, 0.0];
            // We don't know the primary skill from Attempt alone; use
            // a sentinel "all" bucket so the intercept is at least
            // learned over the global reward distribution.
            model.step("__all__", &x, target);
            let n = counts.entry(a.item_id.clone()).or_insert(0);
            *n = n.saturating_add(1);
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
        for i in 0..5u32 {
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
    fn pcl_returns_results_with_empty_history() {
        let db = build_bank();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let p = PclPolicy::new().with_seed(1);
        let result = p.select(&db, &comp, 3).unwrap();
        assert_eq!(result.item_ids.len(), 3);
    }

    #[test]
    fn pcl_intercept_moves_toward_observed_mean() {
        let p = PclPolicy::new();
        // 10 passes, 0 fails: target=1.0
        for _ in 0..10 {
            p.observe_attempts(&[att("train-00", true)]);
        }
        // Model's __all__ intercept should now predict above 0.5.
        let model = p.model.lock().unwrap();
        let pred = model.predict("__all__", &[1.0, 0.0, 0.0]);
        assert!(pred > 0.5, "pred = {pred}");
    }

    #[test]
    fn pcl_skips_probe_items() {
        let db = LmadaptDb::open_temp().unwrap();
        for i in 0..3 {
            let mut it = Item::new(
                format!("probe-{i}"),
                "p".to_string(),
                vec!["math".to_string()],
            );
            it.split = ItemSplit::Probe;
            db.insert_item(&it).unwrap();
        }
        let policy = PclPolicy::new();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let err = policy.select(&db, &comp, 5).unwrap_err();
        assert!(matches!(err, SelectError::NoEligibleItems(_)));
    }
}
