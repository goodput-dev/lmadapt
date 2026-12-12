//! AdaRFT-style adaptive reward-feedback curriculum.
//!
//! Implementation of the Paper-1 baseline from
//!
//! > Shi, T. et al. *Efficient Reinforcement Finetuning via Adaptive
//! > Curriculum Learning* (AdaRFT). ICLR 2026. arXiv:2504.05520.
//!
//! Maintains a per-item EMA of observed pass-rate / reward and picks
//! prompts whose EMA is closest to a target band (default `0.5` ±
//! `0.2`). This puts the policy on the same conceptual axis as the
//! IRT frontier band (`p ≈ 0.5`) but without any item-parameter
//! model — the difference between AdaRFT and lmadapt's frontier
//! policy is one of the headline contrasts in Paper 1's empirical
//! section.
//!
//! Stateful: uses `Mutex<HashMap<item_id, EmaCell>>` for interior
//! mutability so `select` and `observe_attempts` can both take
//! `&self` (the Policy trait contract). Items with no observations
//! yet fall back to a cold-start prior reward of `0.5` (centre of
//! the target band) so they enter the candidate pool until reward
//! evidence accumulates.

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

/// (item_id, family_id, skills, score, n_observations) — kept as a
/// type alias so clippy's `type_complexity` lint stays quiet without
/// us inventing a struct just for the candidate vector.
type ScoredCandidate = (String, Option<String>, Vec<String>, f32, u32);

#[derive(Debug, Clone, Copy)]
struct EmaCell {
    ema_reward: f32,
    n: u32,
}

#[derive(Debug)]
pub struct AdaRftPolicy {
    pub constraints: Constraints,
    pub seed: Option<u64>,
    pub trace_sink: Option<Arc<dyn TraceSink>>,
    /// Centre of the target reward band. AdaRFT (arXiv:2504.05520)
    /// defaults to 0.5; the paper sweeps {0.4, 0.5, 0.6}.
    pub target_reward: f32,
    /// Half-width of the target reward band. 0.2 produces a band of
    /// [0.3, 0.7] — identical to the lmadapt frontier band.
    pub band_half_width: f32,
    /// Smoothing factor on the per-item EMA. `0.3` is the paper's
    /// default and adapts quickly enough on short training horizons.
    pub ema_alpha: f32,
    /// Cold-start prior on items with no observations.
    pub cold_start_reward: f32,
    cells: Mutex<HashMap<String, EmaCell>>,
}

impl Default for AdaRftPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaRftPolicy {
    pub fn new() -> Self {
        Self {
            constraints: Constraints::new(),
            seed: None,
            trace_sink: None,
            target_reward: 0.5,
            band_half_width: 0.2,
            ema_alpha: 0.3,
            cold_start_reward: 0.5,
            cells: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub fn with_target_reward(mut self, target: f32, half_width: f32) -> Self {
        self.target_reward = target;
        self.band_half_width = half_width;
        self
    }

    fn observed_reward(&self, item_id: &str) -> (f32, u32) {
        let cells = self.cells.lock().expect("AdaRftPolicy cells poisoned");
        match cells.get(item_id) {
            Some(c) => (c.ema_reward, c.n),
            None => (self.cold_start_reward, 0),
        }
    }
}

impl Policy for AdaRftPolicy {
    fn name(&self) -> &'static str {
        "adarft"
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
            let (ema_reward, n) = self.observed_reward(&item_id);
            let family_id = item.family_id.as_ref().map(|s| s.to_string());
            let skills: Vec<String> = item.skills.iter().map(|s| s.to_string()).collect();
            candidates.push((item_id, family_id, skills, ema_reward, n));
        }

        if candidates.is_empty() {
            return Err(SelectError::NoEligibleItems(
                "AdaRftPolicy: no active Train items".to_string(),
            ));
        }

        // Partition: items inside the target band first (in priority
        // order = |reward - target| ascending), then everything else
        // shuffled. This mirrors the AdaRFT description in §3.2 of
        // arXiv:2504.05520 where the policy "preferentially samples
        // prompts at the moving difficulty boundary".
        let lo = self.target_reward - self.band_half_width;
        let hi = self.target_reward + self.band_half_width;

        let mut in_band: Vec<_> = candidates
            .iter()
            .filter(|c| c.3 >= lo && c.3 <= hi)
            .cloned()
            .collect();
        in_band.sort_by(|a, b| {
            let da = (a.3 - self.target_reward).abs();
            let db = (b.3 - self.target_reward).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut out_of_band: Vec<_> = candidates
            .iter()
            .filter(|c| !(c.3 >= lo && c.3 <= hi))
            .cloned()
            .collect();
        out_of_band.shuffle(&mut rng);

        // Splice: in-band first, fall through to out-of-band.
        let ordered: Vec<_> = in_band.into_iter().chain(out_of_band.into_iter()).collect();

        let mut state = SelectionState::new();
        let mut selected: Vec<String> = Vec::with_capacity(batch_size);
        let batch_id = uuid::Uuid::new_v4().to_string();

        for (item_id, family_id, skills, _reward, _n) in &ordered {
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
            for (item_id, family_id, skills, reward, _n) in &ordered {
                let was_selected = state.is_selected(item_id);
                let record = crate::trace::SelectionTraceRecord {
                    batch_id: batch_id.clone(),
                    timestamp,
                    rng_seed: self.seed,
                    competence_key: competence_key.clone(),
                    item_id: item_id.clone(),
                    family_id: family_id.clone(),
                    skills: skills.clone(),
                    probability: *reward,
                    score: -(reward - self.target_reward).abs(),
                    frontier_band: (lo, hi),
                    category: if *reward >= lo && *reward <= hi {
                        "in-band".to_string()
                    } else {
                        "out-of-band".to_string()
                    },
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
        let mut cells = self.cells.lock().expect("AdaRftPolicy cells poisoned");
        for a in attempts {
            let reward = if a.passed() { 1.0_f32 } else { 0.0 };
            let cell = cells.entry(a.item_id.clone()).or_insert(EmaCell {
                ema_reward: self.cold_start_reward,
                n: 0,
            });
            let alpha = self.ema_alpha;
            cell.ema_reward = (1.0 - alpha) * cell.ema_reward + alpha * reward;
            cell.n = cell.n.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::{Item, ItemSplit, JudgeDecision};

    fn build_bank() -> LmadaptDb {
        let db = LmadaptDb::open_temp().unwrap();
        for i in 0..10u32 {
            let mut item = Item::new(
                format!("train-{i:02}"),
                format!("p {i}"),
                vec!["math".to_string()],
            );
            item.split = ItemSplit::Train;
            db.insert_item(&item).unwrap();
        }
        db
    }

    fn att(item_id: &str, passed: bool) -> Attempt {
        let judge = if passed {
            JudgeDecision::pass(1.0, 1.0)
        } else {
            JudgeDecision::fail(0.0, 1.0)
        };
        Attempt::new(
            format!("att-{item_id}-{}", uuid::Uuid::new_v4()),
            item_id.to_string(),
            "m".to_string(),
            "step-0".to_string(),
            "out".to_string(),
            judge,
        )
    }

    #[test]
    fn adarft_observe_updates_ema() {
        let p = AdaRftPolicy::new();
        // Cold start should report 0.5.
        let (r0, n0) = p.observed_reward("train-00");
        assert_eq!(n0, 0);
        assert!((r0 - 0.5).abs() < 1e-6);

        // Three passes; EMA(α=0.3) starting from 0.5 should head
        // toward 1.0.
        for _ in 0..3 {
            p.observe_attempts(&[att("train-00", true)]);
        }
        let (r3, n3) = p.observed_reward("train-00");
        assert_eq!(n3, 3);
        assert!(r3 > 0.5);
        assert!(r3 <= 1.0);
    }

    #[test]
    fn adarft_does_not_select_items_far_from_target() {
        // Drive train-00 to reward ≈ 1.0 (far out of band). Without
        // any other reward feedback, every other item stays at the
        // cold-start prior of 0.5 — exactly in-band. The first
        // selection therefore comes from the in-band pool, NOT from
        // train-00, and the trace category for train-00 should be
        // "out-of-band".
        let db = build_bank();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let policy = AdaRftPolicy::new().with_seed(1);

        for _ in 0..20 {
            policy.observe_attempts(&[att("train-00", true)]);
        }

        let result = policy.select(&db, &comp, 3).unwrap();
        assert!(
            !result.item_ids.contains(&"train-00".to_string()),
            "train-00 was selected despite being far out of band: {:?}",
            result.item_ids,
        );

        // Cross-check via the EMA reading: train-00 should now be
        // well above the band's upper edge.
        let (reward, n) = policy.observed_reward("train-00");
        assert!(n == 20);
        assert!(reward > policy.target_reward + policy.band_half_width);
    }

    #[test]
    fn adarft_skips_probe_items() {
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
        let policy = AdaRftPolicy::new();
        let comp = CompetenceState::new("m".into(), "step-0".into());
        let err = policy.select(&db, &comp, 5).unwrap_err();
        assert!(matches!(err, SelectError::NoEligibleItems(_)));
    }
}
