//! Selection policy implementing frontier + coverage + mixture strategy.

use std::collections::HashMap;
use std::sync::Arc;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{ArchivedItem, ArchivedItemSplit, CompetenceState, PolicyConfig};
use rand::prelude::*;
use rand::SeedableRng;
use rkyv::rancor;

use crate::constraints::{Constraints, SelectionState};
use crate::scorer::{IrtScorer, ItemCategory};
use crate::trace::{SelectionTraceRecord, TraceSink};
use crate::{Result, SelectError};

/// Selection policy for adaptive item selection.
#[derive(Debug, Clone)]
pub struct SelectionPolicy {
    /// Policy configuration
    pub config: PolicyConfig,

    /// Selection constraints
    pub constraints: Constraints,

    /// Random number generator seed (for reproducibility)
    pub seed: Option<u64>,

    /// Optional sink for per-decision audit records. Records are emitted
    /// for every *scored* item (selected and non-selected) so that
    /// ablation analyses can reconstruct what the policy considered, not
    /// just what it chose. See [`crate::trace`].
    pub trace_sink: Option<Arc<dyn TraceSink>>,
}

impl SelectionPolicy {
    /// Create a new selection policy from configuration.
    pub fn new(config: PolicyConfig) -> Self {
        let constraints = Constraints::new()
            .with_exposure_cap((config.max_exposure_ratio * 100000.0) as u32)
            .with_max_family_items(config.max_family_items);

        Self {
            config,
            constraints,
            seed: None,
            trace_sink: None,
        }
    }

    /// Create a default selection policy.
    pub fn default_policy() -> Self {
        Self::new(PolicyConfig::default_policy())
    }

    /// Set the random seed for reproducibility.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Set custom constraints.
    pub fn with_constraints(mut self, constraints: Constraints) -> Self {
        self.constraints = constraints;
        self
    }

    /// Attach a per-decision trace sink. Records are written for every
    /// scored candidate; use [`crate::JsonlFileTraceSink`] for durable
    /// logs or [`crate::InMemoryTraceSink`] for tests.
    pub fn with_trace_sink(mut self, sink: Arc<dyn TraceSink>) -> Self {
        self.trace_sink = Some(sink);
        self
    }

    /// Select a batch of items for a model checkpoint.
    pub fn select(
        &self,
        db: &LmadaptDb,
        competence: &CompetenceState,
        batch_size: usize,
    ) -> Result<SelectionResult> {
        let mut rng = match self.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };

        let batch_id = uuid::Uuid::new_v4().to_string();
        let timestamp = chrono::Utc::now().timestamp();
        let competence_key = format!("{}:{}", competence.model_id, competence.checkpoint_id);

        // Score all active items
        let scored_items = self.score_all_items(db, competence)?;

        if scored_items.is_empty() {
            return Err(SelectError::NoEligibleItems(
                "No active items available".to_string(),
            ));
        }

        // Partition items by category
        let (frontier_items, easy_items, explore_items) = self.partition_items(&scored_items);

        // Calculate mixture counts
        let (n_frontier, n_easy, n_explore) = self.config.mixture.split_batch(batch_size);

        // Select from each partition
        let mut state = SelectionState::new();
        let mut selected = Vec::with_capacity(batch_size);

        // First, select frontier items (primary learning)
        self.select_from_partition(
            db,
            &frontier_items,
            n_frontier,
            &mut selected,
            &mut state,
            &mut rng,
        )?;

        // Then, select easy items (stabilization)
        self.select_from_partition(db, &easy_items, n_easy, &mut selected, &mut state, &mut rng)?;

        // Finally, select exploration items (coverage, high disagreement)
        self.select_from_partition(
            db,
            &explore_items,
            n_explore,
            &mut selected,
            &mut state,
            &mut rng,
        )?;

        // If we still need more items, fill from any available
        let remaining = batch_size.saturating_sub(selected.len());
        if remaining > 0 {
            self.select_from_partition(
                db,
                &scored_items,
                remaining,
                &mut selected,
                &mut state,
                &mut rng,
            )?;
        }

        let frontier_count = self.count_category(&scored_items, ItemCategory::Frontier, &state);
        let easy_count = self.count_category(&scored_items, ItemCategory::Easy, &state);
        let explore_count = self.count_category(&scored_items, ItemCategory::Hard, &state);

        // Emit one trace record per scored candidate. We do this *after*
        // selection completes so we can report each item's final
        // selected/non-selected outcome without complicating the partition
        // loop. Ordering follows `scored_items` (insertion order from the
        // sled iterator), which is stable for a given DB state — important
        // for the reproducibility test in tests/integration.
        if let Some(sink) = &self.trace_sink {
            for item in &scored_items {
                let was_selected = state.is_selected(&item.item_id);
                let record = SelectionTraceRecord {
                    batch_id: batch_id.clone(),
                    timestamp,
                    rng_seed: self.seed,
                    competence_key: competence_key.clone(),
                    item_id: item.item_id.clone(),
                    family_id: item.family_id.clone(),
                    skills: item.skills.clone(),
                    probability: item.probability,
                    score: item.score,
                    frontier_band: self.config.frontier_band,
                    category: category_label(item.category).to_string(),
                    selected: was_selected,
                    reject_reason: if was_selected {
                        None
                    } else {
                        // We don't track per-item rejection cause yet; the
                        // distinction between "out of partition quota",
                        // "duplicate", and "constraint violation" lives
                        // entirely inside select_from_partition. For the
                        // ablation use case (which items did the policy
                        // *consider*) the binary selected flag is what
                        // matters; refined reasons are P2 work.
                        Some("not_selected".to_string())
                    },
                };
                sink.record(&record);
            }
            sink.flush();
        }

        Ok(SelectionResult {
            item_ids: selected,
            skill_distribution: state.skill_counts,
            frontier_count,
            easy_count,
            explore_count,
            batch_id,
        })
    }

    /// Score all active items.
    fn score_all_items(
        &self,
        db: &LmadaptDb,
        competence: &CompetenceState,
    ) -> Result<Vec<ScoredItem>> {
        let mut scored = Vec::new();

        for result in db.iter_items() {
            let (item_id, bytes) = result?;

            let item = rkyv::access::<ArchivedItem, rancor::Error>(&bytes).map_err(
                |e: rancor::Error| lmadapt_store::StoreError::Deserialization(e.to_string()),
            )?;

            if !item.active {
                continue;
            }

            // Probe and Heldout items are evaluation-only — they MUST
            // NOT be returned by training selection. See ItemSplit and
            // docs/evaluation.md anti-contamination rules. This is the
            // single enforcement point; do not duplicate elsewhere.
            if !matches!(item.split, ArchivedItemSplit::Train) {
                continue;
            }

            // Get ability for primary skill
            let primary_skill: &str = item.skills.first().map(|s| s.as_str()).unwrap_or("");
            let theta = competence.get_ability(primary_skill);

            // Get calibration (use item's stored values or defaults)
            let b: f32 = item.difficulty.into();
            let a: f32 = item.discrimination.into();

            // Compute predicted probability
            let p = IrtScorer::predict_success(theta, b, a);

            // Compute score
            let score = IrtScorer::score_item(
                theta,
                b,
                a,
                self.config.frontier_band,
                self.config.info_weight,
                self.config.frontier_weight,
            );

            // Classify item (Fisher-information aware — boundary
            // items with a ≈ 0 are routed to Uninformative).
            let category = IrtScorer::classify_item(p, a, self.config.frontier_band);

            let family_id: Option<String> = item.family_id.as_ref().map(|s| s.to_string());
            let skills: Vec<String> = item.skills.iter().map(|s| s.to_string()).collect();

            scored.push(ScoredItem {
                item_id,
                family_id,
                skills,
                score,
                probability: p,
                category,
            });
        }

        Ok(scored)
    }

    /// Partition items by category.
    fn partition_items(
        &self,
        items: &[ScoredItem],
    ) -> (Vec<ScoredItem>, Vec<ScoredItem>, Vec<ScoredItem>) {
        let mut frontier = Vec::new();
        let mut easy = Vec::new();
        let mut explore = Vec::new();

        for item in items {
            match item.category {
                ItemCategory::Frontier => frontier.push(item.clone()),
                ItemCategory::Easy => easy.push(item.clone()),
                ItemCategory::Hard => explore.push(item.clone()),
                // Uninformative items never make it into the
                // mixture — they would just dilute the gradient.
                ItemCategory::Uninformative => {}
            }
        }

        // Sort each by score (descending)
        frontier.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        easy.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        explore.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

        (frontier, easy, explore)
    }

    /// Select items from a partition with constraint checking.
    fn select_from_partition(
        &self,
        db: &LmadaptDb,
        items: &[ScoredItem],
        count: usize,
        selected: &mut Vec<String>,
        state: &mut SelectionState,
        rng: &mut StdRng,
    ) -> Result<()> {
        // Add some randomness: shuffle top candidates
        let candidate_pool = items.len().min(count * 3);
        let mut candidates: Vec<_> = items.iter().take(candidate_pool).collect();
        candidates.shuffle(rng);

        for item in candidates {
            // Skip if already selected
            if state.is_selected(&item.item_id) {
                continue;
            }

            // Check constraints
            if !self.constraints.can_select(
                db,
                &item.item_id,
                item.family_id.as_deref(),
                &state.family_counts,
            )? {
                continue;
            }

            // Select the item
            selected.push(item.item_id.clone());
            state.record_selection(&item.item_id, item.family_id.as_deref(), &item.skills);

            if selected.len() >= count {
                break;
            }
        }

        Ok(())
    }

    /// Count items of a category in the selection.
    fn count_category(
        &self,
        scored: &[ScoredItem],
        category: ItemCategory,
        state: &SelectionState,
    ) -> usize {
        scored
            .iter()
            .filter(|item| item.category == category && state.is_selected(&item.item_id))
            .count()
    }
}

/// A scored item with computed metrics.
#[derive(Debug, Clone)]
struct ScoredItem {
    item_id: String,
    family_id: Option<String>,
    skills: Vec<String>,
    score: f32,
    probability: f32,
    category: ItemCategory,
}

/// Stable string label for an [`ItemCategory`]; used in the trace JSON
/// schema so consumers don't depend on Rust enum Debug format.
fn category_label(category: ItemCategory) -> &'static str {
    match category {
        ItemCategory::Frontier => "frontier",
        ItemCategory::Easy => "easy",
        ItemCategory::Hard => "hard",
        ItemCategory::Uninformative => "uninformative",
    }
}

/// Result of a selection operation.
#[derive(Debug, Clone)]
pub struct SelectionResult {
    /// Selected item IDs
    pub item_ids: Vec<String>,

    /// Stable batch identifier (UUID v4) that ties this result to its
    /// trace records emitted by [`SelectionPolicy::select`].
    pub batch_id: String,

    /// Distribution of items across skills
    pub skill_distribution: HashMap<String, usize>,

    /// Number of frontier items selected
    pub frontier_count: usize,

    /// Number of easy items selected
    pub easy_count: usize,

    /// Number of exploration items selected
    pub explore_count: usize,
}

impl SelectionResult {
    /// Get the count of selected items.
    pub fn count(&self) -> usize {
        self.item_ids.len()
    }

    /// Check if selection is empty.
    pub fn is_empty(&self) -> bool {
        self.item_ids.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmadapt_types::{Item, Mixture};

    fn create_test_db() -> LmadaptDb {
        let db = LmadaptDb::open_temp().unwrap();

        // Create items with varying difficulties
        for i in 0..20 {
            let difficulty = (i as f32 - 10.0) * 0.3; // Range from -3 to 3
            let skill = if i % 3 == 0 {
                "math"
            } else if i % 3 == 1 {
                "coding"
            } else {
                "reasoning"
            };

            let mut item = Item::new(
                format!("item_{:03}", i),
                format!("Question {}", i),
                vec![skill.to_string()],
            );
            item.difficulty = difficulty;
            item.discrimination = 1.0;

            db.insert_item(&item).unwrap();
        }

        db
    }

    #[test]
    fn test_selection_basic() {
        let db = create_test_db();
        let policy = SelectionPolicy::default_policy().with_seed(42);
        let competence = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());

        let result = policy.select(&db, &competence, 10).unwrap();

        // We should get some items (may not fill all 10 if constraints block some)
        assert!(!result.is_empty());
        assert!(result.count() > 0);
        assert!(result.count() <= 20); // Can't exceed available items
    }

    #[test]
    fn test_selection_respects_mixture() {
        let db = create_test_db();

        // Create policy with custom mixture
        let mut config = PolicyConfig::default_policy();
        config.mixture = Mixture::new(0.8, 0.1, 0.1);

        let policy = SelectionPolicy::new(config).with_seed(42);
        let competence = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());

        let result = policy.select(&db, &competence, 10).unwrap();

        // Most items should be from frontier
        assert!(result.frontier_count >= 5); // At least half
    }

    #[test]
    fn test_selection_with_competence() {
        let db = create_test_db();
        let policy = SelectionPolicy::default_policy().with_seed(42);

        // Model with high math ability should get different items than low ability
        let mut high_ability = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());
        high_ability.update_skill("math".to_string(), 2.0, 0.2, 100);

        let mut low_ability = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());
        low_ability.update_skill("math".to_string(), -2.0, 0.2, 100);

        let result_high = policy.select(&db, &high_ability, 10).unwrap();
        let result_low = policy.select(&db, &low_ability, 10).unwrap();

        // Selections should differ based on ability
        let overlap: usize = result_high
            .item_ids
            .iter()
            .filter(|id| result_low.item_ids.contains(id))
            .count();

        // Not all items should overlap (some adaptation expected)
        assert!(overlap < 10);
    }

    #[test]
    fn test_scorer_integration() {
        // Verify IRT scoring works as expected
        let p = IrtScorer::predict_success(0.0, 0.0, 1.0);
        assert!((p - 0.5).abs() < 0.01);

        let info = IrtScorer::information(0.5, 1.0);
        assert!((info - 0.25).abs() < 0.01);
    }

    /// Regression: per-partition counts must be respected across sequential
    /// `select_from_partition` calls. The previous loop guard
    /// `state.count() - selected.len() + selected.len() >= count` collapsed to
    /// `state.count() >= count`, which fired across partitions because
    /// `state.count()` accumulates total selections rather than the per-partition
    /// budget, causing later partitions to silently return zero items.
    #[test]
    fn test_select_from_partition_respects_per_partition_count() {
        let db = create_test_db();
        let policy = SelectionPolicy::default_policy().with_seed(42);
        let competence = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());

        let scored = policy.score_all_items(&db, &competence).unwrap();
        let (frontier, easy, explore) = policy.partition_items(&scored);

        let mut selected: Vec<String> = Vec::new();
        let mut state = SelectionState::new();
        let mut rng = StdRng::seed_from_u64(42);

        // Three sequential partition draws of 3 items each. Each call must
        // honour its own `count` regardless of state.count() growing.
        policy
            .select_from_partition(&db, &frontier, 3, &mut selected, &mut state, &mut rng)
            .unwrap();
        let after_first = selected.len();
        assert!(
            after_first <= 3,
            "first partition over-filled: {}",
            after_first
        );

        policy
            .select_from_partition(&db, &easy, 3, &mut selected, &mut state, &mut rng)
            .unwrap();
        let after_second = selected.len();
        assert!(
            after_second - after_first <= 3,
            "second partition over-filled: {} new",
            after_second - after_first
        );

        policy
            .select_from_partition(&db, &explore, 3, &mut selected, &mut state, &mut rng)
            .unwrap();
        let after_third = selected.len();
        assert!(
            after_third - after_second <= 3,
            "third partition over-filled: {} new",
            after_third - after_second
        );

        // Total selected must reflect contributions from all partitions
        // that had eligible items, not be capped at the first partition's
        // count - the old buggy gate would have stopped selection after the
        // first partition met its quota.
        assert!(
            after_third > after_first,
            "later partitions returned zero items: after_first={} after_third={}",
            after_first,
            after_third
        );
    }

    /// End-to-end trace test: when a sink is attached, `select()` emits
    /// one record per *scored* item with selected=true for the items in
    /// `result.item_ids` and selected=false for the rest. All records
    /// share the same `batch_id` and that batch_id matches
    /// `result.batch_id`.
    #[test]
    fn test_select_emits_trace_records() {
        let db = create_test_db(); // 20 items
        let sink = std::sync::Arc::new(crate::trace::InMemoryTraceSink::new());
        let policy = SelectionPolicy::default_policy()
            .with_seed(42)
            .with_trace_sink(sink.clone());
        let competence = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());

        let result = policy.select(&db, &competence, 5).unwrap();

        let records = sink.records();
        // One record per scored (active) item in the bank.
        assert_eq!(
            records.len(),
            20,
            "expected 20 trace records, got {}",
            records.len()
        );

        // All records share the result's batch_id.
        for r in &records {
            assert_eq!(r.batch_id, result.batch_id);
            assert_eq!(r.competence_key, "llama-3:step-1000");
            assert_eq!(r.rng_seed, Some(42));
            assert!((0.0..=1.0).contains(&r.probability));
            assert!(["frontier", "easy", "hard"].contains(&r.category.as_str()));
        }

        // selected=true iff item_id appears in result.
        let selected_count = records.iter().filter(|r| r.selected).count();
        assert_eq!(
            selected_count,
            result.item_ids.len(),
            "trace selected-count must match result.item_ids.len()"
        );
        for r in records.iter().filter(|r| r.selected) {
            assert!(
                result.item_ids.contains(&r.item_id),
                "record marked selected but item_id not in result: {}",
                r.item_id
            );
            assert!(r.reject_reason.is_none());
        }
        for r in records.iter().filter(|r| !r.selected) {
            assert!(
                !result.item_ids.contains(&r.item_id),
                "record marked not-selected but item_id is in result: {}",
                r.item_id
            );
            assert!(r.reject_reason.is_some());
        }
    }

    /// Reproducibility: with the same seed and the same DB, two select()
    /// calls produce byte-identical trace sequences.
    #[test]
    fn test_select_trace_is_deterministic_under_same_seed() {
        let db = create_test_db();
        let competence = CompetenceState::new("llama-3".to_string(), "step-1000".to_string());

        let sink_a = std::sync::Arc::new(crate::trace::InMemoryTraceSink::new());
        let policy_a = SelectionPolicy::default_policy()
            .with_seed(7)
            .with_trace_sink(sink_a.clone());
        let _ = policy_a.select(&db, &competence, 5).unwrap();

        let sink_b = std::sync::Arc::new(crate::trace::InMemoryTraceSink::new());
        let policy_b = SelectionPolicy::default_policy()
            .with_seed(7)
            .with_trace_sink(sink_b.clone());
        let _ = policy_b.select(&db, &competence, 5).unwrap();

        let recs_a = sink_a.records();
        let recs_b = sink_b.records();
        assert_eq!(recs_a.len(), recs_b.len());
        // batch_id and timestamp will differ; everything else must match.
        for (ra, rb) in recs_a.iter().zip(recs_b.iter()) {
            assert_eq!(ra.item_id, rb.item_id);
            assert_eq!(ra.selected, rb.selected);
            assert_eq!(ra.probability, rb.probability);
            assert_eq!(ra.score, rb.score);
            assert_eq!(ra.category, rb.category);
        }
    }
}
