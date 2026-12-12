//! IRT-based scoring functions.

/// Item Response Theory (IRT) scorer for computing predicted success
/// probabilities and information functions.
#[derive(Debug, Clone, Default)]
pub struct IrtScorer;

impl IrtScorer {
    /// Create a new IRT scorer.
    pub fn new() -> Self {
        Self
    }

    /// Compute predicted success probability using the 2PL IRT model.
    ///
    /// Formula: P(θ) = 1 / (1 + exp(-a * (θ - b)))
    ///
    /// # Arguments
    /// * `theta` - Ability parameter (model's estimated skill level)
    /// * `b` - Difficulty parameter (item's difficulty)
    /// * `a` - Discrimination parameter (how well item distinguishes ability levels)
    ///
    /// # Returns
    /// Probability between 0 and 1
    pub fn predict_success(theta: f32, b: f32, a: f32) -> f32 {
        let logit = a * (theta - b);
        1.0 / (1.0 + (-logit).exp())
    }

    /// Compute the 1PL (Rasch) model probability.
    ///
    /// Assumes discrimination a = 1.0
    pub fn predict_success_1pl(theta: f32, b: f32) -> f32 {
        Self::predict_success(theta, b, 1.0)
    }

    /// Compute Fisher information at a given probability.
    ///
    /// For 2PL: I(θ) = a² * P(θ) * (1 - P(θ))
    ///
    /// Maximum information occurs at P = 0.5 (the frontier zone).
    pub fn information(p: f32, a: f32) -> f32 {
        a * a * p * (1.0 - p)
    }

    /// Compute simplified information (without discrimination).
    ///
    /// I(P) = P * (1 - P)
    ///
    /// This reaches maximum at P = 0.5.
    pub fn information_simple(p: f32) -> f32 {
        p * (1.0 - p)
    }

    /// Check if probability is within the frontier band.
    ///
    /// The frontier band represents the zone of optimal learning where
    /// items are neither too easy nor too hard.
    pub fn in_frontier(p: f32, low: f32, high: f32) -> bool {
        p >= low && p <= high
    }

    /// Compute frontier score (1.0 if in frontier, 0.0 otherwise).
    pub fn frontier_score(p: f32, low: f32, high: f32) -> f32 {
        if Self::in_frontier(p, low, high) {
            1.0
        } else {
            0.0
        }
    }

    /// Compute smooth frontier score using a trapezoidal function.
    ///
    /// Returns 1.0 at the center, tapering to 0.0 at edges.
    pub fn frontier_score_smooth(p: f32, low: f32, high: f32) -> f32 {
        if p < low {
            // Below frontier: ramp up from 0 to 1
            let margin = 0.1;
            if p >= low - margin {
                (p - (low - margin)) / margin
            } else {
                0.0
            }
        } else if p > high {
            // Above frontier: ramp down from 1 to 0
            let margin = 0.1;
            if p <= high + margin {
                (high + margin - p) / margin
            } else {
                0.0
            }
        } else {
            1.0
        }
    }

    /// Score an item for selection combining information and frontier preference.
    ///
    /// # Arguments
    /// * `theta` - Model's ability estimate for the skill
    /// * `b` - Item difficulty
    /// * `a` - Item discrimination
    /// * `frontier_band` - (low, high) probability band for optimal learning
    /// * `info_weight` - Weight for information component
    /// * `frontier_weight` - Weight for frontier preference component
    pub fn score_item(
        theta: f32,
        b: f32,
        a: f32,
        frontier_band: (f32, f32),
        info_weight: f32,
        frontier_weight: f32,
    ) -> f32 {
        let p = Self::predict_success(theta, b, a);
        let info = Self::information(p, a);
        let frontier = Self::frontier_score(p, frontier_band.0, frontier_band.1);

        info_weight * info + frontier_weight * frontier
    }

    /// Classify an item as easy, frontier, hard, or uninformative
    /// based on predicted probability and Fisher information.
    ///
    /// Items with `a² · p · (1 − p) < MIN_INFORMATION` are
    /// classified as `Uninformative` regardless of `p`. Without
    /// this filter, items whose discrimination is at the MMLE
    /// regulariser floor (every panel model passed or failed them)
    /// land in the frontier band by accident — their `p` looks
    /// near 0.5 because `a ≈ 0`, but they carry no learnable
    /// signal. This is the Paper-1 selection invariant: frontier
    /// must mean *informative*, not *near 50% pass*.
    pub fn classify_item(p: f32, a: f32, frontier_band: (f32, f32)) -> ItemCategory {
        if Self::information(p, a) < Self::MIN_INFORMATION {
            return ItemCategory::Uninformative;
        }
        if p < frontier_band.0 {
            ItemCategory::Hard
        } else if p > frontier_band.1 {
            ItemCategory::Easy
        } else {
            ItemCategory::Frontier
        }
    }

    /// Items below this Fisher-information threshold contribute
    /// effectively zero to θ̂ recovery. Calibrated `a` ≥ 0.5 with
    /// `p` ≥ 0.1 clears this comfortably (`I ≥ 0.0225`); the
    /// boundary items the MMLE clamps spit out (`a ≈ 0.05`,
    /// `p ≈ 0.5`) sit at `I ≈ 0.000625`, well below.
    pub const MIN_INFORMATION: f32 = 0.01;
}

/// Category of item based on predicted success probability and
/// Fisher information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemCategory {
    /// Item is too easy (p > frontier_high)
    Easy,
    /// Item is in the optimal learning zone
    Frontier,
    /// Item is too hard (p < frontier_low)
    Hard,
    /// Item carries effectively zero Fisher information at the
    /// learner's current `θ̂` — every panel model passed or failed
    /// it during calibration, so it discriminates nothing.
    Uninformative,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_predict_success() {
        // At ability = difficulty, probability should be 0.5
        let p = IrtScorer::predict_success(0.0, 0.0, 1.0);
        assert!((p - 0.5).abs() < 0.001);

        // Higher ability than difficulty -> higher probability
        let p_easy = IrtScorer::predict_success(1.0, 0.0, 1.0);
        assert!(p_easy > 0.5);

        // Lower ability than difficulty -> lower probability
        let p_hard = IrtScorer::predict_success(-1.0, 0.0, 1.0);
        assert!(p_hard < 0.5);
    }

    #[test]
    fn test_discrimination_effect() {
        // Higher discrimination makes the curve steeper
        let p_low_a = IrtScorer::predict_success(1.0, 0.0, 0.5);
        let p_high_a = IrtScorer::predict_success(1.0, 0.0, 2.0);

        // Both should be > 0.5, but high-a should be more extreme
        assert!(p_high_a > p_low_a);
    }

    #[test]
    fn test_information_maximum() {
        // Information is maximized at p = 0.5
        let info_optimal = IrtScorer::information_simple(0.5);
        let info_easy = IrtScorer::information_simple(0.9);
        let info_hard = IrtScorer::information_simple(0.1);

        assert!(info_optimal > info_easy);
        assert!(info_optimal > info_hard);
        assert!((info_optimal - 0.25).abs() < 0.001);
    }

    #[test]
    fn test_frontier_classification() {
        let frontier_band = (0.3, 0.7);

        // Well-discriminating item (a = 1.0): classify by p only.
        assert_eq!(
            IrtScorer::classify_item(0.2, 1.0, frontier_band),
            ItemCategory::Hard
        );
        assert_eq!(
            IrtScorer::classify_item(0.5, 1.0, frontier_band),
            ItemCategory::Frontier
        );
        assert_eq!(
            IrtScorer::classify_item(0.8, 1.0, frontier_band),
            ItemCategory::Easy
        );
    }

    #[test]
    fn test_uninformative_items_routed_out_of_frontier() {
        // Boundary item: a clamped to MMLE floor of 0.05, p in
        // frontier band by accident. Information ≈ 0.000625 — must
        // be routed to Uninformative, not Frontier.
        let frontier_band = (0.3, 0.7);
        let cat = IrtScorer::classify_item(0.5, 0.05, frontier_band);
        assert_eq!(cat, ItemCategory::Uninformative);
        // Mid-difficulty item with a = 1.0: stays Frontier.
        let cat = IrtScorer::classify_item(0.5, 1.0, frontier_band);
        assert_eq!(cat, ItemCategory::Frontier);
    }

    #[test]
    fn test_score_item() {
        let frontier_band = (0.3, 0.7);

        // Item in frontier should score higher than easy/hard items
        let score_frontier = IrtScorer::score_item(0.0, 0.0, 1.0, frontier_band, 1.0, 1.0);
        let score_easy = IrtScorer::score_item(2.0, 0.0, 1.0, frontier_band, 1.0, 1.0);
        let score_hard = IrtScorer::score_item(-2.0, 0.0, 1.0, frontier_band, 1.0, 1.0);

        assert!(score_frontier > score_easy);
        assert!(score_frontier > score_hard);
    }
}
