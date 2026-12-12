//! Item Response Theory (IRT) inference functions.
//!
//! This module provides the statistical inference primitives that the rest of
//! lmadapt relies on. The *forward* 2PL equations live in `lmadapt-select`
//! (the scoring path); the *inverse* problems — recovering ability `θ` from
//! observed responses, recovering item parameters `(a, b)` from response
//! matrices — live here.
//!
//! The full marginal-MLE pipeline (joint `(a, b, θ)` estimation via EM, item
//! fit diagnostics, anchored calibration across checkpoints) is scheduled for
//! a dedicated `lmadapt-irt` crate; until then, the foundational MAP estimator
//! for θ given fixed `(a, b)` lives here so the closed-loop training path can
//! land in M1.
//!
//! References
//! - Lord (1968). *An application of confidence intervals and of maximum
//!   likelihood to the estimation of an examinee's ability*. Psychometrika 33.
//! - Embretson & Reise (2000). *Item Response Theory for Psychologists*.
//! - Baker & Kim (2004). *Item Response Theory: Parameter Estimation
//!   Techniques*.

use crate::SkillEstimate;

/// Numerically-stable logistic function.
///
/// `sigmoid(x) = 1 / (1 + exp(-x))`, computed as `exp(x) / (1 + exp(x))` for
/// `x < 0` to avoid `exp(-x)` overflowing when `x` is very negative.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Predicted success probability under the 2PL IRT model.
///
/// `P(y = 1 | θ, a, b) = σ(a · (θ − b))`.
#[inline]
pub fn predict_2pl(theta: f32, a: f32, b: f32) -> f32 {
    sigmoid(a * (theta - b))
}

/// Convert a probability in `[0, 1]` to a logit, clamped at `eps` to avoid
/// returning ±∞ at the endpoints.
///
/// This is the canonical bridge between the LLM-as-judge difficulty rating
/// (which lives natively on the `[0, 1]` "perceived hardness" scale) and the
/// IRT `b` parameter (which lives on the logit scale).
///
/// Note that the resulting `b` is a *prior* on item difficulty, not an
/// estimate: ENEM benchmarking (arXiv:2602.06631) shows that even top LLMs
/// systematically underestimate IRT difficulty and have only moderate rank
/// correlation against ground-truth `b`. Use this transform as a cold-start
/// for `Item.difficulty` until response-based MMLE replaces it.
///
/// # Arguments
/// * `p` - Probability in `[0, 1]`. Values outside the range are clamped.
/// * `eps` - Clamp boundary so the input is mapped onto `[eps, 1 - eps]`
///   before the logit is taken. A typical default is `0.02`.
#[inline]
pub fn logit_clamped(p: f32, eps: f32) -> f32 {
    let lo = eps.max(f32::EPSILON);
    let hi = (1.0 - eps).min(1.0 - f32::EPSILON);
    let q = p.clamp(lo, hi);
    (q / (1.0 - q)).ln()
}

/// Default epsilon for [`logit_clamped`]. Maps `[0.02, 0.98]` onto roughly
/// `[-3.9, 3.9]`, which stays well inside the `[-5, 5]` validation range
/// for `Item.difficulty`.
pub const LOGIT_CLAMP_EPS: f32 = 0.02;

/// A single observed response, paired with the item's calibrated parameters.
#[derive(Debug, Clone, Copy)]
pub struct Response2pl {
    /// Item discrimination `a` (logistic slope).
    pub a: f32,
    /// Item difficulty `b` on the logit scale (typically [-5, 5]).
    pub b: f32,
    /// Observed binary outcome (1.0 = correct, 0.0 = incorrect). Partial
    /// credit can be encoded as `y ∈ [0, 1]` and the gradient stays well
    /// defined — but the IRT likelihood interpretation only holds for
    /// binary `y`. For graded responses use a graded-response model
    /// (planned for `lmadapt-irt`).
    pub y: f32,
}

/// Convergence outcome of [`fit_theta_map_2pl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    /// Newton step magnitude fell below tolerance — point estimate trusted.
    Converged,
    /// Hit max iterations without reaching tolerance — point estimate
    /// returned anyway but caller should consider raising max-iter or
    /// loosening tolerance.
    MaxIterReached,
    /// No responses supplied — returned prior unchanged.
    NoResponses,
}

/// MAP estimate of latent ability `θ` under the 2PL IRT model with a
/// Gaussian prior, plus the inverse-Fisher posterior variance at the MAP.
///
/// We maximise the log-posterior
///
/// ```text
/// log p(θ | y) = log N(θ; μ₀, σ₀²) + Σᵢ [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)]
///              where pᵢ = σ(aᵢ (θ − bᵢ))
/// ```
///
/// using Newton–Raphson on the score function
///
/// ```text
/// s(θ) = −(θ − μ₀)/σ₀² + Σᵢ aᵢ (yᵢ − pᵢ)
/// I(θ) =  1/σ₀² + Σᵢ aᵢ² pᵢ (1 − pᵢ)
/// θ ← θ + s(θ) / I(θ)
/// ```
///
/// The Hessian `−I(θ)` is negative definite (positive σ₀² and positive
/// aᵢ² pᵢ (1 − pᵢ)), so Newton steps always move toward the posterior
/// mode and the iteration is globally convergent for the 2PL likelihood.
///
/// # Returns
///
/// `(SkillEstimate { skill, mean=θ̂, variance=1/I(θ̂), n_attempts },
/// FitStatus)`. The caller supplies the `skill` label.
///
/// # Arguments
///
/// * `responses` - One [`Response2pl`] per observed attempt for this skill.
/// * `skill` - Skill label to attach to the returned [`SkillEstimate`].
/// * `prior_mean` - μ₀, the prior mean for θ. Typical default is 0.0 (the
///   panel-calibrated origin of the IRT scale).
/// * `prior_var` - σ₀², the prior variance for θ. Typical default is 1.0
///   (one standard deviation on the calibrated scale).
/// * `max_iter` - Maximum Newton iterations. 50 is generous; convergence
///   usually happens in 5–10 with `n ≳ 30`.
/// * `tol` - Convergence threshold on `|Δθ|`. `1e-4` is a sensible default.
///
/// # Edge cases
///
/// * Empty `responses` returns the prior as a `SkillEstimate` and
///   [`FitStatus::NoResponses`].
/// * Non-finite item parameters or `y` outside `[0, 1]` are silently
///   skipped (caller-side validation is preferred — see
///   `Response2pl::validate`).
pub fn fit_theta_map_2pl(
    responses: &[Response2pl],
    skill: &str,
    prior_mean: f32,
    prior_var: f32,
    max_iter: usize,
    tol: f32,
) -> (SkillEstimate, FitStatus) {
    let n = responses.iter().filter(|r| r.is_finite()).count();

    if n == 0 {
        return (
            SkillEstimate::new(skill.to_string(), prior_mean, prior_var, 0),
            FitStatus::NoResponses,
        );
    }

    let inv_prior_var = 1.0 / prior_var.max(f32::EPSILON);
    let mut theta = prior_mean;

    let mut status = FitStatus::MaxIterReached;
    for _ in 0..max_iter {
        let mut score = -(theta - prior_mean) * inv_prior_var;
        let mut info = inv_prior_var;

        for r in responses.iter().filter(|r| r.is_finite()) {
            let p = predict_2pl(theta, r.a, r.b);
            score += r.a * (r.y - p);
            info += r.a * r.a * p * (1.0 - p);
        }

        // info is bounded below by inv_prior_var > 0, so the division is safe.
        let delta = score / info;
        theta += delta;

        if delta.abs() < tol {
            status = FitStatus::Converged;
            break;
        }
    }

    // Recompute information at the final point so the posterior variance
    // reflects the converged θ̂, not the penultimate iterate.
    let mut info_final = inv_prior_var;
    for r in responses.iter().filter(|r| r.is_finite()) {
        let p = predict_2pl(theta, r.a, r.b);
        info_final += r.a * r.a * p * (1.0 - p);
    }
    let variance = 1.0 / info_final;

    (
        SkillEstimate::new(skill.to_string(), theta, variance, n as u32),
        status,
    )
}

impl Response2pl {
    /// All parameters finite and `y ∈ [0, 1]`.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.y.is_finite()
            && self.a > 0.0
            && (0.0..=1.0).contains(&self.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Sample n binary responses to items with given (a, b) from a model
    /// with true ability theta_true.
    fn sample_responses(
        rng: &mut StdRng,
        theta_true: f32,
        a_vec: &[f32],
        b_vec: &[f32],
    ) -> Vec<Response2pl> {
        assert_eq!(a_vec.len(), b_vec.len());
        a_vec
            .iter()
            .zip(b_vec.iter())
            .map(|(&a, &b)| {
                let p = predict_2pl(theta_true, a, b);
                let y = if rng.gen::<f32>() < p { 1.0 } else { 0.0 };
                Response2pl { a, b, y }
            })
            .collect()
    }

    #[test]
    fn logit_clamped_round_trip() {
        // sigmoid(logit(p)) ≈ p for p well inside [eps, 1 - eps].
        for &p in &[0.1_f32, 0.3, 0.5, 0.7, 0.9] {
            let b = logit_clamped(p, LOGIT_CLAMP_EPS);
            let p_back = sigmoid(b);
            assert!(
                (p_back - p).abs() < 1e-4,
                "round-trip failed: p={}, b={}, p_back={}",
                p,
                b,
                p_back
            );
        }
    }

    #[test]
    fn logit_clamped_clamps_endpoints() {
        // 0 and 1 should not produce ±∞.
        let lo = logit_clamped(0.0, LOGIT_CLAMP_EPS);
        let hi = logit_clamped(1.0, LOGIT_CLAMP_EPS);
        assert!(lo.is_finite() && lo < 0.0);
        assert!(hi.is_finite() && hi > 0.0);
        // And both fall inside the [-5, 5] Item.difficulty validation range.
        assert!((-5.0..=5.0).contains(&lo));
        assert!((-5.0..=5.0).contains(&hi));
    }

    #[test]
    fn logit_clamped_monotone() {
        // Strictly increasing in p.
        let mut prev = f32::NEG_INFINITY;
        for k in 1..=20 {
            let p = k as f32 * 0.05;
            let b = logit_clamped(p, LOGIT_CLAMP_EPS);
            assert!(b > prev, "logit not monotone at p={}: {} <= {}", p, b, prev);
            prev = b;
        }
    }

    #[test]
    fn sigmoid_endpoints_and_midpoint() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(20.0) > 0.999999);
        assert!(sigmoid(-20.0) < 1e-6);
        // No NaN / overflow on extreme inputs.
        assert!(sigmoid(1e9).is_finite());
        assert!(sigmoid(-1e9).is_finite());
    }

    #[test]
    fn predict_2pl_matches_definition() {
        assert!((predict_2pl(0.0, 1.0, 0.0) - 0.5).abs() < 1e-6);
        assert!(predict_2pl(2.0, 1.0, 0.0) > 0.5);
        assert!(predict_2pl(-2.0, 1.0, 0.0) < 0.5);
    }

    #[test]
    fn fit_theta_recovers_no_responses() {
        let (est, status) = fit_theta_map_2pl(&[], "math", 0.5, 0.25, 50, 1e-4);
        assert_eq!(status, FitStatus::NoResponses);
        assert!((est.mean - 0.5).abs() < f32::EPSILON);
        assert!((est.variance - 0.25).abs() < f32::EPSILON);
        assert_eq!(est.n_attempts, 0);
    }

    #[test]
    fn fit_theta_recovers_theta_at_n200() {
        // Items distributed across difficulty range matching the true theta;
        // a-values varied to exercise discrimination weighting.
        let n_items = 200;
        let a_vec: Vec<f32> = (0..n_items)
            .map(|i| 0.5 + (i % 10) as f32 * 0.15) // 0.5 .. 1.85
            .collect();
        let b_vec: Vec<f32> = (0..n_items)
            .map(|i| -2.5 + (i as f32) * 5.0 / (n_items as f32)) // -2.5 .. 2.5
            .collect();

        // True θ values inside the support of the N(0, 1) prior; θ in the
        // tails (|θ| ≥ 1.5) is recovered with measurable shrinkage toward
        // zero by design and is exercised separately below.
        let theta_grid = [-1.0, -0.5, 0.0, 0.5, 1.0];
        let mut total_err = 0.0_f32;
        let mut runs = 0;
        let mut converged = 0;

        for seed in 0..20u64 {
            for &theta_true in &theta_grid {
                let mut rng = StdRng::seed_from_u64(seed);
                let resp = sample_responses(&mut rng, theta_true, &a_vec, &b_vec);
                let (est, status) = fit_theta_map_2pl(&resp, "skill", 0.0, 1.0, 50, 1e-4);
                total_err += (est.mean - theta_true).abs();
                runs += 1;
                if matches!(status, FitStatus::Converged) {
                    converged += 1;
                }
            }
        }

        let mae = total_err / runs as f32;
        // The plan's M2 KPI of RMSE ≤ 0.1 is at n=500 with discriminating
        // items; at n=200 with mixed-discrimination items spread across a
        // wide difficulty range, only a fraction sit near the high-Fisher
        // zone (p ≈ 0.5), so the posterior-noise floor is closer to 0.15.
        // We gate at 0.20 to keep the test honest about what the
        // estimator achieves at this sample size, not flaky on seed
        // variance.
        assert!(
            mae < 0.20,
            "fit_theta MAE = {:.3} at n=200 — expected < 0.20",
            mae
        );
        // Newton should converge on essentially every run with n=200.
        assert!(
            converged as f32 / runs as f32 > 0.95,
            "fit_theta converged {}/{} runs — expected >95%",
            converged,
            runs
        );
    }

    #[test]
    fn fit_theta_prior_shrinks_extreme_theta_toward_zero() {
        // True θ in the tails of the N(0, 1) prior: MAP should sit
        // measurably between the data-only MLE and the prior mean. We just
        // check that the recovered θ̂ falls between 0 and θ_true in
        // expectation across seeds.
        let n_items = 200;
        let a_vec: Vec<f32> = (0..n_items).map(|_| 1.0).collect();
        let b_vec: Vec<f32> = (0..n_items)
            .map(|i| -2.5 + (i as f32) * 5.0 / (n_items as f32))
            .collect();

        for &theta_true in &[-1.8_f32, 1.8] {
            let mut mean_hat = 0.0_f32;
            let trials = 30;
            for seed in 0..trials {
                let mut rng = StdRng::seed_from_u64(seed as u64);
                let resp = sample_responses(&mut rng, theta_true, &a_vec, &b_vec);
                let (est, _) = fit_theta_map_2pl(&resp, "s", 0.0, 1.0, 50, 1e-4);
                mean_hat += est.mean;
            }
            let mean_hat = mean_hat / trials as f32;

            // θ̂ should land between 0 and θ_true, closer to θ_true than the prior.
            assert!(
                mean_hat.signum() == theta_true.signum(),
                "θ̂ flipped sign: θ̂ = {:.3}, θ_true = {:.3}",
                mean_hat,
                theta_true
            );
            assert!(
                mean_hat.abs() < theta_true.abs(),
                "MAP did not shrink: |θ̂| = {:.3}, |θ_true| = {:.3}",
                mean_hat.abs(),
                theta_true.abs()
            );
            assert!(
                mean_hat.abs() > 0.5 * theta_true.abs(),
                "MAP over-shrunk: θ̂ = {:.3}, θ_true = {:.3}",
                mean_hat,
                theta_true
            );
        }
    }

    #[test]
    fn fit_theta_posterior_variance_shrinks_with_n() {
        // More data => narrower posterior. Sanity check, not a tightness bound.
        let theta_true = 0.7;
        let a_vec_small: Vec<f32> = (0..20).map(|_| 1.0).collect();
        let b_vec_small: Vec<f32> = (0..20).map(|i| -2.0 + i as f32 * 0.2).collect();

        let a_vec_big: Vec<f32> = (0..500).map(|_| 1.0).collect();
        let b_vec_big: Vec<f32> = (0..500).map(|i| -2.0 + i as f32 * 0.008).collect();

        let mut rng = StdRng::seed_from_u64(42);
        let resp_small = sample_responses(&mut rng, theta_true, &a_vec_small, &b_vec_small);
        let mut rng = StdRng::seed_from_u64(42);
        let resp_big = sample_responses(&mut rng, theta_true, &a_vec_big, &b_vec_big);

        let (est_small, _) = fit_theta_map_2pl(&resp_small, "s", 0.0, 1.0, 50, 1e-4);
        let (est_big, _) = fit_theta_map_2pl(&resp_big, "s", 0.0, 1.0, 50, 1e-4);

        assert!(
            est_big.variance < est_small.variance,
            "posterior variance did not shrink: small={:.4} big={:.4}",
            est_small.variance,
            est_big.variance
        );
    }

    #[test]
    fn fit_theta_invalid_responses_are_skipped() {
        let resp = vec![
            Response2pl {
                a: f32::NAN,
                b: 0.0,
                y: 1.0,
            },
            Response2pl {
                a: 1.0,
                b: 0.0,
                y: 1.0,
            },
            Response2pl {
                a: 1.0,
                b: 0.0,
                y: 2.0, // out of range
            },
            Response2pl {
                a: -0.5, // non-positive discrimination
                b: 0.0,
                y: 1.0,
            },
        ];
        let (est, _status) = fit_theta_map_2pl(&resp, "s", 0.0, 1.0, 50, 1e-4);
        // Only one valid response was used.
        assert_eq!(est.n_attempts, 1);
    }

    #[test]
    fn fit_theta_uses_prior_when_n_small() {
        // With n=1 and a centred prior, the MAP should sit much closer to 0
        // than the data would otherwise push it.
        let resp = vec![Response2pl {
            a: 1.0,
            b: 0.0,
            y: 1.0,
        }];
        let (est, _) = fit_theta_map_2pl(&resp, "s", 0.0, 1.0, 50, 1e-4);
        // MLE θ given y=1 is +∞; with N(0, 1) prior we get a finite, modest
        // positive shift. Check the prior dominates by asserting θ < 2.0.
        assert!(est.mean > 0.0 && est.mean < 2.0, "θ̂ = {:.3}", est.mean);
    }
}
