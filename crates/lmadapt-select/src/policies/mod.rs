//! Selection-policy implementations behind a common [`Policy`] trait.
//!
//! Paper 1's head-to-head sample-efficiency story (ROADMAP.md) compares
//! lmadapt's frontier-mixture selector against:
//!
//! - random uniform sampling ([`RandomPolicy`]),
//! - fixed easy-to-hard curriculum ([`FixedCurriculumPolicy`]),
//! - AdaRFT scalar-reward feedback ([`AdaRftPolicy`], arXiv:2504.05520),
//! - VCRL group-variance filter ([`VcrlPolicy`], arXiv:2509.19803),
//! - PCL learned value-model proxy ([`PclPolicy`], arXiv:2510.01135).
//!
//! All implement [`Policy::select`] with the same signature, so the
//! experiment harness can swap one for another via a single config
//! string. The [`build_policy`] factory resolves names to boxed
//! implementations.
//!
//! Stateful baselines (AdaRFT, VCRL, PCL) absorb reward feedback from
//! the training loop via [`Policy::observe_attempts`]; the default
//! is a no-op so policies that are stateless (Random, Fixed) get the
//! behaviour for free.

use std::sync::Arc;

use lmadapt_store::LmadaptDb;
use lmadapt_types::{Attempt, CompetenceState};

use crate::policy::{SelectionPolicy, SelectionResult};
use crate::trace::TraceSink;
use crate::Result;

pub mod adarft;
pub mod fixed_curriculum;
pub mod pcl;
pub mod random;
pub mod vcrl;

pub use adarft::AdaRftPolicy;
pub use fixed_curriculum::FixedCurriculumPolicy;
pub use pcl::PclPolicy;
pub use random::RandomPolicy;
pub use vcrl::VcrlPolicy;

/// Anything that can produce a batch of items for a training step.
///
/// Implementations must be `Send + Sync + Debug` so a single
/// `Box<dyn Policy>` can be shared across threads in the experiment
/// harness. `select` takes `&self` so the same policy object can serve
/// multiple selection calls in a long-running training loop without
/// internal mutation.
///
/// The four documented assumptions every implementation must honour:
///
/// 1. Probe / Heldout items (per [`lmadapt_types::ItemSplit`]) MUST
///    never appear in the returned `SelectionResult.item_ids`. This is
///    enforced *inside* the policy, not by the caller.
/// 2. The active `Constraints` (exposure caps, family caps) must be
///    honoured.
/// 3. When `with_seed(seed)` has been set, two consecutive calls with
///    the same `(db_state, competence, batch_size)` must produce
///    identical `item_ids`. The reproducibility integration tests in
///    `tests/integration_reproducibility.rs` assert this for the
///    default policy and will be expanded to every baseline.
/// 4. If no eligible item exists, return
///    [`SelectError::NoEligibleItems`](crate::SelectError) rather
///    than silently truncating to zero items.
pub trait Policy: Send + Sync + std::fmt::Debug {
    /// A stable, human-readable name for logs and experiment configs.
    fn name(&self) -> &'static str;

    /// Select a batch of items. See trait-level documentation for the
    /// contract every implementation must honour.
    fn select(
        &self,
        db: &LmadaptDb,
        competence: &CompetenceState,
        batch_size: usize,
    ) -> Result<SelectionResult>;

    /// Attach a per-decision trace sink. Default: no-op (silently
    /// drops the sink). Implementations that emit traces should
    /// override.
    fn set_trace_sink(&mut self, _sink: Arc<dyn TraceSink>) {}

    /// Absorb a batch of attempt observations from the training loop.
    /// Stateful baselines (AdaRFT, VCRL, PCL) update internal
    /// selection state here — typically via interior mutability so
    /// they keep the `&self` contract on `select`. Default: no-op,
    /// for stateless policies (Random, Fixed, frontier-mixture).
    ///
    /// Called once per training step from the training-loop adapter
    /// (`python/lmadapt/adapters/trl_callback.py`) — but the policy
    /// itself does not depend on TRL, so it can be exercised standalone
    /// from the integration tests.
    fn observe_attempts(&self, _attempts: &[Attempt]) {}
}

impl Policy for SelectionPolicy {
    fn name(&self) -> &'static str {
        "frontier-mixture"
    }

    fn select(
        &self,
        db: &LmadaptDb,
        competence: &CompetenceState,
        batch_size: usize,
    ) -> Result<SelectionResult> {
        SelectionPolicy::select(self, db, competence, batch_size)
    }

    fn set_trace_sink(&mut self, sink: Arc<dyn TraceSink>) {
        self.trace_sink = Some(sink);
    }
}

/// Resolve a policy-name string to a fresh boxed implementation.
///
/// Names recognised: `"frontier-mixture"` (default), `"frontier"`
/// (alias), `"random"`, `"fixed-curriculum"`, `"adarft"`, `"vcrl"`,
/// `"pcl"`. Unknown names return an error so experiment-config typos
/// are caught early.
pub fn build_policy(name: &str) -> Result<Box<dyn Policy>> {
    match name {
        "frontier-mixture" | "frontier" => Ok(Box::new(SelectionPolicy::default_policy())),
        "random" => Ok(Box::new(RandomPolicy::new())),
        "fixed-curriculum" | "fixed" => Ok(Box::new(FixedCurriculumPolicy::new())),
        "adarft" => Ok(Box::new(AdaRftPolicy::new())),
        "vcrl" => Ok(Box::new(VcrlPolicy::new())),
        "pcl" => Ok(Box::new(PclPolicy::new())),
        other => Err(crate::SelectError::Configuration(format!(
            "unknown policy {other:?}; expected one of: \
             frontier-mixture, random, fixed-curriculum, adarft, vcrl, pcl",
        ))),
    }
}
