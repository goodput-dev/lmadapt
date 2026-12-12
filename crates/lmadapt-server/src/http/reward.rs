//! Reward endpoint handler (OpenRLHF-compatible).
//!
//! Wraps the judge layer behind the `/reward` HTTP endpoint that
//! OpenRLHF and our TRL adapter post to. When the client includes
//! `item_ids`, the handler also closes the train→judge→competence
//! loop: each (item_id, prompt, completion, judge_decision) tuple is
//! persisted as an [`Attempt`] and, if `update_competence` is set,
//! per-skill θ estimates are recomputed via
//! [`CompetenceState::fit_theta_for_skill`].
//!
//! Backward compatibility: all new fields are optional; clients posting
//! the bare OpenRLHF schema (queries + prompts + optional labels +
//! optional backend) behave exactly as before — no attempts are
//! persisted and no competence is updated.

use std::collections::HashSet;

use axum::{extract::State, http::StatusCode, Json};
use lmadapt_types::{Attempt, CompetenceState, Item, JudgeDecision};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::state::AppState;

/// Request to compute rewards (OpenRLHF-compatible format with optional
/// lmadapt extensions for closing the training loop).
#[derive(Debug, Deserialize)]
pub struct RewardRequest {
    /// Full query strings (prompt + completion).
    pub queries: Vec<String>,

    /// Original prompts.
    pub prompts: Vec<String>,

    /// Optional labels (for logging/tracking).
    #[serde(default)]
    #[allow(dead_code)]
    pub labels: Option<Vec<String>>,

    /// Optional backend to use.
    #[serde(default)]
    pub backend: Option<String>,

    // --------- lmadapt extensions ---------------------------------------
    /// Optional list of item IDs aligned with `queries` / `prompts`.
    /// When provided, the handler persists an [`Attempt`] record per
    /// query and the train→judge→competence loop closes. When missing,
    /// the handler still computes rewards but does not write attempts.
    #[serde(default)]
    pub item_ids: Option<Vec<String>>,

    /// Model identifier for persisted Attempt records. Defaults to
    /// `"unspecified"`. Required for any downstream
    /// `fit_theta_for_skill` call to identify the correct
    /// `CompetenceState`.
    #[serde(default)]
    pub model_id: Option<String>,

    /// Checkpoint identifier (e.g. "step-1000"). Defaults to
    /// `"unspecified"`. Same identification role as `model_id`.
    #[serde(default)]
    pub checkpoint_id: Option<String>,

    /// Cycle identifier for the attempts in this batch. Defaults to
    /// `"train-<UUID>"`. Probe-isolation auditing
    /// (`LmadaptDb::audit_probe_leak`) expects evaluation cycles to
    /// start with `eval-`.
    #[serde(default)]
    pub cycle_id: Option<String>,

    /// When true (and `item_ids` is provided), the handler updates the
    /// `CompetenceState` for each skill touched by the attempts in
    /// this batch via [`CompetenceState::fit_theta_for_skill`].
    /// Defaults to false to keep the reward endpoint cheap; enable
    /// from the training-loop adapter once per epoch / evaluation
    /// boundary.
    #[serde(default)]
    pub update_competence: bool,
}

/// Response from reward computation (OpenRLHF-compatible format with
/// optional lmadapt extensions).
#[derive(Debug, Serialize)]
pub struct RewardResponse {
    /// Rewards for each query.
    pub rewards: Vec<f32>,

    /// KL rewards (placeholder, not used in lmadapt).
    pub kl_rewards: Vec<f32>,

    /// Filter scores (based on confidence).
    pub filter_score: Vec<f32>,

    /// Number of Attempt records persisted in this call (0 when
    /// `item_ids` was not provided).
    #[serde(default)]
    pub attempts_persisted: usize,

    /// Skills whose `CompetenceState` was updated via
    /// `fit_theta_for_skill` in this call (empty when
    /// `update_competence` was false).
    #[serde(default)]
    pub competence_updated_skills: Vec<String>,
}

/// Compute rewards for a batch of completions.
pub async fn compute_rewards(
    State(state): State<AppState>,
    Json(request): Json<RewardRequest>,
) -> Result<Json<RewardResponse>, (StatusCode, String)> {
    if request.queries.len() != request.prompts.len() {
        return Err((
            StatusCode::BAD_REQUEST,
            "queries and prompts must have the same length".to_string(),
        ));
    }
    if let Some(ids) = &request.item_ids {
        if ids.len() != request.queries.len() {
            return Err((
                StatusCode::BAD_REQUEST,
                "item_ids, when provided, must have the same length as queries".to_string(),
            ));
        }
    }

    let judge = state
        .judge
        .get(request.backend.as_deref())
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "Backend not found".to_string()))?;

    // Extract completions and score
    let pairs: Vec<(String, String)> = request
        .queries
        .iter()
        .zip(request.prompts.iter())
        .map(|(query, prompt)| {
            let completion = if query.starts_with(prompt) {
                query[prompt.len()..].to_string()
            } else {
                query.clone()
            };
            (prompt.clone(), completion)
        })
        .collect();

    // Batch scoring
    let decisions = judge
        .score_batch(&pairs)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let mut rewards = Vec::with_capacity(decisions.len());
    let mut filter_scores = Vec::with_capacity(decisions.len());
    for decision in &decisions {
        rewards.push(decision.score);
        filter_scores.push(decision.confidence);
    }

    // Optional: close the training loop. When `item_ids` is provided,
    // persist one Attempt per query and (if requested) recompute θ for
    // each affected skill.
    let mut attempts_persisted = 0usize;
    let mut competence_updated_skills: Vec<String> = Vec::new();

    if let Some(item_ids) = request.item_ids.as_ref() {
        let model_id = request
            .model_id
            .clone()
            .unwrap_or_else(|| "unspecified".to_string());
        let checkpoint_id = request
            .checkpoint_id
            .clone()
            .unwrap_or_else(|| "unspecified".to_string());
        let cycle_id = request
            .cycle_id
            .clone()
            .unwrap_or_else(|| format!("train-{}", Uuid::new_v4()));

        attempts_persisted = persist_attempts(
            &state,
            item_ids,
            &pairs,
            &decisions,
            &model_id,
            &checkpoint_id,
            &cycle_id,
        )
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

        if request.update_competence {
            competence_updated_skills =
                update_competence(&state, item_ids, &model_id, &checkpoint_id)
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
        }
    }

    Ok(Json(RewardResponse {
        rewards,
        kl_rewards: vec![0.0; request.queries.len()],
        filter_score: filter_scores,
        attempts_persisted,
        competence_updated_skills,
    }))
}

/// Persist one Attempt per (item_id, prompt, completion, decision)
/// tuple. Returns the count successfully persisted; individual failures
/// are logged via `tracing::warn!` rather than aborting the whole
/// reward call, since the rewards have already been computed and are
/// what the training loop is waiting for.
fn persist_attempts(
    state: &AppState,
    item_ids: &[String],
    pairs: &[(String, String)],
    decisions: &[lmadapt_types::JudgeDecision],
    model_id: &str,
    checkpoint_id: &str,
    cycle_id: &str,
) -> Result<usize, String> {
    let mut persisted = 0;
    for (idx, ((_prompt, completion), decision)) in pairs.iter().zip(decisions.iter()).enumerate() {
        let attempt_id = format!("{}-{}", cycle_id, Uuid::new_v4());
        let mut attempt = Attempt::new(
            attempt_id,
            item_ids[idx].clone(),
            model_id.to_string(),
            checkpoint_id.to_string(),
            completion.clone(),
            JudgeDecision {
                decision: decision.decision,
                score: decision.score,
                confidence: decision.confidence,
                rationale: decision.rationale.clone(),
                signals: decision.signals.clone(),
            },
        );
        attempt.cycle_id = Some(cycle_id.to_string());

        match state.db.insert_attempt(&attempt) {
            Ok(()) => persisted += 1,
            Err(e) => {
                tracing::warn!(
                    target: "lmadapt::server::reward",
                    error = %e,
                    item_id = %item_ids[idx],
                    "failed to persist Attempt"
                );
            }
        }
    }
    Ok(persisted)
}

/// Re-fit θ for every skill touched by the attempts in this batch.
/// Returns the list of skill names whose `SkillEstimate` was updated.
fn update_competence(
    state: &AppState,
    item_ids: &[String],
    model_id: &str,
    checkpoint_id: &str,
) -> Result<Vec<String>, String> {
    // Resolve referenced items so we know their skills (and so we can
    // pass the full set to fit_theta_for_skill below).
    let mut items: Vec<Item> = Vec::new();
    let mut skills: HashSet<String> = HashSet::new();
    for id in item_ids {
        match state.db.get_item(id).map_err(|e| e.to_string())? {
            Some(bytes) => {
                let item: Item = match rkyv::access::<
                    lmadapt_types::ArchivedItem,
                    rkyv::rancor::Error,
                >(&bytes)
                {
                    Ok(archived) => rkyv::deserialize::<Item, rkyv::rancor::Error>(archived)
                        .map_err(|e| e.to_string())?,
                    Err(e) => return Err(e.to_string()),
                };
                for s in &item.skills {
                    skills.insert(s.clone());
                }
                items.push(item);
            }
            None => {
                tracing::warn!(
                    target: "lmadapt::server::reward",
                    item_id = %id,
                    "item referenced by reward request not found in db"
                );
            }
        }
    }

    if items.is_empty() {
        return Ok(Vec::new());
    }

    // Pull every attempt for this (model_id, checkpoint_id) so the
    // re-fit sees the full history, not just this batch — this is what
    // makes the loop "closed".
    let attempt_ids = state
        .db
        .attempts_by_model(model_id, checkpoint_id)
        .map_err(|e| e.to_string())?;
    let mut attempts: Vec<Attempt> = Vec::with_capacity(attempt_ids.len());
    for aid in attempt_ids {
        if let Some(a) = state
            .db
            .get_attempt_owned(&aid)
            .map_err(|e| e.to_string())?
        {
            attempts.push(a);
        }
    }

    // Load (or initialise) the CompetenceState, re-fit each touched
    // skill, and persist back. `get_or_create_competence` writes a fresh
    // empty state on first sight; the subsequent insert below
    // overwrites it with the post-fit estimate.
    let _ = state
        .db
        .get_or_create_competence(model_id, checkpoint_id)
        .map_err(|e| e.to_string())?;
    let mut competence = state
        .db
        .get_competence_owned(model_id, checkpoint_id)
        .map_err(|e| e.to_string())?
        .unwrap_or_else(|| CompetenceState::new(model_id.to_string(), checkpoint_id.to_string()));

    let mut updated: Vec<String> = Vec::new();
    for skill in &skills {
        let status = competence.fit_theta_for_skill(skill, &attempts, &items, 0.0, 1.0);
        // Record skills we actually updated (i.e. fit_theta returned
        // Converged or MaxIterReached; NoResponses leaves the estimate
        // untouched).
        if !matches!(status, lmadapt_types::FitStatus::NoResponses) {
            updated.push(skill.clone());
        }
    }

    state
        .db
        .insert_competence(&competence)
        .map_err(|e| e.to_string())?;

    updated.sort();
    Ok(updated)
}
