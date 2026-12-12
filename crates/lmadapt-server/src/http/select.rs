//! Selection endpoint handler.

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};

use crate::state::AppState;

/// Request to select items.
#[derive(Debug, Deserialize)]
pub struct SelectRequest {
    /// Model ID for competence lookup.
    pub model_id: String,

    /// Checkpoint ID for competence lookup.
    pub checkpoint_id: String,

    /// Number of items to select.
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    /// Optional policy overrides.
    #[serde(default)]
    pub policy: Option<PolicyOverride>,
}

fn default_batch_size() -> usize {
    100
}

#[derive(Debug, Deserialize)]
pub struct PolicyOverride {
    pub frontier_low: Option<f32>,
    pub frontier_high: Option<f32>,
    pub mixture_frontier: Option<f32>,
    pub mixture_easy: Option<f32>,
    pub mixture_explore: Option<f32>,
    pub seed: Option<u64>,
}

/// Response from selection.
#[derive(Debug, Serialize)]
pub struct SelectResponse {
    /// Selected item IDs.
    pub item_ids: Vec<String>,

    /// Item prompts.
    pub prompts: Vec<String>,

    /// Item skills.
    pub skills: Vec<Vec<String>>,

    /// Number of items from each category.
    pub frontier_count: usize,
    pub easy_count: usize,
    pub explore_count: usize,

    /// Skill distribution.
    pub skill_distribution: std::collections::HashMap<String, usize>,
}

/// Select items for a model.
pub async fn select_items(
    State(state): State<AppState>,
    Json(request): Json<SelectRequest>,
) -> Result<Json<SelectResponse>, (StatusCode, String)> {
    // Get or create competence state
    let competence = state
        .db
        .get_or_create_competence(&request.model_id, &request.checkpoint_id)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Apply policy overrides if provided
    let mut policy = (*state.policy).clone();

    if let Some(overrides) = &request.policy {
        if let (Some(low), Some(high)) = (overrides.frontier_low, overrides.frontier_high) {
            policy.config.frontier_band = (low, high);
        }
        if let (Some(f), Some(e), Some(x)) = (
            overrides.mixture_frontier,
            overrides.mixture_easy,
            overrides.mixture_explore,
        ) {
            policy.config.mixture = lmadapt_types::Mixture::new(f, e, x);
        }
        if let Some(seed) = overrides.seed {
            policy = policy.with_seed(seed);
        }
    }

    // Perform selection
    let result = policy
        .select(&state.db, &competence, request.batch_size)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Fetch item details
    let mut prompts = Vec::with_capacity(result.item_ids.len());
    let mut skills = Vec::with_capacity(result.item_ids.len());

    for item_id in &result.item_ids {
        if let Ok(Some(item)) = state.db.get_item_owned(item_id) {
            prompts.push(item.prompt);
            skills.push(item.skills);
        } else {
            prompts.push(String::new());
            skills.push(vec![]);
        }
    }

    Ok(Json(SelectResponse {
        item_ids: result.item_ids,
        prompts,
        skills,
        frontier_count: result.frontier_count,
        easy_count: result.easy_count,
        explore_count: result.explore_count,
        skill_distribution: result.skill_distribution,
    }))
}
