//! Calibration API handlers.

use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use lmadapt_judge::Calibrator;
use lmadapt_types::{logit_clamped, ItemUpdate, LOGIT_CLAMP_EPS};

use crate::state::AppState;

/// Request to calibrate items.
#[derive(Debug, Deserialize)]
pub struct CalibrateRequest {
    /// Specific item IDs to calibrate (if not provided, calibrates based on filters)
    #[serde(default)]
    pub item_ids: Vec<String>,

    /// Filter by skill
    pub skill: Option<String>,

    /// Maximum number of items to calibrate
    pub limit: Option<usize>,

    /// Only calibrate items without existing difficulty estimates
    #[serde(default)]
    pub uncalibrated_only: bool,

    /// Backend to use (defaults to configured default)
    pub backend: Option<String>,

    /// Skill taxonomy for classification
    pub taxonomy: Option<Vec<String>>,

    /// Also classify skills
    #[serde(default)]
    pub classify_skills: bool,
}

/// Response from calibration request.
#[derive(Debug, Serialize)]
pub struct CalibrateResponse {
    /// Number of items calibrated
    pub calibrated: usize,

    /// Number of items that failed calibration
    pub failed: usize,

    /// Average difficulty of calibrated items
    pub avg_difficulty: f32,

    /// Results per item
    pub results: Vec<CalibrationItemResult>,
}

/// Calibration result for a single item.
#[derive(Debug, Serialize)]
pub struct CalibrationItemResult {
    pub item_id: String,
    pub success: bool,
    /// LLM zero-shot rating on the probability scale `[0, 1]` —
    /// "perceived hardness". The value stored on `Item.difficulty` is
    /// this same number transformed via [`lmadapt_types::logit_clamped`]
    /// onto the IRT logit scale; the API surfaces the original rating
    /// so callers can audit the LLM's belief independently of the
    /// downstream IRT use.
    pub difficulty: Option<f32>,
    pub confidence: Option<f32>,
    pub skills: Option<Vec<String>>,
    pub error: Option<String>,
}

/// Response for calibration status.
#[derive(Debug, Serialize)]
pub struct CalibrationStatusResponse {
    /// Total number of items
    pub total_items: usize,

    /// Number of calibrated items
    pub calibrated: usize,

    /// Number of uncalibrated items
    pub uncalibrated: usize,

    /// Percentage calibrated
    pub percent_calibrated: f32,

    /// Average difficulty of calibrated items
    pub avg_difficulty: f32,

    /// Distribution of difficulty values
    pub difficulty_distribution: HashMap<String, usize>,
}

/// Query parameters for status endpoint.
#[derive(Debug, Deserialize)]
pub struct StatusQuery {
    /// Filter by skill
    pub skill: Option<String>,
}

/// Calibrate items endpoint.
///
/// POST /calibrate
pub async fn calibrate_items(
    State(state): State<AppState>,
    Json(request): Json<CalibrateRequest>,
) -> impl IntoResponse {
    // Get the judge backend
    let backend = state.judge.get(request.backend.as_deref());

    let backend = match backend {
        Some(b) => b,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": format!("Backend not found: {:?}", request.backend)
                })),
            )
                .into_response();
        }
    };

    let calibrator = Calibrator::new(backend);

    // Collect items to calibrate
    let items = match collect_items(&state, &request) {
        Ok(items) => items,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };

    if items.is_empty() {
        return Json(CalibrateResponse {
            calibrated: 0,
            failed: 0,
            avg_difficulty: 0.0,
            results: vec![],
        })
        .into_response();
    }

    // Run calibration
    let mut results = Vec::with_capacity(items.len());
    let mut calibrated = 0;
    let mut failed = 0;
    let mut total_difficulty = 0.0f32;

    for item in items {
        let mut result = CalibrationItemResult {
            item_id: item.item_id.clone(),
            success: false,
            difficulty: None,
            confidence: None,
            skills: None,
            error: None,
        };

        // Estimate difficulty. Calibrator emits a probability-scale
        // rating in [0, 1] ("perceived hardness"); Item.difficulty is the
        // IRT `b` parameter on the logit scale, so we transform via a
        // clamped logit. This is a *cold-start prior* on b that should be
        // replaced by response-based MMLE once attempts accumulate
        // (ENEM, arXiv:2602.06631, shows LLM zero-shot rating is
        // unreliable as an absolute estimator).
        match calibrator.estimate_difficulty(&item).await {
            Ok(estimate) => {
                let b = logit_clamped(estimate.difficulty, LOGIT_CLAMP_EPS);
                let mut update = ItemUpdate {
                    difficulty: Some(b),
                    ..ItemUpdate::default()
                };

                // Optionally classify skills
                if request.classify_skills {
                    if let Some(taxonomy) = &request.taxonomy {
                        match calibrator.classify_skills(&item, taxonomy).await {
                            Ok(classification) => {
                                if !classification.skills.is_empty() {
                                    update.skills = Some(classification.skills.clone());
                                    result.skills = Some(classification.skills);
                                }
                            }
                            Err(e) => {
                                result.error = Some(format!("Skill classification failed: {}", e));
                            }
                        }
                    }
                }

                // Apply update
                match state
                    .db
                    .update_item(&item.item_id, &update, Some("calibrator"))
                {
                    Ok(_) => {
                        result.success = true;
                        result.difficulty = Some(estimate.difficulty);
                        result.confidence = Some(estimate.confidence);
                        calibrated += 1;
                        total_difficulty += estimate.difficulty;
                    }
                    Err(e) => {
                        result.error = Some(format!("Failed to save: {}", e));
                        failed += 1;
                    }
                }
            }
            Err(e) => {
                result.error = Some(format!("Calibration failed: {}", e));
                failed += 1;
            }
        }

        results.push(result);
    }

    let avg_difficulty = if calibrated > 0 {
        total_difficulty / calibrated as f32
    } else {
        0.0
    };

    Json(CalibrateResponse {
        calibrated,
        failed,
        avg_difficulty,
        results,
    })
    .into_response()
}

/// Get calibration status endpoint.
///
/// GET /calibrate/status
pub async fn calibration_status(
    State(state): State<AppState>,
    Query(query): Query<StatusQuery>,
) -> impl IntoResponse {
    let item_ids = match &query.skill {
        Some(skill) => match state.db.items_by_skill(skill) {
            Ok(ids) => ids,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        },
        None => match state.db.all_item_ids() {
            Ok(ids) => ids,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        },
    };

    let mut calibrated = 0;
    let mut uncalibrated = 0;
    let mut total_difficulty = 0.0f32;
    let mut difficulty_distribution: HashMap<String, usize> = HashMap::new();

    // Initialize buckets
    for bucket in &["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"] {
        difficulty_distribution.insert(bucket.to_string(), 0);
    }

    for item_id in &item_ids {
        if let Ok(Some(item)) = state.db.get_item_owned(item_id) {
            if item.difficulty.abs() > 0.001
                || item
                    .created_by
                    .as_ref()
                    .map(|s| s.contains("calibrat"))
                    .unwrap_or(false)
            {
                calibrated += 1;
                total_difficulty += item.difficulty;

                // Add to distribution bucket
                let bucket = match item.difficulty {
                    d if d < 0.2 => "0.0-0.2",
                    d if d < 0.4 => "0.2-0.4",
                    d if d < 0.6 => "0.4-0.6",
                    d if d < 0.8 => "0.6-0.8",
                    _ => "0.8-1.0",
                };
                *difficulty_distribution.get_mut(bucket).unwrap() += 1;
            } else {
                uncalibrated += 1;
            }
        }
    }

    let total = calibrated + uncalibrated;
    let percent_calibrated = if total > 0 {
        100.0 * calibrated as f32 / total as f32
    } else {
        0.0
    };

    let avg_difficulty = if calibrated > 0 {
        total_difficulty / calibrated as f32
    } else {
        0.0
    };

    Json(CalibrationStatusResponse {
        total_items: total,
        calibrated,
        uncalibrated,
        percent_calibrated,
        avg_difficulty,
        difficulty_distribution,
    })
    .into_response()
}

fn collect_items(
    state: &AppState,
    request: &CalibrateRequest,
) -> Result<Vec<lmadapt_types::Item>, Box<dyn std::error::Error + Send + Sync>> {
    let mut items = Vec::new();

    if !request.item_ids.is_empty() {
        // Specific items
        for item_id in &request.item_ids {
            if let Some(item) = state.db.get_item_owned(item_id)? {
                items.push(item);
            }
        }
    } else if let Some(skill) = &request.skill {
        // Filter by skill
        let item_ids = state.db.items_by_skill(skill)?;
        for item_id in item_ids {
            if let Some(item) = state.db.get_item_owned(&item_id)? {
                items.push(item);
            }
        }
    } else {
        // All items
        let item_ids = state.db.all_item_ids()?;
        for item_id in item_ids {
            if let Some(item) = state.db.get_item_owned(&item_id)? {
                items.push(item);
            }
        }
    }

    // Filter uncalibrated only
    if request.uncalibrated_only {
        items.retain(|item| {
            item.difficulty.abs() < 0.001
                && !item
                    .created_by
                    .as_ref()
                    .map(|s| s.contains("calibrat"))
                    .unwrap_or(false)
        });
    }

    // Apply limit
    if let Some(limit) = request.limit {
        items.truncate(limit);
    }

    Ok(items)
}
