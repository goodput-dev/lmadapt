//! HTTP API handlers.

pub mod calibrate;
pub mod items;
pub mod reward;
pub mod select;

use axum::{
    routing::{get, patch, post},
    Router,
};

use crate::state::AppState;

/// Create the HTTP router.
pub fn create_router(state: AppState) -> Router {
    Router::new()
        // Health check
        .route("/health", get(health_check))
        // Items API
        .route("/items", post(items::create_item))
        .route("/items/:item_id", get(items::get_item))
        .route("/items/:item_id", patch(items::update_item))
        .route("/items/:item_id", axum::routing::delete(items::delete_item))
        .route("/items/by-skill/:skill", get(items::items_by_skill))
        // Selection API
        .route("/select", post(select::select_items))
        // Reward API (OpenRLHF-compatible)
        .route("/reward", post(reward::compute_rewards))
        .route("/get_reward", post(reward::compute_rewards)) // Alias for compatibility
        // Calibration API
        .route("/calibrate", post(calibrate::calibrate_items))
        .route("/calibrate/status", get(calibrate::calibration_status))
        // Stats
        .route("/stats", get(stats))
        .with_state(state)
}

async fn health_check() -> &'static str {
    "ok"
}

async fn stats(
    axum::extract::State(state): axum::extract::State<AppState>,
) -> axum::Json<serde_json::Value> {
    let db_stats = state.db.stats();
    axum::Json(serde_json::json!({
        "items_count": db_stats.items_count,
        "attempts_count": db_stats.attempts_count,
        "competence_count": db_stats.competence_count,
        "size_on_disk_bytes": db_stats.size_on_disk,
    }))
}
