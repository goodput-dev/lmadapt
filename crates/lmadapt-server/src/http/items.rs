//! Item CRUD handlers.

use axum::{
    extract::{Path, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};

use lmadapt_types::{EvalType, Item, ItemFormat, ItemUpdate};

use crate::state::AppState;

/// Request to create an item.
#[derive(Debug, Deserialize)]
pub struct CreateItemRequest {
    pub item_id: String,
    pub prompt: String,
    pub skills: Vec<String>,
    #[serde(default)]
    pub family_id: Option<String>,
    #[serde(default = "default_difficulty")]
    pub difficulty: f32,
    #[serde(default = "default_discrimination")]
    pub discrimination: f32,
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default = "default_eval_type")]
    pub eval_type: String,
    #[serde(default = "default_exposure_cap")]
    pub exposure_cap: u32,
    #[serde(default = "default_active")]
    pub active: bool,
}

fn default_difficulty() -> f32 {
    0.0
}

fn default_discrimination() -> f32 {
    1.0
}

fn default_format() -> String {
    "free_form".to_string()
}

fn default_eval_type() -> String {
    "llm_rubric".to_string()
}

fn default_exposure_cap() -> u32 {
    1000
}

fn default_active() -> bool {
    true
}

/// Response for item operations.
#[derive(Debug, Serialize)]
pub struct ItemResponse {
    pub item_id: String,
    pub prompt: String,
    pub skills: Vec<String>,
    pub family_id: Option<String>,
    pub difficulty: f32,
    pub discrimination: f32,
    pub format: String,
    pub eval_type: String,
    pub exposure_cap: u32,
    pub active: bool,
    pub version: String,
    // Authorship fields
    pub source: Option<String>,
    pub created_by: Option<String>,
    pub updated_by: Option<String>,
    pub created_at: i64,
    pub updated_at: Option<i64>,
    pub license: Option<String>,
    pub metadata: Vec<(String, String)>,
}

impl From<Item> for ItemResponse {
    fn from(item: Item) -> Self {
        Self {
            item_id: item.item_id,
            prompt: item.prompt,
            skills: item.skills,
            family_id: item.family_id,
            difficulty: item.difficulty,
            discrimination: item.discrimination,
            format: format!("{:?}", item.format).to_lowercase(),
            eval_type: format!("{:?}", item.eval_type).to_lowercase(),
            exposure_cap: item.exposure_cap,
            active: item.active,
            version: item.version,
            source: item.source,
            created_by: item.created_by,
            updated_by: item.updated_by,
            created_at: item.created_at,
            updated_at: item.updated_at,
            license: item.license,
            metadata: item.metadata,
        }
    }
}

/// Request to update an item (partial update).
#[derive(Debug, Deserialize)]
pub struct UpdateItemRequest {
    pub prompt: Option<String>,
    pub skills: Option<Vec<String>>,
    pub family_id: Option<String>,
    pub difficulty: Option<f32>,
    pub discrimination: Option<f32>,
    pub active: Option<bool>,
    pub source: Option<String>,
    pub license: Option<String>,
    pub metadata: Option<Vec<(String, String)>>,
    pub exposure_cap: Option<u32>,
    pub format: Option<String>,
    pub eval_type: Option<String>,
    /// Who is making this update (optional, for audit trail)
    pub updated_by: Option<String>,
}

/// Create a new item.
pub async fn create_item(
    State(state): State<AppState>,
    Json(request): Json<CreateItemRequest>,
) -> Result<(StatusCode, Json<ItemResponse>), (StatusCode, String)> {
    let format = match request.format.as_str() {
        "short_answer" => ItemFormat::ShortAnswer,
        "multiple_choice" => ItemFormat::MultipleChoice,
        "code" => ItemFormat::Code,
        _ => ItemFormat::FreeForm,
    };

    let eval_type = match request.eval_type.as_str() {
        "unit_test" => EvalType::UnitTest,
        "exact_match" => EvalType::ExactMatch,
        "ensemble" => EvalType::Ensemble,
        _ => EvalType::LlmRubric,
    };

    let mut item = Item::new(request.item_id, request.prompt, request.skills);
    item.family_id = request.family_id;
    item.difficulty = request.difficulty;
    item.discrimination = request.discrimination;
    item.format = format;
    item.eval_type = eval_type;
    item.exposure_cap = request.exposure_cap;
    item.active = request.active;

    state
        .db
        .insert_item(&item)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok((StatusCode::CREATED, Json(ItemResponse::from(item))))
}

/// Get an item by ID.
pub async fn get_item(
    State(state): State<AppState>,
    Path(item_id): Path<String>,
) -> Result<Json<ItemResponse>, StatusCode> {
    state
        .db
        .get_item_owned(&item_id)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .map(|item| Json(ItemResponse::from(item)))
        .ok_or(StatusCode::NOT_FOUND)
}

/// Delete an item by ID.
pub async fn delete_item(
    State(state): State<AppState>,
    Path(item_id): Path<String>,
) -> Result<StatusCode, (StatusCode, String)> {
    let deleted = state
        .db
        .delete_item(&item_id)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if deleted {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err((StatusCode::NOT_FOUND, "Item not found".to_string()))
    }
}

/// Get items by skill.
pub async fn items_by_skill(
    State(state): State<AppState>,
    Path(skill): Path<String>,
) -> Result<Json<Vec<String>>, (StatusCode, String)> {
    let item_ids = state
        .db
        .items_by_skill(&skill)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(item_ids))
}

/// Update an item (partial update).
pub async fn update_item(
    State(state): State<AppState>,
    Path(item_id): Path<String>,
    Json(request): Json<UpdateItemRequest>,
) -> Result<Json<ItemResponse>, (StatusCode, String)> {
    // Convert format and eval_type strings to enums if provided
    let format = request.format.as_ref().map(|f| match f.as_str() {
        "short_answer" => ItemFormat::ShortAnswer,
        "multiple_choice" => ItemFormat::MultipleChoice,
        "code" => ItemFormat::Code,
        _ => ItemFormat::FreeForm,
    });

    let eval_type = request.eval_type.as_ref().map(|e| match e.as_str() {
        "unit_test" => EvalType::UnitTest,
        "exact_match" => EvalType::ExactMatch,
        "ensemble" => EvalType::Ensemble,
        _ => EvalType::LlmRubric,
    });

    // Build ItemUpdate from request
    let mut update = ItemUpdate::new();
    update.prompt = request.prompt;
    update.skills = request.skills;
    update.family_id = request.family_id;
    update.difficulty = request.difficulty;
    update.discrimination = request.discrimination;
    update.active = request.active;
    update.source = request.source;
    update.license = request.license;
    update.metadata = request.metadata;
    update.exposure_cap = request.exposure_cap;
    update.format = format;
    update.eval_type = eval_type;

    let updated_by = request.updated_by.as_deref();

    let updated = state
        .db
        .update_item(&item_id, &update, updated_by)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
        .ok_or((StatusCode::NOT_FOUND, "Item not found".to_string()))?;

    Ok(Json(ItemResponse::from(updated)))
}
