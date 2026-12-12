//! End-to-end test of the reward endpoint's training-loop closure
//! (P0 #4 in ROADMAP.md).
//!
//! Drives the `compute_rewards` handler directly (no real HTTP) so the
//! test exercises the full code path including persistence and
//! competence update, but stays hermetic — no network, no real judge.
//!
//! Three properties under test:
//!
//! 1. When `item_ids` is omitted, the handler behaves exactly as the
//!    legacy OpenRLHF protocol: returns rewards + filter_scores and
//!    persists nothing.
//! 2. When `item_ids` is provided, one Attempt per query is persisted
//!    with the supplied cycle_id; the response reports the count.
//! 3. When `update_competence` is also true, the affected skill's
//!    `CompetenceState` is created/updated and the response lists
//!    the touched skills. The persisted state must be retrievable by
//!    `get_competence_owned`.

use std::sync::Arc;

use axum::{extract::State, Json};
use lmadapt_judge::JudgeRegistry;
use lmadapt_select::SelectionPolicy;
use lmadapt_server::http::reward::{compute_rewards, RewardRequest};
use lmadapt_server::state::AppState;
use lmadapt_store::LmadaptDb;
use lmadapt_types::Item;

fn build_state_with_bank() -> (AppState, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(LmadaptDb::open(tmp.path().join("db")).expect("open db"));

    // Seed two math items with known IRT parameters so fit_theta has
    // something to chew on.
    for (i, b) in [-0.5_f32, 0.5].iter().enumerate() {
        let mut item = Item::new(
            format!("item-{i:02}"),
            format!("2 + {i} = ?"),
            vec!["math".to_string()],
        );
        item.difficulty = *b;
        item.discrimination = 1.0;
        db.insert_item(&item).expect("insert_item");
    }

    let state = AppState {
        db,
        policy: Arc::new(SelectionPolicy::default_policy()),
        judge: Arc::new(JudgeRegistry::mock()),
    };
    // Return the TempDir so it stays alive for the duration of the test.
    (state, tmp)
}

#[tokio::test]
async fn legacy_protocol_persists_no_attempts() {
    let (state, _tmp) = build_state_with_bank();

    let request = RewardRequest {
        queries: vec!["2 + 0 = ? 0".to_string(), "2 + 1 = ? 3".to_string()],
        prompts: vec!["2 + 0 = ?".to_string(), "2 + 1 = ?".to_string()],
        labels: None,
        backend: Some("mock".to_string()),
        item_ids: None,
        model_id: None,
        checkpoint_id: None,
        cycle_id: None,
        update_competence: false,
    };

    let Json(response) = compute_rewards(State(state.clone()), Json(request))
        .await
        .expect("reward call");
    assert_eq!(response.rewards.len(), 2);
    assert_eq!(response.attempts_persisted, 0);
    assert!(response.competence_updated_skills.is_empty());
    assert_eq!(state.db.count_attempts(), 0);
}

#[tokio::test]
async fn item_ids_persist_attempts_with_cycle_id() {
    let (state, _tmp) = build_state_with_bank();

    let request = RewardRequest {
        queries: vec!["2 + 0 = ? 2".to_string(), "2 + 1 = ? 4".to_string()],
        prompts: vec!["2 + 0 = ?".to_string(), "2 + 1 = ?".to_string()],
        labels: None,
        backend: Some("mock".to_string()),
        item_ids: Some(vec!["item-00".to_string(), "item-01".to_string()]),
        model_id: Some("qwen-1.5b".to_string()),
        checkpoint_id: Some("step-100".to_string()),
        cycle_id: Some("train-2026-06-01".to_string()),
        update_competence: false,
    };

    let Json(response) = compute_rewards(State(state.clone()), Json(request))
        .await
        .expect("reward call");

    assert_eq!(response.attempts_persisted, 2);
    assert_eq!(state.db.count_attempts(), 2);

    // Both attempts must carry the supplied cycle_id.
    let attempts = state
        .db
        .attempts_by_model("qwen-1.5b", "step-100")
        .expect("attempts_by_model");
    assert_eq!(attempts.len(), 2);
    for aid in attempts {
        let attempt = state
            .db
            .get_attempt_owned(&aid)
            .expect("get_attempt_owned")
            .expect("attempt present");
        assert_eq!(attempt.cycle_id.as_deref(), Some("train-2026-06-01"));
    }
}

#[tokio::test]
async fn update_competence_closes_the_loop() {
    let (state, _tmp) = build_state_with_bank();

    let request = RewardRequest {
        queries: vec!["2 + 0 = ? 2".to_string(), "2 + 1 = ? 3".to_string()],
        prompts: vec!["2 + 0 = ?".to_string(), "2 + 1 = ?".to_string()],
        labels: None,
        backend: Some("mock".to_string()),
        item_ids: Some(vec!["item-00".to_string(), "item-01".to_string()]),
        model_id: Some("qwen-1.5b".to_string()),
        checkpoint_id: Some("step-200".to_string()),
        cycle_id: Some("train-loop".to_string()),
        update_competence: true,
    };

    let Json(response) = compute_rewards(State(state.clone()), Json(request))
        .await
        .expect("reward call");

    assert_eq!(response.attempts_persisted, 2);
    assert_eq!(
        response.competence_updated_skills,
        vec!["math".to_string()],
        "expected fit_theta_for_skill to update 'math'"
    );

    // The CompetenceState must now exist and carry a finite θ̂ for math.
    let competence = state
        .db
        .get_competence_owned("qwen-1.5b", "step-200")
        .expect("get_competence_owned")
        .expect("competence stored");
    let skill = competence
        .get_skill("math")
        .expect("math skill in competence");
    assert!(skill.mean.is_finite());
    assert!(skill.variance > 0.0 && skill.variance.is_finite());
    assert!(skill.n_attempts > 0);
}

#[tokio::test]
async fn mismatched_item_ids_length_is_rejected() {
    let (state, _tmp) = build_state_with_bank();

    let request = RewardRequest {
        queries: vec!["q1".to_string(), "q2".to_string()],
        prompts: vec!["p1".to_string(), "p2".to_string()],
        labels: None,
        backend: Some("mock".to_string()),
        item_ids: Some(vec!["only-one".to_string()]),
        model_id: None,
        checkpoint_id: None,
        cycle_id: None,
        update_competence: false,
    };

    let result = compute_rewards(State(state), Json(request)).await;
    let (status, msg) = result.expect_err("expected bad-request");
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
    assert!(
        msg.contains("item_ids"),
        "error message did not mention item_ids: {msg}"
    );
}
