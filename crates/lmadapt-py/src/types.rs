//! Python-compatible type wrappers.

use pyo3::prelude::*;

use lmadapt_types::{
    Attempt, CompetenceState, Decision, EvalType, Item, ItemFormat, ItemUpdate, JudgeDecision,
    SkillEstimate,
};

/// Python wrapper for Item.
#[pyclass(name = "Item")]
#[derive(Clone)]
pub struct PyItem {
    #[pyo3(get, set)]
    pub item_id: String,

    #[pyo3(get, set)]
    pub family_id: Option<String>,

    #[pyo3(get, set)]
    pub version: String,

    #[pyo3(get, set)]
    pub prompt: String,

    #[pyo3(get, set)]
    pub skills: Vec<String>,

    #[pyo3(get, set)]
    pub format: String,

    #[pyo3(get, set)]
    pub eval_type: String,

    #[pyo3(get, set)]
    pub difficulty: f32,

    #[pyo3(get, set)]
    pub discrimination: f32,

    #[pyo3(get, set)]
    pub exposure_cap: u32,

    #[pyo3(get, set)]
    pub active: bool,

    // Authorship fields
    #[pyo3(get, set)]
    pub source: Option<String>,

    #[pyo3(get, set)]
    pub created_by: Option<String>,

    #[pyo3(get, set)]
    pub updated_by: Option<String>,

    #[pyo3(get, set)]
    pub created_at: i64,

    #[pyo3(get, set)]
    pub updated_at: Option<i64>,

    #[pyo3(get, set)]
    pub license: Option<String>,

    #[pyo3(get, set)]
    pub metadata: Vec<(String, String)>,
}

#[pymethods]
impl PyItem {
    #[new]
    #[pyo3(signature = (item_id, prompt, skills, difficulty=0.0, discrimination=1.0, source=None, created_by=None))]
    fn new(
        item_id: String,
        prompt: String,
        skills: Vec<String>,
        difficulty: f32,
        discrimination: f32,
        source: Option<String>,
        created_by: Option<String>,
    ) -> Self {
        Self {
            item_id,
            family_id: None,
            version: "1.0".to_string(),
            prompt,
            skills,
            format: "free_form".to_string(),
            eval_type: "llm_rubric".to_string(),
            difficulty,
            discrimination,
            exposure_cap: 1000,
            active: true,
            source,
            created_by,
            updated_by: None,
            created_at: chrono::Utc::now().timestamp(),
            updated_at: None,
            license: None,
            metadata: Vec::new(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Item(id='{}', skills={:?}, difficulty={:.2}, source={:?})",
            self.item_id, self.skills, self.difficulty, self.source
        )
    }
}

impl From<Item> for PyItem {
    fn from(item: Item) -> Self {
        Self {
            item_id: item.item_id,
            family_id: item.family_id,
            version: item.version,
            prompt: item.prompt,
            skills: item.skills,
            format: format!("{:?}", item.format).to_lowercase(),
            eval_type: format!("{:?}", item.eval_type).to_lowercase(),
            difficulty: item.difficulty,
            discrimination: item.discrimination,
            exposure_cap: item.exposure_cap,
            active: item.active,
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

impl From<PyItem> for Item {
    fn from(py_item: PyItem) -> Self {
        let format = match py_item.format.as_str() {
            "short_answer" => ItemFormat::ShortAnswer,
            "multiple_choice" => ItemFormat::MultipleChoice,
            "code" => ItemFormat::Code,
            _ => ItemFormat::FreeForm,
        };

        let eval_type = match py_item.eval_type.as_str() {
            "unit_test" => EvalType::UnitTest,
            "exact_match" => EvalType::ExactMatch,
            "ensemble" => EvalType::Ensemble,
            _ => EvalType::LlmRubric,
        };

        let mut item = Item::new(py_item.item_id, py_item.prompt, py_item.skills);
        item.family_id = py_item.family_id;
        item.version = py_item.version;
        item.format = format;
        item.eval_type = eval_type;
        item.difficulty = py_item.difficulty;
        item.discrimination = py_item.discrimination;
        item.exposure_cap = py_item.exposure_cap;
        item.active = py_item.active;
        item.source = py_item.source;
        item.created_by = py_item.created_by;
        item.updated_by = py_item.updated_by;
        item.created_at = py_item.created_at;
        item.updated_at = py_item.updated_at;
        item.license = py_item.license;
        item.metadata = py_item.metadata;
        item
    }
}

/// Python wrapper for ItemUpdate (partial updates).
#[pyclass(name = "ItemUpdate")]
#[derive(Clone, Default)]
pub struct PyItemUpdate {
    #[pyo3(get, set)]
    pub prompt: Option<String>,

    #[pyo3(get, set)]
    pub skills: Option<Vec<String>>,

    #[pyo3(get, set)]
    pub difficulty: Option<f32>,

    #[pyo3(get, set)]
    pub discrimination: Option<f32>,

    #[pyo3(get, set)]
    pub active: Option<bool>,

    #[pyo3(get, set)]
    pub source: Option<String>,

    #[pyo3(get, set)]
    pub license: Option<String>,

    #[pyo3(get, set)]
    pub metadata: Option<Vec<(String, String)>>,
}

#[pymethods]
impl PyItemUpdate {
    #[new]
    #[pyo3(signature = (prompt=None, skills=None, difficulty=None, discrimination=None, active=None, source=None, license=None, metadata=None))]
    fn new(
        prompt: Option<String>,
        skills: Option<Vec<String>>,
        difficulty: Option<f32>,
        discrimination: Option<f32>,
        active: Option<bool>,
        source: Option<String>,
        license: Option<String>,
        metadata: Option<Vec<(String, String)>>,
    ) -> Self {
        Self {
            prompt,
            skills,
            difficulty,
            discrimination,
            active,
            source,
            license,
            metadata,
        }
    }

    fn __repr__(&self) -> String {
        let mut fields = Vec::new();
        if self.prompt.is_some() {
            fields.push("prompt");
        }
        if self.skills.is_some() {
            fields.push("skills");
        }
        if self.difficulty.is_some() {
            fields.push("difficulty");
        }
        if self.active.is_some() {
            fields.push("active");
        }
        if self.source.is_some() {
            fields.push("source");
        }
        format!("ItemUpdate(fields=[{}])", fields.join(", "))
    }
}

impl From<PyItemUpdate> for ItemUpdate {
    fn from(py_update: PyItemUpdate) -> Self {
        let mut update = ItemUpdate::new();
        update.prompt = py_update.prompt;
        update.skills = py_update.skills;
        update.difficulty = py_update.difficulty;
        update.discrimination = py_update.discrimination;
        update.active = py_update.active;
        update.source = py_update.source;
        update.license = py_update.license;
        update.metadata = py_update.metadata;
        update
    }
}

/// Python wrapper for Attempt.
#[pyclass(name = "Attempt")]
#[derive(Clone)]
pub struct PyAttempt {
    #[pyo3(get, set)]
    pub attempt_id: String,

    #[pyo3(get, set)]
    pub item_id: String,

    #[pyo3(get, set)]
    pub model_id: String,

    #[pyo3(get, set)]
    pub checkpoint_id: String,

    #[pyo3(get, set)]
    pub output: String,

    #[pyo3(get)]
    pub decision: PyJudgeDecision,

    #[pyo3(get, set)]
    pub timestamp: i64,

    #[pyo3(get, set)]
    pub cycle_id: Option<String>,
}

#[pymethods]
impl PyAttempt {
    #[new]
    fn new(
        attempt_id: String,
        item_id: String,
        model_id: String,
        checkpoint_id: String,
        output: String,
        decision: PyJudgeDecision,
    ) -> Self {
        Self {
            attempt_id,
            item_id,
            model_id,
            checkpoint_id,
            output,
            decision,
            timestamp: chrono::Utc::now().timestamp(),
            cycle_id: None,
        }
    }

    fn passed(&self) -> bool {
        self.decision.decision == "pass"
    }

    fn score(&self) -> f32 {
        self.decision.score
    }

    fn __repr__(&self) -> String {
        format!(
            "Attempt(id='{}', item='{}', decision='{}', score={:.2})",
            self.attempt_id, self.item_id, self.decision.decision, self.decision.score
        )
    }
}

impl From<Attempt> for PyAttempt {
    fn from(attempt: Attempt) -> Self {
        Self {
            attempt_id: attempt.attempt_id,
            item_id: attempt.item_id,
            model_id: attempt.model_id,
            checkpoint_id: attempt.checkpoint_id,
            output: attempt.output,
            decision: PyJudgeDecision::from(attempt.judge_decision),
            timestamp: attempt.timestamp,
            cycle_id: attempt.cycle_id,
        }
    }
}

impl From<PyAttempt> for Attempt {
    fn from(py_attempt: PyAttempt) -> Self {
        let mut attempt = Attempt::new(
            py_attempt.attempt_id,
            py_attempt.item_id,
            py_attempt.model_id,
            py_attempt.checkpoint_id,
            py_attempt.output,
            JudgeDecision::from(py_attempt.decision),
        );
        // Preserve the optional cycle_id and timestamp that the
        // Python caller may have set via PyAttempt's #[pyo3(set)]
        // accessors. Without this the calibration-panel runner
        // can't tag attempts and `audit_probe_leak` /
        // `calibrate-mmle --cycle-prefix` would lose its filter.
        attempt.cycle_id = py_attempt.cycle_id;
        attempt.timestamp = py_attempt.timestamp;
        attempt
    }
}

/// Python wrapper for JudgeDecision.
#[pyclass(name = "JudgeDecision")]
#[derive(Clone)]
pub struct PyJudgeDecision {
    #[pyo3(get, set)]
    pub decision: String,

    #[pyo3(get, set)]
    pub score: f32,

    #[pyo3(get, set)]
    pub confidence: f32,

    #[pyo3(get, set)]
    pub rationale: Option<String>,
}

#[pymethods]
impl PyJudgeDecision {
    #[new]
    #[pyo3(signature = (decision, score, confidence, rationale=None))]
    fn new(decision: String, score: f32, confidence: f32, rationale: Option<String>) -> Self {
        Self {
            decision,
            score,
            confidence,
            rationale,
        }
    }

    #[staticmethod]
    fn pass_decision(score: f32, confidence: f32) -> Self {
        Self {
            decision: "pass".to_string(),
            score,
            confidence,
            rationale: None,
        }
    }

    #[staticmethod]
    fn fail_decision(score: f32, confidence: f32) -> Self {
        Self {
            decision: "fail".to_string(),
            score,
            confidence,
            rationale: None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "JudgeDecision(decision='{}', score={:.2}, confidence={:.2})",
            self.decision, self.score, self.confidence
        )
    }
}

impl From<JudgeDecision> for PyJudgeDecision {
    fn from(decision: JudgeDecision) -> Self {
        let decision_str = match decision.decision {
            Decision::Pass => "pass",
            Decision::Fail => "fail",
            Decision::Partial => "partial",
        };

        Self {
            decision: decision_str.to_string(),
            score: decision.score,
            confidence: decision.confidence,
            rationale: decision.rationale,
        }
    }
}

impl From<PyJudgeDecision> for JudgeDecision {
    fn from(py_decision: PyJudgeDecision) -> Self {
        match py_decision.decision.as_str() {
            "pass" => JudgeDecision::pass(py_decision.score, py_decision.confidence),
            "fail" => JudgeDecision::fail(py_decision.score, py_decision.confidence),
            _ => JudgeDecision::partial(py_decision.score, py_decision.confidence),
        }
    }
}

/// Python wrapper for CompetenceState.
#[pyclass(name = "CompetenceState")]
#[derive(Clone)]
pub struct PyCompetenceState {
    #[pyo3(get, set)]
    pub model_id: String,

    #[pyo3(get, set)]
    pub checkpoint_id: String,

    #[pyo3(get)]
    pub skills: Vec<PySkillEstimate>,

    #[pyo3(get, set)]
    pub last_updated: i64,
}

#[pymethods]
impl PyCompetenceState {
    #[new]
    fn new(model_id: String, checkpoint_id: String) -> Self {
        Self {
            model_id,
            checkpoint_id,
            skills: vec![],
            last_updated: chrono::Utc::now().timestamp(),
        }
    }

    fn get_ability(&self, skill: &str) -> f32 {
        self.skills
            .iter()
            .find(|s| s.skill == skill)
            .map(|s| s.mean)
            .unwrap_or(0.0)
    }

    fn get_variance(&self, skill: &str) -> f32 {
        self.skills
            .iter()
            .find(|s| s.skill == skill)
            .map(|s| s.variance)
            .unwrap_or(1.0)
    }

    fn update_skill(&mut self, skill: String, mean: f32, variance: f32, n_attempts: u32) {
        if let Some(existing) = self.skills.iter_mut().find(|s| s.skill == skill) {
            existing.mean = mean;
            existing.variance = variance;
            existing.n_attempts = n_attempts;
        } else {
            self.skills.push(PySkillEstimate {
                skill,
                mean,
                variance,
                n_attempts,
            });
        }
        self.last_updated = chrono::Utc::now().timestamp();
    }

    fn skill_names(&self) -> Vec<String> {
        self.skills.iter().map(|s| s.skill.clone()).collect()
    }

    /// Refit the per-skill θ MAP estimate from observed attempts under
    /// a Gaussian prior `N(prior_mean, prior_var)`.
    ///
    /// Each attempt's referenced item is looked up in the supplied
    /// `items` list (Python-side dict mapping is the caller's
    /// responsibility); attempts whose item is missing or whose
    /// item is not tagged with `skill` are silently skipped. See
    /// `lmadapt_types::CompetenceState::fit_theta_for_skill` for the
    /// underlying algorithm.
    ///
    /// Returns the string status: "converged" | "max_iter" | "no_responses".
    #[pyo3(signature = (skill, attempts, items, prior_mean=0.0, prior_var=1.0))]
    fn fit_theta_for_skill(
        &mut self,
        skill: &str,
        attempts: Vec<PyAttempt>,
        items: Vec<PyItem>,
        prior_mean: f32,
        prior_var: f32,
    ) -> String {
        use lmadapt_types::FitStatus;

        let attempts_rust: Vec<lmadapt_types::Attempt> =
            attempts.into_iter().map(Into::into).collect();
        let items_rust: Vec<lmadapt_types::Item> = items.into_iter().map(Into::into).collect();

        let mut state: CompetenceState = self.clone().into();
        let status =
            state.fit_theta_for_skill(skill, &attempts_rust, &items_rust, prior_mean, prior_var);
        // Mirror the post-fit state back to self so Python sees the
        // updated SkillEstimate.
        *self = state.into();
        match status {
            FitStatus::Converged => "converged".to_string(),
            FitStatus::MaxIterReached => "max_iter".to_string(),
            FitStatus::NoResponses => "no_responses".to_string(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CompetenceState(model='{}', checkpoint='{}', skills={})",
            self.model_id,
            self.checkpoint_id,
            self.skills.len()
        )
    }
}

impl From<CompetenceState> for PyCompetenceState {
    fn from(state: CompetenceState) -> Self {
        Self {
            model_id: state.model_id,
            checkpoint_id: state.checkpoint_id,
            skills: state
                .skills
                .into_iter()
                .map(PySkillEstimate::from)
                .collect(),
            last_updated: state.last_updated,
        }
    }
}

impl From<PyCompetenceState> for CompetenceState {
    fn from(py_state: PyCompetenceState) -> Self {
        let mut state = CompetenceState::new(py_state.model_id, py_state.checkpoint_id);
        for skill in py_state.skills {
            state.update_skill(skill.skill, skill.mean, skill.variance, skill.n_attempts);
        }
        state
    }
}

/// Python wrapper for SkillEstimate.
#[pyclass(name = "SkillEstimate")]
#[derive(Clone)]
pub struct PySkillEstimate {
    #[pyo3(get, set)]
    pub skill: String,

    #[pyo3(get, set)]
    pub mean: f32,

    #[pyo3(get, set)]
    pub variance: f32,

    #[pyo3(get, set)]
    pub n_attempts: u32,
}

#[pymethods]
impl PySkillEstimate {
    #[new]
    fn new(skill: String, mean: f32, variance: f32, n_attempts: u32) -> Self {
        Self {
            skill,
            mean,
            variance,
            n_attempts,
        }
    }

    fn std_dev(&self) -> f32 {
        self.variance.sqrt()
    }

    fn __repr__(&self) -> String {
        format!(
            "SkillEstimate(skill='{}', mean={:.2}, variance={:.2})",
            self.skill, self.mean, self.variance
        )
    }
}

impl From<SkillEstimate> for PySkillEstimate {
    fn from(estimate: SkillEstimate) -> Self {
        Self {
            skill: estimate.skill,
            mean: estimate.mean,
            variance: estimate.variance,
            n_attempts: estimate.n_attempts,
        }
    }
}
