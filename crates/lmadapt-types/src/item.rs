//! Item and ItemFamily types representing tasks/prompts in the item bank.

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

use crate::{Result, TypeError};

/// A single task or prompt in the item bank.
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct Item {
    /// Unique identifier for this item
    pub item_id: String,

    /// Optional family grouping for paraphrase variants
    pub family_id: Option<String>,

    /// Version string for tracking changes
    pub version: String,

    /// The prompt/task text
    pub prompt: String,

    /// Skills this item tests (e.g., ["reasoning", "coding"])
    pub skills: Vec<String>,

    /// Response format expected
    pub format: ItemFormat,

    /// How to evaluate responses
    pub eval_type: EvalType,

    /// Calibrated difficulty parameter — the IRT `b` parameter on the
    /// **logit scale**. Higher values = harder items.
    ///
    /// Validated to `[-5, 5]`; a typical calibrated bank sits in `[-3, 3]`.
    /// At `θ = b`, the model has 50% predicted success.
    ///
    /// **Scale invariant:** every consumer of this field
    /// ([`crate::predict_2pl`], [`crate::fit_theta_map_2pl`], the IRT
    /// scorer in `lmadapt-select`) treats it as a logit. Callers that
    /// hold a probability-scale estimate (e.g., LLM-as-judge
    /// `DifficultyEstimate.difficulty ∈ [0, 1]`) must transform via
    /// [`crate::logit_clamped`] before writing it here.
    pub difficulty: f32,

    /// Calibrated discrimination parameter — the IRT `a` parameter
    /// (logistic slope). Higher values = better at distinguishing
    /// ability levels. Validated to `(0, 3]`; a typical calibrated
    /// bank sits in `[0.5, 2.0]`.
    pub discrimination: f32,

    /// Maximum number of exposures before rotation
    pub exposure_cap: u32,

    /// Whether this item is active for selection
    pub active: bool,

    /// Which data split this item belongs to. `Train` is the default;
    /// `Probe` and `Heldout` items are *invisible* to training
    /// selection — see [`ItemSplit`].
    pub split: ItemSplit,

    // ─── Authorship & Provenance ─────────────────────────────────────────
    /// Origin/source of this item (e.g., "synthetic", "human", "dataset:gsm8k", "crawl:stackoverflow")
    pub source: Option<String>,

    /// Who or what created this item (person name, model ID, or system)
    /// e.g., "gpt-4", "claude-3", "jane.doe@example.com", "curriculum-generator-v2"
    pub created_by: Option<String>,

    /// Who or what last updated this item
    pub updated_by: Option<String>,

    /// Unix timestamp of creation
    pub created_at: i64,

    /// Unix timestamp of last update
    pub updated_at: Option<i64>,

    /// Optional license or usage restrictions
    pub license: Option<String>,

    /// Free-form metadata for additional provenance info
    /// e.g., [("dataset_split", "train"), ("original_id", "gsm8k_1234")]
    pub metadata: Vec<(String, String)>,
}

impl Item {
    /// Create a new item with default calibration values
    pub fn new(item_id: String, prompt: String, skills: Vec<String>) -> Self {
        Self {
            item_id,
            family_id: None,
            version: "1.0".to_string(),
            prompt,
            skills,
            format: ItemFormat::FreeForm,
            eval_type: EvalType::LlmRubric,
            difficulty: 0.0,
            discrimination: 1.0,
            exposure_cap: 1000,
            active: true,
            split: ItemSplit::Train,
            source: None,
            created_by: None,
            updated_by: None,
            created_at: chrono::Utc::now().timestamp(),
            updated_at: None,
            license: None,
            metadata: Vec::new(),
        }
    }

    /// Create a new item with authorship information
    pub fn new_with_authorship(
        item_id: String,
        prompt: String,
        skills: Vec<String>,
        source: Option<String>,
        created_by: Option<String>,
    ) -> Self {
        Self {
            item_id,
            family_id: None,
            version: "1.0".to_string(),
            prompt,
            skills,
            format: ItemFormat::FreeForm,
            eval_type: EvalType::LlmRubric,
            difficulty: 0.0,
            discrimination: 1.0,
            exposure_cap: 1000,
            active: true,
            split: ItemSplit::Train,
            source,
            created_by,
            updated_by: None,
            created_at: chrono::Utc::now().timestamp(),
            updated_at: None,
            license: None,
            metadata: Vec::new(),
        }
    }

    /// Apply an update to this item, returning a new modified item
    pub fn apply_update(&self, update: &ItemUpdate, updated_by: Option<String>) -> Self {
        let mut item = self.clone();

        if let Some(ref prompt) = update.prompt {
            item.prompt = prompt.clone();
        }
        if let Some(ref skills) = update.skills {
            item.skills = skills.clone();
        }
        if let Some(ref family_id) = update.family_id {
            item.family_id = Some(family_id.clone());
        }
        if let Some(difficulty) = update.difficulty {
            item.difficulty = difficulty;
        }
        if let Some(discrimination) = update.discrimination {
            item.discrimination = discrimination;
        }
        if let Some(active) = update.active {
            item.active = active;
        }
        if let Some(ref source) = update.source {
            item.source = Some(source.clone());
        }
        if let Some(ref license) = update.license {
            item.license = Some(license.clone());
        }
        if let Some(ref metadata) = update.metadata {
            item.metadata = metadata.clone();
        }
        if let Some(exposure_cap) = update.exposure_cap {
            item.exposure_cap = exposure_cap;
        }
        if let Some(ref format) = update.format {
            item.format = *format;
        }
        if let Some(ref eval_type) = update.eval_type {
            item.eval_type = *eval_type;
        }

        // Update version and timestamps
        item.version = increment_version(&item.version);
        item.updated_at = Some(chrono::Utc::now().timestamp());
        item.updated_by = updated_by;

        item
    }

    /// Validate the item
    pub fn validate(&self) -> Result<()> {
        if self.item_id.is_empty() {
            return Err(TypeError::Validation("item_id is required".to_string()));
        }
        if self.prompt.is_empty() {
            return Err(TypeError::Validation("prompt is required".to_string()));
        }
        if self.skills.is_empty() {
            return Err(TypeError::Validation(
                "at least one skill is required".to_string(),
            ));
        }
        if self.difficulty < -5.0 || self.difficulty > 5.0 {
            return Err(TypeError::Validation(
                "difficulty must be between -5 and 5".to_string(),
            ));
        }
        if self.discrimination <= 0.0 || self.discrimination > 3.0 {
            return Err(TypeError::Validation(
                "discrimination must be between 0 and 3".to_string(),
            ));
        }
        if self.exposure_cap == 0 {
            return Err(TypeError::Validation(
                "exposure_cap must be positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Serialize to rkyv bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map(|v| v.to_vec())
            .map_err(|e| TypeError::Serialization(e.to_string()))
    }
}

/// Partial update for an item. All fields are optional.
/// Only non-None fields will be applied during update.
#[derive(Debug, Clone, Default, SerdeSerialize, SerdeDeserialize)]
pub struct ItemUpdate {
    /// Updated prompt text
    pub prompt: Option<String>,

    /// Updated skills list (replaces existing skills)
    pub skills: Option<Vec<String>>,

    /// Updated family ID
    pub family_id: Option<String>,

    /// Updated difficulty
    pub difficulty: Option<f32>,

    /// Updated discrimination
    pub discrimination: Option<f32>,

    /// Updated active status
    pub active: Option<bool>,

    /// Updated source/origin
    pub source: Option<String>,

    /// Updated license
    pub license: Option<String>,

    /// Updated metadata (replaces existing metadata)
    pub metadata: Option<Vec<(String, String)>>,

    /// Updated exposure cap
    pub exposure_cap: Option<u32>,

    /// Updated format
    pub format: Option<ItemFormat>,

    /// Updated eval type
    pub eval_type: Option<EvalType>,
}

impl ItemUpdate {
    /// Create an empty update
    pub fn new() -> Self {
        Self::default()
    }

    /// Set skills update
    pub fn with_skills(mut self, skills: Vec<String>) -> Self {
        self.skills = Some(skills);
        self
    }

    /// Set difficulty update
    pub fn with_difficulty(mut self, difficulty: f32) -> Self {
        self.difficulty = Some(difficulty);
        self
    }

    /// Set active status update
    pub fn with_active(mut self, active: bool) -> Self {
        self.active = Some(active);
        self
    }

    /// Set source update
    pub fn with_source(mut self, source: String) -> Self {
        self.source = Some(source);
        self
    }

    /// Set prompt update
    pub fn with_prompt(mut self, prompt: String) -> Self {
        self.prompt = Some(prompt);
        self
    }

    /// Validate the update (check that any provided values are valid)
    pub fn validate(&self) -> Result<()> {
        if let Some(ref skills) = self.skills {
            if skills.is_empty() {
                return Err(TypeError::Validation("skills cannot be empty".to_string()));
            }
        }
        if let Some(difficulty) = self.difficulty {
            if !(-5.0..=5.0).contains(&difficulty) {
                return Err(TypeError::Validation(
                    "difficulty must be between -5 and 5".to_string(),
                ));
            }
        }
        if let Some(discrimination) = self.discrimination {
            if discrimination <= 0.0 || discrimination > 3.0 {
                return Err(TypeError::Validation(
                    "discrimination must be between 0 and 3".to_string(),
                ));
            }
        }
        if let Some(exposure_cap) = self.exposure_cap {
            if exposure_cap == 0 {
                return Err(TypeError::Validation(
                    "exposure_cap must be positive".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Increment a semantic version string (e.g., "1.0" -> "1.1", "2.5" -> "2.6")
fn increment_version(version: &str) -> String {
    let parts: Vec<&str> = version.split('.').collect();
    if parts.len() >= 2 {
        if let (Ok(major), Ok(minor)) = (parts[0].parse::<u32>(), parts[1].parse::<u32>()) {
            return format!("{}.{}", major, minor + 1);
        }
    }
    // Fallback: append .1 or increment last number
    format!("{}.1", version)
}

/// Response format for an item
#[derive(
    Archive,
    Deserialize,
    Serialize,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub enum ItemFormat {
    /// Short text answer
    ShortAnswer,
    /// Multiple choice (A/B/C/D)
    MultipleChoice,
    /// Free-form text response
    #[default]
    FreeForm,
    /// Code output
    Code,
}

/// Evaluation type for scoring responses
#[derive(
    Archive,
    Deserialize,
    Serialize,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub enum EvalType {
    /// Run unit tests on code
    UnitTest,
    /// Exact string match
    ExactMatch,
    /// LLM-based rubric scoring
    #[default]
    LlmRubric,
    /// Ensemble of multiple judges
    Ensemble,
}

/// Groups variants of the same underlying task (paraphrases, rewrites)
#[derive(Archive, Deserialize, Serialize, Debug, Clone, SerdeSerialize, SerdeDeserialize)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub struct ItemFamily {
    /// Unique identifier for this family
    pub family_id: String,

    /// Skills shared by all items in the family
    pub skills: Vec<String>,

    /// Additional constraints (e.g., topic, difficulty range)
    pub constraints: Vec<(String, String)>,

    /// How to rotate items in the family
    pub rotation_policy: RotationPolicy,
}

/// Policy for rotating items within a family
#[derive(
    Archive,
    Deserialize,
    Serialize,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub enum RotationPolicy {
    /// Cycle through items in order
    #[default]
    RoundRobin,
    /// Random selection
    Random,
    /// Select least recently used
    LeastRecentlyUsed,
}

/// Which split an item belongs to.
///
/// This is the **only mechanism in code** that prevents the evaluation
/// probe set from being selected as training data — anti-contamination
/// policy described in `docs/evaluation.md` is enforced here, not by
/// convention. Reviewers will check this.
///
/// - **Train** — eligible for `SelectionPolicy::select` and for the
///   `record_attempts → fit_theta_for_skill` closed-loop.
/// - **Probe** — frozen evaluation set. Never enters training selection.
///   Use for longitudinal regression detection (run the same probe set
///   at every checkpoint). Attempts on probe items should carry a
///   `cycle_id` starting with `eval-` so [`crate::Attempt`] audits can
///   confirm no probe item appears in a training cycle.
/// - **Heldout** — withheld for ad-hoc analysis (e.g., calibration
///   transfer scaling laws, Paper 1's Figure 2). Treated like `Probe`
///   for selection: never returned by `select`.
#[derive(
    Archive,
    Deserialize,
    Serialize,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[rkyv(compare(PartialEq), derive(Debug))]
pub enum ItemSplit {
    /// Eligible for training selection. The default.
    #[default]
    Train,
    /// Frozen evaluation probe set. Never enters training selection.
    Probe,
    /// Withheld for ad-hoc analysis. Never enters training selection.
    Heldout,
}

impl ItemSplit {
    /// Whether items in this split may be returned by training
    /// `SelectionPolicy::select`. Only `Train` is selectable.
    #[inline]
    pub fn is_selectable_for_training(&self) -> bool {
        matches!(self, ItemSplit::Train)
    }

    /// Whether items in this split are part of an evaluation probe set.
    /// `Probe` and `Heldout` qualify; `Train` does not.
    #[inline]
    pub fn is_eval(&self) -> bool {
        matches!(self, ItemSplit::Probe | ItemSplit::Heldout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_item_creation() {
        let item = Item::new(
            "test_001".to_string(),
            "What is 2 + 2?".to_string(),
            vec!["arithmetic".to_string()],
        );
        assert_eq!(item.item_id, "test_001");
        assert!(item.validate().is_ok());
    }

    #[test]
    fn test_item_validation() {
        let mut item = Item::new(
            "test_001".to_string(),
            "What is 2 + 2?".to_string(),
            vec!["arithmetic".to_string()],
        );

        // Empty item_id
        item.item_id = "".to_string();
        assert!(item.validate().is_err());
        item.item_id = "test_001".to_string();

        // Empty skills
        item.skills = vec![];
        assert!(item.validate().is_err());
        item.skills = vec!["arithmetic".to_string()];

        // Invalid difficulty
        item.difficulty = 10.0;
        assert!(item.validate().is_err());
        item.difficulty = 0.0;

        // Invalid discrimination
        item.discrimination = 0.0;
        assert!(item.validate().is_err());
    }

    #[test]
    fn test_item_serialization_roundtrip() {
        let item = Item::new(
            "test_001".to_string(),
            "What is 2 + 2?".to_string(),
            vec!["arithmetic".to_string(), "math".to_string()],
        );

        let bytes = item.to_bytes().unwrap();
        let archived = rkyv::access::<ArchivedItem, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.item_id.as_str(), "test_001");
        assert_eq!(archived.prompt.as_str(), "What is 2 + 2?");
        assert_eq!(archived.skills.len(), 2);
    }

    #[test]
    fn test_item_with_authorship() {
        let item = Item::new_with_authorship(
            "synth_001".to_string(),
            "What is the capital of France?".to_string(),
            vec!["geography".to_string()],
            Some("synthetic".to_string()),
            Some("gpt-4".to_string()),
        );

        assert_eq!(item.source, Some("synthetic".to_string()));
        assert_eq!(item.created_by, Some("gpt-4".to_string()));
        assert!(item.updated_by.is_none());
        assert!(item.updated_at.is_none());
        assert!(item.validate().is_ok());
    }

    #[test]
    fn test_item_update() {
        let item = Item::new(
            "test_001".to_string(),
            "What is 2 + 2?".to_string(),
            vec!["arithmetic".to_string()],
        );

        let update = ItemUpdate::new()
            .with_skills(vec!["arithmetic".to_string(), "math".to_string()])
            .with_difficulty(0.3)
            .with_source("dataset:gsm8k".to_string());

        let updated = item.apply_update(&update, Some("editor@example.com".to_string()));

        assert_eq!(
            updated.skills,
            vec!["arithmetic".to_string(), "math".to_string()]
        );
        assert_eq!(updated.difficulty, 0.3);
        assert_eq!(updated.source, Some("dataset:gsm8k".to_string()));
        assert_eq!(updated.updated_by, Some("editor@example.com".to_string()));
        assert!(updated.updated_at.is_some());
        assert_eq!(updated.version, "1.1"); // Version incremented
                                            // Original values preserved
        assert_eq!(updated.item_id, "test_001");
        assert_eq!(updated.prompt, "What is 2 + 2?");
    }

    #[test]
    fn test_item_update_validation() {
        let update = ItemUpdate::new().with_skills(vec![]); // Empty skills should fail
        assert!(update.validate().is_err());

        let update = ItemUpdate::new().with_difficulty(10.0); // Out of range
        assert!(update.validate().is_err());

        let update = ItemUpdate::new()
            .with_skills(vec!["valid".to_string()])
            .with_difficulty(0.5);
        assert!(update.validate().is_ok());
    }

    #[test]
    fn test_version_increment() {
        assert_eq!(increment_version("1.0"), "1.1");
        assert_eq!(increment_version("2.5"), "2.6");
        assert_eq!(increment_version("10.99"), "10.100");
        assert_eq!(increment_version("invalid"), "invalid.1");
    }

    #[test]
    fn test_item_metadata() {
        let mut item = Item::new(
            "test_001".to_string(),
            "What is 2 + 2?".to_string(),
            vec!["arithmetic".to_string()],
        );

        item.metadata = vec![
            ("dataset".to_string(), "gsm8k".to_string()),
            ("split".to_string(), "train".to_string()),
            ("original_id".to_string(), "12345".to_string()),
        ];
        item.source = Some("dataset:gsm8k".to_string());
        item.created_by = Some("data-pipeline-v2".to_string());
        item.license = Some("MIT".to_string());

        let bytes = item.to_bytes().unwrap();
        let archived = rkyv::access::<ArchivedItem, rkyv::rancor::Error>(&bytes).unwrap();

        assert_eq!(archived.metadata.len(), 3);
        assert_eq!(archived.source.as_ref().unwrap().as_str(), "dataset:gsm8k");
        assert_eq!(
            archived.created_by.as_ref().unwrap().as_str(),
            "data-pipeline-v2"
        );
        assert_eq!(archived.license.as_ref().unwrap().as_str(), "MIT");
    }
}
