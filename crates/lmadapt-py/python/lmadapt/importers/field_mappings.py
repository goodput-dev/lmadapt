"""Field mappings for popular datasets.

This module provides pre-defined field mappings for popular HuggingFace datasets,
allowing automatic conversion to lmadapt Items.

Example usage:

    from lmadapt.importers import FieldMapping, get_mapping, register_mapping

    # Get a pre-defined mapping
    gsm8k_mapping = get_mapping("gsm8k")

    # Create a custom mapping
    custom_mapping = FieldMapping(
        prompt_field="question",
        answer_field="solution",
        skills_field="category",
    )

    # Register a custom mapping for reuse
    register_mapping("my-dataset", custom_mapping)
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FieldMapping:
    """Mapping configuration for dataset fields to lmadapt Item fields.

    Attributes:
        prompt_field: Field containing the question/task (required)
        answer_field: Field containing reference answer (for verification)
        skills_field: Field containing existing tags/categories
        difficulty_field: Field with existing difficulty (if any)
        id_field: Field for item_id (or auto-generate if None)
        metadata_fields: Additional fields to store in Item.metadata
        format_field: Field indicating response format
        eval_type_field: Field indicating evaluation type
        default_format: Default ItemFormat if not in data
        default_eval_type: Default EvalType if not in data
    """

    prompt_field: str
    answer_field: str | None = None
    skills_field: str | None = None
    difficulty_field: str | None = None
    id_field: str | None = None
    metadata_fields: list[str] = field(default_factory=list)
    format_field: str | None = None
    eval_type_field: str | None = None
    default_format: str = "free_form"
    default_eval_type: str = "llm_rubric"


# Pre-defined mappings for popular datasets
DATASET_MAPPINGS: dict[str, FieldMapping] = {
    # ─── Math Datasets ────────────────────────────────────────────────────────
    "gsm8k": FieldMapping(
        prompt_field="question",
        answer_field="answer",
        skills_field=None,  # No skills in GSM8K, use defaults
        id_field=None,  # Auto-generate
        metadata_fields=[],
    ),
    "openai/gsm8k": FieldMapping(
        prompt_field="question",
        answer_field="answer",
    ),
    "hendrycks/math": FieldMapping(
        prompt_field="problem",
        answer_field="solution",
        skills_field="type",  # algebra, geometry, etc.
        difficulty_field="level",  # Level 1-5
        metadata_fields=["type", "level"],
    ),
    "lighteval/MATH": FieldMapping(
        prompt_field="problem",
        answer_field="solution",
        skills_field="type",
        difficulty_field="level",
    ),
    "competition_math": FieldMapping(
        prompt_field="problem",
        answer_field="solution",
        skills_field="type",
        difficulty_field="level",
    ),
    "math_qa": FieldMapping(
        prompt_field="Problem",
        answer_field="Rationale",
        skills_field="category",
        metadata_fields=["category", "options"],
    ),
    "aqua_rat": FieldMapping(
        prompt_field="question",
        answer_field="rationale",
        metadata_fields=["options", "correct"],
    ),
    # ─── Code Datasets ────────────────────────────────────────────────────────
    "openai/humaneval": FieldMapping(
        prompt_field="prompt",
        answer_field="canonical_solution",
        id_field="task_id",
        metadata_fields=["entry_point", "test"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "openai_humaneval": FieldMapping(
        prompt_field="prompt",
        answer_field="canonical_solution",
        id_field="task_id",
        metadata_fields=["entry_point", "test"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "mbpp": FieldMapping(
        prompt_field="text",
        answer_field="code",
        id_field="task_id",
        metadata_fields=["test_list", "test_setup_code"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "codeparrot/apps": FieldMapping(
        prompt_field="question",
        answer_field="solutions",
        difficulty_field="difficulty",
        metadata_fields=["difficulty", "url"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "deepmind/code_contests": FieldMapping(
        prompt_field="description",
        answer_field="solutions",
        difficulty_field="difficulty",
        metadata_fields=["difficulty", "source", "public_tests", "private_tests"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    # ─── Reasoning Datasets ───────────────────────────────────────────────────
    "cais/mmlu": FieldMapping(
        prompt_field="question",
        answer_field="answer",
        skills_field="subject",
        metadata_fields=["subject", "choices"],
        default_format="multiple_choice",
    ),
    "Rowan/hellaswag": FieldMapping(
        prompt_field="ctx",
        answer_field="label",
        skills_field="activity_label",
        metadata_fields=["activity_label", "endings"],
        default_format="multiple_choice",
    ),
    "allenai/ai2_arc": FieldMapping(
        prompt_field="question",
        answer_field="answerKey",
        metadata_fields=["choices"],
        default_format="multiple_choice",
    ),
    "winogrande": FieldMapping(
        prompt_field="sentence",
        answer_field="answer",
        metadata_fields=["option1", "option2"],
        default_format="multiple_choice",
    ),
    "boolq": FieldMapping(
        prompt_field="question",
        answer_field="answer",
        metadata_fields=["passage"],
        default_format="short_answer",
    ),
    "piqa": FieldMapping(
        prompt_field="goal",
        answer_field="label",
        metadata_fields=["sol1", "sol2"],
        default_format="multiple_choice",
    ),
    "social_i_qa": FieldMapping(
        prompt_field="question",
        answer_field="label",
        metadata_fields=["context", "answerA", "answerB", "answerC"],
        default_format="multiple_choice",
    ),
    # ─── Instruction/Chat Datasets ────────────────────────────────────────────
    "tatsu-lab/alpaca": FieldMapping(
        prompt_field="instruction",
        answer_field="output",
        metadata_fields=["input"],
    ),
    "databricks/dolly-15k": FieldMapping(
        prompt_field="instruction",
        answer_field="response",
        skills_field="category",
        metadata_fields=["category", "context"],
    ),
    "HuggingFaceH4/ultrachat_200k": FieldMapping(
        prompt_field="prompt",
        answer_field="messages",
    ),
    "Open-Orca/OpenOrca": FieldMapping(
        prompt_field="question",
        answer_field="response",
        metadata_fields=["system_prompt"],
    ),
    "WizardLM/WizardLM_evol_instruct_V2_196k": FieldMapping(
        prompt_field="instruction",
        answer_field="output",
    ),
    # ─── Science/Knowledge Datasets ───────────────────────────────────────────
    "openbookqa": FieldMapping(
        prompt_field="question_stem",
        answer_field="answerKey",
        metadata_fields=["choices", "fact1"],
        default_format="multiple_choice",
    ),
    "sciq": FieldMapping(
        prompt_field="question",
        answer_field="correct_answer",
        metadata_fields=["support", "distractor1", "distractor2", "distractor3"],
        default_format="multiple_choice",
    ),
    "commonsense_qa": FieldMapping(
        prompt_field="question",
        answer_field="answerKey",
        skills_field="question_concept",
        metadata_fields=["choices"],
        default_format="multiple_choice",
    ),
    # ─── Text Generation/Summarization ────────────────────────────────────────
    "cnn_dailymail": FieldMapping(
        prompt_field="article",
        answer_field="highlights",
        metadata_fields=["id"],
    ),
    "xsum": FieldMapping(
        prompt_field="document",
        answer_field="summary",
        metadata_fields=["id"],
    ),
    # ─── Translation ──────────────────────────────────────────────────────────
    "wmt14": FieldMapping(
        prompt_field="en",
        answer_field="de",
    ),
    "opus_books": FieldMapping(
        prompt_field="en",
        answer_field="fr",
    ),
    # ─── Paper-1 evaluation suite ─────────────────────────────────────────────
    # These mappings cover every dataset the Paper-1 sample-efficiency
    # study consumes (ROADMAP.md). All entries are conservatively typed
    # to llm_rubric / free_form except code datasets which carry
    # unit-test eval and code format.
    "HuggingFaceH4/MATH-500": FieldMapping(
        prompt_field="problem",
        answer_field="solution",
        skills_field="subject",  # e.g. Algebra, Geometry
        difficulty_field="level",  # 1-5 (use logit_clamped on a normalised scale)
        metadata_fields=["subject", "level", "unique_id"],
    ),
    "MATH-500": FieldMapping(
        prompt_field="problem",
        answer_field="solution",
        skills_field="subject",
        difficulty_field="level",
        metadata_fields=["subject", "level", "unique_id"],
    ),
    "TIGER-Lab/MMLU-Pro": FieldMapping(
        prompt_field="question",
        answer_field="answer",
        skills_field="category",  # 14-way MMLU-Pro category
        metadata_fields=["category", "options", "src"],
        default_format="multiple_choice",
    ),
    "MMLU-Pro": FieldMapping(
        prompt_field="question",
        answer_field="answer",
        skills_field="category",
        metadata_fields=["category", "options", "src"],
        default_format="multiple_choice",
    ),
    "bigcode/bigcodebench": FieldMapping(
        prompt_field="instruct_prompt",
        answer_field="canonical_solution",
        id_field="task_id",
        metadata_fields=["entry_point", "test", "libs"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "evalplus/mbppplus": FieldMapping(
        prompt_field="text",
        answer_field="code",
        id_field="task_id",
        metadata_fields=["test_list", "test_setup_code", "challenge_test_list"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "MBPP+": FieldMapping(
        prompt_field="text",
        answer_field="code",
        id_field="task_id",
        metadata_fields=["test_list", "test_setup_code", "challenge_test_list"],
        default_format="code",
        default_eval_type="unit_test",
    ),
    "AI-MO/aimo-validation-aime": FieldMapping(
        prompt_field="problem",
        answer_field="answer",
        skills_field=None,  # AIME is single-skill (competition math)
        id_field="id",
        metadata_fields=["url", "year"],
    ),
    "AIME": FieldMapping(
        prompt_field="problem",
        answer_field="answer",
        id_field="id",
        metadata_fields=["url", "year"],
    ),
    "agentica-org/DeepScaleR-Preview-Dataset": FieldMapping(
        prompt_field="problem",
        answer_field="answer",
        metadata_fields=["solution"],
    ),
    "DeepScaleR": FieldMapping(
        prompt_field="problem",
        answer_field="answer",
        metadata_fields=["solution"],
    ),
    "google/IFEval": FieldMapping(
        prompt_field="prompt",
        answer_field=None,  # IFEval is rubric-only (no reference)
        id_field="key",
        metadata_fields=["instruction_id_list", "kwargs"],
    ),
    "IFEval": FieldMapping(
        prompt_field="prompt",
        answer_field=None,
        id_field="key",
        metadata_fields=["instruction_id_list", "kwargs"],
    ),
    "Idavidrein/gpqa": FieldMapping(
        prompt_field="Question",
        answer_field="Correct Answer",
        skills_field="Subdomain",
        metadata_fields=[
            "Subdomain",
            "High-level domain",
            "Incorrect Answer 1",
            "Incorrect Answer 2",
            "Incorrect Answer 3",
        ],
        default_format="multiple_choice",
    ),
    "GPQA": FieldMapping(
        prompt_field="Question",
        answer_field="Correct Answer",
        skills_field="Subdomain",
        metadata_fields=[
            "Subdomain",
            "High-level domain",
            "Incorrect Answer 1",
            "Incorrect Answer 2",
            "Incorrect Answer 3",
        ],
        default_format="multiple_choice",
    ),
}


def get_mapping(dataset_name: str) -> FieldMapping | None:
    """Get a pre-defined field mapping for a dataset.

    Args:
        dataset_name: Name of the dataset (e.g., "gsm8k", "openai/humaneval")

    Returns:
        FieldMapping if found, None otherwise
    """
    # Try exact match first
    if dataset_name in DATASET_MAPPINGS:
        return DATASET_MAPPINGS[dataset_name]

    # Try without org prefix
    if "/" in dataset_name:
        short_name = dataset_name.rsplit("/", maxsplit=1)[-1]
        if short_name in DATASET_MAPPINGS:
            return DATASET_MAPPINGS[short_name]

    return None


def register_mapping(dataset_name: str, mapping: FieldMapping) -> None:
    """Register a custom field mapping for a dataset.

    Args:
        dataset_name: Name of the dataset
        mapping: FieldMapping configuration
    """
    DATASET_MAPPINGS[dataset_name] = mapping


def list_supported_datasets() -> list[str]:
    """List all datasets with pre-defined mappings.

    Returns:
        List of dataset names
    """
    return sorted(DATASET_MAPPINGS.keys())


def infer_mapping(sample: dict[str, Any]) -> FieldMapping | None:
    """Attempt to infer field mapping from a dataset sample.

    Looks for common field names and patterns.

    Args:
        sample: A single row from the dataset

    Returns:
        Inferred FieldMapping or None if cannot infer
    """
    fields = set(sample.keys())

    # Common prompt field names
    prompt_candidates = [
        "prompt",
        "question",
        "instruction",
        "problem",
        "input",
        "text",
        "query",
        "task",
        "context",
        "goal",
        "sentence",
    ]
    prompt_field = None
    for candidate in prompt_candidates:
        if candidate in fields:
            prompt_field = candidate
            break

    if not prompt_field:
        return None

    # Common answer field names
    answer_candidates = [
        "answer",
        "response",
        "output",
        "solution",
        "completion",
        "target",
        "label",
        "canonical_solution",
        "code",
        "rationale",
    ]
    answer_field = None
    for candidate in answer_candidates:
        if candidate in fields:
            answer_field = candidate
            break

    # Common skills/category field names
    skills_candidates = ["category", "subject", "type", "topic", "skill", "domain"]
    skills_field = None
    for candidate in skills_candidates:
        if candidate in fields:
            skills_field = candidate
            break

    # Common difficulty field names
    difficulty_candidates = ["difficulty", "level", "complexity", "hardness"]
    difficulty_field = None
    for candidate in difficulty_candidates:
        if candidate in fields:
            difficulty_field = candidate
            break

    # Common ID field names
    id_candidates = ["id", "task_id", "item_id", "idx", "index"]
    id_field = None
    for candidate in id_candidates:
        if candidate in fields:
            id_field = candidate
            break

    return FieldMapping(
        prompt_field=prompt_field,
        answer_field=answer_field,
        skills_field=skills_field,
        difficulty_field=difficulty_field,
        id_field=id_field,
    )
