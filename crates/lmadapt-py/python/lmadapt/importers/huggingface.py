"""HuggingFace dataset importer for lmadapt.

This module provides functionality to import datasets from HuggingFace Hub
and convert them to lmadapt Items with optional difficulty calibration.

Example usage:

    from lmadapt import ItemStore, JudgeRegistry
    from lmadapt.importers import HuggingFaceImporter

    store = ItemStore.open("./lmadapt.db")
    judge = JudgeRegistry()
    judge.register_openai("openai", api_key="...")

    importer = HuggingFaceImporter(store, judge=judge)

    # Import with LLM calibration
    result = importer.import_dataset(
        "gsm8k",
        split="train",
        default_skills=["math", "arithmetic"],
        calibrate=True,
        limit=1000,
    )

    print(f"Imported {result.imported_count} items")
    print(f"Average difficulty: {result.avg_difficulty:.2f}")
"""

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lmadapt import Item, ItemStore, JudgeRegistry
from lmadapt.importers.field_mappings import (
    FieldMapping,
    get_mapping,
    infer_mapping,
)


@dataclass
class CalibrationEstimate:
    """Result of LLM difficulty estimation.

    Attributes:
        difficulty: Estimated difficulty (0.0 to 1.0)
        confidence: LLM's confidence in the estimate (0.0 to 1.0)
        rationale: Explanation of the difficulty rating
        factors: Sub-scores (cognitive_complexity, domain_knowledge, etc.)
    """

    difficulty: float
    confidence: float
    rationale: str
    factors: dict[str, float] = field(default_factory=dict)


@dataclass
class ImportResult:
    """Result of a dataset import operation.

    Attributes:
        imported_count: Number of items successfully imported
        skipped_count: Number of items skipped (errors, duplicates)
        calibrated_count: Number of items that were calibrated
        avg_difficulty: Average difficulty of imported items
        skill_distribution: Count of items per skill
        errors: List of error messages
        duration_secs: Time taken for import
    """

    imported_count: int
    skipped_count: int
    calibrated_count: int
    avg_difficulty: float
    skill_distribution: dict[str, int]
    errors: list[str]
    duration_secs: float


# Prompt template for difficulty estimation
DIFFICULTY_PROMPT = """You are an expert at evaluating the difficulty of educational tasks for large language models.

Given the following task, estimate its difficulty on a scale from 0.0 (trivial) to 1.0 (extremely challenging).

Consider these factors:
1. **Cognitive Complexity**: How many reasoning steps are required?
2. **Domain Knowledge**: How much specialized knowledge is needed?
3. **Problem Size**: How complex is the input/output?
4. **Common Mistakes**: How likely is a capable model to make errors?

Task:
{prompt}

Respond in JSON format only, no other text:
{{
  "difficulty": 0.XX,
  "confidence": 0.XX,
  "rationale": "Brief explanation",
  "factors": {{
    "cognitive_complexity": X.X,
    "domain_knowledge": X.X,
    "problem_size": X.X,
    "mistake_likelihood": X.X
  }}
}}"""


# Prompt template for skill classification
SKILL_CLASSIFICATION_PROMPT = """You are an expert at categorizing educational tasks.

Given the following task and a taxonomy of skills, select ALL applicable skills from the taxonomy.

Task:
{prompt}

Available skills (select from these only):
{taxonomy}

Respond in JSON format only, no other text:
{{
  "skills": ["skill1", "skill2"],
  "rationale": "Brief explanation of why these skills apply"
}}"""


class HuggingFaceImporter:
    """Import datasets from HuggingFace Hub into lmadapt.

    This class handles:
    - Loading datasets from HuggingFace Hub
    - Mapping dataset fields to lmadapt Item fields
    - Optional LLM-based difficulty estimation
    - Optional LLM-based skill classification
    - Batch insertion into the item store
    """

    def __init__(
        self,
        store: ItemStore,
        judge: JudgeRegistry | None = None,
        calibration_backend: str | None = None,
    ):
        """Initialize the importer.

        Args:
            store: ItemStore to import items into
            judge: Optional JudgeRegistry for LLM calibration
            calibration_backend: Backend name to use for calibration
        """
        self.store = store
        self.judge = judge
        self.calibration_backend = calibration_backend

    def import_dataset(
        self,
        dataset_name: str,
        split: str = "train",
        field_mapping: FieldMapping | None = None,
        default_skills: list[str] | None = None,
        source_prefix: str = "huggingface",
        calibrate: bool = False,
        classify_skills: bool = False,
        skill_taxonomy: list[str] | None = None,
        limit: int | None = None,
        skip_errors: bool = True,
        batch_size: int = 100,
        id_prefix: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        subset: str | None = None,
    ) -> ImportResult:
        """Import a dataset from HuggingFace Hub.

        Args:
            dataset_name: HuggingFace dataset name (e.g., "gsm8k", "openai/humaneval")
            split: Dataset split to import (e.g., "train", "test", "validation")
            field_mapping: Custom field mapping (auto-detected if None)
            default_skills: Default skills if not in dataset
            source_prefix: Prefix for source field (e.g., "huggingface")
            calibrate: Run LLM difficulty estimation
            classify_skills: Run LLM skill classification
            skill_taxonomy: Skills to classify into (required if classify_skills=True)
            limit: Maximum number of items to import
            skip_errors: Continue on errors (vs. raise exception)
            batch_size: Batch size for database operations
            id_prefix: Prefix for auto-generated item IDs
            progress_callback: Called with (current, total) during import
            subset: Dataset subset/configuration (e.g., "main" for GSM8K)

        Returns:
            ImportResult with import statistics
        """
        try:
            from datasets import load_dataset  # noqa: PLC0415 (optional dep)
        except ImportError as e:
            raise ImportError(
                "The 'datasets' package is required for HuggingFace imports. "
                "Install it with: pip install datasets"
            ) from e

        start_time = time.time()

        # Auto-detect or validate field mapping
        mapping = field_mapping or get_mapping(dataset_name)

        # Load dataset from HuggingFace Hub. `trust_remote_code` was
        # removed in datasets 5.0; loading-script datasets must now
        # ship parquet (which GSM8K does), so the kwarg is gone.
        try:
            if subset:
                dataset = load_dataset(dataset_name, subset, split=split)
            else:
                dataset = load_dataset(dataset_name, split=split)
        except Exception as e:
            raise RuntimeError(f"Failed to load dataset '{dataset_name}': {e}") from e

        # If no mapping found, try to infer from first sample
        if mapping is None:
            if len(dataset) > 0:
                mapping = infer_mapping(dataset[0])
            if mapping is None:
                raise ValueError(
                    f"No field mapping found for '{dataset_name}' and could not infer. "
                    "Please provide a custom field_mapping."
                )

        # Determine ID prefix
        if id_prefix is None:
            id_prefix = dataset_name.replace("/", "_").replace("-", "_")

        # Import items
        imported_count = 0
        skipped_count = 0
        calibrated_count = 0
        total_difficulty = 0.0
        skill_distribution: dict[str, int] = {}
        errors: list[str] = []

        total_items = min(len(dataset), limit) if limit else len(dataset)

        items_batch: list[Item] = []

        for idx, row in enumerate(dataset):
            if limit and idx >= limit:
                break

            if progress_callback:
                progress_callback(idx + 1, total_items)

            try:
                item = self._convert_row(
                    row=row,
                    mapping=mapping,
                    idx=idx,
                    id_prefix=id_prefix,
                    dataset_name=dataset_name,
                    source_prefix=source_prefix,
                    default_skills=default_skills,
                )

                # LLM skill classification
                if classify_skills and skill_taxonomy and self.judge:
                    classified = self._classify_skills(item.prompt, skill_taxonomy)
                    if classified:
                        item.skills = classified

                # LLM difficulty calibration
                if calibrate and self.judge:
                    estimate = self._estimate_difficulty(item.prompt)
                    if estimate:
                        item.difficulty = estimate.difficulty
                        item.created_by = f"calibrated:{self.calibration_backend or 'llm'}"
                        item.metadata = [
                            *item.metadata,
                            ("calibration_confidence", str(estimate.confidence)),
                            ("calibration_rationale", estimate.rationale),
                        ]
                        calibrated_count += 1

                items_batch.append(item)

                # Track statistics
                total_difficulty += item.difficulty
                for skill in item.skills:
                    skill_distribution[skill] = skill_distribution.get(skill, 0) + 1

                # Batch insert
                if len(items_batch) >= batch_size:
                    self._insert_batch(items_batch)
                    imported_count += len(items_batch)
                    items_batch = []

            except Exception as e:
                error_msg = f"Error at row {idx}: {e}"
                errors.append(error_msg)
                if not skip_errors:
                    raise RuntimeError(error_msg) from e
                skipped_count += 1

        # Insert remaining items
        if items_batch:
            self._insert_batch(items_batch)
            imported_count += len(items_batch)

        duration = time.time() - start_time
        avg_difficulty = total_difficulty / imported_count if imported_count > 0 else 0.0

        return ImportResult(
            imported_count=imported_count,
            skipped_count=skipped_count,
            calibrated_count=calibrated_count,
            avg_difficulty=avg_difficulty,
            skill_distribution=skill_distribution,
            errors=errors,
            duration_secs=duration,
        )

    def _convert_row(
        self,
        row: dict[str, Any],
        mapping: FieldMapping,
        idx: int,  # noqa: ARG002 (kept for caller-side error reporting and future use)
        id_prefix: str,
        dataset_name: str,
        source_prefix: str,
        default_skills: list[str] | None,
    ) -> Item:
        """Convert a dataset row to an Item."""
        # Extract prompt (required)
        prompt = row.get(mapping.prompt_field)
        if prompt is None:
            raise ValueError(f"Prompt field '{mapping.prompt_field}' not found in row")
        prompt = str(prompt).strip()

        # Extract or generate item ID
        if mapping.id_field and mapping.id_field in row:
            item_id = str(row[mapping.id_field])
        else:
            # Generate deterministic ID from prompt
            hash_input = f"{dataset_name}:{prompt}"
            item_id = f"{id_prefix}_{hashlib.sha256(hash_input.encode()).hexdigest()[:12]}"

        # Extract skills. The skills_field carries the dataset's own
        # fine-grained skill (e.g. MATH-500's `subject` ∈ {Algebra,
        # Geometry, ...}); default_skills carries the bench-level skill
        # tag (e.g. "math"). We keep both so the cross-bench
        # calibration query `items_by_skill("math")` still picks up
        # MATH-500 items.
        per_row_skills: list[str] = []
        if mapping.skills_field and mapping.skills_field in row:
            skill_value = row[mapping.skills_field]
            if isinstance(skill_value, list):
                per_row_skills = [str(s) for s in skill_value]
            elif isinstance(skill_value, str):
                per_row_skills = [skill_value]
        if default_skills or per_row_skills:
            seen: set[str] = set()
            skills = []
            for s in [*(default_skills or []), *per_row_skills]:
                if s and s not in seen:
                    seen.add(s)
                    skills.append(s)
        else:
            skills = ["general"]

        # Extract difficulty
        difficulty = 0.0
        if mapping.difficulty_field and mapping.difficulty_field in row:
            diff_value = row[mapping.difficulty_field]
            if isinstance(diff_value, (int, float)):
                # Normalize if it looks like a level (1-5), else assume [0,1].
                difficulty = (diff_value - 1) / 4 if diff_value > 1 else float(diff_value)
            elif isinstance(diff_value, str):
                # Try to parse level string like "Level 1"
                try:
                    level = int("".join(c for c in diff_value if c.isdigit()))
                    difficulty = (level - 1) / 4
                except ValueError:
                    pass

        # Extract metadata
        metadata: list[tuple[str, str]] = []
        for meta_field in mapping.metadata_fields:
            if meta_field in row:
                value = row[meta_field]
                if value is not None:
                    metadata.append((meta_field, str(value)[:1000]))  # Limit size

        # Store answer in metadata if available
        if mapping.answer_field and mapping.answer_field in row:
            answer = row[mapping.answer_field]
            if answer is not None:
                metadata.append(("reference_answer", str(answer)[:5000]))

        # Build source string
        source = f"{source_prefix}:{dataset_name}"

        # The PyO3-bound Item.__new__ only accepts the keyword set
        # (item_id, prompt, skills, difficulty, discrimination,
        # source, created_by). Other fields (format, eval_type,
        # metadata, …) are populated by attribute assignment after
        # construction.
        item = Item(
            item_id=item_id,
            prompt=prompt,
            skills=skills,
            difficulty=difficulty,
            discrimination=1.0,
            source=source,
            created_by="import-pipeline",
        )
        item.metadata = metadata
        return item

    def _insert_batch(self, items: list[Item]) -> None:
        """Insert a batch of items into the store."""
        import contextlib  # noqa: PLC0415 (kept local to this method)

        for item in items:
            # Item might already exist; tolerate duplicate-insert errors.
            with contextlib.suppress(Exception):
                self.store.insert_item(item)

    def _estimate_difficulty(self, prompt: str) -> CalibrationEstimate | None:
        """Estimate difficulty using LLM judge."""
        if not self.judge:
            return None

        try:
            import json  # noqa: PLC0415 (kept local; module is optional path)

            formatted_prompt = DIFFICULTY_PROMPT.format(prompt=prompt)

            # Use the judge to get a response
            # This assumes JudgeRegistry has a method to call the LLM
            result = self.judge.judge(
                prompt=formatted_prompt,
                completion="",  # No completion needed for calibration
                backend=self.calibration_backend,
            )

            # Parse the response
            # The judge returns a JudgeDecision, we need to parse rationale as JSON
            if result and result.rationale:
                try:
                    data = json.loads(result.rationale)
                    return CalibrationEstimate(
                        difficulty=float(data.get("difficulty", 0.5)),
                        confidence=float(data.get("confidence", 0.5)),
                        rationale=data.get("rationale", ""),
                        factors=data.get("factors", {}),
                    )
                except json.JSONDecodeError:
                    pass

        except Exception:
            pass

        return None

    def _classify_skills(self, prompt: str, taxonomy: list[str]) -> list[str] | None:
        """Classify skills using LLM judge."""
        if not self.judge:
            return None

        try:
            import json  # noqa: PLC0415 (kept local; module is optional path)

            taxonomy_str = "\n".join(f"- {skill}" for skill in taxonomy)
            formatted_prompt = SKILL_CLASSIFICATION_PROMPT.format(
                prompt=prompt,
                taxonomy=taxonomy_str,
            )

            result = self.judge.judge(
                prompt=formatted_prompt,
                completion="",
                backend=self.calibration_backend,
            )

            if result and result.rationale:
                try:
                    data = json.loads(result.rationale)
                    skills = data.get("skills", [])
                    # Filter to only include valid skills from taxonomy
                    return [s for s in skills if s in taxonomy]
                except json.JSONDecodeError:
                    pass

        except Exception:
            pass

        return None

    def estimate_difficulty(self, item: Item) -> CalibrationEstimate | None:
        """Public method to estimate difficulty for a single item.

        Args:
            item: Item to estimate difficulty for

        Returns:
            CalibrationEstimate or None if calibration failed
        """
        return self._estimate_difficulty(item.prompt)

    def classify_skills(self, item: Item, taxonomy: list[str]) -> list[str] | None:
        """Public method to classify skills for a single item.

        Args:
            item: Item to classify
            taxonomy: List of valid skill names

        Returns:
            List of classified skills or None if classification failed
        """
        return self._classify_skills(item.prompt, taxonomy)


def import_from_huggingface(
    store: ItemStore,
    dataset_name: str,
    split: str = "train",
    **kwargs: Any,
) -> ImportResult:
    """Convenience function for importing from HuggingFace.

    Args:
        store: ItemStore to import into
        dataset_name: HuggingFace dataset name
        split: Dataset split
        **kwargs: Additional arguments passed to HuggingFaceImporter.import_dataset

    Returns:
        ImportResult with import statistics
    """
    importer = HuggingFaceImporter(store)
    return importer.import_dataset(dataset_name, split=split, **kwargs)
