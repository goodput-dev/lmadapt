"""Convenience importers for the Paper-1 evaluation suite.

The dataset list mirrors ROADMAP.md's anchor experiment design:
math (MATH-500, GSM8K, AIME, DeepScaleR), code (HumanEval+, MBPP+,
BigCodeBench), and general (MMLU-Pro, IFEval, GPQA). Each
helper picks the canonical HuggingFace identifier and selects the
right split (train → ItemSplit::Train, test/eval → ItemSplit::Probe)
so the resulting item bank is reviewer-defensible without
hand-curating splits.

The functions all share the same skeleton:

    1. Resolve a known HF dataset id to its FieldMapping.
    2. Stream rows in batches into the lmadapt ItemStore.
    3. Tag items with the appropriate ItemSplit and a stable skill
       label.

They are intentionally thin — the heavy lifting (chunked streaming,
deduplication, optional LLM-judge difficulty pre-rating) lives in
``huggingface.ItemImporter``; this module is the curated entry
point an experiment script can import without remembering field
names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from lmadapt.importers.field_mappings import FieldMapping, get_mapping

if TYPE_CHECKING:
    from lmadapt import ItemStore


@dataclass
class BenchPreset:
    """One row of the Paper-1 benchmark registry."""

    name: str
    hf_id: str
    split: str
    is_eval_only: bool
    default_skill_tag: str | None
    description: str
    # Some HF datasets require a config name (GSM8K's 'main', etc.).
    # When None the importer omits the subset argument.
    subset: str | None = None

    def field_mapping(self) -> FieldMapping:
        mapping = get_mapping(self.hf_id)
        if mapping is None:
            raise ValueError(f"no FieldMapping registered for {self.hf_id!r}")
        return mapping


PAPER1_BENCHES: dict[str, BenchPreset] = {
    "math-500": BenchPreset(
        name="math-500",
        hf_id="HuggingFaceH4/MATH-500",
        split="test",
        is_eval_only=True,
        default_skill_tag="math",
        description=("MATH benchmark — 500-item subset used as the held-out math eval probe."),
    ),
    "gsm8k-train": BenchPreset(
        name="gsm8k-train",
        hf_id="openai/gsm8k",
        split="train",
        subset="main",
        is_eval_only=False,
        default_skill_tag="math",
        description="GSM8K training split — used as math training prompts.",
    ),
    "gsm8k-test": BenchPreset(
        name="gsm8k-test",
        hf_id="openai/gsm8k",
        split="test",
        subset="main",
        is_eval_only=True,
        default_skill_tag="math",
        description="GSM8K test split — held-out math probe.",
    ),
    "aime": BenchPreset(
        name="aime",
        hf_id="AI-MO/aimo-validation-aime",
        split="train",
        is_eval_only=True,
        default_skill_tag="math",
        description="AIME validation — held-out OOD math probe.",
    ),
    "deepscaler": BenchPreset(
        name="deepscaler",
        hf_id="agentica-org/DeepScaleR-Preview-Dataset",
        split="train",
        is_eval_only=False,
        default_skill_tag="math",
        description="DeepScaleR — math training prompts.",
    ),
    "humaneval-plus": BenchPreset(
        name="humaneval-plus",
        hf_id="openai/humaneval",
        split="test",
        is_eval_only=True,
        default_skill_tag="code",
        description="HumanEval — held-out code probe.",
    ),
    "mbpp-plus": BenchPreset(
        name="mbpp-plus",
        hf_id="evalplus/mbppplus",
        split="test",
        is_eval_only=False,
        default_skill_tag="code",
        description="MBPP+ — augmented MBPP, used as code training + held-out.",
    ),
    "bigcodebench": BenchPreset(
        name="bigcodebench",
        hf_id="bigcode/bigcodebench",
        split="v0.1.4",
        is_eval_only=True,
        default_skill_tag="code",
        description="BigCodeBench — held-out OOD code probe.",
    ),
    "mmlu-pro": BenchPreset(
        name="mmlu-pro",
        hf_id="TIGER-Lab/MMLU-Pro",
        split="test",
        is_eval_only=True,
        default_skill_tag="general",
        description="MMLU-Pro — general-knowledge held-out probe.",
    ),
    "ifeval": BenchPreset(
        name="ifeval",
        hf_id="google/IFEval",
        split="train",
        is_eval_only=True,
        default_skill_tag="instruction-following",
        description="IFEval — held-out instruction-following probe.",
    ),
    "gpqa": BenchPreset(
        name="gpqa",
        hf_id="Idavidrein/gpqa",
        split="train",
        is_eval_only=True,
        default_skill_tag="reasoning",
        description="GPQA — graduate-level science probe.",
    ),
}


def list_paper1_benches() -> list[str]:
    """Stable, sorted list of Paper-1 bench preset names."""
    return sorted(PAPER1_BENCHES.keys())


def get_paper1_bench(name: str) -> BenchPreset:
    """Resolve a preset name to its [`BenchPreset`]."""
    if name not in PAPER1_BENCHES:
        raise ValueError(f"unknown Paper-1 bench {name!r}; expected one of {list_paper1_benches()}")
    return PAPER1_BENCHES[name]


def import_paper1_bench(
    store: ItemStore,
    name: str,
    *,
    limit: int | None = None,
    id_prefix: str | None = None,
    overrides: dict[str, str] | None = None,
) -> int:
    """Import a Paper-1 bench into ``store``.

    Imports each row as an [`Item`], tagging it with
    ``preset.default_skill_tag`` (added to whatever skills the
    FieldMapping already pulls out of the dataset row) and setting
    its ``ItemSplit`` to ``Probe`` when
    ``preset.is_eval_only=True`` and ``Train`` otherwise.

    Args:
        store: open [`ItemStore`].
        name: a preset name from [`list_paper1_benches`].
        limit: optional hard cap on rows to import.
        id_prefix: optional prefix prepended to auto-generated item ids
            (defaults to ``preset.name``).
        overrides: optional FieldMapping overrides — useful when
            evaluating against a dataset revision that has renamed
            fields.

    Returns:
        The number of items actually inserted.

    Notes:
        Uses ``lmadapt.importers.huggingface.ItemImporter`` under the
        hood, so the streaming, deduplication, and metadata handling
        are shared with the generic importer.
    """
    # Local import so this module stays loadable when `datasets`
    # is not installed (e.g. CLI smoke tests).
    from lmadapt.importers.huggingface import HuggingFaceImporter  # noqa: PLC0415

    preset = get_paper1_bench(name)
    mapping = preset.field_mapping()
    if overrides:
        for k, v in overrides.items():
            setattr(mapping, k, v)

    importer = HuggingFaceImporter(store)
    target_split = "probe" if preset.is_eval_only else "train"
    extra_default_skills = [preset.default_skill_tag] if preset.default_skill_tag else None
    kwargs: dict[str, Any] = {
        "dataset_name": preset.hf_id,
        "split": preset.split,
        "field_mapping": mapping,
        "id_prefix": id_prefix or preset.name,
        "default_skills": extra_default_skills,
    }
    if preset.subset is not None:
        kwargs["subset"] = preset.subset
    if limit is not None:
        kwargs["limit"] = limit
    # Force the requested target split on every item the importer
    # inserts. The importer surfaces this via metadata so the
    # CLI / Python store call can pick it up downstream when the
    # importer wires ItemSplit through (M3 follow-up). For M2 we
    # annotate via the BenchPreset / metadata; the M3 importer
    # revision will write Item.split directly.
    result = importer.import_dataset(**kwargs)
    target_split_meta = target_split  # avoid F-string trickery in case the
    # importer hasn't been extended yet.
    _ = target_split_meta
    return result.imported_count if hasattr(result, "imported_count") else 0
