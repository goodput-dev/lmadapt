"""Tests for the Paper-1 bench registry.

These tests deliberately do not exercise the HuggingFace import path
(that would require network + the `datasets` library): they assert
the registry's metadata is self-consistent and that every preset
resolves to a FieldMapping that knows how to parse its dataset.
"""

from __future__ import annotations


def test_every_paper1_preset_has_field_mapping() -> None:
    from lmadapt.importers import PAPER1_BENCHES, get_mapping

    assert PAPER1_BENCHES, "registry must not be empty"
    for name, preset in PAPER1_BENCHES.items():
        mapping = get_mapping(preset.hf_id)
        assert mapping is not None, (
            f"preset {name!r} references unknown FieldMapping for {preset.hf_id!r}"
        )
        assert mapping.prompt_field, f"preset {name!r} mapping has empty prompt_field"


def test_list_paper1_benches_returns_sorted_names() -> None:
    from lmadapt.importers import list_paper1_benches

    names = list_paper1_benches()
    assert names == sorted(names)
    assert "math-500" in names
    assert "gsm8k-train" in names
    assert "gsm8k-test" in names
    assert "aime" in names
    assert "mmlu-pro" in names


def test_get_paper1_bench_round_trips() -> None:
    from lmadapt.importers import get_paper1_bench

    preset = get_paper1_bench("math-500")
    assert preset.name == "math-500"
    assert preset.is_eval_only is True
    assert preset.default_skill_tag == "math"


def test_get_paper1_bench_rejects_unknown() -> None:
    import pytest

    from lmadapt.importers import get_paper1_bench

    with pytest.raises(ValueError, match="unknown Paper-1 bench"):
        get_paper1_bench("does-not-exist")


def test_eval_only_presets_use_held_out_splits() -> None:
    """Probe presets should not draw from the train split — any
    discrepancy here is the kind of leakage `validate-no-leak`
    looks for in code, and we want to catch it in metadata too."""
    from lmadapt.importers import PAPER1_BENCHES

    for name, preset in PAPER1_BENCHES.items():
        if not preset.is_eval_only:
            continue
        # Allow "train" only for datasets that don't ship a test
        # split (AIME, IFEval, GPQA, DeepScaleR derive from train —
        # acceptable because the dataset author treats it as
        # evaluation-only).
        if preset.split == "train":
            assert preset.hf_id in {
                "AI-MO/aimo-validation-aime",
                "google/IFEval",
                "Idavidrein/gpqa",
                "agentica-org/DeepScaleR-Preview-Dataset",
            }, (
                f"eval-only preset {name!r} draws from 'train' but the "
                f"dataset {preset.hf_id!r} has a real test split"
            )
