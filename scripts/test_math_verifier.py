"""Tests for the math answer-extraction reward function.

Lives next to math_verifier.py so pytest can pick it up via the
top-level pytest config (pyproject.toml conftest), and also so
copy-pasting the verifier into a fresh experiment script picks up
the tests alongside.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from math_verifier import extract_answer, grade_batch, grade_completion  # noqa: E402


def test_extract_boxed_picks_last_match() -> None:
    text = r"First box \boxed{12}, second box \boxed{42}."
    assert extract_answer(text) == "42"


def test_extract_gsm8k_final_line() -> None:
    text = "Step 1: …\nStep 2: …\n#### 137"
    assert extract_answer(text) == "137"


def test_extract_trailing_number_with_lead_in() -> None:
    text = "After lots of reasoning, Final Answer: -3"
    assert extract_answer(text) == "-3"


def test_extract_returns_none_on_garbage() -> None:
    assert extract_answer("the answer is somewhere") is None
    assert extract_answer("") is None


def test_normalisation_strips_money_and_commas() -> None:
    assert extract_answer(r"the boxed: \boxed{$1,234$}") == "1234"


def test_grade_completion_pass_and_fail() -> None:
    assert grade_completion(r"… \boxed{42}", "42") == 1.0
    assert grade_completion(r"… \boxed{7}", "42") == 0.0
    # Unparseable → 0.0 (don't silently reward).
    assert grade_completion("nothing to extract", "42") == 0.0


def test_grade_batch_zips_strict() -> None:
    completions = [r"\boxed{1}", r"\boxed{2}", "Final Answer: 3"]
    references = ["1", "0", "3"]
    assert grade_batch(completions, references) == [1.0, 0.0, 1.0]
