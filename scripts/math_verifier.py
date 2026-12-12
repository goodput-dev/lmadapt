"""Answer-extraction reward function for math benchmarks.

Used by `scripts/run_grpo.py` as the GRPO verifier and reusable from
any other reward path (DPO, lm-eval scoring) that wants to score
math completions against ground truth.

What it handles
- GSM8K format: ground-truth answer is the final ``#### <number>``
  line; model is expected to emit the same form.
- MATH-500 / hendrycks/math format: ground-truth is wrapped in
  ``\\boxed{...}`` inside the reference solution.
- AIME / generic: bare integer answers at the end of the completion.

What it does NOT handle
- Symbolic verification (e.g., ``2x+3`` equivalent to ``3+2x``).
  The reward function is a strict-equality check on the *extracted*
  answer string after light normalisation (whitespace strip, sign
  collapse, optional comma removal). Paper 1's anchor experiment is
  on numeric-answer math, where this matches the conventional
  GRPO-on-MATH practice; symbolic equivalence is M3+.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_GSM8K_FINAL_RE = re.compile(r"####\s*(.+?)\s*$", re.MULTILINE)
_TRAILING_NUMBER_RE = re.compile(
    r"""
    (?:final\s+answer\s*[:\-=]?\s*)?     # optional 'Final Answer:' lead-in
    (-?\d{1,12}(?:[.,]\d+)?(?:/\d+)?)    # signed int / decimal / fraction
    \s*[.)\]]?                            # trailing punctuation
    \s*$                                  # at end of string
    """,
    re.IGNORECASE | re.VERBOSE,
)


def extract_answer(text: str) -> str | None:
    """Pull the best-guess final answer out of `text`.

    Tries (in order):
      1. ``\\boxed{...}`` (MATH-style).
      2. ``#### …`` final line (GSM8K-style).
      3. Trailing number at the end of the completion (AIME / generic).

    Returns ``None`` if none of the patterns match.
    """
    if not text:
        return None

    # Prefer the *last* boxed expression — chain-of-thought often
    # has multiple intermediate boxes.
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _normalise(boxed[-1])

    gsm = _GSM8K_FINAL_RE.findall(text)
    if gsm:
        return _normalise(gsm[-1])

    tail = _TRAILING_NUMBER_RE.search(text.strip())
    if tail:
        return _normalise(tail.group(1))

    return None


def _normalise(answer: str) -> str:
    """Light normalisation for string comparison."""
    s = answer.strip()
    # Strip surrounding $ … $ that often wraps MATH answers.
    if s.startswith("$") and s.endswith("$") and len(s) > 1:
        s = s[1:-1].strip()
    # Collapse signs like '+5' / '-0' to canonical form.
    s = s.replace(",", "")  # 1,000 → 1000
    s = s.replace(" ", "")
    return s


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------


def grade_completion(completion: str, reference: str) -> float:
    """1.0 if the extracted answer matches the reference, else 0.0."""
    ext = extract_answer(completion)
    ref = extract_answer(reference) or _normalise(reference)
    if ext is None or ref is None:
        return 0.0
    return 1.0 if ext == ref else 0.0


def grade_batch(
    completions: Iterable[str],
    references: Iterable[str],
) -> list[float]:
    """Batch helper for TRL-style reward functions."""
    return [
        grade_completion(c, r) for c, r in zip(completions, references, strict=True)
    ]


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def main() -> int:
    import sys  # noqa: PLC0415

    if len(sys.argv) < 3:
        print(
            "usage: python -m math_verifier <completion> <reference>",
            file=sys.stderr,
        )
        return 2
    completion, reference = sys.argv[1], sys.argv[2]
    score = grade_completion(completion, reference)
    print(f"score={score:.1f} extracted={extract_answer(completion)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
