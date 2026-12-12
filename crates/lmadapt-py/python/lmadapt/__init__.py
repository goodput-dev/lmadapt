"""lmadapt - Adaptive task selection for LLM training and evaluation.

This package provides high-performance adaptive task selection using Item Response
Theory (IRT) for LLM training and evaluation workflows. It integrates with popular
frameworks like TRL, OpenRLHF, and Axolotl.

Example usage:

    from lmadapt import ItemStore, SelectionPolicy, Item

    # Open or create a database
    store = ItemStore.open("./lmadapt.db")

    # Create and insert items
    item = Item(
        item_id="math_001",
        prompt="What is 2 + 2?",
        skills=["arithmetic", "addition"],
        difficulty=0.5,
    )
    store.insert_item(item)

    # Get or create competence state for a model
    competence = store.get_competence("llama-3.1-8b", "step-1000")

    # Create a selection policy
    policy = SelectionPolicy()
    policy = policy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)

    # Select a batch of items
    result = policy.select(store, competence, batch_size=100)
    print(f"Selected {len(result)} items")
"""

from typing import Any

from lmadapt._lmadapt_native import (
    Attempt,
    CompetenceState,
    DbStats,
    # Types
    Item,
    # Store
    ItemStore,
    ItemUpdate,
    JudgeDecision,
    # Judge
    JudgeRegistry,
    # Selection
    SelectionPolicy,
    SelectionResult,
    SkillEstimate,
    # Version
    __version__,
)

__all__ = [
    "Attempt",
    "CompetenceState",
    "DbStats",
    # Types
    "Item",
    # Store
    "ItemStore",
    "ItemUpdate",
    "JudgeDecision",
    # Judge
    "JudgeRegistry",
    # Selection
    "SelectionPolicy",
    "SelectionResult",
    "SkillEstimate",
    # Version
    "__version__",
    "adapters",
    # Submodules
    "importers",
]


# Lazy imports for optional submodules; deferred so that importing `lmadapt`
# does not require optional deps (trl, datasets, etc.) to be installed.
def __getattr__(name: str) -> Any:
    if name == "importers":
        from lmadapt import importers  # noqa: PLC0415 (lazy by design)

        return importers
    if name == "adapters":
        from lmadapt import adapters  # noqa: PLC0415 (lazy by design)

        return adapters
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
