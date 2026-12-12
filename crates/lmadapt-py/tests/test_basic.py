"""Basic tests for lmadapt Python bindings."""

import os
import tempfile

import pytest


def test_import():
    """Test that the module can be imported."""
    import lmadapt

    assert hasattr(lmadapt, "__version__")
    assert hasattr(lmadapt, "ItemStore")
    assert hasattr(lmadapt, "SelectionPolicy")
    assert hasattr(lmadapt, "JudgeRegistry")


def test_item_creation():
    """Test creating an Item."""
    from lmadapt import Item

    item = Item(
        item_id="test_001",
        prompt="What is 2 + 2?",
        skills=["arithmetic", "addition"],
        difficulty=0.5,
    )

    assert item.item_id == "test_001"
    assert item.prompt == "What is 2 + 2?"
    assert item.skills == ["arithmetic", "addition"]
    assert item.difficulty == 0.5


def test_item_store_temp():
    """Test creating a temporary in-memory store."""
    from lmadapt import Item, ItemStore

    store = ItemStore.open_temp()
    assert store.count_items() == 0

    # Insert an item
    item = Item(
        item_id="test_001",
        prompt="What is 2 + 2?",
        skills=["arithmetic"],
    )
    store.insert_item(item)
    assert store.count_items() == 1

    # Retrieve the item
    retrieved = store.get_item("test_001")
    assert retrieved is not None
    assert retrieved.item_id == "test_001"
    assert retrieved.prompt == "What is 2 + 2?"


def test_item_store_persistence():
    """Test that items persist to disk."""
    from lmadapt import Item, ItemStore

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")

        # Create and populate store
        store = ItemStore.open(db_path)
        item = Item(
            item_id="persist_001",
            prompt="Persistent item",
            skills=["test"],
        )
        store.insert_item(item)
        store.flush()
        del store

        # Reopen and verify
        store2 = ItemStore.open(db_path)
        assert store2.count_items() == 1
        retrieved = store2.get_item("persist_001")
        assert retrieved is not None
        assert retrieved.prompt == "Persistent item"


def test_competence_state():
    """Test competence state operations."""
    from lmadapt import ItemStore

    store = ItemStore.open_temp()

    # Get or create competence
    competence = store.get_competence("test-model", "step-100")
    assert competence.model_id == "test-model"
    assert competence.checkpoint_id == "step-100"

    # Update skill
    competence.update_skill("arithmetic", 0.5, 0.1, 10)
    assert competence.get_ability("arithmetic") == 0.5
    assert competence.get_variance("arithmetic") == pytest.approx(0.1)


def test_selection_policy():
    """Test selection policy creation and configuration."""
    from lmadapt import SelectionPolicy

    policy = SelectionPolicy()
    assert policy.frontier_band == pytest.approx((0.3, 0.7))

    # Configure mixture
    policy = policy.with_mixture(0.6, 0.2, 0.2)
    assert policy.mixture == pytest.approx((0.6, 0.2, 0.2))


def test_selection():
    """Test item selection."""
    from lmadapt import Item, ItemStore, SelectionPolicy

    store = ItemStore.open_temp()

    # Add some items
    for i in range(10):
        item = Item(
            item_id=f"item_{i:03d}",
            prompt=f"Question {i}",
            skills=["skill_a"],
            difficulty=i / 10.0,
        )
        store.insert_item(item)

    competence = store.get_competence("test-model", "step-100")
    policy = SelectionPolicy().with_seed(42)

    result = policy.select(store, competence, batch_size=5)
    assert len(result) == 5
    assert result.count() == 5


def test_judge_registry_mock():
    """Test mock judge registry."""
    from lmadapt import JudgeRegistry

    judge = JudgeRegistry.mock()
    assert "mock" in judge.available_backends()

    decision = judge.score("What is 2+2?", "4")
    assert decision.score >= 0.0
    assert decision.score <= 1.0


def test_judge_decision():
    """Test JudgeDecision creation."""
    from lmadapt import JudgeDecision

    decision = JudgeDecision("pass", 0.9, 0.95, "Correct answer")
    assert decision.decision == "pass"
    assert decision.score == pytest.approx(0.9)
    assert decision.confidence == pytest.approx(0.95)
    assert decision.rationale == "Correct answer"

    # Static constructors
    pass_decision = JudgeDecision.pass_decision(1.0, 0.99)
    assert pass_decision.decision == "pass"

    fail_decision = JudgeDecision.fail_decision(0.0, 0.99)
    assert fail_decision.decision == "fail"


def test_attempt_recording():
    """Test recording attempts."""
    from lmadapt import Attempt, Item, ItemStore, JudgeDecision

    store = ItemStore.open_temp()

    # Add an item
    item = Item(
        item_id="item_001",
        prompt="What is 2+2?",
        skills=["arithmetic"],
    )
    store.insert_item(item)

    # Record an attempt
    decision = JudgeDecision.pass_decision(1.0, 0.99)
    attempt = Attempt(
        attempt_id="attempt_001",
        item_id="item_001",
        model_id="test-model",
        checkpoint_id="step-100",
        output="4",
        decision=decision,
    )
    store.insert_attempt(attempt)

    assert store.count_attempts() == 1

    # Retrieve
    retrieved = store.get_attempt("attempt_001")
    assert retrieved is not None
    assert retrieved.output == "4"
    assert retrieved.passed()


def test_items_by_skill():
    """Test querying items by skill."""
    from lmadapt import Item, ItemStore

    store = ItemStore.open_temp()

    # Add items with different skills
    for i in range(5):
        item = Item(
            item_id=f"math_{i}",
            prompt=f"Math question {i}",
            skills=["math", "arithmetic"],
        )
        store.insert_item(item)

    for i in range(3):
        item = Item(
            item_id=f"code_{i}",
            prompt=f"Coding question {i}",
            skills=["coding", "python"],
        )
        store.insert_item(item)

    math_items = store.items_by_skill("math")
    assert len(math_items) == 5

    code_items = store.items_by_skill("coding")
    assert len(code_items) == 3


def test_db_stats():
    """Test database statistics."""
    from lmadapt import Item, ItemStore

    store = ItemStore.open_temp()

    for i in range(10):
        item = Item(
            item_id=f"item_{i}",
            prompt=f"Question {i}",
            skills=["test"],
        )
        store.insert_item(item)

    stats = store.stats()
    assert stats.items_count == 10
    assert stats.attempts_count == 0
