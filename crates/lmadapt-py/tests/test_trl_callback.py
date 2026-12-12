"""Tests for the LmadaptGRPOCallback that avoid the TRL / torch deps.

The harness drives the callback's public ``observe_step`` method
directly so the closed-loop behaviour (persist Attempts, refit θ on
cadence, final summary) is verified without needing transformers in
the test environment.
"""

from __future__ import annotations

from lmadapt import CompetenceState, Item, ItemStore
from lmadapt.adapters.trl_callback import (
    LmadaptGRPOCallback,
    write_callback_summary,
)


def _seed_bank(store: ItemStore, n: int = 20) -> list[Item]:
    items: list[Item] = []
    for i in range(n):
        item = Item(f"q-{i:02d}", f"prompt {i}", ["math"])
        item.difficulty = -1.0 + 0.2 * (i % 10)
        item.discrimination = 1.0
        store.insert_item(item)
        items.append(item)
    return items


def test_callback_persists_attempts_and_refits_on_cadence() -> None:
    store = ItemStore.open_temp()
    items = _seed_bank(store, n=12)
    competence = CompetenceState("test-model", "step-0")
    callback = LmadaptGRPOCallback(
        store=store,
        competence=competence,
        items=items,
        skill="math",
        refit_every=3,
    )

    # Five "steps" of training, alternating pass/fail reward signals.
    for step in range(5):
        rewards = {f"q-{i:02d}": (1.0 if (i + step) % 2 == 0 else 0.0) for i in range(6)}
        callback.observe_step(step, rewards)

    assert callback.counters.steps_seen == 5
    assert callback.counters.attempts_persisted == 5 * 6
    # refit_every=3 → fits at steps 3 (steps_seen=3) and step 5+ won't fire
    # again until step 6, so 1 fit by step 5.
    assert callback.counters.fits_run >= 1
    # θ̂ should be finite and the skill record should exist.
    estimate = competence.get_ability("math")
    assert isinstance(estimate, float)


def test_callback_skips_when_no_rewards_provided() -> None:
    store = ItemStore.open_temp()
    items = _seed_bank(store, n=4)
    competence = CompetenceState("test-model", "step-0")
    callback = LmadaptGRPOCallback(
        store=store,
        competence=competence,
        items=items,
        skill="math",
        refit_every=2,
    )
    callback.observe_step(0, {})  # empty
    callback.observe_step(1, {})  # empty
    assert callback.counters.steps_seen == 2
    assert callback.counters.attempts_persisted == 0
    assert callback.counters.fits_run == 0


def test_callback_on_observe_hook_runs_after_each_step() -> None:
    store = ItemStore.open_temp()
    items = _seed_bank(store, n=4)
    competence = CompetenceState("test-model", "step-0")
    observed: list[tuple[int, int]] = []

    def hook(step: int, attempts: list) -> None:  # type: ignore[type-arg]
        observed.append((step, len(attempts)))

    callback = LmadaptGRPOCallback(
        store=store,
        competence=competence,
        items=items,
        skill="math",
        refit_every=100,
        on_observe=hook,
    )
    for step in range(3):
        rewards = {f"q-{i:02d}": 1.0 for i in range(2)}
        callback.observe_step(step, rewards)
    assert observed == [(1, 2), (2, 2), (3, 2)]


def test_write_callback_summary_round_trips(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    store = ItemStore.open_temp()
    items = _seed_bank(store, n=4)
    competence = CompetenceState("test-model", "step-0")
    callback = LmadaptGRPOCallback(
        store=store,
        competence=competence,
        items=items,
        skill="math",
        refit_every=1,
    )
    rewards = {f"q-{i:02d}": 1.0 for i in range(4)}
    callback.observe_step(0, rewards)

    summary_path = tmp_path / "summary.json"
    write_callback_summary(callback, summary_path)
    payload = json.loads(summary_path.read_text())
    assert payload["steps_seen"] == 1
    assert payload["attempts_persisted"] == 4
    assert payload["model_id"] == "test-model"
    assert payload["skill"] == "math"
    assert isinstance(payload["final_theta_hat"], float)
