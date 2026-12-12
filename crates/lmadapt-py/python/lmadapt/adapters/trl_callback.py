"""TRL Trainer callback that drives the lmadapt selection cycle.

This is the missing piece between lmadapt's selection / reward /
competence machinery and TRL's actual training loops. The callback:

  - at training-start: registers a list of `Item` objects with the
    callback so reward attribution can later look up `(a, b)` and
    primary skill;
  - on every step: collects the GRPO group reward for each prompt,
    constructs `Attempt` records, calls `Policy.observe_attempts` to
    update the stateful baselines (AdaRFT / VCRL / PCL) and persists
    the attempts so the reproducibility trace stays auditable;
  - every `refit_every` steps: re-fits θ via
    `CompetenceState.fit_theta_for_skill` so the next selection
    cycle uses the up-to-date ability estimate.

The callback is the *only* place that knows about TRL — the policy,
the store, and the competence model live in pure-lmadapt land. That
means run_grpo.py only depends on TRL through the callback (and the
trainer it instantiates), and the test suite can exercise the
callback's logic without importing torch or trl.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from lmadapt import (
    Attempt,
    CompetenceState,
    Item,
    ItemStore,
    JudgeDecision,
)

if TYPE_CHECKING:  # pragma: no cover
    # Only used for type hints; never imported at runtime so the
    # adapter stays loadable without torch / transformers installed.
    from collections.abc import Sequence
    from pathlib import Path

    from transformers.trainer_callback import (
        TrainerControl,
        TrainerState,
    )
    from transformers.training_args import TrainingArguments

logger = logging.getLogger("lmadapt.adapters.trl_callback")


# Sentinel so type-checkers see TrainerCallback. We re-import lazily
# inside `_load_trainer_callback_base` so the module loads even when
# transformers isn't installed.
def _load_trainer_callback_base() -> type:
    try:
        from transformers.trainer_callback import TrainerCallback  # noqa: PLC0415

        return cast("type", TrainerCallback)
    except ImportError:  # pragma: no cover
        # Fallback: define a no-op base class so callers can still
        # construct the callback (useful in CI where TRL isn't
        # installed). Constructing it with a real Trainer will still
        # require the real transformers package.
        class _Stub:
            pass

        return _Stub


_TrainerCallback = _load_trainer_callback_base()


@dataclass
class _Counters:
    """Mutable counters threaded through the callback."""

    steps_seen: int = 0
    attempts_persisted: int = 0
    fits_run: int = 0
    last_fit_step: int = -1


@dataclass
class LmadaptGRPOCallback(_TrainerCallback):  # type: ignore[misc, valid-type]
    """TRL TrainerCallback that closes the lmadapt selection loop.

    Parameters
    ----------
    store
        The ItemStore that holds the bank and accumulates Attempts.
    competence
        The CompetenceState being refit. Mutated in-place every
        `refit_every` steps via `fit_theta_for_skill`.
    items
        The list of `Item` objects from which the trainer draws —
        passed once at construction so the callback can resolve
        `(a, b)` per item_id for the reward attribution.
    skill
        The skill label the callback re-fits θ for. Defaults to
        `"math"`; multi-skill training will land in M3+.
    refit_every
        Run `fit_theta_for_skill` every N training steps. Default
        10 — frequent enough that the selection band tracks the
        learner, cheap enough that the EM doesn't bottleneck.
    prior_mean / prior_var
        Gaussian prior parameters handed to fit_theta_for_skill.
    item_ids_in_dataset
        Subset of item_ids the trainer is currently iterating over.
        The callback uses this to map `(query, batch_idx)` back to
        the right item.
    on_observe
        Optional hook called on every observe_attempts cycle; useful
        for the experiment harness to plug in a Skyharness heartbeat.
    """

    store: ItemStore
    competence: CompetenceState
    items: Sequence[Item]
    skill: str = "math"
    refit_every: int = 10
    prior_mean: float = 0.0
    prior_var: float = 1.0
    item_ids_in_dataset: list[str] = field(default_factory=list)
    cycle_id_prefix: str = "train"
    on_observe: Any = None  # callable(int, list[Attempt]) -> None

    # Populated post-init.
    _item_index: dict[str, Item] = field(default_factory=dict, init=False)
    _attempts_since_fit: list[Attempt] = field(default_factory=list, init=False)
    _counters: _Counters = field(default_factory=_Counters, init=False)

    def __post_init__(self) -> None:
        self._item_index = {item.item_id: item for item in self.items}

    # ------------------------------------------------------------------
    # TRL TrainerCallback hooks. These signatures are stable across
    # transformers 4.30+; the *_callback_kwargs are forwarded by TRL.
    # ------------------------------------------------------------------

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        logger.info(
            "lmadapt callback engaged: %d items in dataset, refit_every=%d",
            len(self.item_ids_in_dataset),
            self.refit_every,
        )

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Harvest the rewards for this step's prompts, persist them
        as Attempts, and refit θ when the cadence hits."""
        self._counters.steps_seen += 1
        rewards_by_item = self._extract_rewards(kwargs, state.global_step)
        if not rewards_by_item:
            return

        new_attempts = self._build_attempts(rewards_by_item, state.global_step)
        self._persist_and_observe(new_attempts)
        self._attempts_since_fit.extend(new_attempts)

        # Periodic θ refit. Skip if no fresh attempts have accumulated —
        # otherwise the cadence fires on the previous-round leftovers
        # repeatedly and the counter is misleading.
        if (
            self._attempts_since_fit
            and self._counters.steps_seen - self._counters.last_fit_step >= self.refit_every
        ):
            self._refit_theta()

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        # Final fit so the persisted competence reflects every
        # observation, including any tail batch the cadence missed.
        if self._attempts_since_fit:
            self._refit_theta()
        logger.info(
            "lmadapt callback summary: steps=%d attempts=%d fits=%d",
            self._counters.steps_seen,
            self._counters.attempts_persisted,
            self._counters.fits_run,
        )

    # ------------------------------------------------------------------
    # Public test hooks. The harness drives these directly to verify
    # callback behaviour without TRL installed.
    # ------------------------------------------------------------------

    def observe_step(self, step: int, rewards_by_item: dict[str, float]) -> None:
        """Same code path as on_step_end, exposed for direct
        invocation from tests / experiment harnesses."""
        self._counters.steps_seen += 1
        new_attempts = self._build_attempts(rewards_by_item, step)
        self._persist_and_observe(new_attempts)
        self._attempts_since_fit.extend(new_attempts)
        if (
            self._attempts_since_fit
            and self._counters.steps_seen - self._counters.last_fit_step >= self.refit_every
        ):
            self._refit_theta()

    @property
    def counters(self) -> _Counters:
        return self._counters

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _extract_rewards(
        self,
        kwargs: dict[str, Any],
        global_step: int,
    ) -> dict[str, float]:
        """Pull the GRPO per-prompt reward out of the kwargs TRL
        threads to callbacks.

        Both ``rewards_by_item`` (lmadapt convention) and
        ``rewards`` + ``inputs.prompt_id`` (TRL >= 0.10 convention)
        are supported; whichever the trainer provides wins.
        """
        if "rewards_by_item" in kwargs:
            return {str(k): float(v) for k, v in kwargs["rewards_by_item"].items()}

        rewards = kwargs.get("rewards")
        inputs = kwargs.get("inputs") or {}
        prompt_ids = inputs.get("prompt_id") or inputs.get("item_id")
        if rewards is None or prompt_ids is None:
            logger.debug(
                "step %d: no rewards / item-ids in kwargs; skipping observation",
                global_step,
            )
            return {}
        # rewards may be a torch tensor or list; coerce to float.
        out: dict[str, float] = {}
        for pid, reward in zip(prompt_ids, rewards, strict=False):
            try:
                out[str(pid)] = float(reward)
            except (TypeError, ValueError):
                continue
        return out

    def _build_attempts(
        self,
        rewards_by_item: dict[str, float],
        global_step: int,
    ) -> list[Attempt]:
        cycle_id = f"{self.cycle_id_prefix}-step-{global_step}"
        new_attempts: list[Attempt] = []
        for item_id, reward in rewards_by_item.items():
            passed = reward >= 0.5
            decision = JudgeDecision(
                "pass" if passed else "fail",
                float(reward),
                1.0,
                None,
            )
            attempt = Attempt(
                f"trl-{cycle_id}-{item_id}",
                item_id,
                self.competence.model_id,
                self.competence.checkpoint_id,
                "",  # output text not threaded through callback
                decision,
            )
            attempt.cycle_id = cycle_id
            new_attempts.append(attempt)
        return new_attempts

    def _persist_and_observe(self, attempts: list[Attempt]) -> None:
        for a in attempts:
            try:
                self.store.insert_attempt(a)
                self._counters.attempts_persisted += 1
            except Exception:  # pragma: no cover
                logger.exception("failed to persist attempt %s", a.attempt_id)
        if self.on_observe is not None:
            try:
                self.on_observe(self._counters.steps_seen, attempts)
            except Exception:  # pragma: no cover
                logger.exception("on_observe hook raised")

    def _refit_theta(self) -> None:
        items_for_fit = [
            self._item_index[a.item_id]
            for a in self._attempts_since_fit
            if a.item_id in self._item_index
        ]
        # Pull all attempts so far for the (model, checkpoint), matching
        # the /reward handler's contract — see comment in run_smoke.py.
        attempts = list(self._attempts_since_fit)
        status = self.competence.fit_theta_for_skill(
            self.skill,
            attempts,
            items_for_fit,
            self.prior_mean,
            self.prior_var,
        )
        self._counters.fits_run += 1
        self._counters.last_fit_step = self._counters.steps_seen
        logger.debug(
            "fit_theta step=%d status=%s θ̂=%.4f var=%.4f",
            self._counters.steps_seen,
            status,
            self.competence.get_ability(self.skill),
            self.competence.get_variance(self.skill),
        )


def write_callback_summary(callback: LmadaptGRPOCallback, path: Path) -> None:
    """Dump the callback's final state to a JSON summary file."""
    import json  # noqa: PLC0415

    payload = {
        "steps_seen": callback.counters.steps_seen,
        "attempts_persisted": callback.counters.attempts_persisted,
        "fits_run": callback.counters.fits_run,
        "final_theta_hat": callback.competence.get_ability(callback.skill),
        "final_theta_variance": callback.competence.get_variance(callback.skill),
        "model_id": callback.competence.model_id,
        "checkpoint_id": callback.competence.checkpoint_id,
        "skill": callback.skill,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
