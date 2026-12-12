#!/usr/bin/env python3
"""GRPO training entrypoint wired to lmadapt.

This is the real-training counterpart of ``scripts/run_smoke.py``.
It uses TRL's :class:`trl.GRPOTrainer` to update a target LLM on a
prompt pool that lmadapt selects, scores completions with the math
verifier, and updates the per-skill ability estimate via
:class:`lmadapt.adapters.LmadaptGRPOCallback`.

Modes
-----

``--smoke``
    Uses tiny defaults (a ~1.5B target model, ``--max-steps 5``,
    a 50-prompt synthetic bank) so the orchestration path is
    exercised on real hardware in roughly a minute. Used by the
    Skyharness ``sweep.smoke.yaml`` once the user is ready to drive
    a real vast.ai instance with real GRPO.

Real training (the default mode)
    Drives a Qwen2.5-Math-1.5B-Instruct GRPO run on GSM8K-train
    (default ``--bank-name gsm8k-train``) for ``--max-steps``
    optimisation steps with selection from the configured policy.

Required deps
-------------

The script defers ``import torch`` and ``import trl`` until run-time
so it stays importable on a CI runner without GPU. Install the
dependencies in your venv before launching:

    pip install "torch>=2.4" "transformers>=4.46" "trl>=0.13" \
                "accelerate>=1.0" "datasets>=3"

(or use the Docker image pinned by the ``sweep.example.yaml``).

Usage
-----

    python scripts/run_grpo.py \\
        --model Qwen/Qwen2.5-Math-1.5B-Instruct \\
        --bank-name gsm8k-train \\
        --policy frontier-mixture \\
        --max-steps 200 \\
        --output-dir runs/grpo-frontier-seed-0

The script writes:
- ``runs/.../callback-summary.json`` — lmadapt counters + final θ̂.
- ``runs/.../selection-trace.jsonl`` — per-call SelectionPolicy trace.
- ``runs/.../trainer_state.json`` — TRL's native trainer state.
- ``runs/.../config.json`` — the resolved CLI args.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lmadapt import (
    CompetenceState,
    Item,
    ItemStore,
    SelectionPolicy,
)
from lmadapt.adapters.trl_callback import LmadaptGRPOCallback, write_callback_summary

logger = logging.getLogger("scripts.run_grpo")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclass
class GrpoConfig:
    model: str
    bank_name: str
    policy: str
    max_steps: int
    output_dir: str
    batch_size: int
    learning_rate: float
    seed: int
    skill: str
    refit_every: int
    bank_limit: int | None
    smoke: bool
    db_path: str | None
    bank_size_smoke: int
    # Paper-1 anchor mode: read the bank from a panel-calibrated DB
    # so the trainer sees items with non-zero (a, b). When set, the
    # `--bank-name` / HF-import code path is skipped.
    calibrated_db: str | None


def parse_args(argv: list[str] | None = None) -> GrpoConfig:
    parser = argparse.ArgumentParser(
        description="lmadapt GRPO training entrypoint (TRL-based)."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument(
        "--bank-name",
        default="gsm8k-train",
        help="Paper-1 preset name (see lmadapt.importers.list_paper1_benches).",
    )
    parser.add_argument(
        "--policy",
        default="frontier-mixture",
        help=(
            "Selection policy. Only frontier-mixture is currently wired to "
            "the Python SelectionPolicy; other names fall back to it with a "
            "warning. The CLI's `lmadapt select --policy ...` flag has the "
            "full registry."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--output-dir", default="runs/grpo-run")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skill", default="math")
    parser.add_argument("--refit-every", type=int, default=10)
    parser.add_argument(
        "--bank-limit",
        type=int,
        default=None,
        help="Cap on the number of bank items loaded from --bank-name.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a tiny model/bank/step-count so the run completes in <2 min.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Persistent sled DB path (default: ephemeral open_temp).",
    )
    parser.add_argument(
        "--bank-size-smoke",
        type=int,
        default=50,
        help="Smoke-mode synthetic bank size when no HF dataset is loaded.",
    )
    parser.add_argument(
        "--calibrated-db",
        default=None,
        help=(
            "Path to a sled DB containing items with calibrated (a, b) — "
            "typically the panel.db produced by `scripts/run_panel.py` + "
            "`lmadapt-cli calibrate-mmle`. When set, items are read from "
            "this DB instead of being re-imported from HuggingFace, and "
            "the SelectionPolicy ranks them at training start."
        ),
    )
    args = parser.parse_args(argv)
    return GrpoConfig(
        model=args.model if not args.smoke else "sshleifer/tiny-gpt2",
        bank_name=args.bank_name,
        policy=args.policy,
        max_steps=args.max_steps if not args.smoke else 5,
        output_dir=args.output_dir,
        batch_size=args.batch_size if not args.smoke else 2,
        learning_rate=args.learning_rate,
        seed=args.seed,
        skill=args.skill,
        refit_every=args.refit_every if not args.smoke else 2,
        bank_limit=args.bank_limit,
        smoke=args.smoke,
        db_path=args.db_path,
        bank_size_smoke=args.bank_size_smoke,
        calibrated_db=args.calibrated_db,
    )


# ---------------------------------------------------------------------------
# Bank + dataset setup
# ---------------------------------------------------------------------------


def _seed_synthetic_bank(
    store: ItemStore, *, size: int, skill: str, rng_seed: int
) -> list[Item]:
    """Synthetic fallback for --smoke when no HF dataset is wired."""
    import random  # noqa: PLC0415

    rng = random.Random(rng_seed)
    items: list[Item] = []
    for i in range(size):
        item_id = f"smoke-{i:04d}"
        # Pretend each prompt is "what is N + M?" so the verifier
        # has a concrete reference to compare against.
        a, b = rng.randint(1, 50), rng.randint(1, 50)
        prompt = f"What is {a} + {b}?\nFinal answer: "
        reference = f"{a + b}"
        item = Item(item_id, prompt, [skill])
        item.difficulty = rng.uniform(-1.5, 1.5)
        item.discrimination = rng.uniform(0.6, 1.6)
        item.metadata = [("reference", reference)]
        store.insert_item(item)
        items.append(item)
    return items


def _load_bank_from_paper1_preset(
    store: ItemStore,
    *,
    bank_name: str,
    limit: int | None,
    skill: str,
) -> list[Item]:
    """Resolve the Paper-1 preset to its FieldMapping and stream rows
    into `store`. Returns the list of `Item` objects the trainer can
    iterate over."""
    from lmadapt.importers import get_paper1_bench, import_paper1_bench  # noqa: PLC0415

    preset = get_paper1_bench(bank_name)
    n = import_paper1_bench(store, bank_name, limit=limit)
    logger.info("imported %d rows from preset %s (%s)", n, bank_name, preset.hf_id)

    # The importer doesn't return the items themselves — we re-fetch
    # everything the store knows about under the default skill tag.
    item_ids: list[str] = store.items_by_skill(skill)
    items: list[Item] = []
    for iid in item_ids:
        item = store.get_item(iid)
        if item is not None:
            items.append(item)
    return items


def _load_bank_from_calibrated_db(
    store: ItemStore, *, skill: str, limit: int | None
) -> list[Item]:
    """Read items (with their calibrated `(a, b)` already populated)
    out of a panel-calibrated DB. The trainer-side store is the same
    sled DB instance, so attempts persisted during training accumulate
    next to the calibration history — `validate-no-leak` then audits
    the full closed loop in one place.
    """
    item_ids = store.items_by_skill(skill)
    items: list[Item] = []
    for iid in item_ids:
        if limit is not None and len(items) >= limit:
            break
        item = store.get_item(iid)
        if item is not None:
            items.append(item)
    return items


def build_bank(cfg: GrpoConfig, store: ItemStore) -> list[Item]:
    if cfg.smoke:
        logger.info("smoke mode: seeding %d synthetic items", cfg.bank_size_smoke)
        return _seed_synthetic_bank(
            store,
            size=cfg.bank_size_smoke,
            skill=cfg.skill,
            rng_seed=cfg.seed,
        )
    if cfg.calibrated_db is not None:
        logger.info("loading calibrated bank from %s", cfg.calibrated_db)
        return _load_bank_from_calibrated_db(
            store, skill=cfg.skill, limit=cfg.bank_limit
        )
    return _load_bank_from_paper1_preset(
        store,
        bank_name=cfg.bank_name,
        limit=cfg.bank_limit,
        skill=cfg.skill,
    )


# ---------------------------------------------------------------------------
# Reward function
# ---------------------------------------------------------------------------


def make_reward_fn(items: list[Item]) -> Any:
    """Return a TRL-compatible reward function (signature
    ``(prompts, completions, **kwargs) -> list[float]``).

    Looks up each prompt's reference answer via the corresponding
    item's metadata, then scores with `math_verifier.grade_batch`.
    """
    from math_verifier import grade_batch  # noqa: PLC0415

    ref_by_prompt = {
        item.prompt: dict(item.metadata).get("reference", "") for item in items
    }

    def reward_fn(prompts: list[str], completions: list[str], **_: Any) -> list[float]:
        refs = [ref_by_prompt.get(p, "") for p in prompts]
        return grade_batch(completions, refs)

    return reward_fn


# ---------------------------------------------------------------------------
# TRL invocation
# ---------------------------------------------------------------------------


def run_trl_grpo(
    cfg: GrpoConfig,
    items: list[Item],
    callback: LmadaptGRPOCallback,
    reward_fn: Any,
    output_dir: Path,
) -> None:
    """Build the dataset, the GRPOTrainer, and drive training to
    completion. All TRL/torch imports are deferred to here so the
    script's CLI parsing and bank setup remain importable without GPU."""
    import torch  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from trl import GRPOConfig as TrlGrpoConfig  # noqa: PLC0415
    from trl import GRPOTrainer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("loading model %s on %s", cfg.model, device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    model.to(device)

    dataset = Dataset.from_dict(
        {
            "prompt": [item.prompt for item in items],
            "item_id": [item.item_id for item in items],
        }
    )

    args = TrlGrpoConfig(
        output_dir=str(output_dir),
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        seed=cfg.seed,
        save_strategy="no",
        logging_steps=1,
        report_to=[],
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=args,
        train_dataset=dataset,
        callbacks=[callback],
    )
    trainer.train()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.environ.get("LMADAPT_LOG", "INFO").upper(),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    cfg = parse_args(argv)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    (output_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    # ItemStore — Paper-1 anchor mode opens the calibrated DB directly
    # (so attempts persisted during training land alongside the panel
    # attempts the calibration was built on); otherwise honour the
    # legacy --db-path / ephemeral options.
    if cfg.calibrated_db:
        Path(cfg.calibrated_db).mkdir(parents=True, exist_ok=True)
        store = ItemStore.open(cfg.calibrated_db)
    elif cfg.db_path:
        Path(cfg.db_path).mkdir(parents=True, exist_ok=True)
        store = ItemStore.open(cfg.db_path)
    else:
        store = ItemStore.open_temp()

    items = build_bank(cfg, store)
    if not items:
        print("[run-grpo] no items loaded; aborting", file=sys.stderr)
        return 2

    # SelectionPolicy. When the bank carries calibrated `(a, b)`
    # (i.e. --calibrated-db is set), use the policy to *rank* the
    # items at training start so the trainer iterates them in
    # frontier-mixture order rather than the store's insertion order.
    # Adaptive re-selection across epochs is wired through the
    # callback's θ̂ refit; the static pre-ranking here is the
    # Paper-1-anchor baseline before the closed-loop replay lands.
    # The Rust-side TraceSink binding is not yet wrapped in PyO3, so
    # we record the policy's chosen order to disk after select()
    # returns rather than streaming per-decision.
    trace_path = output_dir / "selection-trace.jsonl"
    policy = SelectionPolicy().with_seed(cfg.seed)

    competence = (
        CompetenceState("smoke-grpo-model", "smoke-step-0")
        if cfg.smoke
        else (CompetenceState(cfg.model.replace("/", "__"), f"step-0-seed-{cfg.seed}"))
    )

    # When the bank carries calibrated (a, b), order the items the
    # trainer iterates by the SelectionPolicy. The policy returns a
    # frontier-weighted ordering (items near p(correct)≈0.5 at the
    # current θ̂ first); other items follow in the policy's chosen
    # easy/explore mixture. Items the policy doesn't surface (e.g.
    # exposure-capped) get appended at the end so we never drop them.
    if cfg.calibrated_db:
        try:
            result = policy.select(store, competence, batch_size=len(items))
            ordered_ids = list(result.item_ids)
            by_id = {it.item_id: it for it in items}
            tail = [it for it in items if it.item_id not in ordered_ids]
            items = [by_id[i] for i in ordered_ids if i in by_id] + tail
            logger.info(
                "policy ordered %d items: frontier=%d easy=%d explore=%d",
                len(ordered_ids),
                result.frontier_count,
                result.easy_count,
                result.explore_count,
            )
            with trace_path.open("w", encoding="utf-8") as trace:
                for rank, iid in enumerate(ordered_ids):
                    it = by_id.get(iid)
                    if it is None:
                        continue
                    trace.write(
                        json.dumps(
                            {
                                "rank": rank,
                                "item_id": iid,
                                "discrimination": float(it.discrimination),
                                "difficulty": float(it.difficulty),
                                "skills": list(it.skills),
                            }
                        )
                        + "\n"
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "policy.select failed (%s); falling back to insertion order", exc,
            )

    callback = LmadaptGRPOCallback(
        store=store,
        competence=competence,
        items=items,
        skill=cfg.skill,
        refit_every=cfg.refit_every,
    )
    reward_fn = make_reward_fn(items)

    try:
        run_trl_grpo(cfg, items, callback, reward_fn, output_dir)
    except ImportError as exc:
        print(
            f"[run-grpo] TRL / torch not installed: {exc}\n"
            "Install with: pip install 'torch>=2.4' 'transformers>=4.46' "
            "'trl>=0.13' 'accelerate>=1.0' 'datasets>=3'",
            file=sys.stderr,
        )
        return 3

    write_callback_summary(callback, output_dir / "callback-summary.json")
    elapsed = time.time() - started
    summary = {
        "config": asdict(cfg),
        "items_loaded": len(items),
        "elapsed_seconds": elapsed,
        "final_theta_hat": competence.get_ability(cfg.skill),
        "final_theta_variance": competence.get_variance(cfg.skill),
        "steps_seen": callback.counters.steps_seen,
        "attempts_persisted": callback.counters.attempts_persisted,
        "fits_run": callback.counters.fits_run,
        "trace_path": str(trace_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
