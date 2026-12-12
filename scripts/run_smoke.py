#!/usr/bin/env python3
"""End-to-end smoke run that exercises the lmadapt training loop.

This script is the simplest thing that hits every lmadapt component
the Paper-1 sweep depends on, so it can run locally in <60s with no
GPU, and on a vast.ai instance in under a minute. The Skyharness
smoke sweep uses it as the entrypoint to verify the orchestrator
actually drives a real instance end-to-end before any real training
budget is committed.

What it does

    1. Open an `ItemStore` (temporary by default; pass --db-path for
       a persistent run).
    2. Seed N synthetic items with known IRT (a, b) parameters so the
       fit_theta_for_skill loop has ground truth to recover.
    3. Build the requested `SelectionPolicy` (see --policy).
    4. For `--rounds` cycles:
       - select a batch
       - synthesise judge outcomes from `p = sigmoid(a · (θ_true − b))`
       - persist Attempts
       - refit θ via CompetenceState.fit_theta_for_skill
       - record per-round metrics (selected batch size, fraction in
         frontier band, current θ̂, posterior variance, ground-truth
         recovery error)
    5. Write a JSON summary on stdout and, if --output is set, a
       JSONL per-round trace.

What it does NOT do

    - Run a real LLM or call any API. Outcomes are sampled from
      the IRT 2PL of the seeded items, so the recovery curve is a
      pure-statistics ground truth.
    - Communicate with the /reward HTTP server. The smoke runs the
      lmadapt Python API directly; the server path is exercised by
      crates/lmadapt-server/tests/integration_reward_loop.rs.

Usage

    python scripts/run_smoke.py \\
        --policy frontier-mixture \\
        --bank-size 200 \\
        --rounds 20 \\
        --batch-size 16 \\
        --output smoke-trace.jsonl

    # Exit 0 on convergence within `--theta-tolerance`; exit 1 if the
    # recovery error is still above the tolerance after `--rounds`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

# ─── Imports (deferred so --help works without the maturin build) ─────────────

try:
    from lmadapt import (
        Attempt,
        CompetenceState,
        Item,
        ItemStore,
        JudgeDecision,
        SelectionPolicy,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "lmadapt Python extension not found; run "
        "`cd crates/lmadapt-py && maturin develop --release` first"
    ) from exc


# ─── Synthetic data ──────────────────────────────────────────────────────────


def seed_bank(
    store: ItemStore,
    *,
    bank_size: int,
    rng: random.Random,
) -> list[tuple[str, float, float]]:
    """Insert `bank_size` synthetic items into `store` and return the
    ground-truth (item_id, a, b) tuples so the smoke can score recovery."""
    truth: list[tuple[str, float, float]] = []
    for i in range(bank_size):
        # b ~ U(-2, 2), a ~ U(0.5, 1.8); skill always "math".
        b = rng.uniform(-2.0, 2.0)
        a = rng.uniform(0.5, 1.8)
        item_id = f"smoke-{i:04d}"
        item = Item(item_id, f"prompt for {item_id}", ["math"])
        item.difficulty = b
        item.discrimination = a
        store.insert_item(item)
        truth.append((item_id, a, b))
    return truth


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def simulate_outcome(theta_true: float, a: float, b: float, rng: random.Random) -> bool:
    """Sample a binary outcome from the 2PL of the seeded item."""
    return rng.random() < sigmoid(a * (theta_true - b))


# ─── Smoke loop ──────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    started_at = time.time()

    # Open store. The Python `ItemStore.open_temp()` builds an ephemeral
    # sled DB so the smoke leaves no trail on disk; for repeated runs,
    # pass --db-path.
    if args.db_path:
        Path(args.db_path).mkdir(parents=True, exist_ok=True)
        store = ItemStore.open(args.db_path)
    else:
        store = ItemStore.open_temp()

    truth = seed_bank(store, bank_size=args.bank_size, rng=rng)
    truth_map = {item_id: (a, b) for item_id, a, b in truth}
    items_for_fit: list[Item] = [
        Item(item_id, f"p {item_id}", ["math"]) for item_id, _, _ in truth
    ]
    for item, (_, a, b) in zip(items_for_fit, truth, strict=True):
        item.discrimination = a
        item.difficulty = b

    # Default policy = frontier-mixture (lmadapt's default). Other
    # policies live behind their own Python wrappers; for the smoke
    # we limit to the IRT default plus a documented unsupported error.
    if args.policy not in {"frontier-mixture", "frontier"}:
        print(
            f"[smoke] policy {args.policy!r} not yet wired into Python; "
            "using frontier-mixture for the smoke",
            file=sys.stderr,
        )
    policy = SelectionPolicy()
    if args.seed is not None:
        policy = policy.with_seed(args.seed)

    # CompetenceState — we let the smoke pretend it's training a single
    # "smoke-model:smoke-step-0" checkpoint; the closed-loop method we
    # exercise (fit_theta_for_skill) is identical to what the TRL
    # adapter calls per training step.
    competence = CompetenceState("smoke-model", "smoke-step-0")

    # Ground-truth ability — what the simulated learner believes. The
    # smoke pretends the model improves linearly from theta_start to
    # theta_end over `rounds` rounds so the per-round recovery error
    # exhibits non-trivial dynamics.
    theta_start = args.theta_start
    theta_end = args.theta_end

    trace_path = Path(args.output) if args.output else None
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_file = trace_path.open("w", encoding="utf-8")
    else:
        trace_file = None

    metrics_history: list[dict[str, Any]] = []
    last_err = float("inf")
    # Accumulator across rounds. fit_theta_for_skill recomputes the MAP
    # estimate from *all* observed attempts (matching what the real
    # /reward handler does — see crates/lmadapt-server/src/http/reward.rs
    # `update_competence`), so the smoke must hand it the full history,
    # not just this round's batch.
    attempts_so_far: list[Attempt] = []
    for round_idx in range(args.rounds):
        # Move ground-truth θ along the schedule.
        if args.rounds > 1:
            t = round_idx / (args.rounds - 1)
        else:
            t = 1.0
        theta_true = theta_start + (theta_end - theta_start) * t

        # Select a batch.
        result = policy.select(store, competence, args.batch_size)
        if not result.item_ids:
            print(
                f"[smoke] round {round_idx} got an empty selection; aborting",
                file=sys.stderr,
            )
            return 2

        # Simulate outcomes + persist Attempts.
        attempts: list[Attempt] = []
        for item_id in result.item_ids:
            a, b = truth_map[item_id]
            passed = simulate_outcome(theta_true, a, b, rng)
            decision = JudgeDecision(
                "pass" if passed else "fail",
                1.0 if passed else 0.0,
                1.0,
                None,
            )
            attempt = Attempt(
                f"smoke-att-{round_idx:03d}-{item_id}",
                item_id,
                "smoke-model",
                "smoke-step-0",
                "out",
                decision,
            )
            store.insert_attempt(attempt)
            attempts.append(attempt)

        attempts_so_far.extend(attempts)

        # Refit θ — the closed-loop step.
        fit_status = competence.fit_theta_for_skill(
            "math",
            attempts_so_far,
            items_for_fit,
            args.prior_mean,
            args.prior_var,
        )
        theta_hat = competence.get_ability("math")
        theta_var = competence.get_variance("math")
        err = abs(theta_hat - theta_true)

        record = {
            "round": round_idx,
            "theta_true": theta_true,
            "theta_hat": theta_hat,
            "theta_variance": theta_var,
            "abs_error": err,
            "batch_size": len(result.item_ids),
            "pass_count": sum(1 for a in attempts if a.passed()),
            "fit_status": fit_status,
        }
        metrics_history.append(record)
        if trace_file is not None:
            trace_file.write(json.dumps(record) + "\n")
            trace_file.flush()

        if args.verbose:
            print(
                f"[smoke] round {round_idx:03d} "
                f"θ_true={theta_true:+.3f} θ̂={theta_hat:+.3f} "
                f"|err|={err:.3f} pass={record['pass_count']}/{record['batch_size']} "
                f"fit={fit_status}",
                file=sys.stderr,
            )
        last_err = err

    if trace_file is not None:
        trace_file.close()

    elapsed = time.time() - started_at
    summary: dict[str, Any] = {
        "policy": args.policy,
        "bank_size": args.bank_size,
        "batch_size": args.batch_size,
        "rounds": args.rounds,
        "seed": args.seed,
        "theta_start": theta_start,
        "theta_end": theta_end,
        "final_theta_hat": metrics_history[-1]["theta_hat"],
        "final_theta_variance": metrics_history[-1]["theta_variance"],
        "final_abs_error": last_err,
        "mean_abs_error_last_quarter": _mean(
            [r["abs_error"] for r in metrics_history[len(metrics_history) * 3 // 4 :]]
        ),
        "elapsed_seconds": elapsed,
        "output_path": str(trace_path) if trace_path else None,
    }
    print(json.dumps(summary, indent=2))

    # Exit code: 0 if mean error over the last quarter of rounds is
    # below the tolerance, 1 otherwise. The orchestrator checks the
    # exit code to mark the run DONE vs FAILED.
    if summary["mean_abs_error_last_quarter"] > args.theta_tolerance:
        print(
            f"[smoke] FAIL: mean |err| over last quarter "
            f"= {summary['mean_abs_error_last_quarter']:.3f} "
            f"> tolerance {args.theta_tolerance:.3f}",
            file=sys.stderr,
        )
        return 1
    print(
        f"[smoke] PASS: mean |err| over last quarter "
        f"= {summary['mean_abs_error_last_quarter']:.3f} "
        f"≤ tolerance {args.theta_tolerance:.3f}",
        file=sys.stderr,
    )
    return 0


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


# ─── CLI ─────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="End-to-end lmadapt training-loop smoke test."
    )
    p.add_argument(
        "--policy",
        default="frontier-mixture",
        help="Selection policy name. Only frontier-mixture is "
        "currently wired through the Python API; the rest are "
        "exercised via the CLI's --policy flag.",
    )
    p.add_argument("--bank-size", type=int, default=200)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--theta-start",
        type=float,
        default=0.5,
        help=(
            "Initial ground-truth θ. Linearly increases to --theta-end. "
            "Default keeps it constant so the closed-loop fit_theta_for_skill "
            "estimator has a well-defined target; set both endpoints for a "
            "moving target if you want to stress the tracker."
        ),
    )
    p.add_argument("--theta-end", type=float, default=0.5)
    p.add_argument(
        "--prior-mean",
        type=float,
        default=0.0,
        help="Gaussian prior mean for fit_theta_for_skill.",
    )
    p.add_argument("--prior-var", type=float, default=1.0)
    p.add_argument(
        "--theta-tolerance",
        type=float,
        default=0.3,
        help="Smoke fails (exit 1) if mean |θ̂ - θ_true| over the "
        "last quarter of rounds exceeds this.",
    )
    p.add_argument(
        "--db-path",
        default=None,
        help="Persistent sled DB path. Default: open_temp (ephemeral).",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Optional JSONL trace path; one record per round.",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
