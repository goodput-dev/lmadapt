#!/usr/bin/env python3
"""
lmadapt End-to-End Demo
========================
Demonstrates the full adaptive training pipeline:
  1. Create an item store with training tasks
  2. Initialize model competence
  3. Run adaptive selection cycles
  4. Simulate training with IRT-based success probabilities
  5. Score outputs and update competence
  6. Visualize competence growth over time

Prerequisites:
    cd crates/lmadapt-py && maturin develop --release

Usage:
    python3 demo.py
"""

import math
import random
import uuid

# ─── Terminal Colors ─────────────────────────────────────────────────────────


class C:
    BLUE = "\033[0;34m"
    GREEN = "\033[0;32m"
    YELLOW = "\033[1;33m"
    CYAN = "\033[0;36m"
    RED = "\033[0;31m"
    MAGENTA = "\033[0;35m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    NC = "\033[0m"


def header(title: str) -> None:
    w = 64
    print()
    print(f"{C.BLUE}{C.BOLD}{'━' * w}{C.NC}")
    print(f"{C.BLUE}{C.BOLD}  {title}{C.NC}")
    print(f"{C.BLUE}{C.BOLD}{'━' * w}{C.NC}")
    print()


def step(n: int, text: str) -> None:
    print(f"{C.GREEN}{C.BOLD}[Step {n}]{C.NC} {C.GREEN}{text}{C.NC}")
    print()


def info(text: str) -> None:
    print(f"  {C.CYAN}→{C.NC} {text}")


def warn(text: str) -> None:
    print(f"  {C.YELLOW}⚠{C.NC} {text}")


def success(text: str) -> None:
    print(f"  {C.GREEN}✓{C.NC} {text}")


def table_row(label: str, value: str, width: int = 20) -> None:
    print(f"  {C.DIM}{label:<{width}}{C.NC} {value}")


# ─── IRT Helpers ─────────────────────────────────────────────────────────────


def irt_probability(
    ability: float, difficulty: float, discrimination: float = 1.0
) -> float:
    """Compute P(success) using the 2PL IRT model."""
    z = discrimination * (ability - difficulty)
    return 1.0 / (1.0 + math.exp(-z))


def bar_chart(value: float, width: int = 30, fill: str = "█", empty: str = "░") -> str:
    """Create an ASCII bar chart for a 0-1 value."""
    filled = int(value * width)
    return fill * filled + empty * (width - filled)


# ─── Training Items ──────────────────────────────────────────────────────────

TRAINING_ITEMS = [
    # Math - Arithmetic (easy)
    {
        "id": "math_001",
        "prompt": "What is 15 + 27?",
        "skills": ["math", "arithmetic"],
        "difficulty": 0.1,
        "discrimination": 1.2,
    },
    {
        "id": "math_002",
        "prompt": "Calculate 8 × 7.",
        "skills": ["math", "arithmetic"],
        "difficulty": 0.15,
        "discrimination": 1.0,
    },
    {
        "id": "math_003",
        "prompt": "What is 144 / 12?",
        "skills": ["math", "arithmetic"],
        "difficulty": 0.2,
        "discrimination": 1.1,
    },
    # Math - Algebra (medium)
    {
        "id": "math_004",
        "prompt": "Solve for x: 3x + 7 = 22",
        "skills": ["math", "algebra"],
        "difficulty": 0.35,
        "discrimination": 1.3,
    },
    {
        "id": "math_005",
        "prompt": "Factor: x^2 - 9",
        "skills": ["math", "algebra"],
        "difficulty": 0.4,
        "discrimination": 1.2,
    },
    {
        "id": "math_006",
        "prompt": "Solve: 2x^2 - 8 = 0",
        "skills": ["math", "algebra"],
        "difficulty": 0.45,
        "discrimination": 1.4,
    },
    # Math - Calculus (hard)
    {
        "id": "math_007",
        "prompt": "Find the derivative of f(x) = 3x^2 + 2x - 1",
        "skills": ["math", "calculus"],
        "difficulty": 0.55,
        "discrimination": 1.5,
    },
    {
        "id": "math_008",
        "prompt": "Evaluate the integral of 2x dx from 0 to 3",
        "skills": ["math", "calculus"],
        "difficulty": 0.6,
        "discrimination": 1.3,
    },
    {
        "id": "math_009",
        "prompt": "Find the derivative of sin(x^2)",
        "skills": ["math", "calculus"],
        "difficulty": 0.7,
        "discrimination": 1.6,
    },
    # Coding - Basics (easy-medium)
    {
        "id": "code_001",
        "prompt": "Write a function to reverse a string in Python.",
        "skills": ["coding", "python"],
        "difficulty": 0.2,
        "discrimination": 1.0,
    },
    {
        "id": "code_002",
        "prompt": "Implement a function to check if a number is prime.",
        "skills": ["coding", "python"],
        "difficulty": 0.35,
        "discrimination": 1.2,
    },
    {
        "id": "code_003",
        "prompt": "Write a function to find the nth Fibonacci number.",
        "skills": ["coding", "python"],
        "difficulty": 0.4,
        "discrimination": 1.1,
    },
    # Coding - Algorithms (medium-hard)
    {
        "id": "code_004",
        "prompt": "Implement binary search on a sorted array.",
        "skills": ["coding", "algorithms"],
        "difficulty": 0.5,
        "discrimination": 1.4,
    },
    {
        "id": "code_005",
        "prompt": "Write a function to detect a cycle in a linked list.",
        "skills": ["coding", "algorithms"],
        "difficulty": 0.6,
        "discrimination": 1.3,
    },
    {
        "id": "code_006",
        "prompt": "Implement merge sort.",
        "skills": ["coding", "algorithms"],
        "difficulty": 0.65,
        "discrimination": 1.5,
    },
    # Reasoning (varied)
    {
        "id": "reason_001",
        "prompt": "If all cats are animals, and some animals are pets, can we conclude all cats are pets?",
        "skills": ["reasoning", "logic"],
        "difficulty": 0.3,
        "discrimination": 1.0,
    },
    {
        "id": "reason_002",
        "prompt": "A bat and ball cost $1.10 total. The bat costs $1 more than the ball. How much is the ball?",
        "skills": ["reasoning", "logic"],
        "difficulty": 0.45,
        "discrimination": 1.6,
    },
    {
        "id": "reason_003",
        "prompt": "Three switches control three bulbs in another room. You can only enter once. How do you determine which switch controls which bulb?",
        "skills": ["reasoning", "logic"],
        "difficulty": 0.7,
        "discrimination": 1.2,
    },
    # Reasoning - hard
    {
        "id": "reason_004",
        "prompt": "Prove that the square root of 2 is irrational.",
        "skills": ["reasoning", "proofs"],
        "difficulty": 0.8,
        "discrimination": 1.4,
    },
    {
        "id": "reason_005",
        "prompt": "Explain why there are infinitely many prime numbers.",
        "skills": ["reasoning", "proofs"],
        "difficulty": 0.75,
        "discrimination": 1.3,
    },
]


# ─── Main Demo ───────────────────────────────────────────────────────────────


def main():
    header("lmadapt — Adaptive Task Selection Demo")

    print("  This demo shows the full end-to-end adaptive training pipeline.")
    print("  lmadapt uses Item Response Theory (IRT) to select training tasks")
    print("  at the optimal difficulty for the model's current ability level.")
    print()
    print(f"  {C.DIM}P(success) = 1 / (1 + exp(-a × (θ - b))){C.NC}")
    print(
        f"  {C.DIM}  θ = model ability, b = item difficulty, a = discrimination{C.NC}"
    )
    print()

    # ─── Try to import lmadapt ───────────────────────────────────────────────
    try:
        import lmadapt  # noqa: F401 (availability probe)
        from lmadapt import (
            ItemStore,
            Item,
            SelectionPolicy,
            JudgeRegistry,
            Attempt,
            JudgeDecision,
            CompetenceState,
        )
    except ImportError:
        print(f"{C.RED}Error: lmadapt Python module not found.{C.NC}")
        print()
        print("  Install it with:")
        print(f"    {C.YELLOW}cd crates/lmadapt-py && maturin develop --release{C.NC}")
        print()
        print("  Or simulating the demo without the module...")
        print()
        run_simulated_demo()
        return

    run_live_demo(
        ItemStore,
        Item,
        SelectionPolicy,
        JudgeRegistry,
        Attempt,
        JudgeDecision,
        CompetenceState,
    )


def run_live_demo(
    ItemStore,
    Item,
    SelectionPolicy,
    JudgeRegistry,
    Attempt,
    JudgeDecision,
    CompetenceState,
):
    """Run the demo with the actual lmadapt library."""

    # ─── Step 1: Create Store ────────────────────────────────────────────────
    step(1, "Create an Item Store")
    info("Opening a temporary in-memory database...")

    store = ItemStore.open_temp()
    success("Store created (in-memory)")
    print()

    # ─── Step 2: Add Training Items ─────────────────────────────────────────
    step(2, "Add Training Items")
    info(f"Inserting {len(TRAINING_ITEMS)} items across math, coding, and reasoning...")
    print()

    for item_data in TRAINING_ITEMS:
        item = Item(
            item_id=item_data["id"],
            prompt=item_data["prompt"],
            skills=item_data["skills"],
            difficulty=item_data["difficulty"],
            discrimination=item_data["discrimination"],
        )
        store.insert_item(item)

    # Print items table
    print(f"  {'ID':<12} {'Difficulty':>10} {'Skills':<25} {'Prompt':<35}")
    print(f"  {'─' * 12} {'─' * 10} {'─' * 25} {'─' * 35}")
    for item_data in TRAINING_ITEMS[:8]:
        skills_str = ", ".join(item_data["skills"])
        prompt_short = (
            item_data["prompt"][:33] + ".."
            if len(item_data["prompt"]) > 35
            else item_data["prompt"]
        )
        diff_bar = bar_chart(item_data["difficulty"], width=8)
        print(
            f"  {item_data['id']:<12} {diff_bar} {item_data['difficulty']:.2f} {skills_str:<25} {prompt_short}"
        )
    print(f"  {C.DIM}... and {len(TRAINING_ITEMS) - 8} more items{C.NC}")
    print()

    stats = store.stats()
    success(f"Store contains {stats.items_count} items")
    print()

    # ─── Step 3: Initialize Competence ───────────────────────────────────────
    step(3, "Initialize Model Competence")
    info("Setting initial ability estimates (model starts weak)...")
    print()

    model_id = "demo-model"
    checkpoint_id = "cycle-0"
    competence = store.get_competence(model_id, checkpoint_id)

    # Start with low ability across all skills
    initial_abilities = {
        "math": 0.15,
        "arithmetic": 0.25,
        "algebra": 0.10,
        "calculus": 0.05,
        "coding": 0.15,
        "python": 0.20,
        "algorithms": 0.08,
        "reasoning": 0.12,
        "logic": 0.15,
        "proofs": 0.05,
    }

    for skill, ability in initial_abilities.items():
        competence.update_skill(skill, ability, 0.25, 0)

    store.save_competence(competence)

    print(f"  {'Skill':<14} {'Ability':>7}  {'Level'}")
    print(f"  {'─' * 14} {'─' * 7}  {'─' * 32}")
    for skill, ability in sorted(initial_abilities.items()):
        print(f"  {skill:<14} {ability:>6.2f}  {bar_chart(ability, width=30)}")
    print()

    # ─── Step 4: Configure Selection Policy ──────────────────────────────────
    step(4, "Configure Selection Policy")
    info("Setting up frontier-based adaptive selection...")
    print()

    policy = SelectionPolicy()
    policy = policy.with_mixture(frontier=0.6, easy=0.2, explore=0.2)
    policy = policy.with_seed(42)

    table_row("Frontier band:", "0.30 - 0.70 (P(success))")
    table_row("Mixture:", "60% frontier, 20% easy, 20% explore")
    table_row("Seed:", "42 (reproducible)")
    print()
    info("Frontier = items where model has 30-70% chance of success")
    info("This is the 'zone of proximal development' — optimal for learning")
    print()

    # ─── Step 5: Adaptive Training Loop ──────────────────────────────────────
    step(5, "Run Adaptive Training Loop (5 cycles)")
    print()

    num_cycles = 5
    batch_size = 10
    abilities_history = {
        skill: [initial_abilities[skill]] for skill in initial_abilities
    }
    cycle_stats = []

    for cycle in range(num_cycles):
        checkpoint_id = f"cycle-{cycle}"
        competence = store.get_competence(model_id, checkpoint_id)

        # Select items
        result = policy.select(store, competence, batch_size=batch_size)
        selected_ids = result.item_ids

        if not selected_ids:
            warn(f"Cycle {cycle + 1}: No items selected (store may be empty)")
            continue

        # Simulate training: compute success based on IRT
        passes = 0
        total = 0
        skill_successes = {}
        skill_totals = {}

        for item_id in selected_ids:
            item = store.get_item(item_id)
            if item is None:
                continue

            total += 1

            # Get model's ability for primary skill
            primary_skill = item.skills[0] if item.skills else "unknown"
            ability = competence.get_ability(primary_skill)

            # Compute success probability using IRT 2PL
            p_success = irt_probability(ability, item.difficulty, item.discrimination)

            # Add learning bonus (model improves each cycle)
            learning_rate = 0.08 * (cycle + 1)
            p_success = min(0.95, p_success + learning_rate)

            # Simulate outcome
            succeeded = random.random() < p_success

            if succeeded:
                passes += 1
                decision = JudgeDecision.pass_decision(score=1.0, confidence=0.9)
            else:
                decision = JudgeDecision.fail_decision(score=0.0, confidence=0.9)

            # Track per-skill stats
            for skill in item.skills:
                skill_successes[skill] = skill_successes.get(skill, 0) + (
                    1 if succeeded else 0
                )
                skill_totals[skill] = skill_totals.get(skill, 0) + 1

            # Record attempt
            attempt = Attempt(
                attempt_id=f"{checkpoint_id}_{item_id}_{uuid.uuid4().hex[:8]}",
                item_id=item_id,
                model_id=model_id,
                checkpoint_id=checkpoint_id,
                output=f"[simulated output for {item_id}]",
                decision=decision,
            )
            store.insert_attempt(attempt)

        # Update competence based on results
        pass_rate = passes / total if total > 0 else 0
        next_checkpoint = f"cycle-{cycle + 1}"
        next_competence = store.get_competence(model_id, next_checkpoint)

        for skill, ability in initial_abilities.items():
            current_ability = competence.get_ability(skill)
            if skill in skill_totals and skill_totals[skill] > 0:
                skill_pass_rate = skill_successes[skill] / skill_totals[skill]
                # Bayesian-inspired update: move toward observed pass rate
                new_ability = current_ability + 0.3 * (
                    skill_pass_rate - current_ability
                )
            else:
                # Slight improvement even without direct evidence (transfer learning)
                new_ability = current_ability + 0.02
            new_ability = max(0.0, min(1.0, new_ability))
            next_competence.update_skill(
                skill, new_ability, max(0.05, 0.25 - cycle * 0.04), total
            )
            abilities_history[skill].append(new_ability)

        store.save_competence(next_competence)

        # Print cycle summary
        cycle_stats.append(
            {
                "cycle": cycle + 1,
                "pass_rate": pass_rate,
                "frontier": result.frontier_count,
                "easy": result.easy_count,
                "explore": result.explore_count,
            }
        )

        pass_bar = bar_chart(pass_rate, width=20)
        result.frontier_count / max(1, total) * 100
        print(
            f"  {C.BOLD}Cycle {cycle + 1}/{num_cycles}{C.NC}  "
            f"Pass rate: {pass_bar} {pass_rate:.0%}  "
            f"Items: {result.frontier_count}F/{result.easy_count}E/{result.explore_count}X  "
            f"({total} total)"
        )

    print()
    success("Training loop complete!")
    print()

    # ─── Step 6: Visualize Competence Growth ─────────────────────────────────
    step(6, "Competence Growth Over Training")
    print()

    # Show key skills progression
    key_skills = ["arithmetic", "algebra", "calculus", "python", "algorithms", "logic"]
    print(f"  {'Skill':<12} {'Start':>5} → {'End':>5}  {'Progression'}")
    print(f"  {'─' * 12} {'─' * 5}   {'─' * 5}  {'─' * 40}")

    for skill in key_skills:
        history = abilities_history.get(skill, [0.0])
        start = history[0]
        end = history[-1]
        delta = end - start

        # ASCII sparkline
        sparkline = ""
        for val in history:
            if val < 0.2:
                sparkline += "▁"
            elif val < 0.35:
                sparkline += "▂"
            elif val < 0.5:
                sparkline += "▃"
            elif val < 0.65:
                sparkline += "▅"
            elif val < 0.8:
                sparkline += "▆"
            else:
                sparkline += "█"

        color = C.GREEN if delta > 0.1 else (C.YELLOW if delta > 0 else C.RED)
        print(
            f"  {skill:<12} {start:>5.2f} → {color}{end:>5.2f}{C.NC}  "
            f"{sparkline}  ({'+' if delta >= 0 else ''}{delta:.2f})"
        )

    print()

    # ─── Step 7: Show How Selection Adapted ──────────────────────────────────
    step(7, "Selection Adaptation Analysis")
    print()
    info("As the model improved, the selection policy adapted:")
    print()

    print(
        f"  {'Cycle':>5}  {'Pass Rate':>9}  {'Frontier':>8}  {'Easy':>4}  {'Explore':>7}"
    )
    print(f"  {'─' * 5}  {'─' * 9}  {'─' * 8}  {'─' * 4}  {'─' * 7}")
    for cs in cycle_stats:
        print(
            f"  {cs['cycle']:>5}  {cs['pass_rate']:>8.0%}  {cs['frontier']:>8}  {cs['easy']:>4}  {cs['explore']:>7}"
        )
    print()
    info("The frontier shifted to harder items as ability increased!")
    print()

    # ─── Step 8: Export for Training ─────────────────────────────────────────
    step(8, "Export for Training Frameworks")
    print()

    # Show what the selected items look like
    final_competence = store.get_competence(model_id, f"cycle-{num_cycles}")
    final_result = policy.select(store, final_competence, batch_size=5)

    info("Final selection (5 items for next training batch):")
    print()
    if final_result.item_ids:
        for item_id in final_result.item_ids[:5]:
            item = store.get_item(item_id)
            if item:
                skills_str = ", ".join(item.skills)
                print(f"  {C.DIM}[d={item.difficulty:.2f}]{C.NC} {item.prompt[:50]}")
    print()

    info("These can be exported to TRL, OpenRLHF, or Axolotl formats:")
    print(f"    {C.YELLOW}TRLAdapter.to_hf_dataset(store, result.item_ids){C.NC}")
    print(f"    {C.YELLOW}AxolotlAdapter.export_jsonl(store, ids, 'train.jsonl'){C.NC}")
    print(f"    {C.YELLOW}# Or via CLI: lmadapt-cli export --format alpaca{C.NC}")
    print()

    # ─── Final Summary ───────────────────────────────────────────────────────
    header("Demo Complete")

    final_stats = store.stats()
    table_row("Items in store:", str(final_stats.items_count))
    table_row("Attempts recorded:", str(final_stats.attempts_count))
    table_row("Training cycles:", str(num_cycles))
    table_row("Batch size:", str(batch_size))
    print()

    info("Key takeaway: lmadapt automatically selects tasks at the right")
    info("difficulty for your model, maximizing learning per training step.")
    print()


def run_simulated_demo():
    """Run a simulated demo when lmadapt is not installed."""

    header("Simulated Demo (lmadapt not installed)")

    print("  Showing what the adaptive training loop looks like...")
    print()

    # Simulate 5 training cycles with improving model
    abilities = {
        "arithmetic": 0.25,
        "algebra": 0.10,
        "calculus": 0.05,
        "python": 0.20,
        "algorithms": 0.08,
        "logic": 0.15,
    }

    step(1, "Simulating Adaptive Training Loop")
    print()

    for cycle in range(5):
        # Simulate pass rate increasing
        base_pass_rate = 0.3 + cycle * 0.12
        pass_rate = min(0.85, base_pass_rate + random.uniform(-0.05, 0.05))

        # Simulate frontier/easy/explore distribution
        frontier = max(3, int(10 * 0.6 - cycle * 0.5))
        easy = min(5, int(10 * 0.2 + cycle * 0.3))
        explore = 10 - frontier - easy

        pass_bar = bar_chart(pass_rate, width=20)
        print(
            f"  {C.BOLD}Cycle {cycle + 1}/5{C.NC}  "
            f"Pass rate: {pass_bar} {pass_rate:.0%}  "
            f"Items: {frontier}F/{easy}E/{explore}X"
        )

        # Update abilities
        for skill in abilities:
            abilities[skill] = min(0.95, abilities[skill] + random.uniform(0.05, 0.15))

    print()
    success("Simulated training complete!")
    print()

    step(2, "Competence Growth")
    print()

    for skill, ability in sorted(abilities.items()):
        print(f"  {skill:<14} {ability:.2f}  {bar_chart(ability, width=30)}")
    print()

    info("Install lmadapt to run the real demo:")
    print(f"    {C.YELLOW}cd crates/lmadapt-py && maturin develop --release{C.NC}")
    print(f"    {C.YELLOW}python3 demo.py{C.NC}")
    print()


if __name__ == "__main__":
    random.seed(42)
    main()
