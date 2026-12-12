"""OpenRLHF adapter for lmadapt.

This adapter provides integration with OpenRLHF for distributed RLHF training.
It supports the reward model endpoint format used by OpenRLHF.

Example usage:

    from lmadapt import ItemStore, JudgeRegistry
    from lmadapt.adapters import OpenRLHFAdapter

    store = ItemStore.open("./data.db")
    judge = JudgeRegistry.mock()

    # Create reward endpoint compatible response
    queries = ["What is 2+2? Answer: 4", "What is 3+3? Answer: 6"]
    prompts = ["What is 2+2?", "What is 3+3?"]
    response = OpenRLHFAdapter.compute_rewards(judge, queries, prompts)
"""

from collections.abc import Callable
from typing import Any

from lmadapt import ItemStore, JudgeRegistry


class OpenRLHFAdapter:
    """Adapter for OpenRLHF distributed training framework."""

    @staticmethod
    def compute_rewards(
        judge: JudgeRegistry,
        queries: list[str],
        prompts: list[str],
        backend: str | None = None,
    ) -> dict[str, list[float]]:
        """Compute rewards in OpenRLHF format.

        Args:
            judge: JudgeRegistry instance for scoring.
            queries: Full query strings (prompt + completion).
            prompts: Original prompts.
            backend: Optional backend name to use.

        Returns:
            Dictionary with rewards, kl_rewards, and filter_score lists.
        """
        rewards = []
        filter_scores = []

        for query, prompt in zip(queries, prompts, strict=False):
            # Extract completion from query
            completion = query[len(prompt) :] if query.startswith(prompt) else query

            decision = judge.score(prompt, completion, backend=backend)
            rewards.append(decision.score)
            filter_scores.append(decision.confidence)

        return {
            "rewards": rewards,
            "kl_rewards": [0.0] * len(queries),
            "filter_score": filter_scores,
        }

    @staticmethod
    def create_reward_endpoint_handler(
        judge: JudgeRegistry,
        store: ItemStore | None = None,
        record_attempts: bool = False,
    ) -> Callable[..., Any]:
        """Create a handler for the reward endpoint.

        Args:
            judge: JudgeRegistry instance for scoring.
            store: Optional item store for recording attempts.
            record_attempts: Whether to record attempts to the store.

        Returns:
            A handler function for the reward endpoint.
        """

        def handler(request: dict[str, Any]) -> dict[str, list[float]]:
            queries = request.get("queries", [])
            prompts = request.get("prompts", [])

            return OpenRLHFAdapter.compute_rewards(judge, queries, prompts)

        return handler

    @staticmethod
    def export_prompts(
        store: ItemStore,
        item_ids: list[str],
        output_format: str = "jsonl",
    ) -> list[dict[str, Any]]:
        """Export prompts in OpenRLHF-compatible format.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            output_format: Output format (currently only 'jsonl' supported).

        Returns:
            List of dictionaries with prompt data.
        """
        data = []
        for item_id in item_ids:
            item = store.get_item(item_id)
            if item is not None:
                data.append(
                    {
                        "prompt": item.prompt,
                        "id": item.item_id,
                        "metadata": {
                            "skills": item.skills,
                            "difficulty": item.difficulty,
                        },
                    }
                )
        return data
