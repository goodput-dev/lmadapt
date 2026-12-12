"""TRL (Transformers Reinforcement Learning) adapter for lmadapt.

This adapter provides integration with Hugging Face TRL for:
- DPO (Direct Preference Optimization) training
- RLHF (Reinforcement Learning from Human Feedback)
- SFT (Supervised Fine-Tuning)

Example usage:

    from lmadapt import ItemStore, SelectionPolicy
    from lmadapt.adapters import TRLAdapter
    from trl import DPOTrainer

    store = ItemStore.open("./data.db")
    policy = SelectionPolicy()
    competence = store.get_competence("llama-3", "step-1000")

    # Select items and convert to TRL format
    result = policy.select(store, competence, batch_size=1000)
    dataset = TRLAdapter.to_sft_dataset(store, result.item_ids)

    # Use with TRL
    trainer = SFTTrainer(model=model, train_dataset=dataset)
"""

from collections.abc import Callable
from typing import Any

from lmadapt import ItemStore


class TRLAdapter:
    """Adapter for Hugging Face TRL framework."""

    @staticmethod
    def to_sft_dataset(
        store: ItemStore,
        item_ids: list[str],
        prompt_key: str = "prompt",
        completion_key: str = "completion",
    ) -> list[dict[str, str]]:
        """Convert selected items to SFT dataset format.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            prompt_key: Key name for the prompt field.
            completion_key: Key name for the completion field.

        Returns:
            List of dictionaries with prompt and completion fields.
        """
        dataset = []
        for item_id in item_ids:
            item = store.get_item(item_id)
            if item is not None:
                dataset.append(
                    {
                        prompt_key: item.prompt,
                        completion_key: "",  # To be filled by model or reference
                        "item_id": item.item_id,
                        "skills": item.skills,
                        "difficulty": item.difficulty,
                    }
                )
        return dataset

    @staticmethod
    def to_dpo_dataset(
        store: ItemStore,
        item_ids: list[str],
        get_chosen_rejected: Callable[[str], tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Convert selected items to DPO dataset format.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            get_chosen_rejected: Optional function to get chosen/rejected pairs
                                 for each item. If None, returns prompts only.

        Returns:
            List of dictionaries with prompt, chosen, and rejected fields.
        """
        dataset = []
        for item_id in item_ids:
            item = store.get_item(item_id)
            if item is not None:
                entry = {
                    "prompt": item.prompt,
                    "item_id": item.item_id,
                    "skills": item.skills,
                }

                if get_chosen_rejected is not None:
                    chosen, rejected = get_chosen_rejected(item)
                    entry["chosen"] = chosen
                    entry["rejected"] = rejected

                dataset.append(entry)
        return dataset

    @staticmethod
    def create_reward_fn(
        store: ItemStore,
        judge: Any,
    ) -> Callable[[list[str], list[str]], list[float]]:
        """Create a reward function for RLHF training.

        Args:
            store: The item store for recording attempts.
            judge: JudgeRegistry instance for scoring.

        Returns:
            A reward function compatible with TRL trainers.
        """

        def reward_fn(prompts: list[str], completions: list[str]) -> list[float]:
            rewards = []
            for prompt, completion in zip(prompts, completions, strict=False):
                decision = judge.score(prompt, completion)
                rewards.append(decision.score)
            return rewards

        return reward_fn

    @staticmethod
    def to_hf_dataset(
        store: ItemStore,
        item_ids: list[str],
    ) -> Any:
        """Convert to a Hugging Face Dataset object.

        Requires the `datasets` library.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.

        Returns:
            A Hugging Face Dataset object.
        """
        try:
            from datasets import Dataset  # noqa: PLC0415 (optional dep)
        except ImportError as e:
            raise ImportError(
                "The 'datasets' library is required for this method. "
                "Install it with: pip install datasets"
            ) from e

        data = TRLAdapter.to_sft_dataset(store, item_ids)
        return Dataset.from_list(data)
