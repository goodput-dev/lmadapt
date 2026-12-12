"""Axolotl adapter for lmadapt.

This adapter provides integration with Axolotl for fine-tuning workflows.
It supports exporting selected items to Axolotl-compatible dataset formats.

Example usage:

    from lmadapt import ItemStore, SelectionPolicy
    from lmadapt.adapters import AxolotlAdapter

    store = ItemStore.open("./data.db")
    policy = SelectionPolicy()
    competence = store.get_competence("llama-3", "step-1000")

    result = policy.select(store, competence, batch_size=1000)
    config = AxolotlAdapter.create_dataset_config(store, result.item_ids)
"""

import json
from pathlib import Path
from typing import Any

from lmadapt import ItemStore


class AxolotlAdapter:
    """Adapter for Axolotl fine-tuning framework."""

    @staticmethod
    def to_alpaca_format(
        store: ItemStore,
        item_ids: list[str],
        include_input: bool = False,
    ) -> list[dict[str, str]]:
        """Convert selected items to Alpaca instruction format.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            include_input: Whether to include an input field.

        Returns:
            List of dictionaries in Alpaca format.
        """
        data = []
        for item_id in item_ids:
            item = store.get_item(item_id)
            if item is not None:
                entry = {
                    "instruction": item.prompt,
                    "output": "",  # To be filled by reference or model
                }
                if include_input:
                    entry["input"] = ""
                data.append(entry)
        return data

    @staticmethod
    def to_sharegpt_format(
        store: ItemStore,
        item_ids: list[str],
        system_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        """Convert selected items to ShareGPT conversation format.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            system_prompt: Optional system prompt to include.

        Returns:
            List of dictionaries in ShareGPT format.
        """
        data = []
        for item_id in item_ids:
            item = store.get_item(item_id)
            if item is not None:
                conversations = []
                if system_prompt:
                    conversations.append(
                        {
                            "from": "system",
                            "value": system_prompt,
                        }
                    )
                conversations.append(
                    {
                        "from": "human",
                        "value": item.prompt,
                    }
                )
                conversations.append(
                    {
                        "from": "gpt",
                        "value": "",  # To be filled
                    }
                )

                data.append(
                    {
                        "id": item.item_id,
                        "conversations": conversations,
                    }
                )
        return data

    @staticmethod
    def create_dataset_config(
        store: ItemStore,
        item_ids: list[str],
        dataset_type: str = "alpaca",
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Create an Axolotl dataset configuration.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            dataset_type: Type of dataset format ('alpaca' or 'sharegpt').
            output_path: Path to write the dataset file.

        Returns:
            Axolotl dataset configuration dictionary.
        """
        if dataset_type == "alpaca":
            data = AxolotlAdapter.to_alpaca_format(store, item_ids)
        elif dataset_type == "sharegpt":
            data = AxolotlAdapter.to_sharegpt_format(store, item_ids)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        if output_path:
            path = Path(output_path)
            with open(path, "w") as f:
                json.dump(data, f, indent=2)

            return {
                "path": str(path),
                "type": dataset_type,
            }

        return {
            "data": data,
            "type": dataset_type,
        }

    @staticmethod
    def export_jsonl(
        store: ItemStore,
        item_ids: list[str],
        output_path: str,
        format_type: str = "alpaca",
    ) -> int:
        """Export selected items to a JSONL file.

        Args:
            store: The item store containing items.
            item_ids: List of selected item IDs.
            output_path: Path to write the JSONL file.
            format_type: Format type ('alpaca' or 'sharegpt').

        Returns:
            Number of items exported.
        """
        if format_type == "alpaca":
            data = AxolotlAdapter.to_alpaca_format(store, item_ids)
        elif format_type == "sharegpt":
            data = AxolotlAdapter.to_sharegpt_format(store, item_ids)
        else:
            raise ValueError(f"Unknown format type: {format_type}")

        path = Path(output_path)
        with open(path, "w") as f:
            for entry in data:
                f.write(json.dumps(entry) + "\n")

        return len(data)
