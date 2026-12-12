"""Framework adapters for lmadapt.

This module provides adapters for integrating lmadapt with popular LLM training
and evaluation frameworks.

Available adapters:
- TRLAdapter: For Hugging Face TRL (Transformers Reinforcement Learning)
- OpenRLHFAdapter: For OpenRLHF distributed training
- AxolotlAdapter: For Axolotl fine-tuning
"""

from lmadapt.adapters.axolotl import AxolotlAdapter
from lmadapt.adapters.openrlhf import OpenRLHFAdapter
from lmadapt.adapters.trl import TRLAdapter
from lmadapt.adapters.trl_callback import (
    LmadaptGRPOCallback,
    write_callback_summary,
)

__all__ = [
    "AxolotlAdapter",
    "LmadaptGRPOCallback",
    "OpenRLHFAdapter",
    "TRLAdapter",
    "write_callback_summary",
]
