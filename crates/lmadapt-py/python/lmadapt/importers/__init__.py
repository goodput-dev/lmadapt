"""Dataset importers for lmadapt.

This module provides importers for loading datasets from various sources
and converting them to lmadapt Items with optional difficulty calibration.

Example usage:

    from lmadapt import ItemStore
    from lmadapt.importers import HuggingFaceImporter

    store = ItemStore.open("./lmadapt.db")
    importer = HuggingFaceImporter(store)

    # Import GSM8K dataset
    result = importer.import_dataset(
        "gsm8k",
        split="train",
        default_skills=["math", "arithmetic"],
        limit=1000,
    )
    print(f"Imported {result.imported_count} items")
"""

from lmadapt.importers.field_mappings import (
    DATASET_MAPPINGS,
    FieldMapping,
    get_mapping,
    list_supported_datasets,
    register_mapping,
)
from lmadapt.importers.huggingface import (
    CalibrationEstimate,
    HuggingFaceImporter,
    ImportResult,
)
from lmadapt.importers.paper1_bench import (
    PAPER1_BENCHES,
    BenchPreset,
    get_paper1_bench,
    import_paper1_bench,
    list_paper1_benches,
)

__all__ = [
    "DATASET_MAPPINGS",
    "PAPER1_BENCHES",
    "BenchPreset",
    "CalibrationEstimate",
    # Field mappings
    "FieldMapping",
    # Importer
    "HuggingFaceImporter",
    "ImportResult",
    "get_mapping",
    "get_paper1_bench",
    "import_paper1_bench",
    "list_paper1_benches",
    "list_supported_datasets",
    "register_mapping",
]
