"""Sweep / run specifications. Pydantic v2 models loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class ProvisioningConstraints(BaseModel):
    """Constraints on which vast.ai instances Skyharness may rent."""

    gpu_name: str = Field(
        description="vast.ai gpu_name filter, e.g. 'RTX_4090', 'H100_SXM', 'A100_80GB'.",
    )
    num_gpus: int = Field(default=1, ge=1, le=16)
    min_dlperf: float | None = Field(
        default=None,
        description="Lower bound on vast.ai DLPerf score.",
    )
    max_dph_per_gpu: float = Field(
        description="Hard ceiling on per-GPU dollars-per-hour.",
        ge=0.0,
    )
    region: str | None = Field(
        default=None,
        description="vast.ai geolocation filter, e.g. 'US', 'EU'.",
    )
    interruptible: bool = Field(
        default=False,
        description="Allow spot/interruptible instances. Cheaper but requires recovery.",
    )
    image: str = Field(
        default="pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime",
        description="Docker image to run on the instance.",
    )


class CostBound(BaseModel):
    """Per-sweep cost-bound contract. Runs whose worst-case projected cost
    would exceed the remaining envelope are declined before provisioning."""

    max_total_usd: float = Field(ge=0.0)
    max_hours_per_run: float = Field(default=24.0, gt=0.0)


class RunSpec(BaseModel):
    """One concrete training run inside a sweep."""

    name: str = Field(description="Stable, human-readable run name. Must be unique within a sweep.")
    entrypoint: str = Field(
        description="Shell command Skyharness runs inside the rented instance.",
    )
    env: dict[str, str] = Field(default_factory=dict)
    artifacts_s3_prefix: str = Field(
        description=(
            "Hetzner-S3 prefix the run syncs to. Used for resume + final-checkpoint upload."
        ),
    )
    expected_hours: float = Field(
        default=8.0,
        gt=0.0,
        description="Optimistic wall-clock estimate. Used for cost projection.",
    )
    resume_from: str | None = Field(
        default=None,
        description="Optional s3:// URL to seed the instance with on cold start.",
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not v.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                f"run name {v!r} must contain only alphanumeric, '-', and '_'",
            )
        return v


class SweepSpec(BaseModel):
    """Top-level sweep specification loaded from YAML."""

    name: str
    description: str = ""
    provisioning: ProvisioningConstraints
    cost_bound: CostBound
    runs: list[RunSpec]

    @field_validator("runs")
    @classmethod
    def _validate_runs(cls, v: list[RunSpec]) -> list[RunSpec]:
        if not v:
            raise ValueError("sweep must contain at least one run")
        names = [r.name for r in v]
        if len(names) != len(set(names)):
            raise ValueError("run names must be unique within a sweep")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> SweepSpec:
        """Load and validate a SweepSpec from a YAML file."""
        text = Path(path).read_text(encoding="utf-8")
        raw: Any = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise ValueError(
                f"sweep YAML must be a mapping at the top level, got {type(raw).__name__}"
            )
        return cls.model_validate(raw)

    def projected_cost_usd(self) -> float:
        """Worst-case projected cost across all runs at the maximum
        per-GPU hourly rate. Used by the cost-bound contract to decide
        whether to admit the sweep."""
        per_run = (
            self.provisioning.max_dph_per_gpu
            * self.provisioning.num_gpus
            * max(r.expected_hours for r in self.runs)
        )
        return per_run * len(self.runs)
