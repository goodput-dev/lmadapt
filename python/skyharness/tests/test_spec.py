"""Tests for SweepSpec validation and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from skyharness.spec import (
    CostBound,
    ProvisioningConstraints,
    RunSpec,
    SweepSpec,
)


def _make_spec(num_runs: int = 1) -> SweepSpec:
    return SweepSpec(
        name="test",
        provisioning=ProvisioningConstraints(gpu_name="RTX_4090", max_dph_per_gpu=0.50),
        cost_bound=CostBound(max_total_usd=100.0),
        runs=[
            RunSpec(
                name=f"run-{i}",
                entrypoint=f"python step{i}.py",
                artifacts_s3_prefix=f"s3://bucket/run-{i}",
                expected_hours=2.0,
            )
            for i in range(num_runs)
        ],
    )


def test_spec_validates_minimal() -> None:
    spec = _make_spec(num_runs=2)
    assert spec.name == "test"
    assert len(spec.runs) == 2


def test_spec_rejects_empty_runs() -> None:
    with pytest.raises(ValueError, match="at least one run"):
        SweepSpec(
            name="x",
            provisioning=ProvisioningConstraints(gpu_name="RTX_4090", max_dph_per_gpu=0.50),
            cost_bound=CostBound(max_total_usd=10.0),
            runs=[],
        )


def test_spec_rejects_duplicate_run_names() -> None:
    rs = RunSpec(name="dup", entrypoint="x", artifacts_s3_prefix="s3://x")
    with pytest.raises(ValueError, match="unique"):
        SweepSpec(
            name="x",
            provisioning=ProvisioningConstraints(gpu_name="RTX_4090", max_dph_per_gpu=0.50),
            cost_bound=CostBound(max_total_usd=10.0),
            runs=[rs, rs.model_copy()],
        )


def test_spec_rejects_invalid_run_name() -> None:
    with pytest.raises(ValueError, match="alphanumeric"):
        RunSpec(name="bad name!", entrypoint="x", artifacts_s3_prefix="s3://x")


def test_projected_cost_is_per_run_times_num_runs() -> None:
    spec = _make_spec(num_runs=3)
    # max_dph_per_gpu=0.50 * num_gpus=1 * expected_hours=2.0 * 3 runs = 3.00
    assert spec.projected_cost_usd() == pytest.approx(3.00)


def test_from_yaml_round_trips_example_file() -> None:
    path = Path(__file__).resolve().parent.parent / "sweep.example.yaml"
    spec = SweepSpec.from_yaml(path)
    assert spec.name == "paper1-pilot"
    assert len(spec.runs) == 3
    assert spec.cost_bound.max_total_usd == 50.0
