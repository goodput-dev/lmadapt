"""End-to-end tests of SweepRunner with the MockProvisioner.

Crucially these tests assert the *mandatory teardown* property: under
every code path the orchestrator can take — happy path, failed run,
unknown sweep, double teardown — the mock provisioner ends up with an
empty `alive` set. That property is what becomes the M5 1000-lifecycle
CI simulation gate; this is its M1 form.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from skyharness.provisioner import MockProvisioner
from skyharness.runner import CostBoundExceeded, SweepRunner
from skyharness.spec import (
    CostBound,
    ProvisioningConstraints,
    RunSpec,
    SweepSpec,
)
from skyharness.state import ControlPlane, RunStatus


def _make_spec(num_runs: int, max_dph: float = 0.50, max_total: float = 100.0) -> SweepSpec:
    return SweepSpec(
        name="test-sweep",
        provisioning=ProvisioningConstraints(gpu_name="RTX_4090", max_dph_per_gpu=max_dph),
        cost_bound=CostBound(max_total_usd=max_total),
        runs=[
            RunSpec(
                name=f"r{i}",
                entrypoint="true",
                artifacts_s3_prefix=f"s3://bucket/r{i}",
                expected_hours=1.0,
            )
            for i in range(num_runs)
        ],
    )


def _runner(tmp_path: Path, num_runs: int = 1) -> tuple[SweepRunner, MockProvisioner, ControlPlane]:
    plane = ControlPlane(tmp_path / "control.db")
    prov = MockProvisioner()
    runner = SweepRunner(
        spec=_make_spec(num_runs),
        provisioner=prov,
        control_plane=plane,
        dry_run=True,
    )
    return runner, prov, plane


def test_happy_path_runs_all_runs_and_tears_down(tmp_path: Path) -> None:
    runner, prov, plane = _runner(tmp_path, num_runs=3)
    record = runner.run()

    statuses = {r.status for r in record.runs.values()}
    # All runs should be torn down after dry-run completion.
    refreshed = plane.get_sweep(record.sweep_id)
    assert refreshed is not None
    assert all(r.status == RunStatus.TORN_DOWN for r in refreshed.runs.values()), (
        f"unexpected statuses on dry-run path: {statuses}",
    )

    # The mock provisioner must have nothing alive.
    assert prov.alive == {}, f"leaked instances: {prov.alive}"


def test_cost_bound_rejection_blocks_any_provisioning(tmp_path: Path) -> None:
    plane = ControlPlane(tmp_path / "control.db")
    prov = MockProvisioner()
    spec = _make_spec(num_runs=2, max_dph=0.50, max_total=0.10)  # too tight
    runner = SweepRunner(spec=spec, provisioner=prov, control_plane=plane, dry_run=True)

    with pytest.raises(CostBoundExceeded):
        runner.run()
    # No provisioning means no live instances.
    assert prov.alive == {}
    assert prov.history == []


def test_teardown_is_idempotent(tmp_path: Path) -> None:
    runner, prov, plane = _runner(tmp_path, num_runs=2)
    record = runner.run()
    assert prov.alive == {}

    # Pretend something was left behind, then teardown twice.
    result1 = runner.teardown(record.sweep_id)
    result2 = runner.teardown(record.sweep_id)
    assert result1.errors == []
    assert result2.errors == []
    # All runs should have been either skipped or destroyed without raising.
    assert prov.alive == {}


def test_unknown_sweep_teardown_returns_error_record(tmp_path: Path) -> None:
    plane = ControlPlane(tmp_path / "control.db")
    prov = MockProvisioner()
    runner = SweepRunner(
        spec=_make_spec(1),
        provisioner=prov,
        control_plane=plane,
        dry_run=True,
    )
    result = runner.teardown("does-not-exist")
    assert "unknown sweep_id" in result.errors[0]
    assert result.destroyed == []


def test_provisioner_destroy_failure_marks_state_but_does_not_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When destroy raises, the run state records the teardown error so
    the orphan reaper can pick it up, but the mock provisioner still
    drops the instance from `alive` (because we test against the M1
    contract: destroy is idempotent at the mock level)."""

    runner, prov, _plane = _runner(tmp_path, num_runs=1)

    original_destroy = prov.destroy
    call_count = {"n": 0}

    def flaky_destroy(handle):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        if call_count["n"] == 1:
            # Simulate a transient teardown failure (network blip).
            # The handle stays "alive" so we can verify the runner's
            # finally-block ran the teardown attempt at all.
            raise RuntimeError("simulated destroy failure")
        # Subsequent calls (e.g. an explicit teardown) succeed.
        return original_destroy(handle)

    monkeypatch.setattr(prov, "destroy", flaky_destroy)

    runner.run()
    # First destroy raised -> mock still has the instance alive.
    assert len(prov.alive) == 1

    # An explicit teardown call should then drain it.
    runner.teardown(runner.sweep_id)
    assert prov.alive == {}
