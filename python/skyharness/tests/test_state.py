"""Tests for the sqlite control plane."""

from __future__ import annotations

from pathlib import Path

import pytest
from skyharness.state import (
    ControlPlane,
    RunState,
    RunStatus,
    SweepRecord,
)


@pytest.fixture
def plane(tmp_path: Path) -> ControlPlane:
    return ControlPlane(tmp_path / "control.db")


def test_run_status_is_terminal_and_active_are_disjoint() -> None:
    for status in RunStatus:
        assert not (status.is_terminal() and status.is_active()), (
            f"{status} cannot be both terminal and active"
        )


def test_insert_and_get_sweep_round_trips(plane: ControlPlane) -> None:
    record = SweepRecord(
        sweep_id="sweep-1",
        spec_name="paper1-pilot",
        cost_budget_usd=100.0,
        runs={
            "r1": RunState(sweep_id="sweep-1", run_name="r1"),
            "r2": RunState(sweep_id="sweep-1", run_name="r2"),
        },
    )
    plane.insert_sweep(record)
    fetched = plane.get_sweep("sweep-1")
    assert fetched is not None
    assert fetched.spec_name == "paper1-pilot"
    assert set(fetched.runs.keys()) == {"r1", "r2"}
    assert all(r.status == RunStatus.PROVISIONING for r in fetched.runs.values())


def test_update_run_advances_status(plane: ControlPlane) -> None:
    plane.insert_sweep(
        SweepRecord(
            sweep_id="s",
            spec_name="x",
            cost_budget_usd=10.0,
            runs={"r": RunState(sweep_id="s", run_name="r")},
        ),
    )
    state = plane.get_sweep("s").runs["r"]  # type: ignore[union-attr]
    state.status = RunStatus.RUNNING
    state.instance_id = "vast-123"
    plane.update_run(state)

    fetched = plane.get_sweep("s").runs["r"]  # type: ignore[union-attr]
    assert fetched.status == RunStatus.RUNNING
    assert fetched.instance_id == "vast-123"


def test_update_unknown_run_raises(plane: ControlPlane) -> None:
    with pytest.raises(KeyError, match="no such run"):
        plane.update_run(RunState(sweep_id="missing", run_name="r"))


def test_active_runs_excludes_terminal(plane: ControlPlane) -> None:
    plane.insert_sweep(
        SweepRecord(
            sweep_id="s",
            spec_name="x",
            cost_budget_usd=10.0,
            runs={
                "alive": RunState(sweep_id="s", run_name="alive", status=RunStatus.RUNNING),
                "done": RunState(sweep_id="s", run_name="done", status=RunStatus.DONE),
                "torn": RunState(
                    sweep_id="s",
                    run_name="torn",
                    status=RunStatus.TORN_DOWN,
                ),
                "failed": RunState(sweep_id="s", run_name="failed", status=RunStatus.FAILED),
            },
        ),
    )
    active = plane.active_runs()
    assert {r.run_name for r in active} == {"alive"}


def test_control_plane_survives_close_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "control.db"

    plane1 = ControlPlane(path)
    plane1.insert_sweep(
        SweepRecord(
            sweep_id="s",
            spec_name="x",
            cost_budget_usd=10.0,
            runs={"r": RunState(sweep_id="s", run_name="r", status=RunStatus.RUNNING)},
        ),
    )
    plane1.close()

    # Re-open the same path.
    plane2 = ControlPlane(path)
    fetched = plane2.get_sweep("s")
    assert fetched is not None
    assert fetched.runs["r"].status == RunStatus.RUNNING
    plane2.close()
