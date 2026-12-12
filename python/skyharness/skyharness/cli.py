"""Skyharness CLI — `skyharness run | validate | status | teardown`."""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from skyharness.provisioner import MockProvisioner, VastProvisioner
from skyharness.runner import CostBoundExceeded, SweepRunner
from skyharness.spec import SweepSpec
from skyharness.state import ControlPlane, RunStatus

app = typer.Typer(
    add_completion=False,
    help="Preemption-safe, cost-bounded sweep orchestration.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def validate(path: Path = typer.Argument(..., help="Path to sweep YAML.")) -> None:
    """Parse and validate a SweepSpec without provisioning anything."""
    spec = SweepSpec.from_yaml(path)
    console.print(f"[green]✓[/green] {spec.name} — {len(spec.runs)} runs valid")
    console.print(
        f"  projected cost: [bold]${spec.projected_cost_usd():.2f}[/bold] "
        f"(budget ${spec.cost_bound.max_total_usd:.2f})",
    )


@app.command()
def run(
    path: Path = typer.Argument(..., help="Path to sweep YAML."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Use the mock provisioner; walk the state machine without doing real work.",
    ),
    control_db: Path | None = typer.Option(
        None,
        "--control-db",
        help="Override the default ~/.skyharness/control.db path.",
    ),
) -> None:
    """Execute a sweep end-to-end with mandatory teardown."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    spec = SweepSpec.from_yaml(path)
    plane = ControlPlane(control_db)
    provisioner = MockProvisioner() if dry_run else VastProvisioner()

    runner = SweepRunner(
        spec=spec,
        provisioner=provisioner,
        control_plane=plane,
        dry_run=dry_run,
    )
    try:
        record = runner.run()
    except CostBoundExceeded as exc:
        console.print(f"[red]✗[/red] cost-bound contract refused sweep: {exc}")
        raise typer.Exit(2) from None
    finally:
        plane.close()

    console.print(
        f"[green]✓[/green] sweep {record.sweep_id} done — "
        f"{sum(1 for r in record.runs.values() if r.status == RunStatus.TORN_DOWN)} "
        f"/ {len(record.runs)} runs torn down cleanly",
    )


@app.command()
def status(
    sweep_id: str | None = typer.Argument(default=None, help="Sweep id (default: all)."),
    control_db: Path | None = typer.Option(
        None,
        "--control-db",
        help="Override the default control plane path.",
    ),
) -> None:
    """Inspect the control plane."""
    plane = ControlPlane(control_db)
    try:
        sweeps = plane.list_sweeps() if sweep_id is None else _get_or_die(plane, sweep_id)

        if not sweeps:
            console.print("[yellow]no sweeps in control plane[/yellow]")
            return

        for sweep in sweeps:
            table = Table(title=f"sweep [bold]{sweep.sweep_id}[/bold] — {sweep.spec_name}")
            table.add_column("run")
            table.add_column("status")
            table.add_column("instance")
            table.add_column("cost")
            for run_state in sweep.runs.values():
                table.add_row(
                    run_state.run_name,
                    _status_color(run_state.status),
                    run_state.instance_id or "—",
                    f"${run_state.cost_usd:.2f}",
                )
            console.print(table)
    finally:
        plane.close()


@app.command()
def teardown(
    sweep_id: str = typer.Argument(..., help="Sweep to tear down."),
    control_db: Path | None = typer.Option(None, "--control-db"),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Use the mock provisioner — for testing the teardown path.",
    ),
) -> None:
    """Idempotent teardown of any still-alive runs in a sweep."""
    plane = ControlPlane(control_db)
    try:
        provisioner = MockProvisioner() if dry_run else VastProvisioner()
        sweep = plane.get_sweep(sweep_id)
        if sweep is None:
            console.print(f"[red]✗[/red] unknown sweep_id {sweep_id}")
            raise typer.Exit(2)

        # Construct a runner with the sweep's existing spec name — we
        # don't actually re-run anything, only call teardown().
        from skyharness.spec import (
            CostBound,
            ProvisioningConstraints,
            RunSpec,
        )

        runner = SweepRunner(
            spec=SweepSpec(
                name=sweep.spec_name,
                provisioning=ProvisioningConstraints(gpu_name="placeholder", max_dph_per_gpu=0.01),
                cost_bound=CostBound(max_total_usd=0.01),
                runs=[
                    RunSpec(
                        name=run.run_name,
                        entrypoint="placeholder",
                        artifacts_s3_prefix="s3://placeholder",
                    )
                    for run in sweep.runs.values()
                ],
            ),
            provisioner=provisioner,
            control_plane=plane,
        )
        result = runner.teardown(sweep_id)
        console.print(
            f"[green]✓[/green] teardown {sweep_id}: "
            f"destroyed={len(result.destroyed)} skipped={len(result.skipped)} "
            f"errors={len(result.errors)}",
        )
        for err in result.errors:
            console.print(f"  [red]error:[/red] {err}")
    finally:
        plane.close()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _get_or_die(plane: ControlPlane, sweep_id: str) -> list:  # type: ignore[type-arg]
    sweep = plane.get_sweep(sweep_id)
    if sweep is None:
        console.print(f"[red]✗[/red] unknown sweep_id {sweep_id}")
        raise typer.Exit(2)
    return [sweep]


def _status_color(status: RunStatus) -> str:
    palette = {
        RunStatus.DONE: "[green]done[/green]",
        RunStatus.TORN_DOWN: "[green]torn_down[/green]",
        RunStatus.FAILED: "[red]failed[/red]",
        RunStatus.RUNNING: "[cyan]running[/cyan]",
        RunStatus.PROVISIONING: "[yellow]provisioning[/yellow]",
        RunStatus.STAGING: "[yellow]staging[/yellow]",
        RunStatus.INTERRUPTED: "[red]interrupted[/red]",
        RunStatus.RECOVERY: "[yellow]recovery[/yellow]",
        RunStatus.CHECKPOINTING: "[cyan]checkpointing[/cyan]",
    }
    return palette.get(status, status.value)


if __name__ == "__main__":
    app()
