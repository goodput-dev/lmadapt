"""State-machine engine and sqlite control plane.

Every run has a typed state that progresses
PROVISIONING → STAGING → RUNNING → CHECKPOINTING → DONE
(or → INTERRUPTED → RECOVERY when a spot instance is preempted).
States are persisted to a sqlite database so the orchestrator can
crash, be restarted, and pick up where it left off — preemption
recovery and orchestrator-side resilience share the same machinery.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    """One run's lifecycle state. Strings are stable on disk."""

    PROVISIONING = "provisioning"
    STAGING = "staging"
    RUNNING = "running"
    CHECKPOINTING = "checkpointing"
    DONE = "done"
    INTERRUPTED = "interrupted"
    RECOVERY = "recovery"
    FAILED = "failed"
    TORN_DOWN = "torn_down"

    def is_terminal(self) -> bool:
        return self in {RunStatus.DONE, RunStatus.FAILED, RunStatus.TORN_DOWN}

    def is_active(self) -> bool:
        """True if a vast instance / volume might still be alive."""
        return self in {
            RunStatus.PROVISIONING,
            RunStatus.STAGING,
            RunStatus.RUNNING,
            RunStatus.CHECKPOINTING,
            RunStatus.INTERRUPTED,
            RunStatus.RECOVERY,
        }


class RunState(BaseModel):
    """Snapshot of a single run inside a sweep."""

    sweep_id: str
    run_name: str
    status: RunStatus = RunStatus.PROVISIONING
    instance_id: str | None = None
    volume_id: str | None = None
    cost_usd: float = 0.0
    started_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    last_step: int | None = None
    last_heartbeat: float | None = None
    error: str | None = None


class SweepRecord(BaseModel):
    """Top-level record for an in-flight or completed sweep."""

    sweep_id: str
    spec_name: str
    started_at: float = Field(default_factory=time.time)
    cost_budget_usd: float
    cost_used_usd: float = 0.0
    runs: dict[str, RunState] = Field(default_factory=dict)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sweeps (
    sweep_id     TEXT PRIMARY KEY,
    spec_name    TEXT NOT NULL,
    started_at   REAL NOT NULL,
    cost_budget  REAL NOT NULL,
    cost_used    REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS runs (
    sweep_id        TEXT NOT NULL,
    run_name        TEXT NOT NULL,
    status          TEXT NOT NULL,
    state_json      TEXT NOT NULL,
    updated_at      REAL NOT NULL,
    PRIMARY KEY (sweep_id, run_name),
    FOREIGN KEY (sweep_id) REFERENCES sweeps(sweep_id)
);

CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_active
    ON runs(sweep_id, status)
    WHERE status IN ('provisioning', 'staging', 'running', 'checkpointing',
                     'interrupted', 'recovery');
"""


class ControlPlane:
    """Sqlite-backed control plane for in-flight sweeps.

    Operations are transactional at the row level — a crash mid-write
    leaves the row in its pre-update state (sqlite WAL). The
    orchestrator picks up exactly where it left off on next startup.

    Default path: ``~/.skyharness/control.db``. Override for tests by
    passing an explicit path. The parent directory is created on first
    use.
    """

    DEFAULT_PATH = Path.home() / ".skyharness" / "control.db"

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            self.path = self.DEFAULT_PATH
        else:
            self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(_SCHEMA)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a block of operations atomically."""
        self._conn.execute("BEGIN")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def insert_sweep(self, record: SweepRecord) -> None:
        with self.transaction() as cx:
            cx.execute(
                "INSERT INTO sweeps(sweep_id, spec_name, started_at, cost_budget, cost_used) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record.sweep_id,
                    record.spec_name,
                    record.started_at,
                    record.cost_budget_usd,
                    record.cost_used_usd,
                ),
            )
            for run in record.runs.values():
                self._insert_run(cx, run)

    def _insert_run(self, cx: sqlite3.Connection, run: RunState) -> None:
        cx.execute(
            "INSERT INTO runs(sweep_id, run_name, status, state_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                run.sweep_id,
                run.run_name,
                run.status.value,
                run.model_dump_json(),
                run.updated_at,
            ),
        )

    def update_run(self, run: RunState) -> None:
        run.updated_at = time.time()
        with self.transaction() as cx:
            cur = cx.execute(
                "UPDATE runs SET status=?, state_json=?, updated_at=? "
                "WHERE sweep_id=? AND run_name=?",
                (
                    run.status.value,
                    run.model_dump_json(),
                    run.updated_at,
                    run.sweep_id,
                    run.run_name,
                ),
            )
            if cur.rowcount == 0:
                raise KeyError(f"no such run {run.sweep_id}/{run.run_name} in control plane")

    def get_sweep(self, sweep_id: str) -> SweepRecord | None:
        row = self._conn.execute(
            "SELECT spec_name, started_at, cost_budget, cost_used FROM sweeps WHERE sweep_id=?",
            (sweep_id,),
        ).fetchone()
        if row is None:
            return None
        spec_name, started_at, cost_budget, cost_used = row
        runs = {r.run_name: r for r in self._iter_runs(sweep_id)}
        return SweepRecord(
            sweep_id=sweep_id,
            spec_name=spec_name,
            started_at=started_at,
            cost_budget_usd=cost_budget,
            cost_used_usd=cost_used,
            runs=runs,
        )

    def _iter_runs(self, sweep_id: str) -> Iterator[RunState]:
        for row in self._conn.execute(
            "SELECT state_json FROM runs WHERE sweep_id=? ORDER BY run_name",
            (sweep_id,),
        ):
            yield RunState.model_validate(json.loads(row[0]))

    def list_sweeps(self) -> list[SweepRecord]:
        ids = [
            row[0]
            for row in self._conn.execute(
                "SELECT sweep_id FROM sweeps ORDER BY started_at DESC",
            )
        ]
        out: list[SweepRecord] = []
        for sid in ids:
            sweep = self.get_sweep(sid)
            if sweep is not None:
                out.append(sweep)
        return out

    def active_runs(self) -> list[RunState]:
        """Runs whose status still implies a live vast instance / volume.
        The orphan-volume reaper iterates this set."""
        active = {
            RunStatus.PROVISIONING.value,
            RunStatus.STAGING.value,
            RunStatus.RUNNING.value,
            RunStatus.CHECKPOINTING.value,
            RunStatus.INTERRUPTED.value,
            RunStatus.RECOVERY.value,
        }
        placeholders = ",".join("?" * len(active))
        rows = self._conn.execute(
            f"SELECT state_json FROM runs WHERE status IN ({placeholders})",
            tuple(active),
        ).fetchall()
        return [RunState.model_validate(json.loads(r[0])) for r in rows]

    def close(self) -> None:
        self._conn.close()
