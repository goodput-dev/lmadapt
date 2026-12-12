"""Sweep runner — drives runs through the state machine with mandatory
teardown semantics.

This is the M1 skeleton: synchronous execution, mock-or-real
provisioner, no recovery / heartbeat / sweep parallelism. Each run is
provisioned, marked DONE (or FAILED), and the instance is destroyed in
a finally block. Crash safety is provided by the sqlite control plane
in `state.py`: a re-invocation of `SweepRunner` with the same
`sweep_id` picks up active runs and tears them down via the same
mandatory-teardown path.

The production-grade path (streaming logs, heartbeat-based preemption
detection, automatic recovery, sweep mode fan-out, cost-bound
enforcement, orphan reaper, 1000-lifecycle CI simulation) is scheduled
for M3-M5 per ROADMAP.md.
"""

from __future__ import annotations

import logging
import shlex
import uuid

from pydantic import BaseModel

from skyharness.provisioner import InstanceHandle, Provisioner
from skyharness.spec import RunSpec, SweepSpec
from skyharness.ssh import RsyncClient, SshClient, SshError, SshTarget
from skyharness.state import (
    ControlPlane,
    RunState,
    RunStatus,
    SweepRecord,
)

# Short alias for the shlex.quote symbol used heavily inside SSH
# command construction. Keeps the per-call lines below readable.
shlex_quote = shlex.quote

logger = logging.getLogger("skyharness.runner")


class TeardownResult(BaseModel):
    """Audit record returned by `SweepRunner.teardown`."""

    sweep_id: str
    destroyed: list[str]
    skipped: list[str]
    errors: list[str]


class CostBoundExceeded(RuntimeError):
    """Raised when a sweep's projected cost would exceed its budget."""


class SweepRunner:
    """Drive a SweepSpec end-to-end with mandatory teardown.

    Parameters
    ----------
    spec
        Validated sweep specification.
    provisioner
        Anything that satisfies the [`Provisioner`] protocol.
    control_plane
        Persistent control plane. Use a fresh
        ``ControlPlane(tempfile_path)`` in tests.
    dry_run
        When True the runner walks the state machine but performs no
        real work inside the rented instance — useful for validating
        sweep specs end-to-end before paying for compute.
    """

    def __init__(
        self,
        spec: SweepSpec,
        provisioner: Provisioner,
        control_plane: ControlPlane,
        dry_run: bool = False,
        *,
        local_code_root: str | None = None,
        remote_workdir: str = "/workspace/skyharness-run",
        ssh_user: str = "root",
        ssh_identity_file: str | None = None,
        boot_timeout: float = 240.0,
    ) -> None:
        self.spec = spec
        self.provisioner = provisioner
        self.control_plane = control_plane
        self.dry_run = dry_run
        self.local_code_root = local_code_root
        self.remote_workdir = remote_workdir
        self.ssh_user = ssh_user
        self.ssh_identity_file = ssh_identity_file
        self.boot_timeout = boot_timeout
        self.sweep_id: str = f"{spec.name}-{uuid.uuid4().hex[:8]}"

    # ------------------------------------------------------------------
    # Cost-bound contract (M1 skeleton — only projects; M4 enforces in
    # the inner loop too)
    # ------------------------------------------------------------------

    def project_cost(self) -> float:
        return self.spec.projected_cost_usd()

    def admit(self) -> None:
        projected = self.project_cost()
        if projected > self.spec.cost_bound.max_total_usd:
            raise CostBoundExceeded(
                f"sweep projected cost ${projected:.2f} exceeds budget "
                f"${self.spec.cost_bound.max_total_usd:.2f}",
            )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> SweepRecord:
        self.admit()
        record = SweepRecord(
            sweep_id=self.sweep_id,
            spec_name=self.spec.name,
            cost_budget_usd=self.spec.cost_bound.max_total_usd,
            runs={
                r.name: RunState(sweep_id=self.sweep_id, run_name=r.name) for r in self.spec.runs
            },
        )
        self.control_plane.insert_sweep(record)

        for run_spec in self.spec.runs:
            self._execute_run(run_spec)

        # Re-fetch from the control plane: _execute_run mutates a
        # *fresh* RunState fetched per call, so the original `record`
        # never picks up the status transitions. Callers (and the CLI
        # report at end-of-sweep) depend on the returned record
        # reflecting the actual end state.
        refreshed = self.control_plane.get_sweep(self.sweep_id)
        return refreshed if refreshed is not None else record

    def _execute_run(self, run_spec: RunSpec) -> None:
        """Walk a single run through the state machine with mandatory
        teardown semantics: whatever happens in the body of the try
        block, the instance is destroyed exactly once in the finally."""
        state = self.control_plane.get_sweep(self.sweep_id).runs[run_spec.name]  # type: ignore[union-attr]
        handle: InstanceHandle | None = None
        try:
            # ----- PROVISIONING --------------------------------------
            self._set_status(state, RunStatus.PROVISIONING)
            offers = self.provisioner.search(self.spec.provisioning)
            if not offers:
                self._fail(state, "no offers matched provisioning constraints")
                return
            offer_id = str(offers[0]["id"])
            handle = self.provisioner.create(offer_id, self.spec.provisioning)
            state.instance_id = handle.instance_id
            state.volume_id = handle.volume_id
            self.control_plane.update_run(state)

            # ----- STAGING -------------------------------------------
            self._set_status(state, RunStatus.STAGING)
            if not self.dry_run:
                self._stage_run(handle, run_spec)

            # ----- RUNNING -------------------------------------------
            self._set_status(state, RunStatus.RUNNING)
            if not self.dry_run:
                self._run_entrypoint(handle, run_spec)

            # ----- CHECKPOINTING -------------------------------------
            self._set_status(state, RunStatus.CHECKPOINTING)
            if not self.dry_run:
                self._sync_artifacts(handle, run_spec)

            # ----- DONE ----------------------------------------------
            self._set_status(state, RunStatus.DONE)

        except Exception as exc:
            logger.exception("run %s failed", run_spec.name)
            self._fail(state, repr(exc))

        finally:
            # Mandatory teardown. Idempotent because Provisioner.destroy
            # is idempotent. We mark the state as TORN_DOWN only when
            # destroy returns without raising; otherwise we leave the
            # state at FAILED/DONE so the orphan-volume reaper still
            # sees it as needing attention.
            if handle is not None:
                try:
                    self.provisioner.destroy(handle)
                    if state.status != RunStatus.FAILED:
                        self._set_status(state, RunStatus.TORN_DOWN)
                except Exception as exc:
                    logger.exception("teardown of %s raised", handle.instance_id)
                    state.error = (state.error or "") + f"; teardown: {exc!r}"
                    self.control_plane.update_run(state)

    # ------------------------------------------------------------------
    # Helpers (M1 stubs — production-grade in M3)
    # ------------------------------------------------------------------

    def _ssh_target(self, handle: InstanceHandle) -> SshTarget | None:
        """Resolve an [`SshTarget`] from the provisioned instance handle,
        or `None` if the handle is a mock without network coordinates."""
        if not handle.public_ipv4 or not handle.ssh_port:
            return None
        return SshTarget(
            host=handle.public_ipv4,
            port=handle.ssh_port,
            user=self.ssh_user,
            identity_file=self.ssh_identity_file,
        )

    def _stage_run(self, handle: InstanceHandle, run_spec: RunSpec) -> None:
        """Wait for sshd to come up; rsync the local code tree; export
        the configured env vars to a `.env` file the entrypoint sources.

        Skipped silently when the handle has no public coordinates
        (mock provisioner). When `local_code_root` is None the staging
        is a no-op — useful for test sweeps that use a pre-baked
        Docker image and only need env + entrypoint."""
        target = self._ssh_target(handle)
        if target is None:
            logger.debug("stage-run %s: mock handle, skipping ssh path", run_spec.name)
            return

        ssh = SshClient(target)
        ssh.wait_until_ready(boot_timeout=self.boot_timeout)

        # Ensure the remote workdir exists.
        ssh.exec(f"mkdir -p {shlex_quote(self.remote_workdir)}", check=True)

        if self.local_code_root:
            rsync = RsyncClient(target)
            rsync.push(self.local_code_root, self.remote_workdir, delete=False)

        # Write env vars into .skyharness.env so entrypoints can
        # `source .skyharness.env` without leaking secrets into the
        # shell command line. Booleans/numbers normalised to strings.
        env_lines = [f"{k}={shlex_quote(v)}" for k, v in run_spec.env.items()]
        env_blob = "\n".join(env_lines) + "\n"
        # Use a here-doc to push the env atomically.
        ssh.exec(
            f"cat > {shlex_quote(self.remote_workdir)}/.skyharness.env <<'SKYHARNESS_ENV'\n"
            f"{env_blob}SKYHARNESS_ENV\n",
            check=True,
        )

    def _run_entrypoint(self, handle: InstanceHandle, run_spec: RunSpec) -> None:
        """Execute the run's entrypoint over ssh under `nohup`, tee'd
        to `${remote_workdir}/stdout.log`. Blocks until the entrypoint
        exits; on non-zero exit, raises `SshError` so the outer
        try/except marks the run FAILED.

        For long-running entrypoints the M3 production path will use
        a heartbeat + log-tail loop; the M3 first cut blocks because
        the smoke entrypoint runs in seconds.
        """
        target = self._ssh_target(handle)
        if target is None:
            logger.debug("run-entrypoint %s: mock handle, skipping", run_spec.name)
            return
        ssh = SshClient(target)
        wrapped = (
            f"cd {shlex_quote(self.remote_workdir)} && "
            f"set -a && [ -f .skyharness.env ] && . ./.skyharness.env && set +a; "
            f"{run_spec.entrypoint} 2>&1 | tee -a stdout.log; "
            f"exit ${{PIPESTATUS[0]}}"
        )
        # Wrap in `bash -c` so PIPESTATUS works on dash-only images.
        remote_cmd = f"bash -lc {shlex_quote(wrapped)}"
        ssh.exec(remote_cmd, check=True)

    def _sync_artifacts(self, handle: InstanceHandle, run_spec: RunSpec) -> None:
        """Pull `${remote_workdir}/artifacts/` down to a local mirror
        under `~/.skyharness/sweeps/<sweep_id>/<run_name>/artifacts/`.

        The Hetzner S3 destination configured on `run_spec.artifacts_s3_prefix`
        is uploaded by the entrypoint itself (the smoke writes its
        JSONL there), so this step is the local mirror only — enough
        for the orchestrator to surface results without depending on a
        live S3 endpoint."""
        target = self._ssh_target(handle)
        if target is None:
            logger.debug(
                "sync-artifacts %s: mock handle, skipping (target prefix %s)",
                run_spec.name,
                run_spec.artifacts_s3_prefix,
            )
            return
        from pathlib import Path  # noqa: PLC0415

        local_mirror = (
            Path.home() / ".skyharness" / "sweeps" / self.sweep_id / run_spec.name / "artifacts"
        )
        local_mirror.mkdir(parents=True, exist_ok=True)
        try:
            RsyncClient(target).pull(f"{self.remote_workdir}/artifacts/", local_mirror)
        except SshError as exc:
            # Don't fail the whole run just because the artifacts dir
            # was missing — the entrypoint may have skipped creating it.
            logger.warning("sync-artifacts %s skipped: %s", run_spec.name, exc)

    def _set_status(self, state: RunState, status: RunStatus) -> None:
        state.status = status
        self.control_plane.update_run(state)

    def _fail(self, state: RunState, error: str) -> None:
        state.status = RunStatus.FAILED
        state.error = error
        self.control_plane.update_run(state)

    # ------------------------------------------------------------------
    # Teardown of a previously-run sweep — invoked by `skyharness
    # teardown <sweep-id>` from the CLI.
    # ------------------------------------------------------------------

    def teardown(self, sweep_id: str | None = None) -> TeardownResult:
        target = sweep_id or self.sweep_id
        sweep = self.control_plane.get_sweep(target)
        if sweep is None:
            return TeardownResult(
                sweep_id=target,
                destroyed=[],
                skipped=[],
                errors=[f"unknown sweep_id {target}"],
            )

        destroyed: list[str] = []
        skipped: list[str] = []
        errors: list[str] = []
        for state in sweep.runs.values():
            # Skip runs that have no provisioned instance (never got
            # past PROVISIONING) or that have already been torn down
            # successfully. Everything else is fair game — including
            # DONE runs whose finally-block destroy raised, and FAILED
            # runs that may still have an alive instance to reap.
            if state.instance_id is None or state.status == RunStatus.TORN_DOWN:
                skipped.append(state.run_name)
                continue
            handle = InstanceHandle(
                instance_id=state.instance_id,
                volume_id=state.volume_id,
                created_at=state.started_at,
            )
            try:
                self.provisioner.destroy(handle)
                state.status = RunStatus.TORN_DOWN
                self.control_plane.update_run(state)
                destroyed.append(state.run_name)
            except Exception as exc:
                errors.append(f"{state.run_name}: {exc!r}")

        return TeardownResult(
            sweep_id=target,
            destroyed=destroyed,
            skipped=skipped,
            errors=errors,
        )
