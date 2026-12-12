"""SSH and rsync helpers for driving a rented vast.ai instance.

We deliberately avoid `paramiko` and keep the dependency surface
minimal: this module wraps `subprocess` calls to the system `ssh` and
`rsync` binaries, which are universally available on every developer
machine and CI runner. Production hardening (connection multiplexing
via `ControlMaster`, key-rotation, scp streaming) is M3+; the M3
first cut here is enough to drive `scripts/run_smoke.py` on a real
instance and tear it down cleanly.

The orchestrator never trusts the network to come up immediately —
[`SshClient.wait_until_ready`] retries the handshake for up to
`boot_timeout` seconds before giving up.
"""

from __future__ import annotations

import logging
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("skyharness.ssh")


class SshError(RuntimeError):
    """Raised when an ssh / scp / rsync invocation fails."""


@dataclass
class SshTarget:
    """All the details needed to address a single remote host."""

    host: str
    port: int = 22
    user: str = "root"
    identity_file: str | None = None  # path to private key
    strict_host_key_checking: bool = False

    def base_args(self) -> list[str]:
        """Common ssh / scp / rsync flags."""
        args: list[str] = []
        if self.identity_file:
            args += ["-i", self.identity_file]
        if not self.strict_host_key_checking:
            args += [
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "LogLevel=ERROR",
            ]
        args += ["-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=10"]
        return args

    def ssh_destination(self) -> str:
        return f"{self.user}@{self.host}"


class SshClient:
    """Thin wrapper around `subprocess.run(['ssh', ...])`."""

    def __init__(self, target: SshTarget) -> None:
        self.target = target

    def wait_until_ready(self, *, boot_timeout: float = 180.0, poll: float = 5.0) -> None:
        """Block until an ssh handshake succeeds against the target.

        Newly-provisioned vast.ai instances often take 30-90s after
        the REST API returns before sshd is reachable. Poll every
        `poll` seconds; raise [`SshError`] after `boot_timeout`.
        """
        deadline = time.monotonic() + boot_timeout
        last_err = ""
        while time.monotonic() < deadline:
            try:
                result = self._raw_ssh(["true"], capture_output=True, timeout=15)
                if result.returncode == 0:
                    return
                last_err = result.stderr.decode("utf-8", errors="replace")
            except subprocess.TimeoutExpired as exc:
                last_err = f"timeout: {exc}"
            except FileNotFoundError as exc:
                raise SshError("ssh binary not found on PATH; install openssh-client") from exc
            time.sleep(poll)
        raise SshError(
            f"ssh to {self.target.ssh_destination()}:{self.target.port} "
            f"did not become ready within {boot_timeout:.0f}s; last error: {last_err!r}"
        )

    def exec(self, command: str, *, capture_output: bool = False, check: bool = True) -> str:
        """Execute `command` on the remote and return its stdout."""
        result = self._raw_ssh([command], capture_output=capture_output)
        if check and result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace") if result.stderr else ""
            raise SshError(
                f"remote command exit {result.returncode}; cmd={command!r}; stderr={stderr!r}"
            )
        if not capture_output or result.stdout is None:
            return ""
        return result.stdout.decode("utf-8", errors="replace")

    def _raw_ssh(
        self,
        remote_argv: list[str],
        *,
        capture_output: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        argv = [
            "ssh",
            *self.target.base_args(),
            "-p",
            str(self.target.port),
            self.target.ssh_destination(),
            *remote_argv,
        ]
        logger.debug("ssh argv=%s", " ".join(shlex.quote(a) for a in argv))
        return subprocess.run(
            argv,
            capture_output=capture_output,
            timeout=timeout,
            check=False,
        )


class RsyncClient:
    """Wrapper around `rsync -azP -e ssh`."""

    def __init__(self, target: SshTarget) -> None:
        self.target = target

    def push(self, local: Path | str, remote: str, *, delete: bool = False) -> None:
        """Mirror `local` to `target:remote`. Both should be directories;
        rsync's `/` semantics are preserved."""
        local_str = str(local)
        ssh_cmd = (
            "ssh -p "
            + str(self.target.port)
            + " "
            + " ".join(shlex.quote(a) for a in self.target.base_args())
        )
        argv = [
            "rsync",
            "-azP",
            "-e",
            ssh_cmd,
            local_str,
            f"{self.target.ssh_destination()}:{remote}",
        ]
        if delete:
            argv.insert(1, "--delete")
        self._run(argv)

    def pull(self, remote: str, local: Path | str) -> None:
        """Mirror `target:remote` down to `local`."""
        local_str = str(local)
        ssh_cmd = (
            "ssh -p "
            + str(self.target.port)
            + " "
            + " ".join(shlex.quote(a) for a in self.target.base_args())
        )
        argv = [
            "rsync",
            "-azP",
            "-e",
            ssh_cmd,
            f"{self.target.ssh_destination()}:{remote}",
            local_str,
        ]
        self._run(argv)

    def _run(self, argv: list[str]) -> None:
        logger.debug("rsync argv=%s", " ".join(shlex.quote(a) for a in argv))
        try:
            result = subprocess.run(argv, capture_output=True, check=False)
        except FileNotFoundError as exc:
            raise SshError("rsync binary not found on PATH; install rsync") from exc
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace")
            raise SshError(f"rsync exit {result.returncode}; stderr={stderr!r}")
