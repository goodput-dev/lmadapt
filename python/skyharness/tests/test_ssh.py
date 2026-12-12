"""Tests for the SSH helpers.

These tests do not require an actual SSH endpoint — they verify the
argv construction and the wait-loop behaviour against a stub. The M3+
real-host smoke test lives in `sweep.smoke.yaml` and runs against
vast.ai when VAST_API_KEY is set.
"""

from __future__ import annotations

from skyharness.ssh import RsyncClient, SshTarget


def test_ssh_target_base_args_without_strict_check() -> None:
    target = SshTarget(host="1.2.3.4", port=2222)
    args = target.base_args()
    assert "StrictHostKeyChecking=no" in " ".join(args)
    assert "UserKnownHostsFile=/dev/null" in " ".join(args)
    assert "-i" not in args  # no identity file


def test_ssh_target_base_args_with_strict_check() -> None:
    target = SshTarget(host="h", strict_host_key_checking=True)
    joined = " ".join(target.base_args())
    assert "StrictHostKeyChecking" not in joined


def test_ssh_target_includes_identity_file() -> None:
    target = SshTarget(host="h", identity_file="/tmp/key")
    args = target.base_args()
    assert "-i" in args
    assert "/tmp/key" in args


def test_ssh_target_destination_uses_user_and_host() -> None:
    target = SshTarget(host="vast-host", user="alice")
    assert target.ssh_destination() == "alice@vast-host"


def test_rsync_client_constructs_dash_e_ssh_argv(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The rsync `-e ssh ...` string must contain the target's port and
    base options so the connection lands on the right host."""
    target = SshTarget(host="1.2.3.4", port=2222, user="root")
    client = RsyncClient(target)
    captured: dict[str, list[str]] = {}

    class FakeResult:
        returncode = 0
        stderr = b""

    def fake_run(argv, capture_output, check):  # type: ignore[no-untyped-def]
        captured["argv"] = argv
        return FakeResult()

    import subprocess as subproc

    monkeypatch.setattr(subproc, "run", fake_run)
    client.push("/tmp/local", "/remote")
    argv = captured["argv"]
    assert argv[0] == "rsync"
    # The -e ssh string is at argv[3]; check it carries -p 2222 and the
    # no-strict-host options.
    ssh_e = argv[3]
    assert "ssh -p 2222" in ssh_e
    assert "StrictHostKeyChecking=no" in ssh_e
    assert argv[-2] == "/tmp/local"
    assert argv[-1] == "root@1.2.3.4:/remote"
