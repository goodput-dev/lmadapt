"""Provisioner interface and Vast.ai REST client wrapper.

The skeleton in M1 P0 ships:
- the [`Provisioner`] protocol that the orchestrator depends on;
- a [`VastProvisioner`] that wraps the vast.ai REST API for search + create
  + destroy (the production path);
- a [`MockProvisioner`] in-memory implementation that drives the same
  state-machine without ever touching the network — this is what every
  test in `tests/` uses, and what the M5 1000-lifecycle simulation gate
  will exercise.

Streaming logs, heartbeat, and recovery wire-in are scheduled for M3
per ROADMAP.md.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Protocol

import requests
from pydantic import BaseModel

from skyharness.spec import ProvisioningConstraints


class InstanceHandle(BaseModel):
    """Opaque handle to a provisioned vast.ai instance."""

    instance_id: str
    volume_id: str | None = None
    public_ipv4: str | None = None
    ssh_port: int | None = None
    dph_total: float = 0.0
    created_at: float


class Provisioner(Protocol):
    """Anything that can provision and tear down a GPU instance.

    Implementations MUST guarantee that `destroy(handle)` is idempotent
    — calling it multiple times for the same handle (or for a handle
    that was never alive) must not raise. The orchestrator relies on
    this when its mandatory-teardown `finally` block runs more than
    once due to crash recovery.
    """

    def search(self, constraints: ProvisioningConstraints) -> list[dict[str, object]]:
        """Return a ranked list of offer dicts matching the constraints."""

    def create(
        self,
        offer_id: str,
        constraints: ProvisioningConstraints,
    ) -> InstanceHandle:
        """Rent the given offer. Returns when the instance is reachable."""

    def destroy(self, handle: InstanceHandle) -> None:
        """Idempotent teardown. Must remove the instance AND any attached
        volume so no zombie storage charges accrue."""


# ---------------------------------------------------------------------------
# Vast.ai REST wrapper
# ---------------------------------------------------------------------------

VAST_API_BASE = "https://console.vast.ai/api/v0"


class VastProvisioner:
    """Thin wrapper around vast.ai's REST API.

    Only the four operations the orchestrator needs in M1 are implemented:
    `search`, `create`, `destroy`, and a private heartbeat poll the
    runner uses to detect preemption. Streaming logs and rsync staging
    live in the runner, not here.

    The API key is read from `VAST_API_KEY` by default; pass `api_key`
    explicitly to bypass the env.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = VAST_API_BASE,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("VAST_API_KEY")
        if not self.api_key:
            raise ValueError(
                "vast.ai API key not provided; set VAST_API_KEY or "
                "pass api_key= to VastProvisioner",
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )

    def search(self, constraints: ProvisioningConstraints) -> list[dict[str, object]]:
        # Vast.ai's "search" is a POST with a JSON query body. The
        # structure below mirrors the constraints we expose in the
        # SweepSpec. Real production code will need a richer query
        # template — this is the M1 skeleton.
        query: dict[str, object] = {
            "verified": {"eq": True},
            "external": {"eq": False},
            "gpu_name": {"eq": constraints.gpu_name},
            "num_gpus": {"eq": constraints.num_gpus},
            "dph_total": {"lte": constraints.max_dph_per_gpu * constraints.num_gpus},
            "rentable": {"eq": True},
        }
        if constraints.min_dlperf is not None:
            query["dlperf"] = {"gte": constraints.min_dlperf}
        if constraints.region is not None:
            query["geolocation"] = {"eq": constraints.region}
        if constraints.interruptible:
            query["type"] = {"eq": "bid"}

        response = self._session.put(
            f"{self.base_url}/bundles/",
            json={"q": query, "order": [["dph_total", "asc"]]},
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        offers = body.get("offers", [])
        if not isinstance(offers, list):
            raise RuntimeError(f"unexpected vast.ai search response shape: {body!r}")
        return list(offers)

    def create(
        self,
        offer_id: str,
        constraints: ProvisioningConstraints,
    ) -> InstanceHandle:
        body: dict[str, object] = {
            "client_id": "me",
            "image": constraints.image,
            "disk": 32,  # GB; production should make this configurable
            "label": "skyharness",
        }
        response = self._session.put(
            f"{self.base_url}/asks/{offer_id}/",
            json=body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        new_id = data.get("new_contract") or data.get("id")
        if not new_id:
            raise RuntimeError(f"vast.ai create did not return an instance id: {data!r}")
        instance_id = str(new_id)
        dph_total = float(data.get("dph_total", 0.0))

        # Poll the instance until vast.ai resolves SSH details. Newly
        # rented instances often need 30-90s before public_ipaddr /
        # ssh_port are populated; without these the orchestrator's
        # SSH path has no way to reach the instance.
        details = self._wait_for_ssh_details(instance_id)
        return InstanceHandle(
            instance_id=instance_id,
            volume_id=details.get("volume_id"),
            public_ipv4=details.get("public_ipaddr"),
            ssh_port=details.get("ssh_port"),
            dph_total=dph_total,
            created_at=time.time(),
        )

    def _wait_for_ssh_details(
        self,
        instance_id: str,
        *,
        max_wait: float = 240.0,
        poll: float = 5.0,
    ) -> dict[str, Any]:
        """Poll the vast.ai instance-details endpoint until SSH
        coordinates are present, then return them. Raises after
        `max_wait` seconds — the orchestrator catches this and
        triggers mandatory teardown so we never leave a paid-for
        instance running that we cannot connect to."""
        deadline = time.time() + max_wait
        url = f"{self.base_url}/instances/{instance_id}/"
        last_payload: dict[str, object] = {}
        while time.time() < deadline:
            try:
                resp = self._session.get(url, timeout=self.timeout)
            except requests.RequestException:
                time.sleep(poll)
                continue
            if resp.status_code != 200:
                time.sleep(poll)
                continue
            payload = resp.json() or {}
            instance = (
                payload.get("instance") if isinstance(payload.get("instance"), dict) else payload
            )
            if not isinstance(instance, dict):
                instance = {}
            last_payload = instance
            ssh_host = instance.get("public_ipaddr")
            ssh_port = instance.get("ssh_port")
            actual_status = str(instance.get("actual_status", "")).lower()
            if ssh_host and ssh_port and actual_status in {"", "running"}:
                return {
                    "public_ipaddr": str(ssh_host),
                    "ssh_port": int(ssh_port),
                    "volume_id": instance.get("disk_name"),
                }
            time.sleep(poll)
        raise RuntimeError(
            f"vast.ai instance {instance_id} did not expose SSH details "
            f"within {max_wait:.0f}s; last payload: {last_payload!r}",
        )

    def destroy(self, handle: InstanceHandle) -> None:
        # Idempotent: a 404 on the destroy endpoint means the instance
        # is already gone, which is exactly the post-condition we want.
        url = f"{self.base_url}/instances/{handle.instance_id}/"
        try:
            response = self._session.delete(url, timeout=self.timeout)
        except requests.RequestException:
            # Network blip on teardown — fall through to the reaper.
            return
        if response.status_code in (200, 204, 404):
            return
        response.raise_for_status()


# ---------------------------------------------------------------------------
# Mock provisioner (test / dry-run path)
# ---------------------------------------------------------------------------


class MockProvisioner:
    """In-memory provisioner used by tests, dry-runs, and the future
    1000-lifecycle CI simulation. Tracks the set of "alive" handles and
    refuses to leak any (which is what the simulation gate asserts).
    """

    def __init__(self, mock_dph: float = 0.50) -> None:
        self.mock_dph = mock_dph
        self.alive: dict[str, InstanceHandle] = {}
        self.history: list[tuple[str, str]] = []  # (event, instance_id)

    def search(self, constraints: ProvisioningConstraints) -> list[dict[str, object]]:
        # Three synthetic offers, all matching the constraints.
        return [
            {
                "id": f"mock-offer-{i}",
                "gpu_name": constraints.gpu_name,
                "num_gpus": constraints.num_gpus,
                "dph_total": self.mock_dph * constraints.num_gpus,
                "geolocation": constraints.region or "US",
                "verified": True,
            }
            for i in range(3)
        ]

    def create(
        self,
        offer_id: str,  # noqa: ARG002 — kept to satisfy the Provisioner protocol
        constraints: ProvisioningConstraints,
    ) -> InstanceHandle:
        instance_id = f"mock-{uuid.uuid4().hex[:8]}"
        handle = InstanceHandle(
            instance_id=instance_id,
            volume_id=f"vol-{instance_id}",
            public_ipv4="127.0.0.1",
            ssh_port=22,
            dph_total=self.mock_dph * constraints.num_gpus,
            created_at=time.time(),
        )
        self.alive[instance_id] = handle
        self.history.append(("create", instance_id))
        return handle

    def destroy(self, handle: InstanceHandle) -> None:
        # Idempotent — double-destroy is allowed.
        if handle.instance_id in self.alive:
            del self.alive[handle.instance_id]
            self.history.append(("destroy", handle.instance_id))
        else:
            self.history.append(("destroy-noop", handle.instance_id))
