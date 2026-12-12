#!/usr/bin/env python3
"""Calibration-panel driver — runs an Ollama Cloud panel across a bank.

For each `(panel_model, item)` pair in the panel YAML, this script:

  1. Sends the item's prompt to Ollama Cloud (or any base_url-compatible
     endpoint) via ``POST {base_url}/chat``.
  2. Scores the returned completion against the item's reference
     answer using ``math_verifier.grade_completion``.
  3. Persists an ``Attempt`` record under
     ``cycle_id="panel-<panel_name>"`` so
     ``LmadaptDb.audit_probe_leak`` knows it's panel traffic and
     ``lmadapt calibrate-mmle`` picks it up.

After every row is recorded the script optionally invokes
``calibrate-mmle`` end-to-end so a single ``python scripts/run_panel.py
--auto-calibrate`` produces the calibrated ``(a, b)`` bank artefact
Paper 1 depends on.

Auth
----

Set ``OLLAMA_API_KEY`` before invoking. Local-daemon mode (no auth)
is supported via ``--base-url http://localhost:11434/api``.

Concurrency
-----------

Defaults to ``--workers 4`` — Ollama Cloud's free tier rate-limits
fairly aggressively; production runs should pass ``--workers 1`` and
``--max-retries 5`` to be polite.

Cost guard
----------

``--max-rows`` caps the total number of (model, item) requests
issued; the run aborts (and exits 4) if the cap would be exceeded.
This is the cheapest way to keep an accidental "panel × all of
gsm8k-train" from running away.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml

from lmadapt import (
    Attempt,
    Item,
    ItemStore,
    JudgeDecision,
)

# Make math_verifier importable when this script is run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from math_verifier import grade_completion  # noqa: E402

logger = logging.getLogger("scripts.run_panel")


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


@dataclass
class PanelModel:
    panel_id: str
    ollama_model: str


@dataclass
class PanelSpec:
    panel_name: str
    bank_names: list[str]
    models: list[PanelModel]
    max_tokens: int = 256
    temperature: float = 0.0
    # Optional per-bank skill tag overrides (e.g., {"math-500": "math"})
    skill_tags: list[str] = dataclasses.field(default_factory=lambda: ["math"])

    # Back-compat: scripts that still inspect spec.bank_name expect a
    # single-string field. Expose it as a comma-joined view.
    @property
    def bank_name(self) -> str:
        return ",".join(self.bank_names)

    @classmethod
    def from_yaml(cls, path: Path) -> PanelSpec:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"panel YAML must be a mapping; got {type(raw).__name__}")
        models = [PanelModel(**m) for m in raw.get("models", [])]
        if not models:
            raise ValueError("panel YAML lists no models")
        # bank_name accepts a string, comma-separated string, or a list.
        bank_field = raw.get("bank_name") or raw.get("bank_names")
        if bank_field is None:
            raise ValueError("panel YAML missing required `bank_name` or `bank_names` field")
        if isinstance(bank_field, str):
            bank_names = [b.strip() for b in bank_field.split(",") if b.strip()]
        elif isinstance(bank_field, list):
            bank_names = [str(b).strip() for b in bank_field if str(b).strip()]
        else:
            raise ValueError(
                f"bank_name must be a string or list; got {type(bank_field).__name__}"
            )
        if not bank_names:
            raise ValueError("panel YAML lists no banks")
        skill_raw = raw.get("skill_tags") or ["math"]
        if isinstance(skill_raw, str):
            skill_tags = [s.strip() for s in skill_raw.split(",") if s.strip()]
        else:
            skill_tags = [str(s) for s in skill_raw]
        return cls(
            panel_name=raw["panel_name"],
            bank_names=bank_names,
            models=models,
            max_tokens=int(raw.get("max_tokens", 256)),
            temperature=float(raw.get("temperature", 0.0)),
            skill_tags=skill_tags,
        )


# ---------------------------------------------------------------------------
# Ollama Cloud client
# ---------------------------------------------------------------------------


class OllamaClient:
    """Minimal blocking client for ``POST {base_url}/chat`` that
    talks to either Ollama Cloud (`https://ollama.com/api`) or a
    local daemon (`http://localhost:11434/api`)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://ollama.com/api",
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"
        self._session.headers["Accept"] = "application/json"
        self._session.headers["Content-Type"] = "application/json"

    def chat(
        self,
        model: str,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        max_retries: int = 3,
        backoff_seconds: float = 4.0,
    ) -> str:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        last_err = ""
        for attempt in range(max_retries):
            try:
                resp = self._session.post(
                    f"{self.base_url}/chat",
                    json=body,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_err = repr(exc)
                time.sleep(backoff_seconds * (attempt + 1))
                continue
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(backoff_seconds * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            message = payload.get("message") or {}
            content = message.get("content")
            if not isinstance(content, str):
                raise RuntimeError(f"unexpected Ollama response shape: {payload!r}")
            return content
        raise RuntimeError(f"all retries failed; last error: {last_err}")


# ---------------------------------------------------------------------------
# Panel run
# ---------------------------------------------------------------------------


@dataclass
class RowResult:
    panel_id: str
    item_id: str
    reward: float
    completion: str
    error: str | None


def _item_reference(item: Item) -> str | None:
    """Resolve the reference answer from an item's metadata.

    The HuggingFace importer stores GSM8K's gold answer under
    ``reference_answer``; the synthetic seed in run_smoke.py uses
    plain ``reference``. We also accept ``answer`` / ``solution``
    for hand-rolled banks.
    """
    for key, value in item.metadata:
        if key in {"reference", "reference_answer", "answer", "solution"}:
            return value
    return None


_ANSWER_NUDGE = (
    "\n\nAfter your reasoning, finish your response with a line of "
    "exactly `#### <number>` (no units, no extra characters)."
)


def _run_one(
    client: OllamaClient,
    spec: PanelSpec,
    model: PanelModel,
    item: Item,
) -> RowResult:
    reference = _item_reference(item) or ""
    # Nudge the model toward the canonical GSM8K-style answer format
    # so math_verifier.extract_answer finds the answer regardless of
    # how verbose the chain-of-thought is. Models that ignore the
    # nudge still get a fair score when the trailing-number regex
    # catches their final answer.
    prompt = item.prompt + _ANSWER_NUDGE
    try:
        completion = client.chat(
            model.ollama_model,
            prompt,
            max_tokens=spec.max_tokens,
            temperature=spec.temperature,
        )
    except Exception as exc:  # noqa: BLE001
        return RowResult(
            panel_id=model.panel_id,
            item_id=item.item_id,
            reward=0.0,
            completion="",
            error=repr(exc),
        )

    if not reference:
        return RowResult(
            panel_id=model.panel_id,
            item_id=item.item_id,
            reward=0.0,
            completion=completion,
            error="no reference answer in item metadata",
        )
    reward = grade_completion(completion, reference)
    return RowResult(
        panel_id=model.panel_id,
        item_id=item.item_id,
        reward=reward,
        completion=completion,
        error=None,
    )


def _persist_row(
    store: ItemStore,
    result: RowResult,
    spec: PanelSpec,
) -> None:
    if result.error is not None:
        # Skip persistence for failed rows; they'll be retried by a
        # re-invocation under the same cycle_id (the audit then
        # treats the recovered rows as new evidence).
        return
    passed = result.reward >= 0.5
    decision = JudgeDecision(
        "pass" if passed else "fail",
        float(result.reward),
        1.0,
        None,
    )
    attempt = Attempt(
        f"panel-{spec.panel_name}-{result.panel_id}-{result.item_id}",
        result.item_id,
        result.panel_id,
        "panel",
        result.completion,
        decision,
    )
    attempt.cycle_id = f"panel-{spec.panel_name}"
    store.insert_attempt(attempt)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="lmadapt Paper-1 calibration panel driver.")
    p.add_argument("panel", type=Path, help="Path to a panel YAML spec.")
    p.add_argument(
        "--db-path",
        default="panel.db",
        help="Persistent sled DB path; defaults to ./panel.db so the "
        "Attempts stay around for `calibrate-mmle`.",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("OLLAMA_BASE_URL", "https://ollama.com/api"),
        help="Ollama API base URL. Default: $OLLAMA_BASE_URL or "
        "https://ollama.com/api.",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("OLLAMA_API_KEY"),
        help="Bearer token. Default: $OLLAMA_API_KEY.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent in-flight requests. Cloud's free tier dislikes high values.",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries on 429 / 5xx / network failure per request.",
    )
    p.add_argument(
        "--bank-limit",
        type=int,
        default=None,
        help="Cap on items loaded from the bank preset (None = no cap).",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=10000,
        help="Cost guard: refuse to run if total rows would exceed this.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("panel-trace.jsonl"),
        help="JSONL trace of every row (model, item, reward, error).",
    )
    p.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="After persistence, invoke `lmadapt calibrate-mmle` "
        "with --cycle-prefix panel-<panel_name>.",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    if args.api_key is None and "localhost" not in args.base_url:
        print(
            "[panel] OLLAMA_API_KEY not set and --base-url is not localhost; refusing to run.",
            file=sys.stderr,
        )
        return 2

    spec = PanelSpec.from_yaml(args.panel)
    Path(args.db_path).mkdir(parents=True, exist_ok=True)
    store = ItemStore.open(args.db_path)

    # Resolve the bank(s) → load if not present.
    from lmadapt.importers import import_paper1_bench  # noqa: PLC0415

    for bank in spec.bank_names:
        n_imported = import_paper1_bench(store, bank, limit=args.bank_limit)
        logger.info("loaded %d items for bank %s", n_imported, bank)

    # Collect items across every skill tag the panel calibrates against
    # (math by default; mixed-bench panels may include 'reasoning',
    # 'code', etc.). Deduplicate via the item_id since some banks tag
    # an item with multiple skills.
    seen: set[str] = set()
    items: list[Item] = []
    for skill in spec.skill_tags:
        for iid in store.items_by_skill(skill):
            if iid in seen:
                continue
            seen.add(iid)
            it = store.get_item(iid)
            if it is not None:
                items.append(it)

    total_rows = len(items) * len(spec.models)
    if total_rows == 0:
        print("[panel] empty (models × items) — nothing to do", file=sys.stderr)
        return 3
    if total_rows > args.max_rows:
        print(
            f"[panel] {total_rows} rows would exceed --max-rows {args.max_rows}; aborting",
            file=sys.stderr,
        )
        return 4
    logger.info(
        "running %d rows: %d items × %d models",
        total_rows,
        len(items),
        len(spec.models),
    )

    client = OllamaClient(api_key=args.api_key, base_url=args.base_url)

    started = time.time()
    results: list[RowResult] = []
    work = [(model, item) for model in spec.models for item in items]

    with (
        args.output.open("w", encoding="utf-8") as trace,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = {
            pool.submit(_run_one, client, spec, model, item): (
                model.panel_id,
                item.item_id,
            )
            for model, item in work
        }
        for i, fut in enumerate(as_completed(futures)):
            row = fut.result()
            results.append(row)
            _persist_row(store, row, spec)
            trace.write(json.dumps(dataclasses.asdict(row)) + "\n")
            if (i + 1) % 50 == 0:
                logger.info(
                    "row %d / %d (%.1f%%); elapsed=%.0fs",
                    i + 1,
                    total_rows,
                    100 * (i + 1) / total_rows,
                    time.time() - started,
                )

    n_ok = sum(1 for r in results if r.error is None)
    n_fail = total_rows - n_ok
    n_pass = sum(1 for r in results if r.error is None and r.reward >= 0.5)
    summary = {
        "panel_name": spec.panel_name,
        "bank_name": spec.bank_name,
        "models": len(spec.models),
        "items": len(items),
        "rows_total": total_rows,
        "rows_ok": n_ok,
        "rows_failed": n_fail,
        "rows_passed": n_pass,
        "pass_rate": (n_pass / max(n_ok, 1)),
        "elapsed_seconds": time.time() - started,
        "trace_path": str(args.output),
        "db_path": args.db_path,
    }
    print(json.dumps(summary, indent=2))

    if args.auto_calibrate:
        import gc  # noqa: PLC0415
        import shutil  # noqa: PLC0415
        import subprocess  # noqa: PLC0415

        # Release the sled file lock before invoking the calibrator
        # subprocess: sled only allows one process to hold the DB at
        # a time, and the parent's open ItemStore would otherwise
        # block the child's open() with a WouldBlock IO error.
        del store
        gc.collect()

        # Auto-resolve the CLI binary: prefer `lmadapt-cli` (current
        # crate name), fall back to `lmadapt` if a user has aliased
        # the release build into their PATH.
        cli_bin = shutil.which("lmadapt-cli") or shutil.which("lmadapt")
        if cli_bin is None:
            # Last-ditch: look for a workspace-local release build.
            local = Path(__file__).resolve().parent.parent / "target" / "release" / "lmadapt-cli"
            cli_bin = str(local) if local.exists() else None
        if cli_bin is None:
            print(
                "[panel] auto-calibrate requested but no `lmadapt-cli` "
                "binary found on PATH or under target/release/.",
                file=sys.stderr,
            )
            return 5

        cycle_prefix = f"panel-{spec.panel_name}"
        trace_path = str(Path(args.db_path).with_name("calibration-mmle.jsonl"))
        cmd = [
            cli_bin,
            "--db-path",
            str(args.db_path),
            "calibrate-mmle",
            "--cycle-prefix",
            cycle_prefix,
            "--trace-path",
            trace_path,
        ]
        logger.info("auto-calibrating: %s", " ".join(cmd))
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            print(f"[panel] calibrate-mmle exited {rc}", file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
