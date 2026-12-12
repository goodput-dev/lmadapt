#!/usr/bin/env python3
"""Minimal Ollama Cloud probe — hits N models × M items, no DB, no HF.

Used as the first auth+sanity check before paying for a real
calibration-panel run. Prints a JSON summary and writes a JSONL
trace; never touches the lmadapt store.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import requests  # noqa: E402

from math_verifier import extract_answer, grade_completion  # noqa: E402

# Three deterministic arithmetic items with known references — keeps
# the probe self-contained and costs essentially nothing on small
# models.
ITEMS = [
    ("add-7-5", "What is 7 + 5? Give just the final answer.", "12"),
    ("sub-20-13", "Compute 20 - 13. Just the number.", "7"),
    ("mul-9-8", "What is 9 multiplied by 8? Answer with only the number.", "72"),
]


def chat(api_key: str, base_url: str, model: str, prompt: str, *, timeout: float = 60.0) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 64},
    }
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    return ((payload.get("message") or {}).get("content")) or ""


def main() -> int:
    p = argparse.ArgumentParser(description="Ollama Cloud auth + sanity probe.")
    p.add_argument(
        "--models",
        nargs="+",
        default=["ministral-3:3b", "gemma3:4b", "ministral-3:8b"],
        help="Ollama-side model identifiers (from /api/tags).",
    )
    p.add_argument("--base-url", default="https://ollama.com/api")
    p.add_argument("--output", default="runs/probe-ollama.jsonl")
    args = p.parse_args()

    api_key = os.environ.get("OLLAMA_API_KEY")
    if not api_key:
        print("[probe] OLLAMA_API_KEY not set", file=sys.stderr)
        return 2

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    rows = []
    with out_path.open("w", encoding="utf-8") as trace:
        for model in args.models:
            for item_id, prompt, reference in ITEMS:
                t0 = time.time()
                try:
                    completion = chat(api_key, args.base_url, model, prompt)
                    err = None
                except Exception as exc:  # noqa: BLE001
                    completion = ""
                    err = repr(exc)
                reward = grade_completion(completion, reference) if completion else 0.0
                row = {
                    "model": model,
                    "item_id": item_id,
                    "elapsed_s": round(time.time() - t0, 3),
                    "completion_preview": completion[:120],
                    "extracted": extract_answer(completion),
                    "reference": reference,
                    "reward": reward,
                    "error": err,
                }
                trace.write(json.dumps(row) + "\n")
                trace.flush()
                rows.append(row)
                tag = "PASS" if reward > 0.5 else ("FAIL" if err is None else "ERR")
                print(
                    f"[{tag}] {model:24s} {item_id:14s} "
                    f"reward={reward:.1f} extracted={row['extracted']!r}",
                    file=sys.stderr,
                )

    n_ok = sum(1 for r in rows if r["error"] is None)
    n_pass = sum(1 for r in rows if r["reward"] >= 0.5)
    summary = {
        "models": args.models,
        "rows_total": len(rows),
        "rows_ok": n_ok,
        "rows_failed": len(rows) - n_ok,
        "rows_passed": n_pass,
        "pass_rate": n_pass / max(n_ok, 1),
        "elapsed_seconds": round(time.time() - started, 2),
        "trace_path": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
