"""Tests for the panel driver — verify spec parsing, client request
construction, and reward attribution without hitting the real
Ollama Cloud."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from run_panel import OllamaClient, PanelModel, PanelSpec, RowResult  # noqa: E402


def test_panel_spec_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    yaml_text = """
panel_name: t1
bank_name: gsm8k-test
max_tokens: 128
temperature: 0.0
models:
  - { panel_id: qwen, ollama_model: qwen2.5:7b }
  - { panel_id: llama, ollama_model: llama3.1:8b }
""".strip()
    p = tmp_path / "panel.yaml"
    p.write_text(yaml_text)
    spec = PanelSpec.from_yaml(p)
    assert spec.panel_name == "t1"
    assert spec.bank_name == "gsm8k-test"
    assert spec.max_tokens == 128
    assert len(spec.models) == 2
    assert spec.models[0] == PanelModel("qwen", "qwen2.5:7b")


def test_panel_spec_rejects_empty_models(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "panel.yaml"
    p.write_text("panel_name: x\nbank_name: gsm8k-test\nmodels: []\n")
    with pytest.raises(ValueError, match="no models"):
        PanelSpec.from_yaml(p)


def test_panel_spec_accepts_list_bank_name(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """`bank_name` can be a YAML list — needed for mixed-bench panels."""
    yaml_text = """
panel_name: mixed-test
bank_name:
  - gsm8k-test
  - math-500
skill_tags: [math]
models:
  - { panel_id: q, ollama_model: q:7b }
""".strip()
    p = tmp_path / "panel.yaml"
    p.write_text(yaml_text)
    spec = PanelSpec.from_yaml(p)
    assert spec.bank_names == ["gsm8k-test", "math-500"]
    # back-compat view keeps the old `bank_name` attribute callable.
    assert spec.bank_name == "gsm8k-test,math-500"
    assert spec.skill_tags == ["math"]


def test_panel_spec_accepts_comma_separated_bank_name(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """`bank_name: a,b` is sugar for the list form."""
    yaml_text = """
panel_name: mixed-test
bank_name: gsm8k-test,math-500
models:
  - { panel_id: q, ollama_model: q:7b }
""".strip()
    p = tmp_path / "panel.yaml"
    p.write_text(yaml_text)
    spec = PanelSpec.from_yaml(p)
    assert spec.bank_names == ["gsm8k-test", "math-500"]
    # skill_tags defaults to ["math"] when omitted.
    assert spec.skill_tags == ["math"]


def test_ollama_client_request_body(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Verify the chat() call posts the right body and parses the
    ``message.content`` field."""
    captured: dict[str, object] = {}

    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"message": {"content": "the answer is 42"}}

        def raise_for_status(self) -> None:
            return

    class FakeSession:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def post(self, url, json, timeout):  # type: ignore[no-untyped-def]
            captured["url"] = url
            captured["json"] = json
            captured["timeout"] = timeout
            return FakeResp()

    monkeypatch.setattr("requests.Session", FakeSession)
    client = OllamaClient(api_key="sk-key", base_url="https://ollama.com/api")
    out = client.chat("qwen2.5:7b", "what is 21 + 21?", max_tokens=64, temperature=0.0)
    assert out == "the answer is 42"
    assert captured["url"] == "https://ollama.com/api/chat"
    body = captured["json"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen2.5:7b"
    assert body["messages"][0]["role"] == "user"
    assert body["messages"][0]["content"] == "what is 21 + 21?"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "num_predict": 64}


def test_ollama_client_retries_on_429(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    state = {"calls": 0}

    class FakeResp429:
        status_code = 429
        text = "rate limited"

        def json(self) -> dict[str, object]:
            return {}

        def raise_for_status(self) -> None:
            return

    class FakeResp200:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"message": {"content": "ok"}}

        def raise_for_status(self) -> None:
            return

    class FakeSession:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def post(self, url, json, timeout):  # type: ignore[no-untyped-def]
            state["calls"] += 1
            return FakeResp429() if state["calls"] == 1 else FakeResp200()

    monkeypatch.setattr("requests.Session", FakeSession)
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)
    client = OllamaClient(api_key="sk", base_url="https://ollama.com/api")
    out = client.chat("qwen2.5:7b", "q", max_tokens=4, temperature=0.0)
    assert out == "ok"
    assert state["calls"] == 2


def test_row_result_dataclass_fields() -> None:
    row = RowResult(
        panel_id="qwen", item_id="q-0", reward=1.0, completion="42", error=None
    )
    assert row.panel_id == "qwen"
    assert row.reward == 1.0
    assert row.error is None
