import io
import json
import os
from typing import Self

import pytest
from click.testing import CliRunner
from rich.console import Console

from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    detect_local_ollama_models,
)
from maverick_harness.cli import _resolve_startup_model, main


def test_detect_local_ollama_models_parses_tags_and_handles_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "models": [
                {"name": "nomic-embed-text:latest"},
                {"name": "qwen3.5:4b"},
                {"name": "qwen3-coder"},
            ]
        }
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            self.close()

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda _req, timeout=1.5: _FakeResp(payload)
    )
    assert detect_local_ollama_models("http://localhost:11434/v1") == [
        "qwen3.5:4b",
        "qwen3-coder",
    ]

    def _fail(*_a: object, **_kw: object) -> None:
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _fail)
    assert detect_local_ollama_models("http://localhost:11434/v1") == []


def test_resolve_startup_model_auto_detects_ollama_and_prompts_for_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_dotenv", lambda *_a, **_kw: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    console = Console(file=io.StringIO())

    # Explicit --model always wins
    assert (
        _resolve_startup_model("openai:gpt-4o", interactive=True, console=console)
        == "openai:gpt-4o"
    )

    # Non-interactive uses detected local Ollama ONLY when no cloud key is set
    monkeypatch.setattr(
        "maverick_harness.cli.detect_local_ollama_models", lambda: ["qwen3.5:4b"]
    )
    assert (
        _resolve_startup_model(None, interactive=False, console=console)
        == "ollama:qwen3.5:4b"
    )

    # When OPENAI_API_KEY is set, cloud key wins over running Ollama
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert (
        _resolve_startup_model(None, interactive=False, console=console)
        == DEFAULT_MODEL
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Interactive with Ollama + no keys: default [1] chooses local Ollama
    monkeypatch.setattr(console, "input", lambda _prompt="": "")
    assert (
        _resolve_startup_model(None, interactive=True, console=console)
        == "ollama:qwen3.5:4b"
    )

    # Interactive with no Ollama + no keys: user enters OpenRouter key
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr(console, "input", lambda _prompt="": "2")
    monkeypatch.setattr("click.prompt", lambda *_a, **_kw: "sk-or-test-123")
    chosen = _resolve_startup_model(None, interactive=True, console=console)
    assert chosen == DEFAULT_OPENROUTER_MODEL
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-test-123"


def test_headless_missing_openai_key_prints_clean_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_dotenv", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.load_dotenv", lambda *_a, **_kw: False
    )
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    runner = CliRunner()
    res = runner.invoke(main, ["--prompt", "hi", "--model", DEFAULT_MODEL])
    assert res.exit_code == 1
    assert "Missing OPENAI_API_KEY" in res.output
    assert "--model ollama:" in res.output
    assert "Traceback" not in res.output
