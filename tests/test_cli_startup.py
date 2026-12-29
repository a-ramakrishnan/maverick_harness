import io
import json
import os
import socket
import stat
from pathlib import Path
from typing import Self

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from rich.console import Console

from maverick_harness.agent.factory import (
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    check_ollama_context_mismatch,
    detect_local_ollama_models,
    mask_secret,
    save_env_key,
)
from maverick_harness.cli import _resolve_startup_model, main
from maverick_harness.server.app import create_app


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
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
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

    # Interactive with no Ollama + no keys: user enters OpenRouter key (declines saving)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    inputs = iter(["2", "n"])
    monkeypatch.setattr(console, "input", lambda _prompt="": next(inputs))
    monkeypatch.setattr("click.prompt", lambda *_a, **_kw: "sk-or-test-123")
    chosen = _resolve_startup_model(None, interactive=True, console=console)
    assert chosen == DEFAULT_OPENROUTER_MODEL
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-test-123"


def test_headless_missing_openai_key_prints_clean_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.agent.factory.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    runner = CliRunner()
    res = runner.invoke(main, ["--prompt", "hi", "--model", DEFAULT_MODEL])
    assert res.exit_code == 1
    assert "Missing OPENAI_API_KEY" in res.output
    assert "--model ollama:" in res.output
    assert "Traceback" not in res.output


def test_save_env_key_sets_0600_and_updates_in_place(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=keep\nOPENAI_API_KEY=old\n", encoding="utf-8")
    save_env_key("OPENAI_API_KEY", "sk-new-secret-9999", env_path=env_file)
    save_env_key("OPENROUTER_API_KEY", "sk-or-added-8888", env_path=env_file)

    text = env_file.read_text(encoding="utf-8")
    assert "OTHER=keep" in text
    assert "OPENAI_API_KEY=sk-new-secret-9999" in text
    assert "OPENAI_API_KEY=old" not in text
    assert "OPENROUTER_API_KEY=sk-or-added-8888" in text
    if os.name == "posix":
        mode = stat.S_IMODE(env_file.stat().st_mode)
        assert mode == 0o600
    assert mask_secret("sk-new-secret-9999") == "sk-n...9999"


def test_doctor_reports_status_without_crashing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)
    monkeypatch.setattr(
        "maverick_harness.cli.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"uv", "docker"} else None,
    )

    class _FakeProc:
        returncode = 0
        stdout = "29.9.3\n"

    monkeypatch.setattr(
        "maverick_harness.cli.subprocess.run", lambda *_a, **_kw: _FakeProc()
    )
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(
        "maverick_harness.server.app.get_static_ui_dir", lambda *_a, **_kw: tmp_path
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-doctor-test-1234")
    runner = CliRunner()
    for args in (["doctor"], ["--doctor"]):
        res = runner.invoke(main, args)
        assert res.exit_code == 0, res.output
        assert "Environment Check" in res.output
        assert "OPENAI_API_KEY: yes" in res.output
        assert "sk-doctor-test-1234" not in res.output
        assert "sk-d" not in res.output


def test_doctor_detects_ollama_context_mismatch_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.cli.detect_local_ollama_models", lambda: ["qwen3.5:4b"]
    )
    monkeypatch.setattr(
        "maverick_harness.cli.detect_ollama_running_models",
        lambda: [{"name": "qwen3.5:4b", "context_length": 8192}],
    )
    monkeypatch.setattr(
        "maverick_harness.cli.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"uv", "docker"} else None,
    )

    class _FakeProc:
        returncode = 0
        stdout = "29.9.3\n"

    monkeypatch.setattr(
        "maverick_harness.cli.subprocess.run", lambda *_a, **_kw: _FakeProc()
    )
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(
        "maverick_harness.server.app.get_static_ui_dir", lambda *_a, **_kw: tmp_path
    )
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    runner = CliRunner()
    res = runner.invoke(main, ["doctor"])
    assert res.exit_code == 1
    assert "8,192" in res.output
    assert "OLLAMA_CONTEXT_LENGTH" in res.output


def test_f129_doctor_does_not_fail_on_unverified_ollama_4096_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.cli.detect_local_ollama_models", lambda: ["qwen3.5:9b"]
    )
    monkeypatch.setattr(
        "maverick_harness.cli.detect_ollama_running_models",
        lambda: [{"name": "qwen3.5:9b", "context_length": 4096}],
    )
    monkeypatch.setattr(
        "maverick_harness.cli.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"uv", "docker"} else None,
    )

    class _FakeProc:
        returncode = 0
        stdout = "29.9.3\n"

    monkeypatch.setattr(
        "maverick_harness.cli.subprocess.run", lambda *_a, **_kw: _FakeProc()
    )
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(
        "maverick_harness.server.app.get_static_ui_dir", lambda *_a, **_kw: tmp_path
    )
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    runner = CliRunner()
    res = runner.invoke(main, ["doctor"])
    assert res.exit_code == 0, res.output
    assert "Unverified" in res.output


def test_server_defaults_health_swarm_and_evals_to_detected_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:4b"],
    )

    seen: dict[str, str] = {}

    class _FakeSwarmReport:
        def model_dump(self) -> dict[str, object]:
            return {"results": [], "succeeded": 0, "failed": 0}

    class _FakeSwarmRunner:
        def __init__(self, *, default_model: str, **_kw: object) -> None:
            seen["swarm"] = default_model

        async def run_all(self, _tasks: object) -> _FakeSwarmReport:
            return _FakeSwarmReport()

    class _FakeEvalRunner:
        def __init__(self, *, default_model: str, **_kw: object) -> None:
            seen["eval"] = default_model

        async def run(self, _cases: object) -> _FakeSwarmReport:
            return _FakeSwarmReport()

    monkeypatch.setattr("maverick_harness.server.app.SwarmRunner", _FakeSwarmRunner)
    monkeypatch.setattr("maverick_harness.server.app.EvalRunner", _FakeEvalRunner)
    monkeypatch.setattr("maverick_harness.server.app.load_eval_suite", lambda _p: [])

    app = create_app(api_token="tok-det", default_model="ollama:qwen3.5:4b")
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-det"}

    health = client.get("/api/health", headers=headers)
    assert health.status_code == 200
    body = health.json()
    assert body["default_model"] == "ollama:qwen3.5:4b"
    assert "ollama:qwen3.5:4b" in body["models"]

    r_swarm = client.post(
        "/api/swarm/run",
        headers=headers,
        json={"tasks": [{"id": "t1", "prompt": "hi", "agent_name": "explore"}]},
    )
    assert r_swarm.status_code == 200
    assert seen["swarm"] == "ollama:qwen3.5:4b"

    r_eval = client.post(
        "/api/evals/run",
        headers=headers,
        json={"eval_file": "tasks/maverick_evals.json"},
    )
    assert r_eval.status_code == 200
    assert seen["eval"] == "ollama:qwen3.5:4b"


def test_server_serves_static_ui_and_preserves_api_security(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(
        "<!doctype html><title>Mel UI</title>", encoding="utf-8"
    )
    (tmp_path / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app = create_app(api_token="static-tok", static_ui_dir=tmp_path)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    # Root and SPA routes serve index.html without needing Bearer token
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Mel UI" in r_root.text

    r_spa = client.get("/swarm")
    assert r_spa.status_code == 200
    assert "Mel UI" in r_spa.text

    r_asset = client.get("/assets/app.js")
    assert r_asset.status_code == 200
    assert "console.log('ok')" in r_asset.text

    # API routes still require Bearer token and return 404 (not index.html) when unknown
    assert client.get("/api/health").status_code == 401
    assert (
        client.get(
            "/api/health", headers={"Authorization": "Bearer static-tok"}
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/nonexistent", headers={"Authorization": "Bearer static-tok"}
        ).status_code
        == 404
    )

    # Non-loopback Host header is still blocked even on static UI
    r_evil = client.get("/", headers={"Host": "evil.example.com"})
    assert r_evil.status_code == 403


def test_doctor_warns_on_optional_items_and_notes_unloaded_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.cli.detect_local_ollama_models", lambda: ["qwen3.5:4b"]
    )
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)
    monkeypatch.setattr("maverick_harness.cli.shutil.which", lambda _name: None)
    monkeypatch.setattr(
        "maverick_harness.server.app.get_static_ui_dir", lambda *_a, **_kw: None
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    runner = CliRunner()
    res = runner.invoke(main, ["doctor"])
    # Optional checks (uv, Docker, Web UI) warn rather than failing exit code
    assert res.exit_code == 0, res.output
    assert "WARN" in res.output
    assert "Not checked" in res.output


def test_api_models_reflects_available_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:4b"],
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    app = create_app(api_token="tok-m", default_model="ollama:qwen3.5:4b")
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-m"}

    r1 = client.get("/api/models", headers=headers)
    assert r1.status_code == 200
    assert r1.json()["models"] == ["ollama:qwen3.5:4b"]
    assert "ollama:qwen3-coder" not in r1.json()["models"]

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    r2 = client.get("/api/models", headers=headers)
    assert r2.status_code == 200
    assert DEFAULT_MODEL in r2.json()["models"]
    assert "ollama:qwen3.5:4b" in r2.json()["models"]


def test_init_writes_env_and_never_overwrites_without_confirmation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    env_file = tmp_path / ".env"

    # 1. Existing file declined -> untouched
    env_file.write_text("OPENAI_API_KEY=keep-original\n", encoding="utf-8")
    inputs_decline = iter(["1", "n"])
    monkeypatch.setattr(Console, "input", lambda _self, _p="": next(inputs_decline))
    monkeypatch.setattr("click.prompt", lambda *_a, **_kw: "sk-new-should-not-write")

    runner = CliRunner()
    res1 = runner.invoke(main, ["init", "--env-file", str(env_file)])
    assert res1.exit_code == 0, res1.output
    assert env_file.read_text(encoding="utf-8") == "OPENAI_API_KEY=keep-original\n"

    # 2. Confirmed overwrite -> writes new key with 0600
    inputs_confirm = iter(["1", "y"])
    monkeypatch.setattr(Console, "input", lambda _self, _p="": next(inputs_confirm))
    monkeypatch.setattr("click.prompt", lambda *_a, **_kw: "sk-confirmed-9999")
    res2 = runner.invoke(main, ["init", "--env-file", str(env_file)])
    assert res2.exit_code == 0, res2.output
    assert "OPENAI_API_KEY=sk-confirmed-9999" in env_file.read_text(encoding="utf-8")
    assert "sk-confirmed-9999" not in res2.output


def test_check_ollama_context_mismatch_warns_only_when_smaller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # F129: /api/ps reporting 4,096 alone (dynamic-context Ollama build) does NOT warn.
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_ollama_running_models",
        lambda **_kw: [{"name": "qwen3.5:9b", "context_length": 4096}],
    )
    assert check_ollama_context_mismatch("ollama:qwen3.5:9b") is None

    # F129: real request reading > 4,096 tokens in full -> NO warning.
    assert (
        check_ollama_context_mismatch(
            "ollama:qwen3.5:9b",
            observed_prompt_tokens=17523,
            estimated_prompt_tokens=17500,
        )
        is None
    )

    # F129: real request truncated to <= 4,096 despite a larger prompt -> warning stays!
    warn_4096 = check_ollama_context_mismatch(
        "ollama:qwen3.5:9b",
        observed_prompt_tokens=4096,
        estimated_prompt_tokens=8000,
    )
    assert warn_4096 is not None
    assert "4,096" in warn_4096
    assert "OLLAMA_CONTEXT_LENGTH" in warn_4096

    # Explicit non-4096 smaller context still warns when smaller than assumed window.
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_ollama_running_models",
        lambda **_kw: [{"name": "qwen3.5:4b", "context_length": 8192}],
    )
    warn = check_ollama_context_mismatch("ollama:qwen3.5:4b")
    assert warn is not None
    assert "8,192" in warn
    assert "OLLAMA_CONTEXT_LENGTH" in warn

    # Matches when context_window override is 8192
    assert (
        check_ollama_context_mismatch("ollama:qwen3.5:4b", context_window=8192) is None
    )

    # No warning if real request usage already exceeds the reported context_length
    assert (
        check_ollama_context_mismatch(
            "ollama:qwen3.5:4b",
            observed_prompt_tokens=12000,
            estimated_prompt_tokens=12000,
        )
        is None
    )

    # No warning when Ollama reports no running models
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_ollama_running_models",
        lambda **_kw: [],
    )
    assert check_ollama_context_mismatch("ollama:qwen3.5:4b") is None


def test_f129_runner_warns_on_real_ollama_4096_truncation_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end F129 check in HarnessRunner: >4,096 read in full -> no warning; truncated to 4,096 -> warning."""
    import asyncio

    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    from maverick_harness.agent.loop import CodingAgent
    from maverick_harness.harness.events import BudgetWarning
    from maverick_harness.harness.runner import HarnessRunner

    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_ollama_running_models",
        lambda **_kw: [{"name": "qwen3.5:9b", "context_length": 4096}],
    )
    big_prompt = "alpha beta gamma delta " * 1400  # > 5,000 estimated tokens

    def _make_runner(reported_input_tokens: int) -> HarnessRunner:
        def _responder(_messages: object, _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart("ok")],
                usage=RequestUsage(input_tokens=reported_input_tokens, output_tokens=5),
            )

        monkeypatch.setattr(
            "maverick_harness.agent.loop.create_model",
            lambda *_a, **_kw: FunctionModel(_responder),
        )
        agent = CodingAgent(
            model_spec="ollama:qwen3.5:9b",
            workspace_root=tmp_path,
            include_lsp=False,
        )
        return HarnessRunner(agent)

    async def _run(reported_in: int) -> list[BudgetWarning]:
        r = _make_runner(reported_in)
        warns: list[BudgetWarning] = []
        async for ev in r.run_turn(big_prompt):
            if isinstance(ev, BudgetWarning) and "4,096" in ev.message:
                warns.append(ev)
        await r.agent.aclose()
        return warns

    # 1. Full prompt read (>4,096 tokens reported by Ollama) -> NO warning.
    assert asyncio.run(_run(6200)) == []

    # 2. Prompt truncated to 4,096 despite >5,000 tokens sent -> warning emitted!
    trunc_warns = asyncio.run(_run(4096))
    assert len(trunc_warns) == 1
    assert "4,096" in trunc_warns[0].message
    assert "OLLAMA_CONTEXT_LENGTH" in trunc_warns[0].message


def test_actionable_errors_for_ollama_docker_and_port_in_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    runner = CliRunner()

    # 1. Ollama not reachable
    def _fail_urlopen(*_a: object, **_kw: object) -> None:
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _fail_urlopen)
    r1 = runner.invoke(main, ["--prompt", "hi", "--model", "ollama:qwen3.5:4b"])
    assert r1.exit_code == 1
    assert "Ollama is not reachable" in r1.output
    assert "Traceback" not in r1.output

    # 2. Ollama reachable, model not pulled
    payload = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            self.close()

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda _req, timeout=1.5: _FakeResp(payload)
    )
    r2 = runner.invoke(main, ["--prompt", "hi", "--model", "ollama:missing-model"])
    assert r2.exit_code == 1
    assert "ollama pull missing-model" in r2.output
    assert "Traceback" not in r2.output

    # 3. Docker not running with --sandbox docker
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(
        "maverick_harness.cli.shutil.which", lambda _n: "/usr/bin/docker"
    )

    class _StoppedProc:
        returncode = 1
        stdout = ""

    monkeypatch.setattr(
        "maverick_harness.cli.subprocess.run", lambda *_a, **_kw: _StoppedProc()
    )
    r3 = runner.invoke(
        main, ["--prompt", "hi", "--model", DEFAULT_MODEL, "--sandbox", "docker"]
    )
    assert r3.exit_code == 1
    assert "Docker is not running" in r3.output
    assert "Traceback" not in r3.output

    # 4. Port already in use on --serve
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy_port = s.getsockname()[1]
        r4 = runner.invoke(
            main, ["--serve", "--host", "127.0.0.1", "--port", str(busy_port)]
        )
        assert r4.exit_code == 1
        assert "already in use" in r4.output
        assert "Traceback" not in r4.output


def test_serve_opens_signed_in_url_and_respects_no_browser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(
        "maverick_harness.server.app.get_static_ui_dir", lambda *_a, **_kw: tmp_path
    )
    monkeypatch.setattr(
        "maverick_harness.server.lifecycle.ReadyNotifyingServer.run",
        lambda *_a, **_kw: None,
    )

    opened: list[str] = []
    monkeypatch.setattr("maverick_harness.cli.time.sleep", lambda _s: None)
    monkeypatch.setattr("maverick_harness.cli.webbrowser.open", opened.append)

    class _ImmediateThread:
        def __init__(self, *, target: object, daemon: bool = True) -> None:
            self._target = target

        def start(self) -> None:
            assert callable(self._target)
            self._target()

    monkeypatch.setattr("maverick_harness.cli.threading.Thread", _ImmediateThread)

    # Pick a free ephemeral port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    runner = CliRunner()
    r_open = runner.invoke(
        main, ["--serve", "--host", "127.0.0.1", "--port", str(free_port)]
    )
    assert r_open.exit_code == 0, r_open.output
    assert len(opened) == 1
    assert opened[0].startswith(f"http://127.0.0.1:{free_port}/#token=")

    opened.clear()
    r_no = runner.invoke(
        main,
        ["--serve", "--no-browser", "--host", "127.0.0.1", "--port", str(free_port)],
    )
    assert r_no.exit_code == 0, r_no.output
    assert opened == []


def test_load_harness_env_project_overrides_user_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from maverick_harness.agent.factory import load_harness_env

    fake_home = tmp_path / "home"
    user_env = fake_home / ".maverick" / ".env"
    user_env.parent.mkdir(parents=True)
    user_env.write_text(
        "OPENAI_API_KEY=from-home\nOPENROUTER_API_KEY=only-home\n", encoding="utf-8"
    )

    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / ".env").write_text("OPENAI_API_KEY=from-project\n", encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.chdir(project_dir)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    load_harness_env()
    assert os.environ["OPENAI_API_KEY"] == "from-project"
    assert os.environ["OPENROUTER_API_KEY"] == "only-home"


def test_eval_report_includes_ollama_context_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from maverick_harness.evals.runner import EvalRunner

    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_ollama_running_models",
        lambda **_kw: [{"name": "qwen3.5:4b", "context_length": 8192}],
    )
    runner = EvalRunner(suite_name="empty", default_model="ollama:qwen3.5:4b")
    report = asyncio.run(runner.run([]))
    assert len(report.warnings) == 1
    assert "8,192" in report.warnings[0]
    assert "OLLAMA_CONTEXT_LENGTH" in report.warnings[0]


def test_first_run_safety_notice_shown_once_and_skipped_for_docker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from maverick_harness.cli import _maybe_show_first_run_safety_notice

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("maverick_harness.cli._is_docker_daemon_running", lambda: True)

    # Skipped for docker sandbox
    buf_docker = io.StringIO()
    _maybe_show_first_run_safety_notice(
        Console(file=buf_docker), sandbox_type="docker", container_mode=False
    )
    assert buf_docker.getvalue() == ""
    assert not (tmp_path / ".maverick" / "safety_notice_seen").exists()

    # Shown once for local sandbox
    buf1 = io.StringIO()
    _maybe_show_first_run_safety_notice(
        Console(file=buf1), sandbox_type="local", container_mode=False
    )
    assert "Safety notice" in buf1.getvalue()
    assert "--sandbox docker" in buf1.getvalue()
    assert (tmp_path / ".maverick" / "safety_notice_seen").is_file()

    # Not shown on second run
    buf2 = io.StringIO()
    _maybe_show_first_run_safety_notice(
        Console(file=buf2), sandbox_type="local", container_mode=False
    )
    assert buf2.getvalue() == ""


def test_auto_approve_local_headless_requires_yes_and_profile_safe_sets_docker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    runner = CliRunner()
    res = runner.invoke(
        main,
        ["--prompt", "hi", "--model", DEFAULT_MODEL, "--auto-approve", "--no-trace"],
    )
    assert res.exit_code == 1
    assert "--yes" in res.output
    assert "Traceback" not in res.output

    # --profile safe switches to docker & approvals=ask and prints startup line
    monkeypatch.setattr("maverick_harness.cli.shutil.which", lambda _n: None)
    res_safe = runner.invoke(
        main,
        ["--prompt", "hi", "--model", DEFAULT_MODEL, "--profile", "safe", "--no-trace"],
    )
    assert "Profile: safe" in res_safe.output
    assert "sandbox=docker" in res_safe.output
    assert "subagents=read-only" in res_safe.output


def test_tui_help_lists_every_handled_slash_command() -> None:
    import re

    from maverick_harness.tui import app as tui_app

    source = Path(tui_app.__file__).read_text(encoding="utf-8")
    handled = set(re.findall(r'["\'](/[a-z]+)(?:\s|["\'])', source))
    documented = {cmd for cmd, _desc, _ex in tui_app.TUI_COMMANDS}
    assert handled <= documented, f"Undocumented TUI commands: {handled - documented}"


def test_estimate_cost_usd_and_redacted_trace_replay_last(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    from maverick_harness.agent.factory import estimate_cost_usd
    from maverick_harness.harness.events import AssistantReply, ToolCallStarted
    from maverick_harness.harness.trace import TraceLogger

    # Pricing: known cloud model vs local model
    cost = estimate_cost_usd(
        "openai:gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=500_000,
    )
    assert cost is not None
    assert round(cost, 4) == round((0.5 * 0.15) + (0.5 * 0.075) + 0.60, 4)
    assert estimate_cost_usd(DEFAULT_MODEL, 100_000, 10_000) is not None
    assert (
        estimate_cost_usd("openrouter:anthropic/claude-opus-4-beta", 1000, 100) is None
    )
    assert estimate_cost_usd("ollama:qwen3.5:4b", 10_000, 500) is None

    # Redacted trace writing + replay --last opens newest trace
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    traces_dir = tmp_path / ".maverick" / "traces"
    older = traces_dir / "20261210-100000-build.jsonl"
    newer = traces_dir / "20261211-100000-build.jsonl"

    TraceLogger(older).log_event(
        AssistantReply(text="old", input_tokens=10, output_tokens=5, requests=1)
    )
    time.sleep(0.02)
    t_new = TraceLogger(newer)
    t_new.log_event(
        ToolCallStarted(
            tool_name="run_bash",
            args="curl -H 'Authorization: Bearer sk-secret-token-1234567890abcdef'",
        )
    )
    t_new.log_event(
        AssistantReply(
            text="Using key sk-proj-supersecretvalue1234567890",
            input_tokens=100,
            output_tokens=20,
            cache_read_tokens=40,
            requests=2,
        )
    )

    raw_text = newer.read_text(encoding="utf-8")
    assert "sk-secret-token-1234567890abcdef" not in raw_text
    assert "sk-proj-supersecretvalue1234567890" not in raw_text
    assert "[REDACTED]" in raw_text
    if os.name == "posix":
        assert stat.S_IMODE(newer.stat().st_mode) == 0o600
        assert stat.S_IMODE(traces_dir.stat().st_mode) == 0o700

    runner = CliRunner()
    res = runner.invoke(main, ["replay", "--last"])
    assert res.exit_code == 0, res.output
    assert newer.name in res.output
    assert "100 in" in res.output


def test_anthropic_provider_factory_startup_doctor_and_server_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.models.anthropic import AnthropicModel

    from maverick_harness.agent.factory import (
        DEFAULT_ANTHROPIC_MODEL,
        create_model,
        estimate_cost_usd,
        list_available_models,
    )

    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.agent.factory.load_harness_env", lambda: None)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.server.app.detect_local_ollama_models", list)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models", list
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    # 1. Missing key gives actionable error
    with pytest.raises(RuntimeError, match="Missing ANTHROPIC_API_KEY"):
        create_model(DEFAULT_ANTHROPIC_MODEL)

    # 2. With key set: create_model returns AnthropicModel with caching & 8 retries
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-key-9999")
    model = create_model(DEFAULT_ANTHROPIC_MODEL)
    assert isinstance(model, AnthropicModel)
    assert model.client.max_retries == 8
    assert model.settings is not None
    assert model.settings.get("anthropic_cache") == "5m"
    assert model.settings.get("anthropic_cache_instructions") == "5m"
    assert model.settings.get("anthropic_cache_tool_definitions") == "5m"

    # Verify prompt caching actually emits cache_control over HTTP
    import asyncio

    import httpx2
    from anthropic import AsyncAnthropic
    from pydantic_ai import Agent
    from pydantic_ai.providers.anthropic import AnthropicProvider

    captured_body: dict[str, object] = {}

    def _fake_handler(request: httpx2.Request) -> httpx2.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        sse_lines = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_test","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"pong"}}\n\n',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}\n\n',
            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(sse_lines).encode("utf-8"),
        )

    fake_http = httpx2.AsyncClient(transport=httpx2.MockTransport(_fake_handler))
    cached_model = AnthropicModel(
        "claude-opus-5-5",
        provider=AnthropicProvider(
            anthropic_client=AsyncAnthropic(
                api_key="sk-ant-test", http_client=fake_http
            )
        ),
        settings=model.settings,
    )
    asyncio.run(Agent(cached_model, instructions="You are helpful.").run("ping"))
    assert "cache_control" in json.dumps(captured_body)

    console = Console(file=io.StringIO())
    assert (
        _resolve_startup_model(None, interactive=False, console=console)
        == DEFAULT_ANTHROPIC_MODEL
    )
    avail = list_available_models()
    assert DEFAULT_ANTHROPIC_MODEL in avail
    assert "anthropic:claude-sonnet-5-5" in avail

    # 3. Exact pricing for current 5.5 Anthropic model IDs
    opus_cost = estimate_cost_usd("anthropic:claude-opus-5-5", 1_000_000, 1_000_000)
    sonnet_cost = estimate_cost_usd("anthropic:claude-sonnet-5-5", 1_000_000, 1_000_000)
    assert opus_cost == pytest.approx(24.0)
    assert sonnet_cost == pytest.approx(12.0)

    # 4. Server provider settings endpoint masks and persists ANTHROPIC_API_KEY
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = create_app(api_token="tok-ant")
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-ant"}

    r1 = client.get("/api/settings/providers", headers=headers)
    assert r1.status_code == 200
    assert r1.json()["anthropic"]["configured"] is False

    r2 = client.post(
        "/api/settings/providers",
        headers=headers,
        json={"anthropic_api_key": "sk-ant-live-secret-4321", "save_to_env": False},
    )
    assert r2.status_code == 200
    body = r2.json()
    assert body["anthropic"]["configured"] is True
    assert body["anthropic"]["masked_key"] == "sk-a...4321"
    assert "sk-ant-live-secret-4321" not in json.dumps(body)
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-live-secret-4321"


def test_server_provider_settings_endpoints_mask_secrets_and_require_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("maverick_harness.server.app.detect_local_ollama_models", list)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = create_app(api_token="test-tok")
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    # Requires Bearer token
    assert client.get("/api/settings/providers").status_code == 401

    headers = {"Authorization": "Bearer test-tok"}
    r1 = client.get("/api/settings/providers", headers=headers)
    assert r1.status_code == 200
    assert r1.json()["openai"]["configured"] is False

    r2 = client.post(
        "/api/settings/providers",
        headers=headers,
        json={"openai_api_key": "sk-live-secret-abcd", "save_to_env": False},
    )
    assert r2.status_code == 200
    body = r2.json()
    assert body["openai"]["configured"] is True
    assert body["openai"]["masked_key"] == "sk-l...abcd"
    assert "sk-live-secret-abcd" not in json.dumps(body)
    assert os.environ["OPENAI_API_KEY"] == "sk-live-secret-abcd"


def test_cli_version_flag_prints_installed_version() -> None:
    from importlib.metadata import version

    expected = version("maverick-harness")
    runner = CliRunner()
    for flag in ("--version", "-V"):
        res = runner.invoke(main, [flag])
        assert res.exit_code == 0, res.output
        assert expected in res.output
