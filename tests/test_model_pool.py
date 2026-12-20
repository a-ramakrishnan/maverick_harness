"""Tests for M9 steps 1-2: available model pool, LM Studio probe, provider health & capability registry."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any, Self

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.capabilities import (
    build_pool_capabilities,
    get_model_capabilities,
)
from maverick_harness.agent.factory import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_MODEL,
    GLOBAL_PROVIDER_HEALTH,
    NO_MODEL_AVAILABLE_ERROR,
    ProviderHealthTracker,
    build_model_pool,
    detect_local_lmstudio_models,
    list_available_models,
    save_env_key,
)
from maverick_harness.agent.pricing import load_price_table
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import _resolve_startup_model
from maverick_harness.cli import main as cli_main
from maverick_harness.context.compaction import context_window_for_model
from maverick_harness.harness.events import ProviderUnavailable, RunError
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app


@pytest.fixture(autouse=True)
def _reset_global_health() -> Any:
    GLOBAL_PROVIDER_HEALTH.clear_all()
    yield
    GLOBAL_PROVIDER_HEALTH.clear_all()


def _clear_all_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_BASE_URL",
        "LMSTUDIO_BASE_URL",
    ):
        # Ensure monkeypatch tracks the key's pre-test absence even if code under
        # test later populates os.environ via load_harness_env() / settings API.
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. Available model pool across all surfaces
# ---------------------------------------------------------------------------


def test_pool_only_anthropic_key_filters_all_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-only")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    # 1. Pool & list_available_models
    pool = build_model_pool()
    assert list(pool.models_by_provider.keys()) == ["anthropic"]
    assert all(m.startswith("anthropic:") for m in pool.all_models)
    assert pool.unavailable_providers["openai"] == "no OPENAI_API_KEY"
    assert pool.unavailable_providers["openrouter"] == "no OPENROUTER_API_KEY"
    assert pool.unavailable_providers["ollama"] == "Ollama not running"
    assert pool.unavailable_providers["lmstudio"] == "LM Studio not running"

    # Default model whose key is missing is NOT added
    avail_with_missing_default = list_available_models(DEFAULT_MODEL)
    assert DEFAULT_MODEL not in avail_with_missing_default
    assert all(m.startswith("anthropic:") for m in avail_with_missing_default)

    # 2. Server /api/models & /api/health
    app = create_app(
        api_token="tok-m9",
        default_model=DEFAULT_MODEL,
        default_workspace_root=tmp_path,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-m9"}

    r_models = client.get("/api/models", headers=headers)
    assert r_models.status_code == 200
    body = r_models.json()
    assert body["models"]
    assert all(m.startswith("anthropic:") for m in body["models"])
    assert body["unavailable_providers"]["openai"] == "no OPENAI_API_KEY"

    r_health = client.get("/api/health", headers=headers)
    assert r_health.status_code == 200
    assert all(m.startswith("anthropic:") for m in r_health.json()["models"])

    # 3. ACP model picker
    acp_agent = MelAcpAgent(
        default_model=DEFAULT_ANTHROPIC_MODEL,
        mcp_enabled=False,
        trace_sessions=False,
        acp_db_path=tmp_path / "acp.db",
    )

    async def _check_acp() -> None:
        sess = await acp_agent._open_session(
            "acp-m9", tmp_path, DEFAULT_ANTHROPIC_MODEL
        )
        try:
            opts = acp_agent._session_config_options(sess)
            model_opt = next(o for o in opts if o.id == "model")
            values = [opt.value for opt in model_opt.options]  # type: ignore[union-attr]
            assert values
            assert all(v.startswith("anthropic:") for v in values)
        finally:
            sess.runner.agent.close()

    asyncio.run(_check_acp())


def test_pool_no_keys_and_ollama_running_returns_only_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:9b", "llama3.2:latest"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    pool = build_model_pool(DEFAULT_MODEL)
    assert pool.all_models == ["ollama:qwen3.5:9b", "ollama:llama3.2:latest"]
    assert list(pool.models_by_provider.keys()) == ["ollama"]
    assert DEFAULT_MODEL not in pool.all_models


def test_pool_empty_returns_empty_and_startup_fails_with_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_local_lmstudio_models", list)

    pool = build_model_pool(DEFAULT_MODEL)
    assert pool.is_empty
    assert pool.all_models == []
    assert list_available_models(DEFAULT_MODEL) == []

    # Startup fails immediately with clear actionable message (not DEFAULT_MODELS)
    import click

    with pytest.raises(click.ClickException) as exc_info:
        _resolve_startup_model(None, interactive=False, console=Console(quiet=True))
    assert NO_MODEL_AVAILABLE_ERROR in str(exc_info.value)

    runner = CliRunner()
    res = runner.invoke(cli_main, ["--prompt", "hello"])
    assert res.exit_code != 0
    assert NO_MODEL_AVAILABLE_ERROR in res.output


def test_pool_finds_key_only_in_user_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    # Write ANTHROPIC_API_KEY only to isolated ~/.maverick/.env (not in os.environ)
    env_file = Path.home() / ".maverick" / ".env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("ANTHROPIC_API_KEY=sk-ant-from-dotenv\n", encoding="utf-8")

    avail = list_available_models()
    assert avail
    assert all(m.startswith("anthropic:") for m in avail)


class _FakeUrlResp(io.BytesIO):
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_a: object) -> None:
        self.close()


def test_lmstudio_live_probe_and_stopped_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )

    seen_urls: list[str] = []
    running = [True]

    def _fake_urlopen(req: Any, timeout: float = 1.5) -> _FakeUrlResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(url)
        if not running[0]:
            raise OSError("connection refused")
        assert url.endswith("/v1/models")
        payload = json.dumps(
            {
                "data": [
                    {"id": "qwen2.5-coder-7b-instruct"},
                    {"id": "text-embedding-nomic"},
                ]
            }
        ).encode("utf-8")
        return _FakeUrlResp(payload)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    base_url = "http://127.0.0.1:1234/v1"
    monkeypatch.setenv("LMSTUDIO_BASE_URL", base_url)
    assert detect_local_lmstudio_models(base_url) == ["qwen2.5-coder-7b-instruct"]

    pool_live = build_model_pool()
    assert pool_live.all_models == ["lmstudio:qwen2.5-coder-7b-instruct"]
    assert "lmstudio" not in pool_live.unavailable_providers
    assert any(u == "http://127.0.0.1:1234/v1/models" for u in seen_urls)

    # Once stopped, LM Studio disappears with clear reason
    running[0] = False
    pool_down = build_model_pool()
    assert pool_down.all_models == []
    assert pool_down.unavailable_providers["lmstudio"] == "LM Studio not running"


# ---------------------------------------------------------------------------
# 2. Per-session provider health: 401 drop, 429/500 pause, key save restores
# ---------------------------------------------------------------------------


def test_provider_health_401_drops_with_one_notice_and_key_save_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bad-key")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    class _FakeAuthError(RuntimeError):
        status_code = 401

    def _raise_401(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise _FakeAuthError("Error code: 401 - invalid x-api-key")

    agent = build_agent_from_spec(
        "build",
        model_spec=DEFAULT_ANTHROPIC_MODEL,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent._agent.model = FunctionModel(_raise_401)
    runner = HarnessRunner(agent)
    trace_path = tmp_path / "health_401.jsonl"
    tracer = TraceLogger(trace_path)

    async def _run_twice() -> tuple[list[Any], list[Any]]:
        e1 = [ev async for ev in runner.run_turn("turn 1")]
        e2 = [ev async for ev in runner.run_turn("turn 2")]
        return e1, e2

    ev1, ev2 = asyncio.run(_run_twice())
    for ev in [*ev1, *ev2]:
        tracer.log_event(ev)
    agent.close()

    # First 401 emits ONE ProviderUnavailable event; second does NOT duplicate it
    unavail_1 = [e for e in ev1 if isinstance(e, ProviderUnavailable)]
    unavail_2 = [e for e in ev2 if isinstance(e, ProviderUnavailable)]
    assert len(unavail_1) == 1
    assert unavail_1[0].provider == "anthropic"
    assert unavail_1[0].action == "dropped"
    assert "401" in unavail_1[0].reason
    assert unavail_2 == []
    assert any(isinstance(e, RunError) for e in ev1)

    # Trace file recorded exactly one ProviderUnavailable event
    trace_rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    unavail_rows = [
        r for r in trace_rows if r.get("event_type") == "ProviderUnavailable"
    ]
    assert len(unavail_rows) == 1
    assert unavail_rows[0]["action"] == "dropped"

    # Pool excludes anthropic with reason
    pool_dropped = build_model_pool(health=runner.provider_health)
    assert "anthropic" not in pool_dropped.models_by_provider
    assert "401 earlier this session" in pool_dropped.unavailable_providers["anthropic"]

    # Saving a new key via save_env_key / clearing restores the provider
    GLOBAL_PROVIDER_HEALTH.record_error(
        "anthropic", "401 unauthorized", status_code=401
    )
    assert not GLOBAL_PROVIDER_HEALTH.is_available("anthropic")
    save_env_key("ANTHROPIC_API_KEY", "sk-ant-new-good", env_path=tmp_path / ".env")
    assert GLOBAL_PROVIDER_HEALTH.is_available("anthropic")

    runner.provider_health.clear_provider("anthropic")
    pool_restored = build_model_pool(health=runner.provider_health)
    assert "anthropic" in pool_restored.models_by_provider


def test_provider_health_429_and_500_pause_and_recover_with_fake_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    now = [100.0]
    health = ProviderHealthTracker(pause_seconds=30.0, clock=lambda: now[0])

    # 429 pauses openai for 30s
    ev_429 = health.record_error(
        "openai", "HTTP 429 Too Many Requests", status_code=429
    )
    assert ev_429 is not None
    assert ev_429.action == "paused"
    assert ev_429.pause_seconds == pytest.approx(30.0)
    assert not health.is_available("openai")

    # 500 behaves like 429 on anthropic
    ev_500 = health.record_error(
        "anthropic", "HTTP 500 Internal Server Error", status_code=500
    )
    assert ev_500 is not None
    assert ev_500.action == "paused"
    assert not health.is_available("anthropic")

    # During pause, both are omitted from pool with pause reasons
    pool_paused = build_model_pool(health=health)
    assert pool_paused.is_empty
    assert "429" in pool_paused.unavailable_providers["openai"]
    assert "500" in pool_paused.unavailable_providers["anthropic"]

    # Still paused at +29s
    now[0] = 129.0
    assert not health.is_available("openai")
    assert not health.is_available("anthropic")

    # Back at +30s
    now[0] = 130.0
    assert health.is_available("openai")
    assert health.is_available("anthropic")
    pool_back = build_model_pool(health=health)
    assert "openai" in pool_back.models_by_provider
    assert "anthropic" in pool_back.models_by_provider


# ---------------------------------------------------------------------------
# 3. Capability registry: wraps existing tables, unknown -> "unknown", CLI
# ---------------------------------------------------------------------------


def test_capability_registry_matches_prices_toml_and_context_windows() -> None:
    tbl = load_price_table(use_cache=False)
    for model_name, expected_price in tbl.models.items():
        provider = "anthropic" if model_name.startswith("claude") else "openai"
        spec = f"{provider}:{model_name}"
        cap = get_model_capabilities(spec, price_table=tbl, probe_ollama=False)
        assert cap.context_window == context_window_for_model(spec)
        assert cap.price == expected_price
        assert cap.is_local is False
        assert cap.tool_calling is True


def test_capability_registry_unknown_models_report_unknown_not_false() -> None:
    for spec in (
        "openai:my-custom-finetune-v9",
        "openrouter:acme/unknown-model",
        "ollama:custom-local:7b",
        "lmstudio:some-gguf-model",
    ):
        cap = get_model_capabilities(spec, probe_ollama=False)
        assert cap.tool_calling == "unknown"
        assert cap.tool_calling is not False
        assert cap.vision == "unknown"
        assert cap.vision is not False
        assert cap.thinking == "unknown"
        assert cap.thinking is not False


def test_capability_registry_ollama_show_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _fake_urlopen(req: Any, timeout: float = 1.5) -> _FakeUrlResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        assert url == "http://127.0.0.1:11434/api/show"
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        payload = json.dumps(
            {"capabilities": ["completion", "tools", "thinking"]}
        ).encode("utf-8")
        return _FakeUrlResp(payload)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    cap = get_model_capabilities(
        "ollama:qwen3.5:9b",
        probe_ollama=True,
        ollama_base_url="http://127.0.0.1:11434/v1",
    )
    assert seen_payloads == [{"name": "qwen3.5:9b"}]
    assert cap.is_local is True
    assert cap.price is None
    assert cap.tool_calling is True
    assert cap.vision is False
    assert cap.thinking is True


def test_normal_run_keeps_prefix_fingerprint_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-normal")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    def _ok(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("ok")])

    agent = build_agent_from_spec(
        "build",
        model_spec=DEFAULT_ANTHROPIC_MODEL,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent._agent.model = FunctionModel(_ok)
    runner = HarnessRunner(agent)
    fp_before = agent.prefix_fingerprint

    async def _two_turns() -> None:
        _ = [ev async for ev in runner.run_turn("first")]
        _ = [ev async for ev in runner.run_turn("second")]

    asyncio.run(_two_turns())
    fp_after = agent.prefix_fingerprint
    agent.close()

    assert fp_after == fp_before
    assert runner.model_pool is not None
    assert list(runner.model_pool.models_by_provider.keys()) == ["anthropic"]


def test_server_saving_provider_key_clears_dropped_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bad")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.server.app.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.server.app.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    GLOBAL_PROVIDER_HEALTH.record_error("anthropic", "401 bad key", status_code=401)
    app = create_app(
        api_token="tok-recover",
        default_model=DEFAULT_ANTHROPIC_MODEL,
        default_workspace_root=tmp_path,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-recover"}

    r_before = client.get("/api/models", headers=headers)
    assert r_before.status_code == 200
    assert r_before.json()["models"] == []
    assert (
        "401 earlier this session"
        in r_before.json()["unavailable_providers"]["anthropic"]
    )

    r_save = client.post(
        "/api/settings/providers",
        headers=headers,
        json={"anthropic_api_key": "sk-ant-good-new"},
    )
    assert r_save.status_code == 200

    r_after = client.get("/api/models", headers=headers)
    assert r_after.status_code == 200
    assert any(m.startswith("anthropic:") for m in r_after.json()["models"])
    assert "anthropic" not in r_after.json()["unavailable_providers"]


def test_cli_models_and_doctor_models_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-cli-test")
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_local_lmstudio_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)

    runner = CliRunner()

    # mel models --json
    r_json = runner.invoke(cli_main, ["models", "--json"])
    assert r_json.exit_code == 0, r_json.output
    data = json.loads(r_json.output)
    assert all(m.startswith("anthropic:") for m in data["models"])
    assert data["unavailable_providers"]["openai"] == "no OPENAI_API_KEY"
    assert len(data["capabilities"]) == len(data["models"])
    assert data["capabilities"][0]["context_window"] == context_window_for_model(
        data["models"][0]
    )

    # mel doctor --no-mcp --models
    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp", "--models"])
    assert r_doc.exit_code == 0, r_doc.output
    assert "Models" in r_doc.output
    assert "anthropic=3" in r_doc.output
    assert "no OPENAI_API_KEY" in r_doc.output
    assert "Available Models" in r_doc.output

    # build_pool_capabilities helper
    pool = build_model_pool(ollama_models=[], lmstudio_models=[])
    assert "anthropic:claude-haiku-5-5" in pool.all_models
    caps = build_pool_capabilities(pool, probe_ollama=False)
    assert [c.model_spec for c in caps] == pool.all_models


def test_f66_error_classifier_ignores_bare_numbers_like_max_tokens_500() -> None:
    from maverick_harness.evals.replay import classify_provider_error

    for benign in (
        "Invalid parameter: max_tokens=500 is below minimum",
        "ValueError: expected <= 500 bytes, got 502",
        "line 403 column 401 syntax error",
        "budget limit 429 tokens exceeded",
    ):
        kind, code = classify_provider_error(benign)
        assert kind == "runtime_error", f"unexpected {kind} for {benign!r}"
        assert code is None

    health = ProviderHealthTracker()
    assert health.record_error("openai", "Invalid parameter: max_tokens=500") is None
    assert health.is_available("openai")

    # Real HTTP / SDK status errors still classify accurately
    assert classify_provider_error("HTTP 500 Internal Server Error") == (
        "server_error",
        500,
    )
    assert classify_provider_error("HTTP/1.1 503 Service Unavailable") == (
        "server_error",
        503,
    )
    assert classify_provider_error("status_code: 429, body: slow down") == (
        "rate_limit",
        429,
    )
    assert classify_provider_error("Error code: 401 - invalid x-api-key") == (
        "auth_error",
        401,
    )
    assert classify_provider_error("401 unauthorized") == ("auth_error", 401)
    assert classify_provider_error("Provider returned 502") == ("server_error", 502)


def test_f67_server_create_session_empty_pool_returns_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    app = create_app(
        api_token="tok-empty",
        default_model="",
        default_workspace_root=tmp_path,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-empty"}

    r = client.post("/api/sessions", headers=headers, json={})
    assert r.status_code == 400
    assert r.json()["detail"] == NO_MODEL_AVAILABLE_ERROR


def test_f68_web_session_401_drop_visible_in_models_health_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bad-session")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.server.app.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.server.app.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    class _Fake401(RuntimeError):
        status_code = 401

    def _raise_401(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise _Fake401("Error code: 401 - invalid x-api-key")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(_raise_401),
    )

    app = create_app(
        api_token="tok-f68",
        default_model=DEFAULT_ANTHROPIC_MODEL,
        default_workspace_root=tmp_path,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-f68"}

    r_sess = client.post(
        "/api/sessions",
        headers=headers,
        json={"model_spec": DEFAULT_ANTHROPIC_MODEL},
    )
    assert r_sess.status_code == 200, r_sess.text
    sid = r_sess.json()["session_id"]

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/turns",
        headers=headers,
        json={"prompt": "trigger 401"},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())
    assert "ProviderUnavailable" in body

    # /api/models, /api/health, and /api/settings/providers all reflect the 401 drop
    for ep in ("/api/models", "/api/health", "/api/settings/providers"):
        resp = client.get(ep, headers=headers)
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["models"] == [], ep
        assert (
            "401 earlier this session" in payload["unavailable_providers"]["anthropic"]
        ), ep

    # Saving a new key restores anthropic across all endpoints
    r_save = client.post(
        "/api/settings/providers",
        headers=headers,
        json={"anthropic_api_key": "sk-ant-restored"},
    )
    assert r_save.status_code == 200
    r_models_after = client.get("/api/models", headers=headers)
    assert "anthropic:claude-haiku-5-5" in r_models_after.json()["models"]
    assert "anthropic" not in r_models_after.json()["unavailable_providers"]
