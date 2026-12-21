"""Tests for M9 Steps 3-5: role routing, fallback switching & capability filtering."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from rich.console import Console

from maverick_harness.agent.capabilities import ModelCapabilities
from maverick_harness.agent.factory import (
    DEFAULT_ANTHROPIC_MODEL,
    ProviderHealthTracker,
    build_model_pool,
    estimate_cost_usd,
    save_env_key,
)
from maverick_harness.agent.routing import (
    CapabilityRequirement,
    check_candidate_fits,
    load_models_config,
    resolve_role_model,
    select_context_upgrade_model,
    select_fallback_model,
)
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.agents.workers import parse_worker_markdown
from maverick_harness.cli import _resolve_startup_model
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.budget import BudgetTracker
from maverick_harness.harness.events import (
    AssistantReply,
    CacheBreak,
    ContextCompacted,
    ModelRequestStats,
    ModelSwitch,
    ProviderUnavailable,
    RunError,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app


def _clear_all_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_BASE_URL",
        "LMSTUDIO_BASE_URL",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)


def _stub_no_local_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in (
        "maverick_harness.agent.factory",
        "maverick_harness.server.app",
        "maverick_harness.cli",
    ):
        monkeypatch.setattr(f"{mod}.detect_local_ollama_models", lambda *_a, **_kw: [])
        monkeypatch.setattr(
            f"{mod}.detect_local_lmstudio_models", lambda *_a, **_kw: []
        )
    monkeypatch.setattr(
        "maverick_harness.cli.detect_ollama_running_models", lambda *_a, **_kw: []
    )


# ---------------------------------------------------------------------------
# 1. Step 3: Role config, precedence, skip warnings, subagent pricing & UI
# ---------------------------------------------------------------------------


def test_role_routing_skips_unavailable_and_reports_reason_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-only")

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nexplore = ["openai:gpt-4o-mini", "anthropic:claude-haiku-5-5"]\n',
        encoding="utf-8",
    )

    pool = build_model_pool()
    res = resolve_role_model(
        "explore",
        pool=pool,
        main_model="anthropic:claude-sonnet-5-5",
        workspace_root=tmp_path,
        req=CapabilityRequirement(requires_tools=True),
    )
    assert res.model_spec == "anthropic:claude-haiku-5-5"
    assert res.source == "repo"
    assert len(res.skipped) == 1
    assert res.skipped[0].model_spec == "openai:gpt-4o-mini"
    assert "no OPENAI_API_KEY" in res.skipped[0].reason


def test_role_routing_precedence_cli_worker_repo_user_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-prec")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-prec")

    user_cfg = Path.home() / ".maverick" / "config.toml"
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        "[models]\n"
        'explore = "openai:gpt-4o-mini"\n'
        'plan = "openai:gpt-6.1-terra"\n'
        'reviewer = "anthropic:claude-opus-5-5"\n',
        encoding="utf-8",
    )

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nexplore = "anthropic:claude-haiku-5-5"\n',
        encoding="utf-8",
    )

    pool = build_model_pool()
    main_m = "anthropic:claude-sonnet-5-5"

    # Level 1: CLI flag wins over everything
    r_cli = resolve_role_model(
        "explore",
        pool=pool,
        main_model=main_m,
        workspace_root=tmp_path,
        cli_override="openai:gpt-6.2-sol",
        worker_models=["anthropic:claude-opus-5-5"],
    )
    assert r_cli.model_spec == "openai:gpt-6.2-sol"
    assert r_cli.source == "cli"

    # Level 2: Worker file model (string or ordered list) wins over repo/user
    md = (
        "---\n"
        "name: explore\n"
        "description: Explorer\n"
        "model:\n"
        "  - openrouter:anthropic/claude-sonnet-4\n"
        "  - anthropic:claude-opus-5-5\n"
        "---\n\nExplore body.\n"
    )
    spec = parse_worker_markdown(md, path=tmp_path / "explore.md", source="project")
    assert spec.model_candidates == (
        "openrouter:anthropic/claude-sonnet-4",
        "anthropic:claude-opus-5-5",
    )
    r_worker = resolve_role_model(
        "explore",
        pool=pool,
        main_model=main_m,
        workspace_root=tmp_path,
        worker_models=spec.model_candidates,
    )
    assert r_worker.model_spec == "anthropic:claude-opus-5-5"
    assert r_worker.source == "worker"
    assert r_worker.skipped[0].model_spec == "openrouter:anthropic/claude-sonnet-4"

    # Level 3: Repo overrides user key-by-key
    r_repo = resolve_role_model(
        "explore", pool=pool, main_model=main_m, workspace_root=tmp_path
    )
    assert r_repo.model_spec == "anthropic:claude-haiku-5-5"
    assert r_repo.source == "repo"

    # Level 4: User config applies for keys not overridden by repo
    r_user = resolve_role_model(
        "plan", pool=pool, main_model=main_m, workspace_root=tmp_path
    )
    assert r_user.model_spec == "openai:gpt-6.1-terra"
    assert r_user.source == "user"

    # Level 5: Unconfigured role falls back to main model
    r_main = resolve_role_model(
        "summarizer", pool=pool, main_model=main_m, workspace_root=tmp_path
    )
    assert r_main.model_spec == main_m
    assert r_main.source == "main"


def test_role_no_available_entry_uses_main_and_bad_entries_warn_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-only")

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        "[models]\n"
        'explore = ["openai:gpt-4o-mini", "bad_no_colon", "bogus:model"]\n'
        'mystery_role = "anthropic:claude-haiku-5-5"\n',
        encoding="utf-8",
    )

    cfg = load_models_config(tmp_path)
    assert len(cfg.warnings) == 3
    assert any("bad_no_colon" in w for w in cfg.warnings)
    assert any("bogus" in w for w in cfg.warnings)
    assert any("mystery_role" in w for w in cfg.warnings)

    pool = build_model_pool()
    res = resolve_role_model(
        "explore",
        pool=pool,
        main_model="anthropic:claude-sonnet-5-5",
        config=cfg,
    )
    # Never fails the run: falls back to main model
    assert res.model_spec == "anthropic:claude-sonnet-5-5"
    assert res.source == "main"
    assert len(res.skipped) == 1
    assert res.skipped[0].model_spec == "openai:gpt-4o-mini"


def test_subagent_routed_to_haiku_is_priced_at_haiku_and_traced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-sub")

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        "[models]\n"
        'main = "anthropic:claude-sonnet-5-5"\n'
        'explore = ["openai:gpt-4o-mini", "anthropic:claude-haiku-5-5"]\n',
        encoding="utf-8",
    )

    created_specs: list[str] = []
    main_step = [0]

    def _main_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        main_step[0] += 1
        if main_step[0] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "list files"},
                        tool_call_id="del-1",
                    )
                ],
                usage=RequestUsage(input_tokens=1_000, output_tokens=100),
            )
        return ModelResponse(
            parts=[TextPart("Done exploring.")],
            usage=RequestUsage(input_tokens=1_500, output_tokens=100),
        )

    def _haiku_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("Found 3 files.")],
            usage=RequestUsage(input_tokens=20_000, output_tokens=2_000),
        )

    def _fake_create_model(spec: str, **_kw: Any) -> Any:
        created_specs.append(spec)
        if "haiku" in spec:
            return FunctionModel(_haiku_fn)
        return FunctionModel(_main_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _fake_create_model)

    # Startup resolves main = sonnet-5-5 from [models]
    resolved_main = _resolve_startup_model(
        None, interactive=False, console=Console(quiet=True), workspace_root=tmp_path
    )
    assert resolved_main == "anthropic:claude-sonnet-5-5"

    agent = build_agent_from_spec(
        "build",
        model_spec=resolved_main,
        policy=PermissionPolicy(mode="full_access", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    tracker = BudgetTracker()
    runner = HarnessRunner(agent, budget_tracker=tracker)

    async def _go() -> list[Any]:
        return [ev async for ev in runner.run_turn("Explore the repo")]

    events = asyncio.run(_go())
    agent.close()

    assert "anthropic:claude-haiku-5-5" in created_specs
    # Subagent's ModelRequestStats is forwarded into parent event stream/trace
    sub_stats = [
        ev
        for ev in events
        if isinstance(ev, ModelRequestStats) and ev.agent_name == "explore"
    ]
    assert len(sub_stats) == 1
    assert sub_stats[0].model_spec == "anthropic:claude-haiku-5-5"
    expected_haiku_cost = estimate_cost_usd(
        "anthropic:claude-haiku-5-5", 20_000, 2_000, 0
    )
    assert expected_haiku_cost is not None
    assert sub_stats[0].cost_usd == pytest.approx(expected_haiku_cost)
    # Budget tracker priced Haiku separately from Sonnet
    assert "anthropic:claude-haiku-5-5" in tracker.turn_by_model
    assert tracker.turn_by_model[
        "anthropic:claude-haiku-5-5"
    ].cost_usd == pytest.approx(expected_haiku_cost)
    # Skip warning for missing OPENAI_API_KEY recorded once
    assert any("no OPENAI_API_KEY" in w for w in agent.routing_warnings)


def test_cli_models_doctor_and_server_api_show_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ui")

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        "[models]\n"
        'main = "anthropic:claude-sonnet-5-5"\n'
        'explore = ["openai:gpt-4o-mini", "anthropic:claude-haiku-5-5"]\n'
        'fallback = ["anthropic:claude-haiku-5-5"]\n',
        encoding="utf-8",
    )

    runner = CliRunner()
    r_json = runner.invoke(cli_main, ["models", "--json"])
    assert r_json.exit_code == 0, r_json.output
    data = json.loads(r_json.output)
    roles_by_name = {r["role"]: r for r in data["roles"]}
    assert roles_by_name["main"]["model_spec"] == "anthropic:claude-sonnet-5-5"
    assert roles_by_name["explore"]["model_spec"] == "anthropic:claude-haiku-5-5"
    assert roles_by_name["explore"]["skipped"][0]["model_spec"] == "openai:gpt-4o-mini"
    assert data["fallback"] == ["anthropic:claude-haiku-5-5"]

    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp", "--models"])
    assert r_doc.exit_code == 0, r_doc.output
    assert "Roles" in r_doc.output
    assert "claude-haiku-5-5" in r_doc.output
    assert "no OPENAI_API_KEY" in r_doc.output

    app = create_app(
        api_token="tok-roles",
        default_model="anthropic:claude-sonnet-5-5",
        default_workspace_root=tmp_path,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-roles"}
    r_api = client.get("/api/models", headers=headers)
    assert r_api.status_code == 200
    api_roles = {r["role"]: r for r in r_api.json()["roles"]}
    assert api_roles["explore"]["model_spec"] == "anthropic:claude-haiku-5-5"
    assert r_api.json()["fallback"] == ["anthropic:claude-haiku-5-5"]


# ---------------------------------------------------------------------------
# 2. Step 4: Fallback on 429/401, cache_break=model_fallback, return to main
# ---------------------------------------------------------------------------


def test_fallback_429_switches_emits_cache_break_and_returns_after_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fb")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fb")

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    # First fallback is unavailable (no OPENROUTER_API_KEY) and must be skipped.
    repo_cfg.write_text(
        "[models]\n"
        'fallback = ["openrouter:anthropic/claude-sonnet-4", "openai:gpt-4o-mini"]\n',
        encoding="utf-8",
    )

    class _Fake429(RuntimeError):
        status_code = 429

    fail_anthropic = [False]

    def _anth_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if fail_anthropic[0]:
            raise _Fake429("HTTP 429 Too Many Requests")
        return ModelResponse(
            parts=[TextPart("from anthropic")],
            usage=RequestUsage(
                input_tokens=4_000, output_tokens=50, cache_read_tokens=2_000
            ),
        )

    def _openai_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("from openai fallback")],
            usage=RequestUsage(input_tokens=4_200, output_tokens=60),
        )

    def _fake_create_model(spec: str, **_kw: Any) -> Any:
        if spec.startswith("openai:"):
            return FunctionModel(_openai_fn)
        return FunctionModel(_anth_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _fake_create_model)

    now = [100.0]
    health = ProviderHealthTracker(pause_seconds=30.0, clock=lambda: now[0])
    agent = build_agent_from_spec(
        "build",
        model_spec=DEFAULT_ANTHROPIC_MODEL,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    runner = HarnessRunner(agent, provider_health=health)
    trace_path = tmp_path / "fallback.jsonl"
    tracer = TraceLogger(trace_path)

    async def _scenario() -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        # Turn 1: succeeds on anthropic with prompt cache reads
        e1 = [ev async for ev in runner.run_turn("turn 1")]
        # Turn 2: anthropic fails with 429 -> skips openrouter, switches to openai:gpt-4o-mini
        fail_anthropic[0] = True
        e2 = [ev async for ev in runner.run_turn("turn 2")]
        # Turn 3 at +10s: anthropic still paused -> stays on openai fallback
        now[0] = 110.0
        e3 = [ev async for ev in runner.run_turn("turn 3")]
        # Turn 4 at +31s: pause expired -> returns to anthropic main model
        now[0] = 131.0
        fail_anthropic[0] = False
        e4 = [ev async for ev in runner.run_turn("turn 4")]
        return e1, e2, e3, e4

    e1, e2, e3, e4 = asyncio.run(_scenario())
    for ev in [*e1, *e2, *e3, *e4]:
        tracer.log_event(ev)
    agent.close()

    # Turn 2 switched via fallback, succeeded, and recorded model_fallback cache break
    switches_2 = [ev for ev in e2 if isinstance(ev, ModelSwitch)]
    assert len(switches_2) == 1
    assert switches_2[0].from_model == DEFAULT_ANTHROPIC_MODEL
    assert switches_2[0].to_model == "openai:gpt-4o-mini"
    assert switches_2[0].reason == "fallback"
    assert switches_2[0].error_kind == "rate_limit"
    assert any(
        isinstance(ev, AssistantReply) and "from openai fallback" in ev.text
        for ev in e2
    )
    assert not any(isinstance(ev, RunError) for ev in e2)
    breaks_2 = [ev for ev in e2 if isinstance(ev, CacheBreak)]
    assert any(b.reason == "model_fallback" for b in breaks_2)
    assert any(isinstance(ev, ProviderUnavailable) for ev in e2)

    # Turn 3 stayed on fallback (no return switch yet)
    assert not any(isinstance(ev, ModelSwitch) for ev in e3)
    assert any(
        isinstance(ev, AssistantReply) and "from openai fallback" in ev.text
        for ev in e3
    )

    # Turn 4 returned to main once 30s pause ended
    switches_4 = [ev for ev in e4 if isinstance(ev, ModelSwitch)]
    assert len(switches_4) == 1
    assert switches_4[0].from_model == "openai:gpt-4o-mini"
    assert switches_4[0].to_model == DEFAULT_ANTHROPIC_MODEL
    assert switches_4[0].reason == "return_to_main"
    assert any(
        isinstance(ev, AssistantReply) and "from anthropic" in ev.text for ev in e4
    )

    # Trace file contains ModelSwitch records
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(r.get("event_type") == "ModelSwitch" for r in rows)


def test_fallback_401_stays_on_fallback_until_key_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bad")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-ok")

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nfallback = ["openai:gpt-4o-mini"]\n',
        encoding="utf-8",
    )

    class _Fake401(RuntimeError):
        status_code = 401

    anth_ok = [False]

    def _anth_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if not anth_ok[0]:
            raise _Fake401("Error code: 401 - invalid x-api-key")
        return ModelResponse(parts=[TextPart("anthropic restored")])

    def _openai_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("openai fallback")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda spec, **_kw: FunctionModel(
            _openai_fn if spec.startswith("openai:") else _anth_fn
        ),
    )

    now = [100.0]
    health = ProviderHealthTracker(pause_seconds=30.0, clock=lambda: now[0])
    agent = build_agent_from_spec(
        "build",
        model_spec=DEFAULT_ANTHROPIC_MODEL,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    runner = HarnessRunner(agent, provider_health=health)

    async def _scenario() -> tuple[list[Any], list[Any], list[Any]]:
        e1 = [ev async for ev in runner.run_turn("t1")]
        # Even hours later, 401 stays dropped until key is saved
        now[0] = 5000.0
        e2 = [ev async for ev in runner.run_turn("t2")]
        # User saves new key -> clears drop -> next turn returns to main
        save_env_key("ANTHROPIC_API_KEY", "sk-ant-fixed", env_path=tmp_path / ".env")
        health.clear_provider("anthropic")
        anth_ok[0] = True
        e3 = [ev async for ev in runner.run_turn("t3")]
        return e1, e2, e3

    e1, e2, e3 = asyncio.run(_scenario())
    agent.close()

    assert any(isinstance(ev, ModelSwitch) and ev.reason == "fallback" for ev in e1)
    assert not any(isinstance(ev, ModelSwitch) for ev in e2)
    assert any(
        isinstance(ev, AssistantReply) and "openai fallback" in ev.text for ev in e2
    )
    assert any(
        isinstance(ev, ModelSwitch)
        and ev.reason == "return_to_main"
        and ev.to_model == DEFAULT_ANTHROPIC_MODEL
        for ev in e3
    )
    assert any(
        isinstance(ev, AssistantReply) and "anthropic restored" in ev.text for ev in e3
    )


def test_no_fallback_configured_preserves_existing_error_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-err")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-unused")

    class _Fake429(RuntimeError):
        status_code = 429

    def _raise_429(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise _Fake429("HTTP 429 Too Many Requests")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(_raise_429),
    )

    agent = build_agent_from_spec(
        "build",
        model_spec=DEFAULT_ANTHROPIC_MODEL,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    runner = HarnessRunner(agent)
    events = asyncio.run(
        asyncio.wait_for(
            _collect(runner.run_turn("hello")),
            timeout=10,
        )
    )
    agent.close()

    # Decision 4: with no fallback configured, nothing switches and RunError is emitted
    assert not any(isinstance(ev, ModelSwitch) for ev in events)
    assert any(isinstance(ev, RunError) and "429" in ev.message for ev in events)


async def _collect(agen: Any) -> list[Any]:
    return [ev async for ev in agen]


# ---------------------------------------------------------------------------
# 3. Step 5: Capability filter (context window, tool_calling, vision, safeguard)
# ---------------------------------------------------------------------------


def test_capability_filter_context_window_tool_calling_and_unknown_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-cap")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:9b"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    pool = build_model_pool()

    # 32K Ollama window is skipped when context is 41K
    fits_small, reason_small, _ = check_candidate_fits(
        "ollama:qwen3.5:9b",
        pool=pool,
        req=CapabilityRequirement(min_context_tokens=41_000, requires_tools=True),
    )
    assert fits_small is False
    assert reason_small == "32K window < 41K context"

    # Unknown tool_calling ("unknown") passes when tools are required
    fits_unk, reason_unk, _ = check_candidate_fits(
        "ollama:qwen3.5:9b",
        pool=pool,
        req=CapabilityRequirement(min_context_tokens=8_000, requires_tools=True),
    )
    assert fits_unk is True
    assert reason_unk is None

    # Explicit tool_calling=False is skipped when tools are required
    no_tools_cap = ModelCapabilities(
        model_spec="ollama:qwen3.5:9b",
        provider="ollama",
        model_name="qwen3.5:9b",
        context_window=128_000,
        tool_calling=False,
        vision=False,
        thinking="unknown",
        price=None,
        is_local=True,
    )
    fits_nt, reason_nt, _ = check_candidate_fits(
        "ollama:qwen3.5:9b",
        pool=pool,
        req=CapabilityRequirement(requires_tools=True),
        capabilities_override=no_tools_cap,
    )
    assert fits_nt is False
    assert reason_nt == "tool calling not supported"

    # Vision check stays inactive by default, and enforces when requires_vision=True
    fits_v_off, _, _ = check_candidate_fits(
        "ollama:qwen3.5:9b",
        pool=pool,
        req=CapabilityRequirement(requires_tools=False, requires_vision=False),
        capabilities_override=no_tools_cap,
    )
    assert fits_v_off is True
    fits_v_on, reason_v_on, _ = check_candidate_fits(
        "ollama:qwen3.5:9b",
        pool=pool,
        req=CapabilityRequirement(requires_tools=False, requires_vision=True),
        capabilities_override=no_tools_cap,
    )
    assert fits_v_on is False
    assert reason_v_on == "vision not supported"

    # Fallback skips a too-small candidate and picks the larger one
    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nfallback = ["ollama:qwen3.5:9b", "anthropic:claude-haiku-5-5"]\n',
        encoding="utf-8",
    )
    fb, skipped = select_fallback_model(
        current_model="anthropic:claude-sonnet-5-5",
        pool=pool,
        workspace_root=tmp_path,
        req=CapabilityRequirement(min_context_tokens=41_000, requires_tools=True),
    )
    assert fb == "anthropic:claude-haiku-5-5"
    assert len(skipped) == 1
    assert skipped[0].model_spec == "ollama:qwen3.5:9b"
    assert "32K window < 41K context" in skipped[0].reason


def test_context_window_upgrade_safeguard_and_compaction_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-safe")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:9b"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    pool = build_model_pool()

    # Safeguard: local Ollama with NO [models] config must NEVER auto-upgrade to cloud Anthropic
    choice_none, _ = select_context_upgrade_model(
        current_model="ollama:qwen3.5:9b",
        current_window=32_000,
        context_tokens=45_000,
        pool=pool,
        workspace_root=tmp_path,
    )
    assert choice_none is None

    # Once configured in [models], upgrading to that configured cloud model IS allowed
    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nfallback = ["anthropic:claude-sonnet-5-5"]\n',
        encoding="utf-8",
    )
    choice_cfg, _ = select_context_upgrade_model(
        current_model="ollama:qwen3.5:9b",
        current_window=32_000,
        context_tokens=45_000,
        pool=pool,
        workspace_root=tmp_path,
    )
    assert choice_cfg is not None
    assert choice_cfg.target_model == "anthropic:claude-sonnet-5-5"
    assert choice_cfg.source == "config"
    assert "45K" in choice_cfg.format_detail()
    assert "32K" in choice_cfg.format_detail()


def test_runner_switches_main_model_on_context_exceeded_else_compacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ctx")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:9b"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart("ok")])
        ),
    )

    big_history = [
        ModelRequest(parts=[UserPromptPart(content="A" * 24_000)]),
        ModelResponse(parts=[TextPart(content="B" * 24_000)]),
        ModelRequest(parts=[UserPromptPart(content="C" * 24_000)]),
        ModelResponse(parts=[TextPart(content="D" * 24_000)]),
        ModelRequest(parts=[UserPromptPart(content="E" * 24_000)]),
        ModelResponse(parts=[TextPart(content="F" * 24_000)]),
        ModelRequest(parts=[UserPromptPart(content="G" * 24_000)]),
        ModelResponse(parts=[TextPart(content="H" * 24_000)]),
    ]  # ~48K tokens across 8 messages (> 32K ollama window and > DEFAULT_KEEP_RECENT)

    # Case A: NO [models] config -> local model does NOT move to cloud; compacts as before
    agent_a = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent_a.message_history = list(big_history)
    runner_a = HarnessRunner(agent_a)
    ev_a = asyncio.run(_collect(runner_a.run_turn("next question")))
    assert agent_a.model_spec == "ollama:qwen3.5:9b"
    assert not any(isinstance(ev, ModelSwitch) for ev in ev_a)
    assert any(isinstance(ev, ContextCompacted) for ev in ev_a)
    agent_a.close()

    # Case B: Configured bigger model -> switches instead of compacting, with notice
    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nfallback = ["anthropic:claude-sonnet-5-5"]\n',
        encoding="utf-8",
    )
    agent_b = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent_b.message_history = list(big_history)
    runner_b = HarnessRunner(agent_b)
    ev_b = asyncio.run(_collect(runner_b.run_turn("next question")))
    assert agent_b.model_spec == "anthropic:claude-sonnet-5-5"
    switches = [ev for ev in ev_b if isinstance(ev, ModelSwitch)]
    assert len(switches) == 1
    assert switches[0].reason == "context_window"
    assert switches[0].from_model == "ollama:qwen3.5:9b"
    assert switches[0].to_model == "anthropic:claude-sonnet-5-5"
    assert "exceeds" in switches[0].detail
    assert not any(isinstance(ev, ContextCompacted) for ev in ev_b)
    # Stays on bigger model on subsequent turn (does not bounce back to 32K)
    ev_b2 = asyncio.run(_collect(runner_b.run_turn("follow up")))
    assert agent_b.model_spec == "anthropic:claude-sonnet-5-5"
    assert not any(isinstance(ev, ModelSwitch) for ev in ev_b2)
    agent_b.close()


def test_context_upgrade_triggers_at_85_percent_before_compaction_and_ignores_explore_f71(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At ~85-88% of a 32K window (~28K tokens), Mel switches instead of compacting,
    and F71 ensures explore/summarizer entries are never promoted to main."""
    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-88pct")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:9b"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart("ok")])
        ),
    )

    # ~27K-28K tokens (~85-88% of 32K window: above 24K compaction trigger, below 32K full window)
    near_limit_history = [
        ModelRequest(parts=[UserPromptPart(content="A" * 13_500)]),
        ModelResponse(parts=[TextPart(content="B" * 13_500)]),
        ModelRequest(parts=[UserPromptPart(content="C" * 13_500)]),
        ModelResponse(parts=[TextPart(content="D" * 13_500)]),
        ModelRequest(parts=[UserPromptPart(content="E" * 13_500)]),
        ModelResponse(parts=[TextPart(content="F" * 13_500)]),
        ModelRequest(parts=[UserPromptPart(content="G" * 13_500)]),
        ModelResponse(parts=[TextPart(content="H" * 13_500)]),
    ]

    # F71: only explore & summarizer configured -> must NOT promote them to main; compacts instead
    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        "[models]\n"
        'explore = "anthropic:claude-haiku-5-5"\n'
        'summarizer = "anthropic:claude-haiku-5-5"\n',
        encoding="utf-8",
    )
    agent_f71 = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent_f71.message_history = list(near_limit_history)
    runner_f71 = HarnessRunner(agent_f71)
    ev_f71 = asyncio.run(_collect(runner_f71.run_turn("next question")))
    assert agent_f71.model_spec == "ollama:qwen3.5:9b"
    assert not any(isinstance(ev, ModelSwitch) for ev in ev_f71)
    assert any(isinstance(ev, ContextCompacted) for ev in ev_f71)
    agent_f71.close()

    # With fallback configured, ~85-88% context switches BEFORE compaction runs (no compaction!)
    repo_cfg.write_text(
        "[models]\n"
        'explore = "anthropic:claude-haiku-5-5"\n'
        'fallback = ["anthropic:claude-sonnet-5-5"]\n',
        encoding="utf-8",
    )
    agent_sw = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent_sw.message_history = list(near_limit_history)
    runner_sw = HarnessRunner(agent_sw)
    ev_sw = asyncio.run(_collect(runner_sw.run_turn("next question")))
    assert agent_sw.model_spec == "anthropic:claude-sonnet-5-5"
    switches = [ev for ev in ev_sw if isinstance(ev, ModelSwitch)]
    assert len(switches) == 1
    assert switches[0].reason == "context_window"
    assert "compaction threshold" in switches[0].detail
    assert not any(isinstance(ev, ContextCompacted) for ev in ev_sw)
    agent_sw.close()

    # Mid-turn growth: starts below 24K (~20K), tool output pushes context to ~27K (85%) -> switches mid-turn, no compaction!
    big_file = tmp_path / "big.txt"
    big_file.write_text(("Z" * 120 + "\n") * 200, encoding="utf-8")  # ~6K tokens
    step = [0]

    def _mid_turn_model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step[0] += 1
        if step[0] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "big.txt"},
                        tool_call_id="rf-big",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("finished on bigger model")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(_mid_turn_model),
    )
    agent_mid = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="full_access", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent_mid.message_history = [
        ModelRequest(parts=[UserPromptPart(content="M" * 40_000)]),
        ModelResponse(parts=[TextPart(content="N" * 40_000)]),
    ]  # ~20K tokens (< 24K trigger at turn start)
    runner_mid = HarnessRunner(agent_mid)
    ev_mid = asyncio.run(_collect(runner_mid.run_turn("read big.txt")))
    assert agent_mid.model_spec == "anthropic:claude-sonnet-5-5"
    mid_switches = [ev for ev in ev_mid if isinstance(ev, ModelSwitch)]
    assert len(mid_switches) == 1
    assert mid_switches[0].reason == "context_window"
    assert step[0] == 2
    assert not any(isinstance(ev, ContextCompacted) for ev in ev_mid)
    agent_mid.close()


def test_f70_server_session_respects_its_own_workspace_models_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-f70")

    server_ws = tmp_path / "server_root"
    server_ws.mkdir()
    other_ws = tmp_path / "repo_b"
    (other_ws / ".maverick").mkdir(parents=True)
    (other_ws / ".maverick" / "config.toml").write_text(
        '[models]\nmain = "anthropic:claude-haiku-5-5"\n',
        encoding="utf-8",
    )

    app = create_app(
        api_token="tok-f70",
        default_model="anthropic:claude-opus-5-5",
        default_workspace_root=server_ws,
        sessions_db_path=tmp_path / "sessions.db",
        acquire_db_lock=False,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-f70"}

    # 1. With no model_spec, the workspace's [models].main is used
    r_auto = client.post(
        "/api/sessions",
        headers=headers,
        json={"workspace_root": str(other_ws)},
    )
    assert r_auto.status_code == 200, r_auto.text
    assert r_auto.json()["model_spec"] == "anthropic:claude-haiku-5-5"

    # 2. An explicit model_spec beats the repo's [models].main
    r_explicit = client.post(
        "/api/sessions",
        headers=headers,
        json={
            "workspace_root": str(other_ws),
            "model_spec": "anthropic:claude-opus-5-5",
        },
    )
    assert r_explicit.status_code == 200, r_explicit.text
    assert r_explicit.json()["model_spec"] == "anthropic:claude-opus-5-5"
    saved_sid = r_explicit.json()["session_id"]

    # 3. Restoring a saved session in a new server keeps the model it was saved with
    app2 = create_app(
        api_token="tok-f70",
        default_model="anthropic:claude-sonnet-5-5",
        default_workspace_root=server_ws,
        sessions_db_path=tmp_path / "sessions.db",
        acquire_db_lock=False,
        mcp_enabled=False,
        trace_sessions=False,
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    r_restored = client2.get(f"/api/sessions/{saved_sid}", headers=headers)
    assert r_restored.status_code == 200, r_restored.text
    assert r_restored.json()["model_spec"] == "anthropic:claude-opus-5-5"
    # Trigger full session hydration (rebuilding agent from stored record) and verify model sticks
    r_patch = client2.patch(
        f"/api/sessions/{saved_sid}",
        headers=headers,
        json={"title": "Restored opus session"},
    )
    assert r_patch.status_code == 200, r_patch.text
    assert r_patch.json()["model_spec"] == "anthropic:claude-opus-5-5"


def test_acp_explicit_model_loaded_thread_and_mcp_rebuild_preserve_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acp import schema as acp_schema

    from maverick_harness.acp.server import MelAcpAgent
    from tests.fixtures.mcp_fixture import (
        CountingFastMCPTransport,
        make_fixture_mcp_server,
    )

    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-acp")

    ws = tmp_path / "acp_repo"
    (ws / ".maverick").mkdir(parents=True)
    (ws / ".maverick" / "config.toml").write_text(
        "[models]\n"
        'main = "anthropic:claude-haiku-5-5"\n'
        'plan = "anthropic:claude-sonnet-5-5"\n',
        encoding="utf-8",
    )
    (ws / ".maverick" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "proj_demo": {
                        "command": "echo",
                        "args": ["hi"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    acp_db = tmp_path / "acp.db"
    fake_transport = CountingFastMCPTransport(make_fixture_mcp_server())

    class _FakeConn:
        async def session_update(self, **_kw: Any) -> None:
            return None

        async def request_permission(self, **_kw: Any) -> Any:
            return acp_schema.RequestPermissionResponse(
                outcome=acp_schema.AllowedOutcome(
                    outcome="selected", option_id="approve"
                )
            )

    async def _run() -> None:
        # 1. Explicit --model beats repo's [models].main
        acp_explicit = MelAcpAgent(
            default_model="anthropic:claude-opus-5-5",
            model_override_explicit=True,
            mcp_enabled=True,
            mcp_client_overrides={"proj_demo": fake_transport},
            trace_sessions=False,
            acp_db_path=acp_db,
        )
        acp_explicit.on_connect(_FakeConn())  # type: ignore[arg-type]
        resp_new = await acp_explicit.new_session(cwd=str(ws))
        sess = acp_explicit._sessions[resp_new.session_id]
        assert sess.runner.agent.model_spec == "anthropic:claude-opus-5-5"

        # 2. Project MCP approval rebuild actually rebuilds the agent AND keeps opus (not haiku)
        agent_before_rebuild = sess.runner.agent
        await acp_explicit._maybe_prompt_project_mcp(sess)
        assert sess.runner.agent is not agent_before_rebuild
        assert sess.runner.agent.model_spec == "anthropic:claude-opus-5-5"

        # Persist the opus session so we can load it into a fresh MelAcpAgent
        await acp_explicit._persist_session(sess)
        saved_sid = sess.session_id

        # 3. Switching to another agent (plan) still uses role routing (plan = sonnet)
        await acp_explicit.set_config_option(
            config_id="agent", session_id=saved_sid, value="plan"
        )
        assert sess.runner.agent.model_spec == "anthropic:claude-sonnet-5-5"
        sess.runner.agent.close()

        # Re-save opus record cleanly before testing load_session
        # (Use a second saved opus session so the persisted model is opus.)
        resp_opus2 = await acp_explicit.new_session(cwd=str(ws))
        sess2 = acp_explicit._sessions[resp_opus2.session_id]
        assert sess2.runner.agent.model_spec == "anthropic:claude-opus-5-5"
        await acp_explicit._persist_session(sess2)
        opus2_sid = sess2.session_id
        sess2.runner.agent.close()

        # 4. Fresh MelAcpAgent WITHOUT explicit --model:
        #    - new_session uses repo's [models].main (haiku)
        #    - load_session keeps the stored model (opus)
        acp_default = MelAcpAgent(
            default_model="anthropic:claude-sonnet-5-5",
            model_override_explicit=False,
            mcp_enabled=False,
            trace_sessions=False,
            acp_db_path=acp_db,
        )
        acp_default.on_connect(_FakeConn())  # type: ignore[arg-type]

        resp_auto = await acp_default.new_session(cwd=str(ws))
        sess_auto = acp_default._sessions[resp_auto.session_id]
        assert sess_auto.runner.agent.model_spec == "anthropic:claude-haiku-5-5"
        sess_auto.runner.agent.close()

        await acp_default.load_session(cwd=str(ws), session_id=opus2_sid)
        sess_loaded = acp_default._sessions[opus2_sid]
        assert sess_loaded.runner.agent.model_spec == "anthropic:claude-opus-5-5"
        sess_loaded.runner.agent.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. No change to normal runs when no [models] config exists
# ---------------------------------------------------------------------------


def test_normal_run_without_models_config_preserves_model_fingerprint_and_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_provider_env(monkeypatch)
    _stub_no_local_servers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-baseline")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(
                parts=[TextPart("baseline reply")],
                usage=RequestUsage(input_tokens=2_000, output_tokens=200),
            )
        ),
    )

    resolved = _resolve_startup_model(
        None, interactive=False, console=Console(quiet=True), workspace_root=tmp_path
    )
    assert resolved == DEFAULT_ANTHROPIC_MODEL

    agent = build_agent_from_spec(
        "build",
        model_spec=resolved,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    fp_before = agent.prefix_fingerprint()
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("hi")))
    fp_after = agent.prefix_fingerprint()
    agent.close()

    assert fp_after == fp_before
    assert not any(isinstance(ev, ModelSwitch) for ev in events)
    replies = [ev for ev in events if isinstance(ev, AssistantReply)]
    assert len(replies) == 1
    expected_cost = estimate_cost_usd(DEFAULT_ANTHROPIC_MODEL, 2_000, 200, 0)
    assert replies[0].cost_usd == pytest.approx(expected_cost)


def test_f72_explicit_max_context_tokens_compacts_with_one_note_and_no_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F72: explicit max_context_tokens is an absolute cap — compact, do not switch,
    emit the note once per session, and keep normal 75% switching when unset."""
    from click.testing import CliRunner

    from maverick_harness.cli import main as cli_main

    _clear_all_provider_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-f72")
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:9b"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda *_a, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart("ok")])
        ),
    )

    repo_cfg = tmp_path / ".maverick" / "config.toml"
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text(
        '[models]\nfallback = ["anthropic:claude-sonnet-5-5"]\n',
        encoding="utf-8",
    )

    # ~16K tokens across 8 messages (> 12K explicit cap, < 24K 75% of 32K window)
    history_16k = [
        ModelRequest(parts=[UserPromptPart(content="A" * 8_000)]),
        ModelResponse(parts=[TextPart(content="B" * 8_000)]),
        ModelRequest(parts=[UserPromptPart(content="C" * 8_000)]),
        ModelResponse(parts=[TextPart(content="D" * 8_000)]),
        ModelRequest(parts=[UserPromptPart(content="E" * 8_000)]),
        ModelResponse(parts=[TextPart(content="F" * 8_000)]),
        ModelRequest(parts=[UserPromptPart(content="G" * 8_000)]),
        ModelResponse(parts=[TextPart(content="H" * 8_000)]),
    ]

    # 1. Cap set (max_context_tokens=12_000): compacts, does NOT switch, emits note ONCE
    agent_cap = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
        max_context_tokens=12_000,
    )
    agent_cap.message_history = list(history_16k)
    runner_cap = HarnessRunner(agent_cap)

    ev1 = asyncio.run(_collect(runner_cap.run_turn("first turn")))
    assert agent_cap.model_spec == "ollama:qwen3.5:9b"
    assert not any(isinstance(ev, ModelSwitch) for ev in ev1)
    comp1 = [ev for ev in ev1 if isinstance(ev, ContextCompacted)]
    assert len(comp1) == 1
    assert (
        comp1[0].note
        == "Compacting at your --max-context-tokens 12000; automatic model switching is off."
    )

    # Turn 2: grow history past 12K (even past 75% of 32K = 24K!) -> still compacts,
    # still no switch, and the note must NOT repeat.
    agent_cap.message_history = [
        ModelRequest(parts=[UserPromptPart(content="X" * 14_000)]),
        ModelResponse(parts=[TextPart(content="Y" * 14_000)]),
        ModelRequest(parts=[UserPromptPart(content="Z" * 14_000)]),
        ModelResponse(parts=[TextPart(content="W" * 14_000)]),
        ModelRequest(parts=[UserPromptPart(content="P" * 14_000)]),
        ModelResponse(parts=[TextPart(content="Q" * 14_000)]),
        ModelRequest(parts=[UserPromptPart(content="R" * 14_000)]),
        ModelResponse(parts=[TextPart(content="S" * 14_000)]),
    ]
    ev2 = asyncio.run(_collect(runner_cap.run_turn("second turn")))
    assert agent_cap.model_spec == "ollama:qwen3.5:9b"
    assert not any(isinstance(ev, ModelSwitch) for ev in ev2)
    comp2 = [ev for ev in ev2 if isinstance(ev, ContextCompacted)]
    assert len(comp2) == 1
    assert comp2[0].note == ""
    agent_cap.close()

    # 2. No cap: without max_context_tokens, Mel still switches at 75% (~28K on 32K)
    history_28k = [
        ModelRequest(parts=[UserPromptPart(content="A" * 14_000)]),
        ModelResponse(parts=[TextPart(content="B" * 14_000)]),
        ModelRequest(parts=[UserPromptPart(content="C" * 14_000)]),
        ModelResponse(parts=[TextPart(content="D" * 14_000)]),
        ModelRequest(parts=[UserPromptPart(content="E" * 14_000)]),
        ModelResponse(parts=[TextPart(content="F" * 14_000)]),
        ModelRequest(parts=[UserPromptPart(content="G" * 14_000)]),
        ModelResponse(parts=[TextPart(content="H" * 14_000)]),
    ]
    agent_nocap = build_agent_from_spec(
        "build",
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        workspace_root=tmp_path,
    )
    agent_nocap.message_history = list(history_28k)
    runner_nocap = HarnessRunner(agent_nocap)
    ev_nc = asyncio.run(_collect(runner_nocap.run_turn("next question")))
    assert agent_nocap.model_spec == "anthropic:claude-sonnet-5-5"
    switches = [ev for ev in ev_nc if isinstance(ev, ModelSwitch)]
    assert len(switches) == 1
    assert switches[0].reason == "context_window"
    assert not any(isinstance(ev, ContextCompacted) for ev in ev_nc)
    agent_nocap.close()

    # 3. CLI help mentions --max-context-tokens disables switching to a bigger model
    cli_res = CliRunner().invoke(cli_main, ["--help"])
    assert cli_res.exit_code == 0
    assert "--max-context-tokens" in cli_res.output
    assert "bigger" in cli_res.output.lower()
    acp_res = CliRunner().invoke(cli_main, ["acp", "--help"])
    assert acp_res.exit_code == 0
    assert "--max-context-tokens" in acp_res.output
