"""Tests for M18: cache-friendly context, 3-point caching, cache-write pricing, compaction, break tracking, and resume."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.usage import RequestUsage

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.factory import create_model, estimate_cost_usd
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pricing import (
    estimate_input_cost_usd,
    load_price_table,
)
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main
from maverick_harness.context.compaction import DEFAULT_EXPLICIT_TARGET_RATIO
from maverick_harness.harness.budget import BudgetLimits, BudgetTracker
from maverick_harness.harness.cache import (
    CacheBreakTracker,
    build_anthropic_cache_settings,
    default_cache_ttl_for_surface,
    format_cache_hit_pct,
    resolve_cache_ttl,
    resolve_resumed_system_prompt,
)
from maverick_harness.harness.events import (
    AssistantReply,
    CacheBreak,
    ContextCompacted,
    ModelRequestStats,
    TurnStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.mcp.config import McpConfigLoadResult, McpServerEntry
from maverick_harness.mcp.session import McpSession
from maverick_harness.mcp.toolsets import SchemaAwareToolset
from maverick_harness.permissions.policy import build_policy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore, StoredSession
from maverick_harness.store.tui_sessions import (
    TuiSessionManager,
    snapshot_agent_session,
)
from maverick_harness.telemetry.checks import (
    evaluate_checks_on_trace_file,
    load_checks,
)
from maverick_harness.telemetry.reports import generate_report
from maverick_harness.telemetry.store import index_trace_file

# ---------------------------------------------------------------------------
# 1. Surface TTLs, config precedence, and 3-point Anthropic cache settings
# ---------------------------------------------------------------------------


def test_surface_default_ttls_and_config_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "repo"
    ws.mkdir()

    # Defaults per surface
    assert default_cache_ttl_for_surface("tui") == "1h"
    assert default_cache_ttl_for_surface("web") == "1h"
    assert default_cache_ttl_for_surface("zed") == "1h"
    assert default_cache_ttl_for_surface("cli") == "5m"
    assert default_cache_ttl_for_surface("eval") == "5m"

    assert resolve_cache_ttl("tui", workspace_root=ws) == "1h"
    assert resolve_cache_ttl("cli", workspace_root=ws) == "5m"

    # User config overrides default
    user_cfg = Path.home() / ".maverick" / "config.toml"
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text('cache_ttl = "5m"\n', encoding="utf-8")
    assert resolve_cache_ttl("tui", workspace_root=ws) == "5m"

    # Project config overrides user config
    proj_cfg = ws / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True, exist_ok=True)
    proj_cfg.write_text('[cache]\nttl = "1h"\n', encoding="utf-8")
    assert resolve_cache_ttl("cli", workspace_root=ws) == "1h"

    # CLI override wins over everything
    assert resolve_cache_ttl("tui", cli_override="off", workspace_root=ws) == "off"
    assert resolve_cache_ttl("cli", cli_override="5m", workspace_root=ws) == "5m"


def test_anthropic_three_point_cache_settings_and_wire_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")

    for ttl in ("5m", "1h"):
        s = build_anthropic_cache_settings(ttl)
        assert s.get("anthropic_cache") == ttl
        assert s.get("anthropic_cache_instructions") == ttl
        assert s.get("anthropic_cache_tool_definitions") == ttl

    assert build_anthropic_cache_settings("off") == {}

    # create_model forwards cache_ttl to AnthropicModelSettings
    m_1h = create_model("anthropic:claude-haiku-5-5", cache_ttl="1h")
    assert isinstance(m_1h, AnthropicModel)
    assert m_1h.settings is not None
    assert m_1h.settings.get("anthropic_cache") == "1h"
    assert m_1h.settings.get("anthropic_cache_instructions") == "1h"
    assert m_1h.settings.get("anthropic_cache_tool_definitions") == "1h"

    m_off = create_model("anthropic:claude-haiku-5-5", cache_ttl="off")
    assert isinstance(m_off, AnthropicModel)
    assert not m_off.settings or "anthropic_cache" not in m_off.settings

    # Verify HTTP request emits 3 cache_control breakpoints (top-level, system, tools)
    captured: dict[str, Any] = {}

    def _handler(request: httpx2.Request) -> httpx2.Response:
        captured.update(json.loads(request.content.decode("utf-8")))
        sse = (
            'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}\n\n'
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}\n\n'
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    fake_http = httpx2.AsyncClient(transport=httpx2.MockTransport(_handler))
    model = AnthropicModel(
        "claude-haiku-5-5",
        provider=AnthropicProvider(
            anthropic_client=AsyncAnthropic(
                api_key="sk-ant-test", http_client=fake_http
            )
        ),
        settings=m_1h.settings,
    )
    ag = Agent(model, instructions="Stable system prompt.")

    @ag.tool_plain
    def ping(x: str) -> str:
        """Echo x."""
        return x

    asyncio.run(ag.run("hello"))
    expected_cc = {"type": "ephemeral", "ttl": "1h"}
    assert captured.get("cache_control") == expected_cc
    assert isinstance(captured.get("system"), list)
    assert captured["system"][-1].get("cache_control") == expected_cc
    assert isinstance(captured.get("tools"), list)
    assert captured["tools"][-1].get("cache_control") == expected_cc


# ---------------------------------------------------------------------------
# 2. Deterministic prefix fingerprint & MCP tool sorting
# ---------------------------------------------------------------------------


def test_prefix_fingerprint_stable_across_steps_and_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_n = 0

    def _fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return ModelResponse(
                parts=[ToolCallPart("list_files", {}, tool_call_id="tc-1")],
                usage=RequestUsage(
                    input_tokens=4000,
                    cache_write_tokens=3800,
                    cache_read_tokens=0,
                    output_tokens=50,
                ),
            )
        return ModelResponse(
            parts=[TextPart(f"done-{call_n}")],
            usage=RequestUsage(
                input_tokens=4200,
                cache_read_tokens=3800,
                cache_write_tokens=200,
                output_tokens=40,
            ),
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec, **_kw: FunctionModel(_fn),
    )
    policy = build_policy(mode="full_access", workspace_root=tmp_path)
    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=policy,
        sandbox=LocalSandbox(workspace_root=tmp_path),
        workspace_root=tmp_path,
        cache_ttl="1h",
    )
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        evs: list[Any] = []
        async for ev in runner.run_turn("first turn"):
            evs.append(ev)
        async for ev in runner.run_turn("second turn"):
            evs.append(ev)
        return evs

    events = asyncio.run(_run())
    stats = [e for e in events if isinstance(e, ModelRequestStats)]
    assert len(stats) == 3
    hashes = {s.prefix_hash for s in stats}
    assert len(hashes) == 1
    assert len({s.prompt_hash for s in stats}) == 1
    assert len({s.tools_hash for s in stats}) == 1
    assert all(s.cache_ttl == "1h" for s in stats)
    # TurnStarted records prefix_hash & cache_ttl too
    starts = [e for e in events if isinstance(e, TurnStarted)]
    assert len(starts) == 2
    assert starts[0].prefix_hash == starts[1].prefix_hash == stats[0].prefix_hash
    assert starts[0].cache_ttl == "1h"


def test_mcp_tool_order_stable_across_server_and_tool_permutations(
    tmp_path: Path,
) -> None:
    class _FakeToolset:
        def __init__(self, tool_names: list[str]) -> None:
            self._names = tool_names

        async def get_tools(self, _ctx: Any) -> dict[str, Any]:
            return {n: {"name": n} for n in self._names}

    # Test SchemaAwareToolset sorting directly
    policy = build_policy(mode="supervised", workspace_root=tmp_path)
    ts_a = SchemaAwareToolset(
        wrapped=_FakeToolset(["zeta", "alpha", "mu"]),
        tool_schemas=sorted(
            [
                {"name": "zeta", "description": "z"},
                {"name": "alpha", "description": "a"},
                {"name": "mu", "description": "m"},
            ],
            key=lambda s: str(s.get("name", "")),
        ),
        server_name="srv",
    )
    assert [s["name"] for s in ts_a.tool_schemas] == ["alpha", "mu", "zeta"]
    ordered_keys = list(asyncio.run(ts_a.get_tools(None)).keys())
    assert ordered_keys == ["alpha", "mu", "zeta"]

    # Test McpSession sorts servers alphabetically and tools alphabetically per server
    from tests.fixtures.mcp_fixture import make_collision_mcp_server

    def _connect_order(
        server_order: list[tuple[str, list[str]]],
    ) -> list[tuple[str, list[str]]]:
        entries = [
            McpServerEntry(
                name=name,
                status="ready",
                source="user",
                transport="stdio",
                command="echo",
            )
            for name, _ in server_order
        ]
        cfg = McpConfigLoadResult(servers=entries)
        overrides = {
            name: make_collision_mcp_server(name, tools)[1]
            for name, tools in server_order
        }

        async def _go() -> list[tuple[str, list[str]]]:
            sess = McpSession.from_config(
                cfg,
                policy=policy,
                approver=None,
                client_overrides=overrides,
            )
            async with sess:
                wrapped = sess.toolsets_for(read_only=False)
                return [
                    (
                        getattr(w, "server_name", ""),
                        [s["name"] for s in getattr(w, "tool_schemas", [])],
                    )
                    for w in wrapped
                ]

        return asyncio.run(_go())

    order_1 = _connect_order(
        [("z_srv", ["tool_b", "tool_a"]), ("a_srv", ["tool_y", "tool_x"])]
    )
    order_2 = _connect_order(
        [("a_srv", ["tool_x", "tool_y"]), ("z_srv", ["tool_a", "tool_b"])]
    )
    assert (
        order_1
        == order_2
        == [
            ("a_srv", ["a_srv_tool_x", "a_srv_tool_y"]),
            ("z_srv", ["z_srv_tool_a", "z_srv_tool_b"]),
        ]
    )


# ---------------------------------------------------------------------------
# 3. Cache-write pricing (1.25x 5m, 2x 1h, Haiku >100K tier, M10 budget)
# ---------------------------------------------------------------------------


def test_cache_write_pricing_5m_1h_and_haiku_tier() -> None:
    tbl = load_price_table(use_cache=False)
    haiku = tbl.lookup("anthropic:claude-haiku-5-5")
    assert haiku is not None
    # Base tier (<= 100K): input=0.10, cache_read=0.01, cache_write=0.125 (1.25x), cache_write_1h=0.20 (2x), output=0.50
    assert haiku.cache_write == pytest.approx(0.125)
    assert haiku.cache_write_1h == pytest.approx(0.20)
    # >100K tier: input=0.50, cache_read=0.05, cache_write=0.625 (1.25x), cache_write_1h=1.00 (2x), output=2.50
    assert len(haiku.tiers) == 1
    assert haiku.tiers[0].cache_write == pytest.approx(0.625)
    assert haiku.tiers[0].cache_write_1h == pytest.approx(1.00)

    # Pure 1M 5m cache write at base tier -> $0.125
    cost_5m = estimate_cost_usd(
        "anthropic:claude-haiku-5-5",
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=1_000_000,
        cache_write_1h_tokens=0,
    )
    assert cost_5m == pytest.approx(0.125)

    # Pure 1M 1h cache write at base tier -> $0.20
    cost_1h = estimate_cost_usd(
        "anthropic:claude-haiku-5-5",
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=1_000_000,
        cache_write_1h_tokens=1_000_000,
    )
    assert cost_1h == pytest.approx(0.20)

    # Mixed 150K prompt (>100K tier): 100K cache_read + 30K 5m write + 10K 1h write + 10K uncached + 2K output
    # = (10K * 0.50 + 100K * 0.05 + 30K * 0.625 + 10K * 1.00 + 2K * 2.50) / 1M
    expected_tiered = (
        10_000 * 0.50 + 100_000 * 0.05 + 30_000 * 0.625 + 10_000 * 1.00 + 2_000 * 2.50
    ) / 1_000_000
    actual_tiered = estimate_cost_usd(
        "anthropic:claude-haiku-5-5",
        input_tokens=150_000,
        output_tokens=2_000,
        cache_read_tokens=100_000,
        cache_write_tokens=40_000,
        cache_write_1h_tokens=10_000,
        prompt_tokens=150_000,
    )
    assert actual_tiered == pytest.approx(expected_tiered)

    # Before-request input estimator uses 5m/1h write rates for new tokens
    est_5m = estimate_input_cost_usd(
        "anthropic:claude-haiku-5-5", 10_000, cache_ttl="5m"
    )
    est_1h = estimate_input_cost_usd(
        "anthropic:claude-haiku-5-5", 10_000, cache_ttl="1h"
    )
    est_off = estimate_input_cost_usd(
        "anthropic:claude-haiku-5-5", 10_000, cache_ttl="off"
    )
    assert est_5m == pytest.approx(10_000 * 0.125 / 1_000_000)
    assert est_1h == pytest.approx(10_000 * 0.20 / 1_000_000)
    assert est_off == pytest.approx(10_000 * 0.10 / 1_000_000)

    # BudgetTracker includes cache-write cost in spend and pre-request checks
    tracker = BudgetTracker(BudgetLimits(max_turn_cost_usd=0.001), cache_ttl="1h")
    tracker.record_call(
        "anthropic:claude-haiku-5-5",
        input_tokens=5_000,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=5_000,
        cache_write_1h_tokens=5_000,
    )
    assert tracker.turn_cost_usd == pytest.approx(5_000 * 0.20 / 1_000_000)


# ---------------------------------------------------------------------------
# 4. Compaction: 45% explicit target & at-most-once-per-turn rule
# ---------------------------------------------------------------------------


def test_compaction_explicit_45pct_and_once_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_EXPLICIT_TARGET_RATIO == pytest.approx(0.45)

    # Verify once-per-turn rule in HarnessRunner and 45% explicit target ratio:
    # Step 1 triggers compaction (above max_context_tokens=600, below hard_limit).
    # Step 2 grows again slightly above 600 (still below hard_limit) -> must NOT compact a second time in the same turn!
    step = 0

    def _fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("read_file", {"path": "a.txt"}, tool_call_id="tc-1")
                ],
                usage=RequestUsage(input_tokens=700, output_tokens=50),
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart("read_file", {"path": "b.txt"}, tool_call_id="tc-2")
                ],
                usage=RequestUsage(input_tokens=700, output_tokens=50),
            )
        return ModelResponse(
            parts=[TextPart("all done")],
            usage=RequestUsage(input_tokens=720, output_tokens=30),
        )

    (tmp_path / "a.txt").write_text("x" * 1800, encoding="utf-8")
    (tmp_path / "b.txt").write_text("y" * 1800, encoding="utf-8")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec, **_kw: FunctionModel(_fn),
    )
    policy = build_policy(mode="full_access", workspace_root=tmp_path)
    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=policy,
        sandbox=LocalSandbox(workspace_root=tmp_path),
        workspace_root=tmp_path,
        context_window=10_000,
        max_context_tokens=2000,
        cache_ttl="1h",
    )
    assert agent.effective_compaction_target_tokens() == 900
    agent.max_context_tokens = 600
    assert agent.effective_compaction_target_tokens() == 270
    runner = HarnessRunner(agent, context_window=10_000, max_context_tokens=600)
    assert runner._hard_context_limit() >= 600

    # Pre-seed history so step 1 already needs compaction
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    agent.message_history = [
        ModelRequest(parts=[UserPromptPart(content="seed " + ("w " * 500))]),
        ModelResponse(parts=[TextPart("ack " + ("w " * 500))]),
        ModelRequest(parts=[UserPromptPart(content="seed2 " + ("w " * 500))]),
        ModelResponse(parts=[TextPart("ack2 " + ("w " * 500))]),
    ]

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("read both files")]

    events = asyncio.run(_run())
    compactions = [e for e in events if isinstance(e, ContextCompacted)]
    assert len(compactions) == 1


# ---------------------------------------------------------------------------
# 5. Cache-break classification (all 7 reasons), telemetry report & M13 check
# ---------------------------------------------------------------------------


def test_cache_break_tracker_classifies_all_seven_reasons() -> None:
    def _fresh_tracker() -> CacheBreakTracker:
        tr = CacheBreakTracker(cache_ttl="5m")
        # Warmup request 1 (writes cache)
        d1 = tr.observe_request(
            model_spec="anthropic:claude-haiku-5-5",
            agent_name="build",
            prefix_hash="p1:t1",
            prompt_hash="p1",
            tools_hash="t1",
            cache_ttl="5m",
            input_tokens=5000,
            cache_read_tokens=0,
            cache_write_tokens=4800,
            now_ts=1000.0,
        )
        assert d1 is None
        # Steady hit request 2
        d2 = tr.observe_request(
            model_spec="anthropic:claude-haiku-5-5",
            agent_name="build",
            prefix_hash="p1:t1",
            prompt_hash="p1",
            tools_hash="t1",
            cache_ttl="5m",
            input_tokens=5500,
            cache_read_tokens=4800,
            cache_write_tokens=500,
            now_ts=1010.0,
        )
        assert d2 is None
        return tr

    # 1. compaction
    t = _fresh_tracker()
    t.mark_compacted()
    det = t.observe_request(
        model_spec="anthropic:claude-haiku-5-5",
        agent_name="build",
        prefix_hash="p1:t1",
        prompt_hash="p1",
        tools_hash="t1",
        cache_ttl="5m",
        input_tokens=3600,
        cache_read_tokens=3200,
        cache_write_tokens=400,
        now_ts=1020.0,
    )
    assert det is not None and det.reason == "compaction"

    # 2. model_switch
    t = _fresh_tracker()
    det = t.observe_request(
        model_spec="anthropic:claude-sonnet-5-5",
        agent_name="build",
        prefix_hash="p1:t1",
        prompt_hash="p1",
        tools_hash="t1",
        cache_ttl="5m",
        input_tokens=5500,
        cache_read_tokens=0,
        cache_write_tokens=5500,
        now_ts=1020.0,
    )
    assert det is not None and det.reason == "model_switch"

    # 3. agent_switch
    t = _fresh_tracker()
    det = t.observe_request(
        model_spec="anthropic:claude-haiku-5-5",
        agent_name="plan",
        prefix_hash="p2:t2",
        prompt_hash="p2",
        tools_hash="t2",
        cache_ttl="5m",
        input_tokens=5500,
        cache_read_tokens=0,
        cache_write_tokens=5500,
        now_ts=1020.0,
    )
    assert det is not None and det.reason == "agent_switch"

    # 4. prompt_changed
    t = _fresh_tracker()
    det = t.observe_request(
        model_spec="anthropic:claude-haiku-5-5",
        agent_name="build",
        prefix_hash="p2:t1",
        prompt_hash="p2",
        tools_hash="t1",
        cache_ttl="5m",
        input_tokens=5500,
        cache_read_tokens=0,
        cache_write_tokens=5500,
        now_ts=1020.0,
    )
    assert det is not None and det.reason == "prompt_changed"

    # 5. tools_changed
    t = _fresh_tracker()
    det = t.observe_request(
        model_spec="anthropic:claude-haiku-5-5",
        agent_name="build",
        prefix_hash="p1:t2",
        prompt_hash="p1",
        tools_hash="t2",
        cache_ttl="5m",
        input_tokens=5500,
        cache_read_tokens=0,
        cache_write_tokens=5500,
        now_ts=1020.0,
    )
    assert det is not None and det.reason == "tools_changed"

    # 6. cache_expired (5m = 300s elapsed -> 400s)
    t = _fresh_tracker()
    det = t.observe_request(
        model_spec="anthropic:claude-haiku-5-5",
        agent_name="build",
        prefix_hash="p1:t1",
        prompt_hash="p1",
        tools_hash="t1",
        cache_ttl="5m",
        input_tokens=5500,
        cache_read_tokens=0,
        cache_write_tokens=5500,
        now_ts=1410.0,
    )
    assert det is not None and det.reason == "cache_expired"

    # 7. unknown (everything identical, within TTL, but cache read dropped to 0)
    t = _fresh_tracker()
    det = t.observe_request(
        model_spec="anthropic:claude-haiku-5-5",
        agent_name="build",
        prefix_hash="p1:t1",
        prompt_hash="p1",
        tools_hash="t1",
        cache_ttl="5m",
        input_tokens=5500,
        cache_read_tokens=0,
        cache_write_tokens=5500,
        now_ts=1020.0,
    )
    assert det is not None and det.reason == "unknown"


def test_telemetry_cache_report_and_unknown_cache_break_check(
    tmp_path: Path,
) -> None:
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    trace_file = traces_dir / "20261219-120000-build.jsonl"
    tracer = TraceLogger(trace_file)
    tracer.log_event(
        TurnStarted(
            prompt="hello",
            agent_name="build",
            model_spec="anthropic:claude-haiku-5-5",
            surface="tui",
            session_id="tui-1",
            cache_ttl="1h",
            prefix_hash="abc123",
        )
    )
    tracer.log_event(
        ModelRequestStats(
            request_index=1,
            model_spec="anthropic:claude-haiku-5-5",
            agent_name="build",
            cache_ttl="1h",
            prefix_hash="abc123",
            prompt_hash="p1",
            tools_hash="t1",
            input_tokens=4000,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=3800,
            cache_write_1h_tokens=3800,
            cost_usd=0.00083,
        )
    )
    tracer.log_event(
        ModelRequestStats(
            request_index=2,
            model_spec="anthropic:claude-haiku-5-5",
            agent_name="build",
            cache_ttl="1h",
            prefix_hash="abc123",
            prompt_hash="p1",
            tools_hash="t1",
            input_tokens=4500,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=4300,
            cache_write_1h_tokens=4300,
            cost_usd=0.00093,
        )
    )
    tracer.log_event(
        CacheBreak(
            reason="unknown",
            request_index=2,
            model_spec="anthropic:claude-haiku-5-5",
            agent_name="build",
            cache_ttl="1h",
            prev_prefix_hash="abc123",
            prefix_hash="abc123",
            prev_cache_read_tokens=3800,
            cache_read_tokens=0,
            cache_write_tokens=4300,
            input_tokens=4500,
            elapsed_seconds=12.0,
            detail="Cache read dropped unexpectedly",
        )
    )
    tracer.log_event(
        AssistantReply(
            text="done",
            model_spec="anthropic:claude-haiku-5-5",
            input_tokens=8500,
            output_tokens=200,
            cache_read_tokens=0,
            cache_write_tokens=8100,
            cache_write_1h_tokens=8100,
            cache_ttl="1h",
            requests=2,
            cost_usd=0.00176,
        )
    )

    db_path = tmp_path / "telemetry.db"
    index_trace_file(trace_file, db_path=db_path, traces_root=traces_dir)

    report = generate_report("cache", db_path=db_path, since="all")
    assert report["report"] == "cache"
    assert report["summary"]["requests"] == 2
    assert report["summary"]["cache_write_1h_tokens"] == 8100
    assert report["summary"]["total_breaks"] == 1
    assert report["summary"]["unknown_breaks"] == 1
    assert report["breaks_by_reason"][0]["reason"] == "unknown"
    assert report["breaks_by_reason"][0]["traces"] == 1

    # Test default/bounded --since windows ("7d", "30d") on the real schema
    # Also ensure an old trace (>40 days ago) is excluded by 7d and 30d windows
    old_ts = (datetime.now(UTC) - timedelta(days=45)).isoformat()
    old_trace = traces_dir / "20261001-120000-build.jsonl"
    old_lines = [
        json.dumps(
            {
                "ts": old_ts,
                "event_type": "TurnStarted",
                "prompt": "old turn",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "surface": "tui",
                "session_id": "tui-old",
                "cache_ttl": "1h",
                "prefix_hash": "old123",
            }
        ),
        json.dumps(
            {
                "ts": old_ts,
                "event_type": "AssistantReply",
                "text": "old done",
                "model_spec": "anthropic:claude-haiku-5-5",
                "input_tokens": 9999,
                "output_tokens": 100,
                "cache_read_tokens": 0,
                "cache_write_tokens": 9000,
                "cache_write_1h_tokens": 9000,
                "cache_ttl": "1h",
                "requests": 1,
            }
        ),
    ]
    old_trace.write_text("\n".join(old_lines) + "\n", encoding="utf-8")
    index_trace_file(old_trace, db_path=db_path, traces_root=traces_dir)

    rep_all = generate_report("cache", db_path=db_path, since="all")
    assert rep_all["summary"]["turns"] == 2

    for window in ("7d", "30d"):
        rep_win = generate_report("cache", db_path=db_path, since=window)
        assert rep_win["report"] == "cache"
        assert rep_win["summary"]["turns"] == 1
        assert rep_win["summary"]["requests"] == 2
        assert rep_win["summary"]["cache_write_1h_tokens"] == 8100
        assert rep_win["summary"]["total_breaks"] == 1
        assert rep_win["summary"]["unknown_breaks"] == 1

    # Built-in check unknown_cache_break fires on this trace
    loaded = load_checks(workspace_root=tmp_path)
    assert any(c.id == "unknown_cache_break" for c in loaded.active_checks)
    issues = evaluate_checks_on_trace_file(trace_file, workspace_root=tmp_path)
    assert any(
        i.check_id == "unknown_cache_break" and i.severity == "warn" for i in issues
    )

    # CLI `mel telemetry cache` works with default (--since 30d), --since 7d, and --since all
    runner_cli = CliRunner()
    res_default = runner_cli.invoke(
        main,
        ["telemetry", "cache", "--db", str(db_path), "--json"],
    )
    assert res_default.exit_code == 0, res_default.output
    parsed_default = json.loads(res_default.output)
    assert parsed_default["summary"]["turns"] == 1
    assert parsed_default["summary"]["unknown_breaks"] == 1

    res_7d = runner_cli.invoke(
        main,
        ["telemetry", "cache", "--db", str(db_path), "--since", "7d", "--json"],
    )
    assert res_7d.exit_code == 0, res_7d.output
    assert json.loads(res_7d.output)["summary"]["turns"] == 1

    res_all = runner_cli.invoke(
        main,
        ["telemetry", "cache", "--db", str(db_path), "--since", "all", "--json"],
    )
    assert res_all.exit_code == 0, res_all.output
    assert json.loads(res_all.output)["summary"]["turns"] == 2

    # Web API `/api/telemetry/reports/cache` (default 30d and explicit 7d)
    app = create_app(
        api_token="tok-cache-api",
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "web_sessions.db",
        acquire_db_lock=False,
        traces_dir=traces_dir,
        outputs_dir=tmp_path / "outputs",
        telemetry_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        mcp_enabled=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-cache-api"}

    api_30d = client.get("/api/telemetry/reports/cache", headers=headers)
    assert api_30d.status_code == 200, api_30d.text
    body_30d = api_30d.json()
    assert body_30d["report"] == "cache"
    assert body_30d["summary"]["turns"] == 1
    assert body_30d["summary"]["unknown_breaks"] == 1
    assert body_30d["breaks_by_reason"][0]["reason"] == "unknown"

    api_7d = client.get("/api/telemetry/reports/cache?since=7d", headers=headers)
    assert api_7d.status_code == 200, api_7d.text
    assert api_7d.json()["summary"]["turns"] == 1


# ---------------------------------------------------------------------------
# 6. Usage hit % formatting (including "n/a" for non-caching providers)
# ---------------------------------------------------------------------------


def test_format_cache_hit_pct_and_headless_usage_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        format_cache_hit_pct(10_000, 9_400, model_spec="anthropic:claude-haiku-5-5")
        == "94%"
    )
    assert (
        format_cache_hit_pct(
            10_000, 0, cache_write_tokens=9_000, model_spec="anthropic:claude-haiku-5-5"
        )
        == "0%"
    )
    assert format_cache_hit_pct(10_000, 0, model_spec="ollama:qwen3.5:9b") == "n/a"
    assert format_cache_hit_pct(0, 0, model_spec="anthropic:claude-haiku-5-5") == "n/a"

    # Headless CLI output includes cache=n/a for Ollama
    def _fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("hello from ollama")],
            usage=RequestUsage(input_tokens=1500, output_tokens=40),
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec, **_kw: FunctionModel(_fn),
    )
    monkeypatch.setattr(
        "maverick_harness.cli.check_ollama_model_ready", lambda _m: None
    )
    monkeypatch.setattr(
        "maverick_harness.cli.check_ollama_context_mismatch",
        lambda _m, **_kw: None,
    )
    monkeypatch.setenv("HOME", str(tmp_path))

    cli_runner = CliRunner()
    res = cli_runner.invoke(
        main,
        ["--model", "ollama:qwen3.5:9b", "--prompt", "say hi", "--no-trace"],
    )
    assert res.exit_code == 0, res.output
    assert "cache=n/a" in res.output


# ---------------------------------------------------------------------------
# 7. Resume reuses saved system prompt before expiry and rebuilds after expiry
# ---------------------------------------------------------------------------


def test_resume_reuses_prompt_within_ttl_and_rebuilds_after_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC)
    fresh_ts = (now - timedelta(minutes=10)).isoformat()
    expired_ts = (now - timedelta(hours=2)).isoformat()

    assert (
        resolve_resumed_system_prompt(
            "SAVED PROMPT V1", fresh_ts, cache_ttl="1h", now=now
        )
        == "SAVED PROMPT V1"
    )
    assert (
        resolve_resumed_system_prompt(
            "SAVED PROMPT V1", expired_ts, cache_ttl="1h", now=now
        )
        is None
    )
    assert (
        resolve_resumed_system_prompt(
            "SAVED PROMPT V1", fresh_ts, cache_ttl="5m", now=now
        )
        is None
    )
    assert (
        resolve_resumed_system_prompt(
            "SAVED PROMPT V1", fresh_ts, cache_ttl="off", now=now
        )
        is None
    )

    # End-to-end persistence in SessionStore & TUI snapshot
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec, **_kw: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart("ok")])
        ),
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    policy = build_policy(mode="supervised", workspace_root=ws)
    agent = build_agent_from_spec(
        "build",
        model_spec="anthropic:claude-haiku-5-5",
        policy=policy,
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
        cache_ttl="1h",
        system_prompt_override="CUSTOM SAVED PROMPT",
    )
    assert agent._instructions == "CUSTOM SAVED PROMPT"
    assert agent.cache_ttl == "1h"

    db_path = tmp_path / "tui.db"
    mgr = TuiSessionManager(db_path)
    try:
        rec = snapshot_agent_session(
            agent,
            session_id="tui-res-1",
            title="resume test",
            created_at=fresh_ts,
            turns=1,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            requests=1,
            compactions=0,
            last_request_at=fresh_ts,
        )
        mgr.save_session(rec)
        loaded = mgr.get_session("tui-res-1")
        assert loaded is not None
        assert loaded.system_prompt == "CUSTOM SAVED PROMPT"
        assert loaded.cache_ttl == "1h"
        assert loaded.last_request_at == fresh_ts
    finally:
        mgr.close()

    # Web UI hydration reuses saved prompt within 1h TTL and rebuilds after expiry
    web_db = tmp_path / "web.db"
    store = SessionStore(web_db, exclusive_lock=False)
    recent_iso = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    old_iso = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
    store.save_session(
        StoredSession(
            session_id="sess-warm",
            title="warm",
            agent_name="build",
            model_spec="anthropic:claude-haiku-5-5",
            sandbox_type="local",
            workspace_root=str(ws),
            system_prompt="WARM PROMPT SNAPSHOT",
            cache_ttl="1h",
            last_request_at=recent_iso,
            turns=1,
        )
    )
    store.save_session(
        StoredSession(
            session_id="sess-cold",
            title="cold",
            agent_name="build",
            model_spec="anthropic:claude-haiku-5-5",
            sandbox_type="local",
            workspace_root=str(ws),
            system_prompt="EXPIRED PROMPT SNAPSHOT",
            cache_ttl="1h",
            last_request_at=old_iso,
            turns=1,
        )
    )

    seen_overrides: list[str | None] = []

    def _spy_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        seen_overrides.append(kwargs.get("system_prompt_override"))
        return build_agent_from_spec(agent_name, **kwargs)

    app = create_app(
        api_token="tok-m18",
        default_workspace_root=ws,
        session_store=store,
        acquire_db_lock=False,
        agent_builder=_spy_builder,
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        telemetry_db_path=tmp_path / "tel.db",
        provenance_db_path=tmp_path / "prov.db",
        mcp_enabled=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-m18"}

    r_warm = client.get("/api/sessions/sess-warm/policy", headers=headers)
    assert r_warm.status_code == 200
    assert seen_overrides[-1] == "WARM PROMPT SNAPSHOT"

    r_cold = client.get("/api/sessions/sess-cold/policy", headers=headers)
    assert r_cold.status_code == 200
    assert seen_overrides[-1] is None
    store.close()

    # Zed ACP load_session reuses saved prompt within TTL and rebuilds after expiry
    acp_db = tmp_path / "acp.db"
    acp_store = SessionStore(acp_db, exclusive_lock=False)
    acp_store.save_session(
        StoredSession(
            session_id="acp-warm",
            title="acp warm",
            agent_name="build",
            model_spec="anthropic:claude-haiku-5-5",
            sandbox_type="local",
            workspace_root=str(ws),
            system_prompt="ACP WARM PROMPT",
            cache_ttl="1h",
            last_request_at=recent_iso,
            turns=1,
        )
    )
    acp_store.save_session(
        StoredSession(
            session_id="acp-cold",
            title="acp cold",
            agent_name="build",
            model_spec="anthropic:claude-haiku-5-5",
            sandbox_type="local",
            workspace_root=str(ws),
            system_prompt="ACP EXPIRED PROMPT",
            cache_ttl="1h",
            last_request_at=old_iso,
            turns=1,
        )
    )
    acp_store.close()

    acp_seen: list[str | None] = []

    def _acp_spy(agent_name: str, **kwargs: Any) -> CodingAgent:
        acp_seen.append(kwargs.get("system_prompt_override"))
        return build_agent_from_spec(agent_name, **kwargs)

    acp_agent = MelAcpAgent(
        default_model="anthropic:claude-haiku-5-5",
        agent_builder=_acp_spy,
        acp_db_path=acp_db,
        traces_dir=tmp_path / "acp_traces",
        outputs_dir=tmp_path / "acp_outputs",
        telemetry_db_path=tmp_path / "acp_tel.db",
        provenance_db_path=tmp_path / "acp_prov.db",
        mcp_enabled=False,
    )
    try:
        asyncio.run(acp_agent.load_session(cwd=str(ws), session_id="acp-warm"))
        assert acp_seen[-1] == "ACP WARM PROMPT"
        asyncio.run(acp_agent.load_session(cwd=str(ws), session_id="acp-cold"))
        assert acp_seen[-1] is None
    finally:
        asyncio.run(acp_agent.close_all())
