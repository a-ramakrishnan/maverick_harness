"""Comprehensive tests for M10: tiered pricing, cost/token budgets, UIs, evals, and telemetry."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from maverick_harness.agent.factory import estimate_cost_usd
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pricing import (
    clear_price_table_cache,
    load_price_table,
)
from maverick_harness.agents.catalog import AgentSpec
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import _run_doctor, _run_headless
from maverick_harness.cli import main as cli_main
from maverick_harness.evals.runner import EvalCase, EvalRunner
from maverick_harness.harness.budget import (
    BUDGET_WARN_MODEL_NOTE,
    EXIT_CODE_BUDGET_EXCEEDED,
    BudgetLimits,
    BudgetTracker,
    apply_budget_slash_command,
    load_budget_config,
)
from maverick_harness.harness.events import (
    AssistantReply,
    BudgetWarning,
    RunError,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.telemetry.checks import ensure_issues_current
from maverick_harness.telemetry.store import (
    get_session_usage_totals,
    index_trace_file,
    list_unpriced_models_seen,
)
from maverick_harness.tui.app import run_tui


def _init_git(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("# repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


# ---------------------------------------------------------------------------
# 1. Prices & Tiers
# ---------------------------------------------------------------------------


def test_shipped_prices_valid_user_override_tiers_and_bad_file_fallback(
    tmp_path: Path,
) -> None:
    del tmp_path
    clear_price_table_cache()

    table = load_price_table(use_cache=False)
    assert table.warnings == []
    assert not table.user_loaded
    assert "claude-haiku-5-5" in table.models

    # Tier switches above 100K prompt tokens on claude-haiku-5-5 (per-request prompt_tokens)
    # Base: input $0.10/M, cache $0.01/M, output $0.50/M
    # >100K tier: input $0.50/M, cache $0.05/M, output $2.50/M
    c_at_100k = estimate_cost_usd(
        "anthropic:claude-haiku-5-5", 100_000, 1_000, 0, prompt_tokens=100_000
    )
    c_over_100k = estimate_cost_usd(
        "anthropic:claude-haiku-5-5", 100_001, 1_000, 0, prompt_tokens=100_001
    )
    assert c_at_100k == pytest.approx((100_000 * 0.10 + 1_000 * 0.50) / 1_000_000.0)
    assert c_over_100k == pytest.approx((100_001 * 0.50 + 1_000 * 2.50) / 1_000_000.0)
    assert c_over_100k is not None and c_at_100k is not None
    assert c_over_100k > c_at_100k * 4.5
    # 100K threshold counts the whole prompt including cache reads, and the whole
    # request is then charged at the higher tier ($0.50 / $0.05 / $2.50).
    c_over_with_cache = estimate_cost_usd(
        "anthropic:claude-haiku-5-5",
        input_tokens=120_000,
        output_tokens=1_000,
        cache_read_tokens=90_000,
        prompt_tokens=120_000,
    )
    assert c_over_with_cache == pytest.approx(
        (30_000 * 0.50 + 90_000 * 0.05 + 1_000 * 2.50) / 1_000_000.0
    )
    # Cumulative call without prompt_tokens stays at base rates
    c_cum = estimate_cost_usd(
        "anthropic:claude-haiku-5-5", 1_000_000, 1_000_000, 500_000
    )
    assert c_cum == pytest.approx(0.05 + 0.005 + 0.50)

    # User override in ~/.maverick/prices.toml wins and can add new models
    user_prices = Path.home() / ".maverick" / "prices.toml"
    user_prices.parent.mkdir(parents=True, exist_ok=True)
    user_prices.write_text(
        """
[models."claude-haiku-5-5"]
input = 0.50
cache_read = 0.05
output = 2.00

[models."custom-cloud-v1"]
input = 1.00
cache_read = 0.10
output = 4.00
""",
        encoding="utf-8",
    )
    clear_price_table_cache()
    t_over = load_price_table(use_cache=False)
    assert t_over.user_loaded
    assert t_over.warnings == []
    assert estimate_cost_usd(
        "anthropic:claude-haiku-5-5", 1_000_000, 0, 0
    ) == pytest.approx(0.50)
    assert estimate_cost_usd(
        "openai:custom-cloud-v1", 500_000, 250_000, 0
    ) == pytest.approx(1.50)

    # Bad user prices file emits clear warning and falls back to built-in prices
    user_prices.write_text(
        """
[models."claude-haiku-5-5"]
input = -5.0
output = 1.0
""",
        encoding="utf-8",
    )
    clear_price_table_cache()
    t_bad = load_price_table(use_cache=False)
    assert not t_bad.user_loaded
    assert len(t_bad.warnings) == 1
    assert "Falling back to built-in prices" in t_bad.warnings[0]
    assert estimate_cost_usd(
        "anthropic:claude-haiku-5-5", 10_000, 0, 0
    ) == pytest.approx(0.0010)


def test_doctor_shows_prices_row_and_unpriced_models_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    monkeypatch.setenv("HOME", str(tmp_path))
    clear_price_table_cache()

    # Seed telemetry with an unpriced cloud model
    trace_file = tmp_path / ".maverick" / "traces" / "t1.jsonl"
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    trace_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": "2026-12-18T10:00:00Z",
                        "event_type": "TurnStarted",
                        "prompt": "hi",
                        "agent_name": "build",
                        "model_spec": "openai:mystery-unpriced-9",
                        "surface": "tui",
                        "session_id": "s1",
                    }
                ),
                json.dumps(
                    {
                        "ts": "2026-12-18T10:00:01Z",
                        "event_type": "AssistantReply",
                        "text": "ok",
                        "model_spec": "openai:mystery-unpriced-9",
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "cache_read_tokens": 0,
                        "requests": 1,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    index_trace_file(trace_file)
    assert list_unpriced_models_seen() == ["openai:mystery-unpriced-9"]

    con = Console(record=True, width=160)
    _run_doctor(con, mcp_enabled=False)
    out = con.export_text()
    assert "Prices" in out
    assert "openai:mystery-unpriced-9" in out


# ---------------------------------------------------------------------------
# 2. Budget config precedence (project can only lower user limits)
# ---------------------------------------------------------------------------


def test_project_budget_can_only_lower_user_limits(tmp_path: Path) -> None:
    home = Path.home()
    ws = tmp_path / "repo"
    (home / ".maverick").mkdir(parents=True, exist_ok=True)
    (ws / ".maverick").mkdir(parents=True)

    (home / ".maverick" / "budget.toml").write_text(
        "max_turn_cost_usd = 0.50\nmax_session_cost_usd = 2.00\nmax_turn_tokens = 20000\n",
        encoding="utf-8",
    )
    (ws / ".maverick" / "budget.toml").write_text(
        # Tries to raise turn cost (must be ignored!) and lower session cost (must apply!)
        "max_turn_cost_usd = 1.50\nmax_session_cost_usd = 1.00\nmax_session_tokens = 50000\n",
        encoding="utf-8",
    )

    cfg = load_budget_config(workspace_root=ws)
    assert cfg.limits.max_turn_cost_usd == pytest.approx(0.50)
    assert cfg.limits.max_session_cost_usd == pytest.approx(1.00)
    assert cfg.limits.max_turn_tokens == 20_000
    assert cfg.limits.max_session_tokens == 50_000
    assert any("tried to raise max_turn_cost_usd" in w for w in cfg.warnings)


# ---------------------------------------------------------------------------
# 3. Counting: subagents on different models, compaction summarizer, verify fixes, local models
# ---------------------------------------------------------------------------


def test_subagent_different_model_compaction_and_verify_fix_all_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-budget-test")
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()
    _init_git(ws)

    # Subagent catalog with explore on claude-opus-5-5 ($4/M in, $20/M out)
    # while main build agent is on claude-haiku-5-5 ($0.10/M in, $0.50/M out).
    catalog = {
        "build": AgentSpec(
            name="build",
            description="Main",
            role_instructions="Build",
            read_only=False,
            can_delegate=True,
            max_steps=10,
        ),
        "explore": AgentSpec(
            name="explore",
            description="Explorer",
            role_instructions="Explore",
            read_only=True,
            can_delegate=False,
            max_steps=4,
            model_override="anthropic:claude-opus-5-5",
        ),
    }

    main_step = {"n": 0}
    sub_step = {"n": 0}

    def _main_model(_msgs: Any, _info: Any) -> ModelResponse:
        main_step["n"] += 1
        if main_step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "check repo"},
                        tool_call_id="del_1",
                    )
                ],
                usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
            )
        if main_step["n"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "app.py", "content": "x = 1\n"},
                        tool_call_id="wf_1",
                    )
                ],
                usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
            )
        if main_step["n"] == 3:
            # First reply triggers failing verify -> verify fix attempt!
            return ModelResponse(
                parts=[TextPart(content="Wrote initial app.py")],
                usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
            )
        # Step 4: verify-fix attempt writes passing file then finishes
        if main_step["n"] == 4:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "ok.flag", "content": "ok\n"},
                        tool_call_id="wf_2",
                    )
                ],
                usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
            )
        return ModelResponse(
            parts=[TextPart(content="Fixed and verified!")],
            usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
        )

    def _sub_model(_msgs: Any, _info: Any) -> ModelResponse:
        sub_step["n"] += 1
        return ModelResponse(
            parts=[TextPart(content="Subagent explored repo.")],
            usage=RequestUsage(input_tokens=50_000, output_tokens=5_000),
        )

    import maverick_harness.agent.loop as loop_mod

    def _fake_create_model(spec: str) -> Any:
        if "opus" in spec:
            return FunctionModel(_sub_model)
        return FunctionModel(_main_model)

    monkeypatch.setattr(loop_mod, "create_model", _fake_create_model)

    # Compaction summarizer priced on gpt-4o-mini ($0.15/M in, $0.60/M out)
    def _fake_summarizer(step_lines: list[str], existing: str) -> str | None:
        del step_lines, existing
        _fake_summarizer.last_usage = (20_000, 2_000, 0, 1)  # type: ignore[attr-defined]
        return "- summary"

    _fake_summarizer.last_usage = (0, 0, 0, 0)  # type: ignore[attr-defined]
    _fake_summarizer.model_spec = "openai:gpt-4o-mini"  # type: ignore[attr-defined]

    policy = PermissionPolicy(mode="full_access", workspace_root=ws)
    agent = build_agent_from_spec(
        "build",
        model_spec="anthropic:claude-haiku-5-5",
        policy=policy,
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
        catalog=catalog,
        summarizer=_fake_summarizer,
    )
    tracker = BudgetTracker()
    runner = HarnessRunner(
        agent,
        verify_enabled=True,
        verify_command="test -f ok.flag",
        budget_tracker=tracker,
    )

    # Also exercise summarizer directly through runner wrapper
    wrapped = runner._wrapped_summarizer()
    assert wrapped is not None
    tracker.start_turn()
    wrapped(["step 1"], "")
    sum_cost_expected = estimate_cost_usd("openai:gpt-4o-mini", 20_000, 2_000, 0)
    assert sum_cost_expected is not None
    assert tracker.turn_cost_usd == pytest.approx(sum_cost_expected)
    tracker.reset_session()

    events: list[Any] = []

    async def _go() -> None:
        async for ev in runner.run_turn("delegate, write app.py, pass verify"):
            events.append(ev)

    asyncio.run(_go())
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].verify_status == "passed"
    assert main_step["n"] == 5  # 3 initial + 2 verify-fix requests
    assert sub_step["n"] == 1

    expected_main = 5 * (
        estimate_cost_usd("anthropic:claude-haiku-5-5", 10_000, 1_000, 0) or 0.0
    )
    expected_sub = (
        estimate_cost_usd("anthropic:claude-opus-5-5", 50_000, 5_000, 0) or 0.0
    )
    assert replies[0].cost_usd == pytest.approx(expected_main + expected_sub)
    # Confirm opus subagent was priced at opus rates (much higher than haiku)
    assert "anthropic:claude-opus-5-5" in tracker.turn_by_model
    assert tracker.turn_by_model["anthropic:claude-opus-5-5"].cost_usd == pytest.approx(
        expected_sub
    )


def test_local_model_gets_token_limits_only_and_unpriced_cloud_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    import maverick_harness.agent.loop as loop_mod

    # 1. Local model: cost limit does NOT stop it, token limit DOES stop it.
    step = {"n": 0}

    def _local_model(_msgs: Any, _info: Any) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "README.md"},
                        tool_call_id="rf1",
                    )
                ],
                usage=RequestUsage(input_tokens=1_500, output_tokens=500),
            )
        return ModelResponse(
            parts=[TextPart(content="done")],
            usage=RequestUsage(input_tokens=1_500, output_tokens=500),
        )

    monkeypatch.setattr(
        loop_mod, "create_model", lambda _spec: FunctionModel(_local_model)
    )
    (ws / "README.md").write_text("hi\n", encoding="utf-8")

    # Cost limit $0.0001 on ollama -> ignored (no stop, no cost_usd)
    agent_local = CodingAgent(
        model_spec="ollama:qwen3.5:9b",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner_local = HarnessRunner(
        agent_local,
        budget_tracker=BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0001)),
    )
    evs_local: list[Any] = []

    async def _run_local() -> None:
        async for ev in runner_local.run_turn("read readme"):
            evs_local.append(ev)

    asyncio.run(_run_local())
    assert any(isinstance(e, AssistantReply) and e.cost_usd is None for e in evs_local)
    assert not any(isinstance(e, RunError) for e in evs_local)

    # 2. Unpriced cloud model with cost + token limit: warns ONCE and enforces token limit!
    step["n"] = 0
    agent_unpriced = CodingAgent(
        model_spec="openai:unknown-cloud-model-x",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner_unpriced = HarnessRunner(
        agent_unpriced,
        budget_tracker=BudgetTracker(
            BudgetLimits(max_turn_cost_usd=0.001, max_turn_tokens=2_500)
        ),
    )
    evs_unpriced: list[Any] = []

    async def _run_unpriced() -> None:
        async for ev in runner_unpriced.run_turn("read readme"):
            evs_unpriced.append(ev)

    asyncio.run(_run_unpriced())
    unpriced_warns = [
        e
        for e in evs_unpriced
        if isinstance(e, BudgetWarning) and e.dimension == "unpriced"
    ]
    assert len(unpriced_warns) == 1
    errs = [e for e in evs_unpriced if isinstance(e, RunError)]
    assert len(errs) == 1
    assert errs[0].kind == "budget_exceeded"


# ---------------------------------------------------------------------------
# 4. Limits: 80% warning to user + model, 100% stop keeping edits + verify skipped,
#    before-request check, and session limit refusing next turn until raised
# ---------------------------------------------------------------------------


def test_turn_limit_80_warn_and_100_stop_keeps_edits_lists_files_and_skips_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()
    _init_git(ws)

    # Haiku 5.5 base rates: $0.10/M in, $0.50/M out.
    # Limit = $0.0100.
    # Request 1: 60,000 in ($0.0060) + 5,000 out ($0.0025) = $0.0085 (85% -> triggers 80% warn!)
    # Remaining headroom ($0.0015) comfortably fits Request 2's input overhead (~$0.0005).
    # Request 1 writes `edited.py`!
    # Request 2: receives the 80% model note, spends 10,000 in ($0.0010) + 2,000 out ($0.0010) = $0.0020
    # Cumulative = $0.0105 / $0.0100 (+$0.0005 over -> stops cleanly!)
    seen_model_notes: list[str] = []
    step = {"n": 0}

    def _model(messages: Any, _info: Any) -> ModelResponse:
        step["n"] += 1
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(
                        p, (SystemPromptPart, UserPromptPart)
                    ) and "80% of the budget" in str(p.content):
                        seen_model_notes.append(str(p.content))
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "edited.py", "content": "VALUE = 42\n"},
                        tool_call_id="w1",
                    )
                ],
                usage=RequestUsage(input_tokens=60_000, output_tokens=5_000),
            )
        return ModelResponse(
            parts=[TextPart(content="Almost done")],
            usage=RequestUsage(input_tokens=10_000, output_tokens=2_000),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    tracker = BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0100))
    runner = HarnessRunner(
        agent,
        verify_enabled=True,
        verify_command="echo should-not-run",
        budget_tracker=tracker,
    )
    events: list[Any] = []

    async def _go() -> None:
        async for ev in runner.run_turn("edit edited.py"):
            events.append(ev)

    asyncio.run(_go())

    # 80% warning sent once to user AND once to model
    warn_80 = [e for e in events if isinstance(e, BudgetWarning) and e.scope == "turn"]
    assert len(warn_80) == 1
    assert warn_80[0].percent >= 80.0
    assert any(BUDGET_WARN_MODEL_NOTE in n for n in seen_model_notes)

    # 100% stop: RunError(kind="budget_exceeded"), edits kept, changed file + verify skipped + overshoot shown
    errs = [e for e in events if isinstance(e, RunError)]
    assert len(errs) == 1
    err = errs[0]
    assert err.kind == "budget_exceeded"
    assert (ws / "edited.py").read_text(encoding="utf-8") == "VALUE = 42\n"
    assert "edited.py" in err.message
    assert "Verify was skipped" in err.message
    assert "+$0.0005 over" in err.message
    assert "/budget +1" in err.message


def test_80_percent_note_stays_in_history_and_preserves_anthropic_prompt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding the 80% budget note must not alter system[0] or drop out of the next request."""
    import httpx2
    from anthropic import AsyncAnthropic
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    clear_price_table_cache()
    ws = tmp_path / "ws_80_cache"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n", encoding="utf-8")
    (ws / "b.txt").write_text("beta\n", encoding="utf-8")

    def _strip_cache_control(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_cache_control(v)
                for k, v in obj.items()
                if k != "cache_control"
            }
        if isinstance(obj, list):
            return [_strip_cache_control(v) for v in obj]
        return obj

    captured_bodies: list[dict[str, Any]] = []
    cache_reads_per_req: list[int] = []
    req_count = {"n": 0}

    def _mock_anthropic(request: httpx2.Request) -> httpx2.Response:
        req_count["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)

        # Simulate Anthropic's exact prefix cache check: system + prior messages must match.
        cache_read = 0
        if len(captured_bodies) >= 2:
            prev = captured_bodies[-2]
            prev_sys = _strip_cache_control(prev.get("system"))
            cur_sys = _strip_cache_control(body.get("system"))
            prev_msgs = _strip_cache_control(prev.get("messages", []))
            cur_msgs = _strip_cache_control(body.get("messages", []))
            if prev_sys == cur_sys and cur_msgs[: len(prev_msgs)] == prev_msgs:
                cache_read = 11_000 + (req_count["n"] - 2) * 500
        cache_reads_per_req.append(cache_read)

        # Req 1 spends $0.0085 (85% of $0.01 -> triggers 80% warning & note on Req 2);
        # Req 2 spends ~$0.0005 (with note, total $0.0090 < $0.01);
        # Req 3 runs AFTER the note and finishes cleanly!
        if req_count["n"] == 1:
            in_uncached, out_tok = 80_000, 1_000
            sse = (
                f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"m1","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{in_uncached},"cache_read_input_tokens":{cache_read},"output_tokens":1}}}}}}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"read_file","input":{}}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"a.txt\\"}"}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                f'event: message_delta\ndata: {{"type":"message_delta","delta":{{"stop_reason":"tool_use","stop_sequence":null}},"usage":{{"output_tokens":{out_tok}}}}}\n\n'
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            )
        elif req_count["n"] == 2:
            in_uncached, out_tok = 500, 200
            sse = (
                f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"m2","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{in_uncached},"cache_read_input_tokens":{cache_read},"output_tokens":1}}}}}}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c2","name":"read_file","input":{}}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"b.txt\\"}"}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                f'event: message_delta\ndata: {{"type":"message_delta","delta":{{"stop_reason":"tool_use","stop_sequence":null}},"usage":{{"output_tokens":{out_tok}}}}}\n\n'
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            )
        else:
            in_uncached, out_tok = 500, 100
            sse = (
                f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"m3","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{in_uncached},"cache_read_input_tokens":{cache_read},"output_tokens":1}}}}}}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"All done."}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                f'event: message_delta\ndata: {{"type":"message_delta","delta":{{"stop_reason":"end_turn","stop_sequence":null}},"usage":{{"output_tokens":{out_tok}}}}}\n\n'
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    fake_http = httpx2.AsyncClient(transport=httpx2.MockTransport(_mock_anthropic))
    cached_model = AnthropicModel(
        "claude-haiku-5-5",
        provider=AnthropicProvider(
            anthropic_client=AsyncAnthropic(
                api_key="sk-ant-dummy", http_client=fake_http
            )
        ),
        settings={"anthropic_cache": True},
    )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: cached_model)

    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    tracker = BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0100))
    runner = HarnessRunner(agent, budget_tracker=tracker)

    events: list[Any] = []

    async def _go() -> None:
        async for ev in runner.run_turn("Read a.txt then b.txt"):
            events.append(ev)

    asyncio.run(_go())

    assert req_count["n"] == 3
    assert any(isinstance(e, BudgetWarning) and e.scope == "turn" for e in events)
    assert any(isinstance(e, AssistantReply) for e in events)
    # System prompt must stay identical across all 3 requests (no mid-turn system preamble!)
    assert _strip_cache_control(captured_bodies[1]["system"]) == _strip_cache_control(
        captured_bodies[0]["system"]
    )
    assert _strip_cache_control(captured_bodies[2]["system"]) == _strip_cache_control(
        captured_bodies[0]["system"]
    )
    # The 80% note appears in Request 2 AND remains in Request 3 and saved history
    assert BUDGET_WARN_MODEL_NOTE in json.dumps(captured_bodies[1]["messages"])
    assert BUDGET_WARN_MODEL_NOTE in json.dumps(captured_bodies[2]["messages"][2])
    assert any(BUDGET_WARN_MODEL_NOTE in str(m) for m in agent.message_history)
    # Both Request 2 (with note) AND Request 3 (after note) get cache reads!
    assert cache_reads_per_req[1] > 0
    assert cache_reads_per_req[2] > 0


def test_before_request_check_stops_oversized_request_without_calling_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    calls = {"n": 0}

    def _never_called(_msgs: Any, _info: Any) -> ModelResponse:
        calls["n"] += 1
        return ModelResponse(parts=[TextPart(content="nope")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod, "create_model", lambda _spec: FunctionModel(_never_called)
    )

    # gpt-6.1-terra input is $2.00/M; prompt + overhead is > 500 tokens -> > $0.001.
    # A tiny limit of $0.0001 must stop BEFORE the first request is ever sent!
    agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner = HarnessRunner(
        agent,
        budget_tracker=BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0001)),
    )
    events: list[Any] = []

    async def _go() -> None:
        async for ev in runner.run_turn("hello " * 500):
            events.append(ev)

    asyncio.run(_go())
    assert calls["n"] == 0
    errs = [e for e in events if isinstance(e, RunError)]
    assert len(errs) == 1
    assert errs[0].kind == "budget_exceeded"
    assert "before next request" in errs[0].message


def test_before_request_check_accounts_for_prompt_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached prefix counts at cache-read rate (and 0 billable tokens); uncached uses full input."""
    clear_price_table_cache()

    # 1. Unit-level token limit: 40,000-token cached context with 30,000-token turn limit
    #    must NOT block when only 1,000 new tokens are added.
    tok_tracker = BudgetTracker(BudgetLimits(max_turn_tokens=30_000))
    tok_tracker.start_turn()
    # Before any caching is seen, 40k > 30k DOES stop.
    assert (
        tok_tracker.check_before_request("anthropic:claude-haiku-5-5", 40_000)
        is not None
    )
    # After a previous request had cache reads (40k total, 38k cache read -> 2k billable):
    tok_tracker.record_call(
        "anthropic:claude-haiku-5-5", 40_000, 100, cache_read_tokens=38_000
    )
    tok_tracker.finish_turn()
    tok_tracker.start_turn()
    # Next turn step 1 adds 1,000 new tokens on top of the 40,000-token cached context:
    assert (
        tok_tracker.check_before_request("anthropic:claude-haiku-5-5", 41_000) is None
    )
    # Adding 35,000 brand-new tokens in one request DOES exceed the 30,000-token limit:
    breach_big = tok_tracker.check_before_request("anthropic:claude-haiku-5-5", 75_000)
    assert breach_big is not None
    assert breach_big.dimension == "tokens"
    assert breach_big.projected_spent == pytest.approx(35_000.0)

    # 2. Unit-level cost limit: with $0.0047 spent of $0.01 on Haiku 5.5 ($0.10/M in, $0.01/M cache),
    #    a 60,000-token cached context + 1,000 new tokens costs ~$0.0007 (not $0.0061), so it passes.
    cost_tracker = BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0100))
    cost_tracker.start_turn()
    cost_tracker.record_call(
        "anthropic:claude-haiku-5-5", 60_000, 100, cache_read_tokens=58_000
    )
    # Simulate $0.0047 already spent in this turn
    cost_tracker.turn_cost_usd = 0.0047
    # Cached request (60k cached @ $0.01/M = $0.0006 + 1k new @ $0.10/M = $0.0001 -> total $0.0054 <= $0.01)
    assert (
        cost_tracker.check_before_request("anthropic:claude-haiku-5-5", 61_000) is None
    )
    # After cache invalidation (e.g. compaction), full 61k is priced at input rate ($0.0061 + $0.0047 > $0.01)
    cost_tracker.invalidate_prompt_cache("anthropic:claude-haiku-5-5")
    breach_uncached = cost_tracker.check_before_request(
        "anthropic:claude-haiku-5-5", 61_000
    )
    assert breach_uncached is not None
    assert breach_uncached.dimension == "cost"

    # 3. End-to-end HarnessRunner cached loop: 40,000-token context, 30,000-token turn limit.
    ws = tmp_path / "ws_cached_loop"
    ws.mkdir()
    calls = {"n": 0}

    def _cached_model(_msgs: Any, _info: Any) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(
                parts=[TextPart(content="turn 1 ok")],
                usage=RequestUsage(
                    input_tokens=40_000,
                    output_tokens=200,
                    cache_read_tokens=38_000,
                ),
            )
        return ModelResponse(
            parts=[TextPart(content="turn 2 ok")],
            usage=RequestUsage(
                input_tokens=40_200,
                output_tokens=200,
                cache_read_tokens=39_800,
            ),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod, "create_model", lambda _spec: FunctionModel(_cached_model)
    )
    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    tracker = BudgetTracker(BudgetLimits(max_turn_tokens=None))
    runner = HarnessRunner(agent, budget_tracker=tracker)

    async def _run_turns() -> tuple[list[Any], list[Any]]:
        # Turn 1 builds a ~40,000-token cached context (160,000 chars ≈ 40,000 tokens)
        t1: list[Any] = []
        async for ev in runner.run_turn("A" * 160_000):
            t1.append(ev)
        # Turn 2 sets a 30,000-token turn limit smaller than the 40,000-token context
        tracker.limits.max_turn_tokens = 30_000
        t2: list[Any] = []
        async for ev in runner.run_turn("short follow-up question"):
            t2.append(ev)
        return t1, t2

    t1_events, t2_events = asyncio.run(_run_turns())
    assert any(isinstance(e, AssistantReply) for e in t1_events)
    assert not any(isinstance(e, RunError) for e in t2_events)
    assert any(
        isinstance(e, AssistantReply) and "turn 2 ok" in e.text for e in t2_events
    )
    assert calls["n"] == 2


def test_session_limit_refuses_next_turn_until_raised_with_budget_slash_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    calls = {"n": 0}

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        calls["n"] += 1
        # Haiku 5.5: 10,000 in ($0.0010) + 1,000 out ($0.0005) = $0.0015 per turn
        return ModelResponse(
            parts=[TextPart(content=f"reply {calls['n']}")],
            usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    tracker = BudgetTracker(BudgetLimits(max_session_cost_usd=0.0020))
    runner = HarnessRunner(agent, budget_tracker=tracker)

    async def _turn(p: str) -> list[Any]:
        out: list[Any] = []
        async for ev in runner.run_turn(p):
            out.append(ev)
        return out

    # Turn 1: $0.0015 / $0.0020 -> passes
    evs1 = asyncio.run(_turn("turn 1"))
    assert any(isinstance(e, AssistantReply) for e in evs1)
    assert calls["n"] == 1

    # Turn 2: $0.0030 / $0.0020 -> stops with budget_exceeded
    evs2 = asyncio.run(_turn("turn 2"))
    assert any(isinstance(e, RunError) and e.kind == "budget_exceeded" for e in evs2)
    assert calls["n"] == 2

    # Turn 3: refused immediately before calling model!
    evs3 = asyncio.run(_turn("turn 3"))
    assert calls["n"] == 2
    assert any(isinstance(e, RunError) and e.kind == "budget_exceeded" for e in evs3)

    # Raise budget with /budget +1 -> Turn 4 succeeds!
    ok, msg = apply_budget_slash_command(tracker, "+1")
    assert ok and "Raised cost budget" in msg
    evs4 = asyncio.run(_turn("turn 4"))
    assert calls["n"] == 3
    assert any(isinstance(e, AssistantReply) for e in evs4)

    # /budget off clears all limits
    ok_off, _ = apply_budget_slash_command(tracker, "off")
    assert ok_off and not tracker.limits.has_any_limit()


# ---------------------------------------------------------------------------
# 5. Telemetry index, budget_stop check, resume totals & broken-index fallback
# ---------------------------------------------------------------------------


def test_telemetry_budget_events_budget_stop_check_resume_and_broken_db_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    trace_path = tmp_path / "traces" / "web" / "20261218-100000-build-sess-r1.jsonl"
    tel_db = tmp_path / "telemetry.db"

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content="expensive reply")],
            usage=RequestUsage(input_tokens=20_000, output_tokens=2_000),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    # 20k in ($0.0020) + 2k out ($0.0010) = $0.0030 > $0.0020 -> budget_exceeded
    runner = HarnessRunner(
        agent,
        surface="web",
        session_id="sess-r1",
        budget_tracker=BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0020)),
    )
    tracer = TraceLogger(trace_path)

    async def _go() -> None:
        async for ev in runner.run_turn("trigger budget stop"):
            tracer.log_event(ev)

    asyncio.run(_go())
    index_trace_file(trace_path, db_path=tel_db)
    ensure_issues_current(tel_db, workspace_root=ws, force_all=True)

    # Verify budget_events table and budget_stop trace check fired
    conn = sqlite3.connect(tel_db)
    try:
        b_rows = conn.execute("SELECT kind FROM budget_events").fetchall()
        assert any(r[0] == "exceeded" for r in b_rows)
        i_rows = conn.execute(
            "SELECT check_id, severity FROM issues WHERE check_id = 'budget_stop'"
        ).fetchall()
        assert i_rows == [("budget_stop", "warn")]
    finally:
        conn.close()

    # Session totals survive resume via M32 telemetry index
    s_cost, s_tok, s_priced, s_warn = get_session_usage_totals(
        "web", "sess-r1", db_path=tel_db, refresh=False
    )
    assert s_warn is None
    assert s_priced is True
    assert s_cost == pytest.approx(0.0030)
    assert s_tok == 22_000

    # Broken telemetry.db falls back cleanly with a warning
    broken_db = tmp_path / "broken_telemetry.db"
    broken_db.write_bytes(b"not a valid sqlite database at all")
    b_cost, b_tok, b_priced, b_warn = get_session_usage_totals(
        "web", "sess-r1", db_path=broken_db, refresh=False
    )
    assert b_cost == 0.0
    assert b_tok == 0
    assert b_priced is False
    assert b_warn is not None and "falling back" in b_warn.lower()


# ---------------------------------------------------------------------------
# 6. Interfaces: Headless exit code, TUI banner/session total, Web UI API, Zed ACP
# ---------------------------------------------------------------------------


def test_headless_returns_budget_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content="hi")],
            usage=RequestUsage(input_tokens=20_000, output_tokens=2_000),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner = HarnessRunner(
        agent,
        budget_tracker=BudgetTracker(BudgetLimits(max_turn_cost_usd=0.0010)),
    )
    rc = asyncio.run(_run_headless(runner, "hi", trace_path=None))
    assert rc == EXIT_CODE_BUDGET_EXCEEDED


def test_tui_shows_project_budget_session_cost_and_budget_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".maverick").mkdir()
    (ws / ".maverick" / "budget.toml").write_text(
        "max_session_cost_usd = 1.00\n", encoding="utf-8"
    )

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content="ok")],
            usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
        )

    import maverick_harness.agent.loop as loop_mod
    import maverick_harness.tui.app as tui_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    inputs = iter(["hello", "/budget +2", "/budget", "/exit"])

    class _FakePromptSession:
        async def prompt_async(self, *_a: Any, **_kw: Any) -> str:
            return next(inputs)

    monkeypatch.setattr(tui_mod, "PromptSession", lambda **_kw: _FakePromptSession())

    cfg = load_budget_config(workspace_root=ws)
    agent = CodingAgent(
        model_spec="anthropic:claude-haiku-5-5",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )
    runner = HarnessRunner(
        agent,
        budget_tracker=BudgetTracker(
            cfg.limits, project_limits=cfg.project_limits, warnings=cfg.warnings
        ),
    )
    con = Console(record=True, width=160)
    asyncio.run(
        run_tui(
            runner,
            console=con,
            trace_path=None,
            provenance_db_path=tmp_path / "prov.db",
            telemetry_db_path=tmp_path / "tel.db",
        )
    )
    out = con.export_text()
    assert "Project budget:" in out
    assert "session $0.0015" in out
    assert "Raised cost budget" in out
    assert "$3.00" in out


def test_web_ui_api_budget_and_cost_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content="web reply")],
            usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    app = create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        sessions_db_path=tmp_path / "sessions.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "prov.db",
        default_workspace_root=ws,
        default_model="anthropic:claude-haiku-5-5",
        api_token="tok",
        mcp_enabled=False,
        max_session_cost=0.01,
    )
    headers = {"Authorization": "Bearer tok"}
    with TestClient(app, base_url="http://localhost:8420") as client:
        r_new = client.post(
            "/api/sessions",
            json={"agent_name": "build", "model_spec": "anthropic:claude-haiku-5-5"},
            headers=headers,
        )
        assert r_new.status_code == 200
        sid = r_new.json()["session_id"]
        assert r_new.json()["budget"]["limits"]["max_session_cost_usd"] == 0.01

        r_turn = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "say hi"},
            headers=headers,
        )
        assert r_turn.status_code == 200
        r_info = client.get(f"/api/sessions/{sid}", headers=headers)
        assert r_info.status_code == 200
        budget = r_info.json()["budget"]
        assert budget["turn_cost_usd"] == pytest.approx(0.0015)
        assert budget["session_cost_usd"] == pytest.approx(0.0015)
        assert budget["progress_ratio"] == pytest.approx(0.15)

        r_up = client.post(
            f"/api/sessions/{sid}/budget",
            json={"command": "+1"},
            headers=headers,
        )
        assert r_up.status_code == 200
        assert r_up.json()["budget"]["limits"]["max_session_cost_usd"] == pytest.approx(
            1.01
        )


def test_zed_acp_shows_usage_line_and_supports_budget_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acp import schema as s

    from maverick_harness.acp.server import MelAcpAgent
    from tests.test_acp import _RecordingClient, _wire_acp_pair

    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content="zed reply")],
            usage=RequestUsage(input_tokens=10_000, output_tokens=1_000),
        )

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    async def _go() -> tuple[list[Any], str]:
        acp_agent = MelAcpAgent(
            default_model="anthropic:claude-haiku-5-5",
            acp_db_path=tmp_path / "acp.db",
            traces_dir=tmp_path / "traces",
            outputs_dir=tmp_path / "outputs",
            telemetry_db_path=tmp_path / "tel.db",
            provenance_db_path=tmp_path / "prov.db",
            mcp_enabled=False,
            max_session_cost=0.05,
        )
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(acp_agent, client)
        try:
            new_resp = await client_conn.new_session(cwd=str(ws))
            sid = new_resp.session_id
            resp = await client_conn.prompt(
                prompt=[s.TextContentBlock(type="text", text="hello zed")],
                session_id=sid,
            )
            assert resp.stop_reason == "end_turn"
            await client_conn.prompt(
                prompt=[s.TextContentBlock(type="text", text="/budget +1")],
                session_id=sid,
            )
            chunks = [
                u.content.text
                for _, u in client.updates
                if isinstance(u, s.AgentMessageChunk)
                and isinstance(u.content, s.TextContentBlock)
            ]
            notices = [
                u for _, u in client.updates if isinstance(u, s.SessionUpdateNotice)
            ]
            return notices, "\n".join(chunks)
        finally:
            await client_conn.close()
            await agent_conn.close()
            await acp_agent.close_all()

    notices, text = asyncio.run(_go())
    usage_notices = [n for n in notices if n.title == "Usage"]
    assert len(usage_notices) >= 1
    assert "$0.0015" in (usage_notices[0].description or "")
    assert "Raised cost budget" in text


# ---------------------------------------------------------------------------
# 7. Evals: per-case max_cost_usd and suite --max-suite-cost
# ---------------------------------------------------------------------------


def test_eval_case_budget_exceeded_and_suite_max_cost_skips_remaining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    clear_price_table_cache()
    ws = tmp_path / "ws"
    ws.mkdir()

    ran_cases: list[str] = []

    import maverick_harness.agent.loop as loop_mod

    def _model(_msgs: Any, _info: Any) -> ModelResponse:
        # Each case spends $0.0030 on claude-haiku-5-5 (20k in + 2k out)
        return ModelResponse(
            parts=[TextPart(content="ANSWER_OK")],
            usage=RequestUsage(input_tokens=20_000, output_tokens=2_000),
        )

    monkeypatch.setattr(loop_mod, "create_model", lambda _spec: FunctionModel(_model))

    def _factory(task: SwarmTask, *, workspace_root: Path | None = None) -> CodingAgent:
        ran_cases.append(task.id)
        return CodingAgent(
            model_spec="anthropic:claude-haiku-5-5",
            policy=PermissionPolicy(mode="full_access", workspace_root=workspace_root),
            workspace_root=workspace_root,
        )

    # 1. Single case over max_cost_usd fails with budget_exceeded
    case_over = EvalCase(
        id="over-budget",
        kind="capability",
        prompt="answer",
        must_contain=["ANSWER_OK"],
        max_cost_usd=0.0010,
    )
    runner_single = EvalRunner(
        suite_name="budget-case",
        default_model="anthropic:claude-haiku-5-5",
        workspace=ws,
        isolation="none",
        agent_factory=_factory,
    )
    rep1 = asyncio.run(runner_single.run([case_over]))
    assert rep1.results[0].passed is False
    assert any(
        c.name == "budget_exceeded" and not c.passed for c in rep1.results[0].checks
    )

    # 2. Suite --max-suite-cost stops after case 1 ($0.0030 >= $0.0025);
    # case 2 & 3 are marked skipped_budget ("not run (budget)") and excluded from pass rate!
    ran_cases.clear()
    suite_cases = [
        EvalCase(id="c1", kind="regression", prompt="p1", must_contain=["ANSWER_OK"]),
        EvalCase(id="c2", kind="regression", prompt="p2", must_contain=["ANSWER_OK"]),
        EvalCase(id="c3", kind="capability", prompt="p3", must_contain=["ANSWER_OK"]),
    ]
    runner_suite = EvalRunner(
        suite_name="budget-suite",
        default_model="anthropic:claude-haiku-5-5",
        workspace=ws,
        isolation="none",
        agent_factory=_factory,
        max_suite_cost_usd=0.0025,
    )
    rep2 = asyncio.run(runner_suite.run(suite_cases))
    assert ran_cases == ["c1"]
    assert rep2.suite_budget_stopped is True
    assert rep2.skipped_budget_count == 2
    assert rep2.evaluated_total == 1
    assert rep2.passed_count == 1
    assert rep2.pass_rate == 1.0
    assert rep2.regression_broken is False
    assert rep2.results[1].skipped_budget is True
    assert rep2.results[1].checks[0].detail == "not run (budget)"

    # CLI flags reject invalid values cleanly
    cli = CliRunner()
    res = cli.invoke(cli_main, ["--max-turn-cost", "0"])
    assert res.exit_code != 0


def test_f59_mel_notes_are_not_replayed_as_user_messages(tmp_path: Path) -> None:
    """[Mel note: ...] parts in history are shown as dim notes, never as user prompts or titles."""
    from acp import schema as acp_schema
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )

    from maverick_harness.acp.server import MelAcpAgent
    from maverick_harness.agent.pydantic_adapter import from_pydantic_messages
    from maverick_harness.context.compaction import (
        extract_pinned_instructions,
        is_mel_note,
    )
    from maverick_harness.evals.mine import extract_trace_turns
    from maverick_harness.store.tui_sessions import (
        build_ui_events_from_history,
        derive_title_from_history,
    )

    assert is_mel_note(BUDGET_WARN_MODEL_NOTE) is True
    assert is_mel_note("  [Mel note: something]") is True
    assert is_mel_note("real user prompt") is False

    history = [
        ModelRequest(parts=[UserPromptPart(content="  " + BUDGET_WARN_MODEL_NOTE)]),
        ModelRequest(parts=[UserPromptPart(content="Fix the parser bug")]),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "a.py"},
                    tool_call_id="c1",
                )
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="read_file", content="x = 1", tool_call_id="c1"
                ),
                UserPromptPart(content=BUDGET_WARN_MODEL_NOTE),
            ]
        ),
        ModelResponse(parts=[TextPart(content="Done fixing the parser.")]),
        # Also test a Mel note right after an unanswered user prompt (no stray _(stopped)_)
        ModelRequest(parts=[UserPromptPart(content="Second prompt")]),
        ModelRequest(
            parts=[UserPromptPart(content="[Mel note: !PIN -> not a user pin]")]
        ),
        ModelResponse(parts=[TextPart(content="Second reply")]),
    ]

    # 1. Title extraction skips Mel notes and picks the real user prompt.
    assert derive_title_from_history(history) == "Fix the parser bug"

    # 2. Pin extraction ignores Mel notes.
    assert extract_pinned_instructions(from_pydantic_messages(history)) == []

    # 3. Web UI history builder emits MelNote instead of TurnStarted for Mel notes.
    ui_events = build_ui_events_from_history(
        history, agent_name="build", model_spec="anthropic:claude-haiku-5-5"
    )
    turn_prompts = [
        ev["prompt"] for ev in ui_events if ev.get("event_type") == "TurnStarted"
    ]
    assert turn_prompts == ["Fix the parser bug", "Second prompt"]
    mel_notes = [ev["message"] for ev in ui_events if ev.get("event_type") == "MelNote"]
    assert BUDGET_WARN_MODEL_NOTE in mel_notes
    assert len(mel_notes) == 3

    # 4. evals mine skips any Mel note prompt defensively.
    mined_turns, _ = extract_trace_turns(
        [
            {
                "event_type": "TurnStarted",
                "prompt": BUDGET_WARN_MODEL_NOTE,
                "agent_name": "build",
            },
            {
                "event_type": "TurnStarted",
                "prompt": "Real prompt",
                "agent_name": "build",
            },
        ]
    )
    assert mined_turns == ["Real prompt"]

    # 5. Zed ACP _replay_history never replays Mel notes as UserMessageChunk or adds stray _(stopped)_.
    ws = tmp_path / "ws_acp_f59"
    ws.mkdir()
    sent_updates: list[Any] = []
    acp_agent = MelAcpAgent(default_model="ollama:qwen3.5:9b")

    async def _capture_update(_session_id: str, update: Any) -> None:
        sent_updates.append(update)

    acp_agent._send_update = _capture_update  # type: ignore[method-assign]
    asyncio.run(acp_agent._replay_history("acp-f59", history))

    user_chunks = [
        u.content.text
        for u in sent_updates
        if isinstance(u, acp_schema.UserMessageChunk)
        and isinstance(u.content, acp_schema.TextContentBlock)
    ]
    assert user_chunks == ["Fix the parser bug", "Second prompt"]
    agent_chunks = [
        u.content.text
        for u in sent_updates
        if isinstance(u, acp_schema.AgentMessageChunk)
        and isinstance(u.content, acp_schema.TextContentBlock)
    ]
    assert "_(stopped)_" not in agent_chunks
    notices = [u for u in sent_updates if isinstance(u, acp_schema.SessionUpdateNotice)]
    assert len(notices) == 3
    assert all(n.severity == "info" and n.title == "Mel note" for n in notices)
    assert any(BUDGET_WARN_MODEL_NOTE in n.description for n in notices)


def test_f57_every_listed_cloud_model_has_a_price_in_prices_toml() -> None:
    """F57: all listed cloud models and current Claude models have entries in prices.toml."""
    from maverick_harness.agent.factory import (
        DEFAULT_ANTHROPIC_MODELS,
        DEFAULT_MODELS,
        DEFAULT_OPENAI_MODELS,
        DEFAULT_OPENROUTER_MODELS,
        estimate_cost_usd,
    )
    from maverick_harness.agent.pricing import load_price_table

    tbl = load_price_table(use_cache=False)
    listed = {
        *DEFAULT_MODELS,
        *DEFAULT_OPENAI_MODELS,
        *DEFAULT_ANTHROPIC_MODELS,
        *DEFAULT_OPENROUTER_MODELS,
        "anthropic:claude-fable-5-2",
        "anthropic:claude-opus-5",
        "anthropic:claude-opus-5-5",
        "anthropic:claude-sonnet-5",
        "anthropic:claude-sonnet-5-5",
        "anthropic:claude-haiku-5-5",
        "anthropic:claude-opus-4-6",
        "anthropic:claude-opus-4-7",
        "anthropic:claude-opus-4-8",
        "anthropic:claude-sonnet-4-6",
    }
    for spec in sorted(listed):
        entry = tbl.lookup(spec)
        assert entry is not None, f"Missing price in prices.toml for '{spec}'"
        assert entry.input > 0
        assert entry.output > 0
        assert entry.cache_read >= 0
        assert entry.cache_write >= entry.input
        assert entry.cache_write_1h >= entry.cache_write
        cost = estimate_cost_usd(spec, 10_000, 1_000, 2_000)
        assert cost is not None and cost > 0

    # Spot-check official base rates for F57 additions
    fable = tbl.lookup("anthropic:claude-fable-5-2")
    assert fable is not None
    assert fable.input == pytest.approx(8.0)
    assert fable.cache_read == pytest.approx(0.20)
    assert fable.output == pytest.approx(40.0)
    opus5 = tbl.lookup("anthropic:claude-opus-5")
    assert opus5 is not None
    assert opus5.input == pytest.approx(5.0)
    assert opus5.output == pytest.approx(25.0)
    sonnet5 = tbl.lookup("anthropic:claude-sonnet-5")
    assert sonnet5 is not None
    assert sonnet5.input == pytest.approx(2.0)
    assert sonnet5.output == pytest.approx(10.0)


def test_claude_4_6_and_later_long_prompts_priced_at_base_rate() -> None:
    """Claude 4.6+ models have flat 1M-context pricing; only Haiku 5.5 has a >100K tier."""
    from maverick_harness.agent.factory import estimate_cost_usd
    from maverick_harness.agent.pricing import load_price_table

    tbl = load_price_table(use_cache=False)

    # Sonnet 5.5: $2/M in, $10/M out -> 300K in + 1K out = $0.61 (not $1.215)
    sonnet55 = tbl.lookup("anthropic:claude-sonnet-5-5")
    assert sonnet55 is not None
    assert sonnet55.tiers == ()
    assert estimate_cost_usd(
        "anthropic:claude-sonnet-5-5",
        300_000,
        1_000,
        0,
        prompt_tokens=300_000,
    ) == pytest.approx(0.61)

    # Opus 5.5: $4/M in, $20/M out -> 300K in + 1K out = $1.22 (not $2.43)
    opus55 = tbl.lookup("anthropic:claude-opus-5-5")
    assert opus55 is not None
    assert opus55.tiers == ()
    assert estimate_cost_usd(
        "anthropic:claude-opus-5-5",
        300_000,
        1_000,
        0,
        prompt_tokens=300_000,
    ) == pytest.approx(1.22)

    # Sonnet 5 and Sonnet 4.6 also stay at base rates above 200K
    for spec, expected in (
        ("anthropic:claude-sonnet-5", 0.61),
        ("anthropic:claude-sonnet-4-6", 0.915),
    ):
        entry = tbl.lookup(spec)
        assert entry is not None
        assert entry.tiers == ()
        assert estimate_cost_usd(
            spec,
            300_000,
            1_000,
            0,
            prompt_tokens=300_000,
        ) == pytest.approx(expected)

    # Haiku 5.5 keeps its >100K long-prompt tier ($0.50/M in, $2.50/M out)
    haiku55 = tbl.lookup("anthropic:claude-haiku-5-5")
    assert haiku55 is not None
    assert len(haiku55.tiers) == 1
    assert haiku55.tiers[0].above_prompt_tokens == 100_000
    assert estimate_cost_usd(
        "anthropic:claude-haiku-5-5",
        150_000,
        1_000,
        0,
        prompt_tokens=150_000,
    ) == pytest.approx(0.15 * 0.50 + 0.001 * 2.50)

    # Older Sonnet 4 / 4.5 tiers remain untouched
    for spec in ("anthropic:claude-sonnet-4", "anthropic:claude-sonnet-4-5"):
        entry = tbl.lookup(spec)
        assert entry is not None
        assert len(entry.tiers) == 1
        assert entry.tiers[0].above_prompt_tokens == 200_000
