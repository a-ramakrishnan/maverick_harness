"""Tests for M39 Phases 1-2: ask_user, plan mode lock, persistence, and compaction."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.catalog import AgentSpec
from maverick_harness.agents.delegate import build_agent_from_spec, make_delegate_tool
from maverick_harness.cli import _run_headless
from maverick_harness.context.compaction import (
    SECTION_APPROVED_PLAN,
    compact_messages,
    parse_summary_block,
)
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.harness.events import (
    AssistantReply,
    PlanModeChanged,
    QuestionAnswered,
    QuestionAsked,
    RunError,
    ToolCallFinished,
)
from maverick_harness.harness.interaction import (
    EXIT_CODE_AWAITING_INPUT,
    HumanInputRequest,
    HumanInputResponse,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionMode, PermissionPolicy
from maverick_harness.permissions.risk import BUILTIN_TOOL_RISK, RiskClass
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SCHEMA_VERSION, SessionStore, StoredSession
from maverick_harness.tools.interaction import PLAN_APPROVED_RESULT_PREFIX


def _make_agent(
    tmp_path: Path,
    model: FunctionModel,
    *,
    mode: PermissionMode = "full_access",
    read_only: bool = False,
    approver: Any = None,
    extra_tools: list[Any] | None = None,
    include_ask_user: bool = True,
    include_plan_mode: bool = True,
) -> CodingAgent:
    policy = PermissionPolicy(mode=mode, workspace_root=tmp_path)
    with patch("maverick_harness.agent.loop.create_model", return_value=model):
        return CodingAgent(
            model_spec="anthropic:claude-sonnet-5-5",
            read_only=read_only,
            policy=policy,
            approver=approver,
            sandbox=LocalSandbox(workspace_root=tmp_path),
            workspace_root=tmp_path,
            extra_tools=extra_tools,
            include_ask_user=include_ask_user,
            include_plan_mode=include_plan_mode,
        )


def _tool_returns_in_messages(messages: list[ModelMessage]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for msg in messages:
        for part in getattr(msg, "parts", ()):
            if getattr(part, "part_kind", "") == "tool-return":
                out.append((str(part.tool_name), str(part.content)))
    return out


# ---------------------------------------------------------------------------
# Tool registration & risk classification
# ---------------------------------------------------------------------------


def test_tool_registration_by_agent_role(tmp_path: Path) -> None:
    for name in ("ask_user", "enter_plan_mode", "exit_plan_mode"):
        assert BUILTIN_TOOL_RISK[name] is RiskClass.READ

    dummy_model = FunctionModel(
        lambda messages, info: ModelResponse(parts=[TextPart(content="ok")])
    )
    with patch("maverick_harness.agent.loop.create_model", return_value=dummy_model):
        build_agent = build_agent_from_spec(
            "build",
            model_spec="anthropic:claude-sonnet-5-5",
            workspace_root=tmp_path,
            model_override_explicit=True,
        )
        assert "ask_user" in build_agent.frozen_tool_names
        assert "enter_plan_mode" in build_agent.frozen_tool_names
        assert "exit_plan_mode" in build_agent.frozen_tool_names

        for ro_name in ("plan", "explore", "reviewer"):
            ro_agent = build_agent_from_spec(
                ro_name,
                model_spec="anthropic:claude-sonnet-5-5",
                workspace_root=tmp_path,
                model_override_explicit=True,
            )
            assert "ask_user" in ro_agent.frozen_tool_names
            assert "enter_plan_mode" not in ro_agent.frozen_tool_names
            assert "exit_plan_mode" not in ro_agent.frozen_tool_names


# ---------------------------------------------------------------------------
# Phase 1: ask_user validation, live events, cancellation, exclusive steps
# ---------------------------------------------------------------------------


def test_ask_user_validation_errors(tmp_path: Path) -> None:
    calls = 0
    seen_results: list[tuple[str, str]] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "   "},
                        tool_call_id="c1",
                    )
                ]
            )
        if calls == 2:
            seen_results.extend(_tool_returns_in_messages(messages))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={
                            "question": "Pick one",
                            "options": ["A", "B", "C", "D", "E"],
                        },
                        tool_call_id="c2",
                    )
                ]
            )
        seen_results.extend(_tool_returns_in_messages(messages))
        return ModelResponse(parts=[TextPart(content="Done validating")])

    handler_called = False

    def handler(req: HumanInputRequest) -> HumanInputResponse:
        nonlocal handler_called
        handler_called = True
        return HumanInputResponse(answer="should not be called")

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(fn))
        runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)
        return [ev async for ev in runner.run_turn("test")]

    events = asyncio.run(_run())
    assert not handler_called
    assert any(
        isinstance(e, AssistantReply) and "Done validating" in e.text for e in events
    )
    tool_outputs = [c for name, c in seen_results if name == "ask_user"]
    assert any("non-empty question" in out for out in tool_outputs)
    assert any("at most 4" in out for out in tool_outputs)


def test_ask_user_streams_question_before_answer_and_continues(
    tmp_path: Path,
) -> None:
    calls = 0
    captured_answer = ""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls, captured_answer
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={
                            "question": "Which database?",
                            "options": ["Postgres", "SQLite", "postgres"],
                        },
                        tool_call_id="q1",
                    )
                ]
            )
        for name, content in _tool_returns_in_messages(messages):
            if name == "ask_user":
                captured_answer = content
        return ModelResponse(parts=[TextPart(content=f"Got: {captured_answer}")])

    async def _run() -> list[Any]:
        question_seen = asyncio.Event()
        release_answer = asyncio.Event()

        async def handler(req: HumanInputRequest) -> HumanInputResponse:
            assert req.kind == "question"
            assert req.question == "Which database?"
            assert req.options == ("Postgres", "SQLite")
            await release_answer.wait()
            return HumanInputResponse(answer="DuckDB custom", answered_by="user")

        agent = _make_agent(tmp_path, FunctionModel(fn))
        runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)

        events: list[Any] = []

        async def consume() -> None:
            async for ev in runner.run_turn("Set up db"):
                events.append(ev)
                if isinstance(ev, QuestionAsked):
                    question_seen.set()
                    release_answer.set()

        await asyncio.wait_for(consume(), timeout=5.0)
        assert question_seen.is_set()
        return events

    events = asyncio.run(_run())
    types = [type(e).__name__ for e in events]
    assert types.index("QuestionAsked") < types.index("QuestionAnswered")
    assert types.index("QuestionAnswered") < types.index("ToolCallFinished")
    answered = [e for e in events if isinstance(e, QuestionAnswered)]
    assert len(answered) == 1
    assert answered[0].answer == "DuckDB custom"
    assert answered[0].answered_by == "user"
    assert "DuckDB custom" in captured_answer
    reply = [e for e in events if isinstance(e, AssistantReply)][-1]
    assert "DuckDB custom" in reply.text
    assert reply.awaiting_input is False


def test_ask_user_cancel_while_waiting_repairs_history(tmp_path: Path) -> None:
    turn = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn
        turn += 1
        if turn == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Wait forever?"},
                        tool_call_id="q-cancel",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Recovered on next turn")])

    async def _run() -> list[Any]:
        entered = asyncio.Event()

        async def hanging_handler(req: HumanInputRequest) -> HumanInputResponse:
            entered.set()
            await asyncio.sleep(60)
            return HumanInputResponse(answer="never")

        agent = _make_agent(tmp_path, FunctionModel(fn))
        runner = HarnessRunner(
            agent, verify_enabled=False, human_input_handler=hanging_handler
        )

        async def run_first() -> None:
            async for _ in runner.run_turn("First turn"):
                pass

        task = asyncio.create_task(run_first())
        await asyncio.wait_for(entered.wait(), timeout=3.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        return [ev async for ev in runner.run_turn("Second turn")]

    events2 = asyncio.run(_run())
    replies = [e for e in events2 if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert "Recovered on next turn" in replies[0].text


def test_exclusive_step_blocks_sibling_write_and_second_question(
    tmp_path: Path,
) -> None:
    calls = 0
    seen_returns: list[tuple[str, str]] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "oops.txt", "content": "should not write"},
                        tool_call_id="w1",
                    ),
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "First question?"},
                        tool_call_id="q1",
                    ),
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Second question?"},
                        tool_call_id="q2",
                    ),
                ]
            )
        seen_returns.extend(_tool_returns_in_messages(messages))
        return ModelResponse(parts=[TextPart(content="Understood")])

    questions_received: list[str] = []

    def handler(req: HumanInputRequest) -> HumanInputResponse:
        questions_received.append(req.question)
        return HumanInputResponse(answer="Yes")

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
        runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)
        return [ev async for ev in runner.run_turn("Do thing")]

    events = asyncio.run(_run())
    assert not (tmp_path / "oops.txt").exists()
    assert questions_received == ["First question?"]
    write_rets = [c for name, c in seen_returns if name == "write_file"]
    assert (
        write_rets
        and "cannot run 'write_file' in the same step as 'ask_user'" in write_rets[0]
    )
    ask_rets = [c for name, c in seen_returns if name == "ask_user"]
    assert any("User answered: Yes" in r for r in ask_rets)
    assert any(
        "cannot run 'ask_user' in the same step as 'ask_user'" in r for r in ask_rets
    )
    assert any(isinstance(e, AssistantReply) for e in events)


# ---------------------------------------------------------------------------
# Phase 1: Unattended stop (NO --yes exception) + CLI exit code 4
# ---------------------------------------------------------------------------


def test_unattended_ask_user_stops_cleanly_even_in_full_access(
    tmp_path: Path,
) -> None:
    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="ask_user",
                    args={
                        "question": "Deploy to prod?",
                        "options": ["Yes", "Staging only"],
                    },
                    tool_call_id="q-unattended",
                )
            ]
        )

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
        runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=None)
        return [ev async for ev in runner.run_turn("Deploy")]

    events = asyncio.run(_run())
    assert not any(isinstance(e, RunError) for e in events)
    asked = [e for e in events if isinstance(e, QuestionAsked)]
    assert len(asked) == 1
    assert asked[0].question == "Deploy to prod?"

    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].awaiting_input is True
    assert replies[0].awaiting_input_kind == "question"
    assert "Deploy to prod?" in replies[0].text
    assert "1. Yes" in replies[0].text
    assert "2. Staging only" in replies[0].text


def test_unattended_exit_plan_mode_and_headless_exit_code_4(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode",
                        args={"reason": "need design"},
                        tool_call_id="ep1",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="exit_plan_mode",
                    args={
                        "summary": "Refactor auth module",
                        "plan": "1. Extract token helper\n2. Add tests",
                    },
                    tool_call_id="xp1",
                )
            ]
        )

    agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
    runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=None)
    exit_code = asyncio.run(_run_headless(runner, "Refactor auth", trace_path=None))

    assert exit_code == EXIT_CODE_AWAITING_INPUT == 4
    captured = capsys.readouterr()
    assert "Refactor auth module" in captured.out
    assert "1. Extract token helper" in captured.out
    assert agent.policy.plan_mode is True


def test_exclusive_step_blocks_sibling_write_alongside_exit_plan_mode(
    tmp_path: Path,
) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode", args={}, tool_call_id="ep1"
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={"plan": "1. Write file"},
                        tool_call_id="xp1",
                    ),
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "too_early.txt", "content": "nope"},
                        tool_call_id="w1",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done")])

    def approve_handler(req: HumanInputRequest) -> HumanInputResponse:
        return HumanInputResponse(plan_decision="approve")

    agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
    runner = HarnessRunner(
        agent, verify_enabled=False, human_input_handler=approve_handler
    )
    asyncio.run(_collect(runner, "Plan and execute"))

    # Sibling write_file in the same step as exit_plan_mode must NOT have executed
    assert not (tmp_path / "too_early.txt").exists()
    assert agent.policy.plan_mode is False


# ---------------------------------------------------------------------------
# Phase 1: Subagent ask_user bubbles back to parent via delegate_task
# ---------------------------------------------------------------------------


def test_subagent_ask_user_returns_to_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sub_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="ask_user",
                    args={
                        "question": "Should I inspect migrations too?",
                        "options": ["Yes", "No"],
                    },
                    tool_call_id="sub-q1",
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda spec, **kwargs: FunctionModel(sub_fn),
    )

    parent_policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    delegate_fn = make_delegate_tool(
        default_model="anthropic:claude-sonnet-5-5",
        sandbox=LocalSandbox(workspace_root=tmp_path),
        workspace_root=tmp_path,
        parent_policy=parent_policy,
    )

    result = asyncio.run(delegate_fn("explore", "Search the repo"))
    assert "[Subagent 'explore' paused with a question]" in result
    assert "Should I inspect migrations too?" in result
    assert "1. Yes" in result
    assert "2. No" in result


# ---------------------------------------------------------------------------
# Phase 2: Plan mode permission lock (writes, shell, MCP, subagents, same-step)
# ---------------------------------------------------------------------------


def test_plan_mode_policy_lock_rules(tmp_path: Path) -> None:
    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    policy.allowed_tools.add("run_bash")
    policy.allowed_tools.add("mcp__demo__fetch")

    policy.enter_plan_mode()
    assert policy.plan_mode is True
    assert policy.mode == "full_access"

    r_read = policy.evaluate_detailed("read_file", {"path": "README.md"})
    assert r_read.decision == "allow"

    for w_tool in ("write_file", "edit_file"):
        r_write = policy.evaluate_detailed(w_tool, {"path": "foo.py"})
        assert r_write.decision == "deny"
        assert r_write.source == "plan_mode"

    r_bash = policy.evaluate_detailed("run_bash", {"command": "ls -la"})
    assert r_bash.decision == "ask"
    assert r_bash.once_only is True
    assert r_bash.source == "plan_mode"

    policy.risk_registry.register("mcp__demo__fetch", RiskClass.READ)
    r_mcp = policy.evaluate_detailed("mcp__demo__fetch", {"id": "1"})
    assert r_mcp.decision == "ask"
    assert r_mcp.once_only is True
    assert r_mcp.source == "plan_mode"

    restored = policy.exit_plan_mode("approve")
    assert restored == "full_access"
    assert policy.plan_mode is False
    assert policy.mode == "full_access"
    assert (
        policy.evaluate_detailed("write_file", {"path": "foo.py"}).decision == "allow"
    )


def test_plan_approval_keeps_latest_mode_and_auto_edits_only_raises_supervised(
    tmp_path: Path,
) -> None:
    # 1. Tighten mode while planning (full_access -> supervised), then approve -> stays supervised
    p_tighten = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    p_tighten.enter_plan_mode()
    p_tighten.mode = "supervised"
    assert p_tighten.exit_plan_mode("approve") == "supervised"
    assert p_tighten.mode == "supervised"
    assert p_tighten.plan_mode is False

    # 2. Loosen mode while planning (supervised -> auto_edits), then approve -> stays auto_edits
    p_loosen = PermissionPolicy(mode="supervised", workspace_root=tmp_path)
    p_loosen.enter_plan_mode()
    p_loosen.mode = "auto_edits"
    assert p_loosen.exit_plan_mode("approve") == "auto_edits"
    assert p_loosen.mode == "auto_edits"
    assert p_loosen.plan_mode is False

    # 3. approve_auto_edits raises supervised -> auto_edits, keeps auto_edits, never lowers full_access
    p_sup = PermissionPolicy(mode="supervised", workspace_root=tmp_path)
    p_sup.enter_plan_mode()
    assert p_sup.exit_plan_mode("approve_auto_edits") == "auto_edits"

    p_auto = PermissionPolicy(mode="auto_edits", workspace_root=tmp_path)
    p_auto.enter_plan_mode()
    assert p_auto.exit_plan_mode("approve_auto_edits") == "auto_edits"

    p_full = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    p_full.enter_plan_mode()
    assert p_full.exit_plan_mode("approve_auto_edits") == "full_access"
    assert p_full.mode == "full_access"


def test_server_restart_without_auto_approve_keeps_supervised_after_plan_approval(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sessions.db"
    store = SessionStore(db_path)
    store.save_session(
        StoredSession(
            session_id="srv-downgrade-1",
            title="Downgraded plan session",
            agent_name="build",
            model_spec="anthropic:claude-sonnet-5-5",
            sandbox_type="local",
            workspace_root=str(tmp_path),
            permission_mode="full_access",
            auto_approve=True,
            plan_mode=True,
            pre_plan_mode="full_access",
            status="idle",
        )
    )
    store.close()

    hydrated_agents: list[CodingAgent] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="ok")])

    def builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(fn),
        ):
            ag = CodingAgent(
                model_spec="anthropic:claude-sonnet-5-5",
                policy=kwargs["policy"],
                approver=kwargs.get("approver"),
                sandbox=kwargs["sandbox"],
                workspace_root=kwargs["workspace_root"],
                agent_name=agent_name,
            )
            hydrated_agents.append(ag)
            return ag

    app = create_app(
        sessions_db_path=db_path,
        default_workspace_root=tmp_path,
        agent_builder=builder,
        api_token="test-tok",
        allow_api_auto_approve=False,
        trace_sessions=False,
        mcp_enabled=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        headers = {"Authorization": "Bearer test-tok"}
        r_get = client.get("/api/sessions/srv-downgrade-1", headers=headers)
        assert r_get.status_code == 200
        info = r_get.json()
        assert info["plan_mode"] is True
        assert info["permission_mode"] == "supervised"

        assert len(hydrated_agents) == 1
        ag = hydrated_agents[0]
        assert ag.policy.plan_mode is True
        assert ag.policy.mode == "supervised"
        assert ag.policy.pre_plan_mode is None

        # Approving the plan must stay supervised, NEVER escalating back to full_access
        assert ag.policy.exit_plan_mode("approve") == "supervised"
        assert ag.policy.mode == "supervised"
        assert ag.policy.plan_mode is False


def test_plan_mode_blocks_mutating_subagents_allows_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sub_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="explored ok")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda spec, **kwargs: FunctionModel(sub_fn),
    )

    mutator_spec = AgentSpec(
        name="mutator",
        description="Can write files",
        role_instructions="Write files",
        read_only=False,
        can_delegate=False,
        max_steps=5,
    )
    explore_spec = AgentSpec(
        name="explore",
        description="Read-only explorer",
        role_instructions="Explore",
        read_only=True,
        can_delegate=False,
        max_steps=5,
    )
    catalog = {"mutator": mutator_spec, "explore": explore_spec}

    parent_policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    parent_policy.enter_plan_mode()

    delegate_fn = make_delegate_tool(
        default_model="anthropic:claude-sonnet-5-5",
        catalog=catalog,
        sandbox=LocalSandbox(workspace_root=tmp_path),
        workspace_root=tmp_path,
        allow_mutating_subagents=True,
        parent_policy=parent_policy,
    )

    blocked = asyncio.run(delegate_fn("mutator", "Edit app.py"))
    assert "while in plan mode" in blocked

    allowed = asyncio.run(delegate_fn("explore", "List files"))
    assert "explored ok" in allowed


@pytest.mark.parametrize("order", ["write_first", "plan_first"])
def test_same_step_enter_plan_mode_blocks_sibling_write(
    tmp_path: Path, order: str
) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            w = ToolCallPart(
                tool_name="write_file",
                args={"path": "sneaky.txt", "content": "nope"},
                tool_call_id="w1",
            )
            p = ToolCallPart(
                tool_name="enter_plan_mode",
                args={"reason": "planning"},
                tool_call_id="p1",
            )
            parts = [w, p] if order == "write_first" else [p, w]
            return ModelResponse(parts=parts)
        return ModelResponse(parts=[TextPart(content="In plan mode")])

    agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
    runner = HarnessRunner(agent, verify_enabled=False)
    events = asyncio.run(_collect(runner, "Plan"))

    assert not (tmp_path / "sneaky.txt").exists()
    assert agent.policy.plan_mode is True
    pm_events = [e for e in events if isinstance(e, PlanModeChanged)]
    assert len(pm_events) == 1
    assert pm_events[0].active is True
    assert pm_events[0].source == "model"


async def _collect(runner: HarnessRunner, prompt: str) -> list[Any]:
    return [ev async for ev in runner.run_turn(prompt)]


# ---------------------------------------------------------------------------
# Phase 2: Plan approval flows (approve, approve_auto_edits, reject, /plan)
# ---------------------------------------------------------------------------


def test_plan_approve_starts_work_in_same_turn(tmp_path: Path) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode",
                        args={"reason": "design"},
                        tool_call_id="ep1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "blocked.txt", "content": "no"},
                        tool_call_id="w-blocked",
                    )
                ]
            )
        if calls == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={
                            "summary": "Create hello.txt",
                            "plan": "1. Write hello.txt with greeting",
                        },
                        tool_call_id="xp1",
                    )
                ]
            )
        if calls == 4:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "hello.txt", "content": "hi!"},
                        tool_call_id="w-ok",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Plan executed!")])

    def approve_handler(req: HumanInputRequest) -> HumanInputResponse:
        assert req.kind == "plan_approval"
        assert "1. Write hello.txt" in req.plan
        return HumanInputResponse(plan_decision="approve", answered_by="user")

    agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
    runner = HarnessRunner(
        agent, verify_enabled=False, human_input_handler=approve_handler
    )
    events = asyncio.run(_collect(runner, "Create greeting"))

    assert not (tmp_path / "blocked.txt").exists()
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hi!"
    assert agent.policy.plan_mode is False
    assert agent.policy.mode == "full_access"
    assert agent.approved_plan == "1. Write hello.txt with greeting"

    pm_events = [e for e in events if isinstance(e, PlanModeChanged)]
    assert [e.active for e in pm_events] == [True, False]
    assert pm_events[1].source == "plan_approved"


def test_plan_approve_auto_edits_respects_hard_floors(tmp_path: Path) -> None:
    calls = 0
    approver_calls: list[tuple[str, dict[str, Any]]] = []

    def approver(tool_name: str, args: dict[str, Any]) -> bool:
        approver_calls.append((tool_name, args))
        return False

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode", args={}, tool_call_id="ep1"
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={"plan": "1. Write app.py\n2. Write .env"},
                        tool_call_id="xp1",
                    )
                ]
            )
        if calls == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "app.py", "content": "x = 1\n"},
                        tool_call_id="w1",
                    )
                ]
            )
        if calls == 4:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": ".env", "content": "SECRET=1\n"},
                        tool_call_id="w2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done")])

    def handler(req: HumanInputRequest) -> HumanInputResponse:
        return HumanInputResponse(plan_decision="approve_auto_edits")

    agent = _make_agent(
        tmp_path, FunctionModel(fn), mode="supervised", approver=approver
    )
    runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)
    asyncio.run(_collect(runner, "Do work"))

    assert agent.policy.plan_mode is False
    assert agent.policy.mode == "auto_edits"
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / ".env").exists()
    assert len(approver_calls) == 1
    assert approver_calls[0][0] == "write_file"
    assert approver_calls[0][1]["path"] == ".env"


def test_plan_reject_keeps_plan_mode_and_passes_feedback(tmp_path: Path) -> None:
    calls = 0
    seen_reject_return = ""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls, seen_reject_return
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode", args={}, tool_call_id="ep1"
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={"plan": "Use MySQL"},
                        tool_call_id="xp1",
                    )
                ]
            )
        if calls == 3:
            for name, content in _tool_returns_in_messages(messages):
                if name == "exit_plan_mode":
                    seen_reject_return = content
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "premature.txt", "content": "no"},
                        tool_call_id="w1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Will revise plan")])

    def reject_handler(req: HumanInputRequest) -> HumanInputResponse:
        return HumanInputResponse(plan_decision="reject", answer="Use SQLite instead")

    agent = _make_agent(tmp_path, FunctionModel(fn), mode="full_access")
    runner = HarnessRunner(
        agent, verify_enabled=False, human_input_handler=reject_handler
    )
    events = asyncio.run(_collect(runner, "Plan DB"))

    assert agent.policy.plan_mode is True
    assert not (tmp_path / "premature.txt").exists()
    assert "Use SQLite instead" in seen_reject_return
    assert "remaining in plan mode" in seen_reject_return
    assert any(isinstance(e, AssistantReply) for e in events)
    assert any(
        isinstance(e, ToolCallFinished) and e.tool_name == "write_file" and e.is_error
        for e in events
    )


def test_manual_set_plan_mode_toggle(tmp_path: Path) -> None:
    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="ok")])

    agent = _make_agent(tmp_path, FunctionModel(fn), mode="auto_edits")
    runner = HarnessRunner(agent, verify_enabled=False)

    ev_on = runner.set_plan_mode(True)
    assert ev_on is not None
    assert ev_on.active is True
    assert ev_on.source == "user"
    assert agent.policy.plan_mode is True
    assert runner.set_plan_mode(True) is None

    ev_off = runner.set_plan_mode(False)
    assert ev_off is not None
    assert ev_off.active is False
    assert ev_off.permission_mode == "auto_edits"
    assert agent.policy.plan_mode is False
    assert runner.set_plan_mode(False) is None


# ---------------------------------------------------------------------------
# Phase 2: Restart persistence (DB v6 + server hydration) & compaction
# ---------------------------------------------------------------------------


def test_session_store_migrates_v5_to_v6_and_persists_plan_mode(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sessions.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', '5')")
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            model_spec TEXT NOT NULL,
            sandbox_type TEXT NOT NULL,
            workspace_root TEXT NOT NULL,
            worktree_path TEXT NOT NULL DEFAULT '',
            worktree_repo_root TEXT NOT NULL DEFAULT '',
            worktree_branch TEXT NOT NULL DEFAULT '',
            permission_mode TEXT NOT NULL DEFAULT 'supervised',
            auto_approve INTEGER NOT NULL DEFAULT 0,
            max_steps INTEGER,
            context_window INTEGER,
            max_context_tokens INTEGER,
            compaction_target_tokens INTEGER,
            trace_summaries INTEGER NOT NULL DEFAULT 0,
            trace_path TEXT NOT NULL DEFAULT '',
            system_prompt TEXT NOT NULL DEFAULT '',
            cache_ttl TEXT NOT NULL DEFAULT '1h',
            last_request_at TEXT NOT NULL DEFAULT '',
            turns INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            context_tokens INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'idle',
            conversation_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE session_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            event_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE checkpoints (
            session_id TEXT NOT NULL,
            turn INTEGER NOT NULL,
            commit_sha TEXT NOT NULL,
            event_count INTEGER NOT NULL DEFAULT 0,
            conversation_json TEXT NOT NULL DEFAULT '[]',
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            PRIMARY KEY (session_id, turn)
        )
        """
    )
    conn.execute(
        """
        INSERT INTO sessions (
            session_id, title, agent_name, model_spec, sandbox_type,
            workspace_root, created_at, updated_at
        ) VALUES ('legacy-1', 'Old', 'build', 'anthropic:claude-sonnet-5-5',
                  'local', ?, '2026-01-01', '2026-01-01')
        """,
        (str(tmp_path),),
    )
    conn.commit()
    conn.close()

    store = SessionStore(db_path)
    assert SCHEMA_VERSION == 6
    legacy = store.get_session("legacy-1")
    assert legacy is not None
    assert legacy.plan_mode is False
    assert legacy.pre_plan_mode == ""
    assert legacy.approved_plan == ""

    store.save_session(
        StoredSession(
            session_id="plan-1",
            title="Planned session",
            agent_name="build",
            model_spec="anthropic:claude-sonnet-5-5",
            sandbox_type="local",
            workspace_root=str(tmp_path),
            permission_mode="auto_edits",
            plan_mode=True,
            pre_plan_mode="auto_edits",
            approved_plan="## Phase 1\nBuild feature X",
            status="awaiting_input",
        )
    )
    loaded = store.get_session("plan-1")
    assert loaded is not None
    assert loaded.plan_mode is True
    assert loaded.pre_plan_mode == "auto_edits"
    assert loaded.approved_plan == "## Phase 1\nBuild feature X"
    assert loaded.status == "awaiting_input"
    store.close()


def test_server_restart_restores_plan_mode_and_approved_plan(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    store = SessionStore(db_path)
    store.save_session(
        StoredSession(
            session_id="srv-plan-1",
            title="Restart plan test",
            agent_name="build",
            model_spec="anthropic:claude-sonnet-5-5",
            sandbox_type="local",
            workspace_root=str(tmp_path),
            permission_mode="auto_edits",
            plan_mode=True,
            pre_plan_mode="auto_edits",
            approved_plan="## Step 1\nRefactor parser\n\n## Step 2\nAdd tests",
            status="idle",
        )
    )
    store.close()

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="ok")])

    def builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(fn),
        ):
            return CodingAgent(
                model_spec="anthropic:claude-sonnet-5-5",
                policy=kwargs["policy"],
                approver=kwargs.get("approver"),
                sandbox=kwargs["sandbox"],
                workspace_root=kwargs["workspace_root"],
                agent_name=agent_name,
            )

    app = create_app(
        sessions_db_path=db_path,
        default_workspace_root=tmp_path,
        agent_builder=builder,
        api_token="test-tok",
        trace_sessions=False,
        mcp_enabled=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        headers = {"Authorization": "Bearer test-tok"}
        r_list = client.get("/api/sessions", headers=headers)
        assert r_list.status_code == 200
        info = r_list.json()[0]
        assert info["plan_mode"] is True
        assert "Refactor parser" in info["approved_plan"]

        r_get = client.get("/api/sessions/srv-plan-1", headers=headers)
        assert r_get.status_code == 200
        hydrated = r_get.json()
        assert hydrated["plan_mode"] is True
        assert hydrated["approved_plan"] == (
            "## Step 1\nRefactor parser\n\n## Step 2\nAdd tests"
        )


def test_compaction_preserves_approved_plan_across_multiple_compactions() -> None:
    plan_md = (
        "## Phase 1: Core\n"
        "- Create interaction bridge\n"
        "- Wire ask_user tool\n\n"
        "## Phase 2: Verification\n"
        "- Run unit tests"
    )

    messages: list[TranscriptMessage] = [
        TranscriptMessage(role="request", parts=[TextItem(content="Implement M39")]),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="exit_plan_mode",
                    args={"plan": plan_md, "summary": "M39 plan"},
                    tool_call_id="xp-1",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="exit_plan_mode",
                    content=f"{PLAN_APPROVED_RESULT_PREFIX}. Plan mode is now off.",
                    tool_call_id="xp-1",
                )
            ],
        ),
    ]
    for i in range(12):
        messages.append(
            TranscriptMessage(
                role="response",
                parts=[
                    ToolCallItem(
                        tool_name="read_file",
                        args={"path": f"file_{i}.py"},
                        tool_call_id=f"r-{i}",
                    )
                ],
            )
        )
        messages.append(
            TranscriptMessage(
                role="request",
                parts=[
                    ToolResultItem(
                        tool_name="read_file",
                        content=f"contents of file_{i}.py " + ("x" * 200),
                        tool_call_id=f"r-{i}",
                    )
                ],
            )
        )

    compacted1 = compact_messages(messages, keep_recent=4)
    head1 = compacted1[0].parts[0].content
    assert isinstance(head1, str)
    assert SECTION_APPROVED_PLAN in head1
    parsed1 = parse_summary_block(head1)
    assert parsed1 is not None
    assert parsed1.approved_plan == plan_md

    extended = list(compacted1)
    for i in range(12, 22):
        extended.append(
            TranscriptMessage(
                role="response",
                parts=[
                    ToolCallItem(
                        tool_name="read_file",
                        args={"path": f"file_{i}.py"},
                        tool_call_id=f"r-{i}",
                    )
                ],
            )
        )
        extended.append(
            TranscriptMessage(
                role="request",
                parts=[
                    ToolResultItem(
                        tool_name="read_file",
                        content=f"more contents {i} " + ("y" * 200),
                        tool_call_id=f"r-{i}",
                    )
                ],
            )
        )

    compacted2 = compact_messages(extended, keep_recent=4)
    head2 = compacted2[0].parts[0].content
    assert isinstance(head2, str)
    parsed2 = parse_summary_block(head2)
    assert parsed2 is not None
    assert parsed2.approved_plan == plan_md
