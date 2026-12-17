"""Tests for M6: Todo tool that survives compaction, resume, UIs, traces, and evals."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.catalog import BUILTIN_AGENTS
from maverick_harness.agents.delegate import build_agent_from_spec, make_delegate_tool
from maverick_harness.context.compaction import (
    PINNED_HEADER,
    SUMMARY_MARKER,
    extract_todos_from_transcript,
    maybe_compact_with_report,
    parse_summary_block,
    render_summary_block,
)
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.evals.mine import mine_trace_events, serialize_eval_case
from maverick_harness.evals.replay import analyze_trace, load_trace
from maverick_harness.evals.runner import (
    EvalCase,
    EvalRunner,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.events import TodoUpdated
from maverick_harness.harness.runner import HarnessRunner, extract_todos_from_messages
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import Decision, PermissionPolicy
from maverick_harness.permissions.risk import (
    BUILTIN_TOOL_RISK,
    RiskClass,
    ToolRiskRegistry,
)
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import (
    SessionStore,
    StoredSession,
    serialize_messages,
)
from maverick_harness.store.tui_sessions import TuiSessionManager, load_session_history
from maverick_harness.tools.registry import get_tools
from maverick_harness.tools.todo import (
    MAX_TODO_ITEMS,
    MAX_TODO_TEXT_CHARS,
    TODO_CARRYOVER_HEADER,
    TODO_CLEARED_NOTE,
    TODO_SECTION_HEADER,
    compute_todo_metrics,
    make_todo_write_tool,
    validate_todo_items,
)


@pytest.fixture(autouse=True)
def _fake_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def _make_agent(
    tmp_path: Path,
    model_fn: Any,
    *,
    agent_name: str = "build",
    read_only: bool = False,
    auto_approve: bool = True,
    max_steps: int = 12,
) -> CodingAgent:
    policy = PermissionPolicy(
        mode="full_access" if auto_approve else "supervised",
        workspace_root=tmp_path,
    )
    agent = CodingAgent(
        model_spec="openai:gpt-4o-mini",
        agent_name=agent_name,
        read_only=read_only,
        workspace_root=tmp_path,
        policy=policy,
        max_steps=max_steps,
    )
    agent._agent.model = FunctionModel(model_fn)
    return agent


def _collect_turn(runner: HarnessRunner, prompt: str) -> list[Any]:
    async def _run() -> list[Any]:
        events: list[Any] = []
        async for ev in runner.run_turn(prompt):
            events.append(ev)
        return events

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# 1. Tool contract & validation
# ---------------------------------------------------------------------------


def test_todo_write_replace_clear_and_validation() -> None:
    tool = make_todo_write_tool()

    out = tool(
        [
            {"text": "Inspect parser", "status": "in_progress"},
            {"text": "Add tests", "status": "pending"},
        ]
    )
    assert "Todo list (0/2 completed):" in out
    assert "[~] Inspect parser (in_progress)" in out
    assert "[ ] Add tests" in out

    # Full replace
    out2 = tool(
        [
            {"text": "Inspect parser", "status": "completed"},
            {"text": "Add tests", "status": "completed"},
        ]
    )
    assert "Todo list (2/2 completed):" in out2

    # Empty list clears
    cleared = tool([])
    assert "empty" in cleared.lower()

    # > 30 items rejected
    too_many = [
        {"text": f"item {i}", "status": "pending"} for i in range(MAX_TODO_ITEMS + 1)
    ]
    err_many = tool(too_many)
    assert err_many.startswith("Error:")
    assert str(MAX_TODO_ITEMS) in err_many

    # > 200 chars rejected
    err_long = tool([{"text": "x" * (MAX_TODO_TEXT_CHARS + 1), "status": "pending"}])
    assert err_long.startswith("Error:")
    assert str(MAX_TODO_TEXT_CHARS) in err_long

    # 2 in_progress rejected
    err_two = tool(
        [
            {"text": "Step 1", "status": "in_progress"},
            {"text": "Step 2", "status": "in_progress"},
        ]
    )
    assert err_two.startswith("Error:")
    assert "in_progress" in err_two

    # Bad status rejected
    err_status = tool([{"text": "Step 1", "status": "done"}])
    assert err_status.startswith("Error:")
    assert "status" in err_status.lower()

    # Empty text rejected
    err_empty = tool([{"text": "   ", "status": "pending"}])
    assert err_empty.startswith("Error:")


# ---------------------------------------------------------------------------
# 2. Who gets todo_write & risk classification
# ---------------------------------------------------------------------------


def test_todo_write_availability_and_risk_class(tmp_path: Path) -> None:
    # Risk class is READ and cannot be reclassified
    assert BUILTIN_TOOL_RISK["todo_write"] is RiskClass.READ
    reg = ToolRiskRegistry()
    assert reg.classify("todo_write") is RiskClass.READ
    with pytest.raises(ValueError):
        reg.register("todo_write", RiskClass.WRITE_LOCAL)

    # Never asks in supervised, auto_edits, or full_access
    for mode in ("supervised", "auto_edits", "full_access"):
        policy = PermissionPolicy(mode=mode, workspace_root=tmp_path)
        res = policy.evaluate_detailed("todo_write", {"items": []})
        assert res.decision is Decision.ALLOW
        assert res.risk_class is RiskClass.READ

    # Every main agent (including read-only plan/explore/reviewer) gets todo_write
    for name in BUILTIN_AGENTS:
        ag = build_agent_from_spec(
            name,
            model_spec="openai:gpt-4o-mini",
            workspace_root=tmp_path,
        )
        tool_names = set(ag._agent._function_toolset.tools.keys())
        assert "todo_write" in tool_names, f"{name} should have todo_write"

    # Explicit read_only=True get_tools has todo_write, include_todo=False omits it
    ro_names = [
        fn.__name__ for fn in get_tools(read_only=True, workspace_root=tmp_path)
    ]
    assert "todo_write" in ro_names
    sub_names = [
        fn.__name__
        for fn in get_tools(read_only=True, workspace_root=tmp_path, include_todo=False)
    ]
    assert "todo_write" not in sub_names

    # Delegated subagent does NOT get todo_write
    captured_tools: list[set[str]] = []
    orig_init = CodingAgent.__init__

    def _spy_init(self: CodingAgent, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if kwargs.get("include_todo") is False:
            captured_tools.append(set(self._agent._function_toolset.tools.keys()))
            self._agent.model = FunctionModel(
                lambda _msgs, _info: ModelResponse(parts=[TextPart(content="sub-done")])
            )

    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    delegate_fn = make_delegate_tool(
        default_model="openai:gpt-4o-mini",
        parent_policy=policy,
        workspace_root=tmp_path,
    )
    # Patch CodingAgent.__init__ briefly while invoking delegate_task
    from maverick_harness.agents import delegate as delegate_mod

    orig_cls_init = delegate_mod.CodingAgent.__init__
    delegate_mod.CodingAgent.__init__ = _spy_init  # type: ignore[method-assign]
    try:
        res = asyncio.run(delegate_fn("explore", "Check files"))
    finally:
        delegate_mod.CodingAgent.__init__ = orig_cls_init  # type: ignore[method-assign]

    assert "sub-done" in res
    assert len(captured_tools) == 1
    assert "todo_write" not in captured_tools[0]


# ---------------------------------------------------------------------------
# 3. Failed todo_write does not mutate state or emit TodoUpdated
# ---------------------------------------------------------------------------


def test_failed_todo_write_leaves_state_unchanged(tmp_path: Path) -> None:
    call_idx = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Valid step", "status": "in_progress"},
                            ]
                        },
                        tool_call_id="c1",
                    )
                ]
            )
        if call_idx == 2:
            # Invalid: 2 in_progress items
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Bad A", "status": "in_progress"},
                                {"text": "Bad B", "status": "in_progress"},
                            ]
                        },
                        tool_call_id="c2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done")])

    agent = _make_agent(tmp_path, model_fn)
    runner = HarnessRunner(agent)
    events = _collect_turn(runner, "Do task")

    todo_events = [e for e in events if isinstance(e, TodoUpdated)]
    assert len(todo_events) == 1
    assert [i.text for i in runner.todos] == ["Valid step"]
    assert extract_todos_from_messages(agent.message_history) == runner.todos


# ---------------------------------------------------------------------------
# 4. Compaction: placement right after pinned rules, never trimmed, survives 2x
# ---------------------------------------------------------------------------


def test_todo_list_survives_two_compactions_and_never_trimmed() -> None:
    todos = validate_todo_items(
        [
            {"text": "Step 1: parse inputs", "status": "completed"},
            {"text": "Step 2: update engine", "status": "in_progress"},
            {"text": "Step 3: add regression tests", "status": "pending"},
        ]
    )
    transcript: list[TranscriptMessage] = [
        TranscriptMessage(
            role="request",
            parts=[TextItem(content="!PIN -> Never drop todo items\nBuild feature X.")],
        ),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="todo_write",
                    args={"items": [t.model_dump() for t in todos]},
                    tool_call_id="t1",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="todo_write",
                    tool_call_id="t1",
                    content="Todo list (1/3 completed):\n1. [x] Step 1: parse inputs (completed)",
                )
            ],
        ),
    ]
    # Add plenty of noisy turns to force severe trimming
    for i in range(18):
        transcript.append(
            TranscriptMessage(
                role="request",
                parts=[TextItem(content=f"Extra request {i}: " + ("context " * 40))],
            )
        )
        transcript.append(
            TranscriptMessage(
                role="response",
                parts=[TextItem(content=f"Reply {i}: " + ("output " * 40))],
            )
        )

    # First compaction with tight target budget
    compacted_1, report_1 = maybe_compact_with_report(
        transcript,
        max_tokens=500,
        target_tokens=220,
        keep_recent=2,
    )
    assert report_1 is not None
    summary_1 = "\n".join(
        p.content for p in compacted_1[0].parts if isinstance(p, TextItem)
    )
    assert PINNED_HEADER in summary_1
    assert SUMMARY_MARKER in summary_1
    assert TODO_SECTION_HEADER in summary_1
    snapshot_note = "Snapshot at compaction time; your latest todo_write replaces it."
    assert f"{TODO_SECTION_HEADER}\n{snapshot_note}\n" in summary_1

    # Verify ordering: PINNED_HEADER -> SUMMARY_MARKER -> ## Todo list -> ## Original goal
    pin_pos = summary_1.index(PINNED_HEADER)
    marker_pos = summary_1.index(SUMMARY_MARKER)
    todo_pos = summary_1.index(TODO_SECTION_HEADER)
    goal_pos = summary_1.index("## Original goal")
    assert pin_pos < marker_pos < todo_pos < goal_pos

    # All 3 todos survived even under tight 220-token target
    extracted_1 = extract_todos_from_transcript(compacted_1)
    assert extracted_1 == todos

    # Add more turns WITHOUT calling todo_write again and compact a 2nd time
    transcript_2 = list(compacted_1)
    for i in range(12):
        transcript_2.append(
            TranscriptMessage(
                role="request",
                parts=[TextItem(content=f"Follow-up {i}: " + ("more text " * 35))],
            )
        )
        transcript_2.append(
            TranscriptMessage(
                role="response",
                parts=[TextItem(content=f"Follow-up reply {i}: " + ("resp " * 35))],
            )
        )
    compacted_2, report_2 = maybe_compact_with_report(
        transcript_2,
        max_tokens=500,
        target_tokens=200,
        keep_recent=2,
    )
    assert report_2 is not None
    summary_2 = "\n".join(
        p.content for p in compacted_2[0].parts if isinstance(p, TextItem)
    )
    assert TODO_SECTION_HEADER in summary_2
    # F43: snapshot note is present exactly once (never duplicated across compactions)
    assert summary_2.count(snapshot_note) == 1
    assert extract_todos_from_transcript(compacted_2) == todos

    # Round-trip parse_summary_block -> render_summary_block
    parsed = parse_summary_block(summary_2)
    assert parsed is not None
    assert parsed.todos == todos
    rerendered = render_summary_block(parsed)
    reparsed = parse_summary_block(rerendered)
    assert reparsed is not None
    assert reparsed.todos == todos


# ---------------------------------------------------------------------------
# 5. Clear sends one-time note (only on next turn), then stops
# ---------------------------------------------------------------------------


def test_clear_todos_sends_note_once_only(tmp_path: Path) -> None:
    seen_requests: list[list[ModelMessage]] = []
    step = 0

    def model_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_requests.append(list(msgs))
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={"items": [{"text": "Task A", "status": "in_progress"}]},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=f"Reply {step}")])

    agent = _make_agent(tmp_path, model_fn)
    runner = HarnessRunner(agent)

    _collect_turn(runner, "Turn 1")
    assert len(runner.todos) == 1

    ev = runner.clear_todos()
    assert ev.items == []
    assert ev.source == "user"
    assert runner.todos == []

    # Turn 2 gets TODO_CLEARED_NOTE (may be SystemPromptPart or wrapped UserPromptPart)
    _collect_turn(runner, "Turn 2")
    turn2_req = seen_requests[-1][-1]
    assert isinstance(turn2_req, ModelRequest)
    turn2_texts = [
        str(p.content)
        for p in turn2_req.parts
        if isinstance(p, (SystemPromptPart, UserPromptPart))
    ]
    assert any(TODO_CLEARED_NOTE in s for s in turn2_texts)

    # Turn 3 gets NO new clear note
    _collect_turn(runner, "Turn 3")
    turn3_req = seen_requests[-1][-1]
    assert isinstance(turn3_req, ModelRequest)
    turn3_texts = [
        str(p.content)
        for p in turn3_req.parts
        if isinstance(p, (SystemPromptPart, UserPromptPart))
    ]
    assert not any(TODO_CLEARED_NOTE in s for s in turn3_texts)

    # Reconstructing from history after clear yields []
    assert extract_todos_from_messages(agent.message_history) == []


# ---------------------------------------------------------------------------
# 6. Prompt cache stability: unchanged todos keep earlier prefix byte-identical
# ---------------------------------------------------------------------------


def test_prompt_cache_prefix_unchanged_when_todos_unchanged(tmp_path: Path) -> None:
    seen_prefixes: list[bytes] = []
    seen_lens: list[int] = []
    call = 0

    def model_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call
        call += 1
        if call == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [{"text": "Keep steady", "status": "in_progress"}]
                        },
                        tool_call_id="t1",
                    )
                ]
            )
        if call == 2:
            return ModelResponse(parts=[TextPart(content="Turn 1 done")])
        if call == 3:
            # Capture full history up through Turn 2 request
            seen_lens.append(len(msgs))
            seen_prefixes.append(serialize_messages(list(msgs)).encode("utf-8"))
            return ModelResponse(parts=[TextPart(content="Turn 2 done")])
        # Turn 3: verify prefix of msgs[:seen_lens[0]] is byte-identical
        seen_prefixes.append(
            serialize_messages(list(msgs[: seen_lens[0]])).encode("utf-8")
        )
        return ModelResponse(parts=[TextPart(content="Turn 3 done")])

    agent = _make_agent(tmp_path, model_fn)
    runner = HarnessRunner(agent)

    _collect_turn(runner, "Start work")
    _collect_turn(runner, "Continue without touching todos")
    _collect_turn(runner, "Finish without touching todos")

    assert len(seen_prefixes) == 2
    assert seen_prefixes[0] == seen_prefixes[1]


# ---------------------------------------------------------------------------
# 7. Agent switch carry-over (plan -> build)
# ---------------------------------------------------------------------------


def test_todos_carry_over_on_agent_switch(tmp_path: Path) -> None:
    plan_call = 0

    def plan_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal plan_call
        plan_call += 1
        if plan_call == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Design schema", "status": "completed"},
                                {"text": "Implement handler", "status": "pending"},
                            ]
                        },
                        tool_call_id="p1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Plan ready")])

    build_requests: list[list[ModelMessage]] = []

    def build_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        build_requests.append(list(msgs))
        return ModelResponse(parts=[TextPart(content="Implemented")])

    plan_agent = _make_agent(tmp_path, plan_fn, agent_name="plan", read_only=True)
    build_ag = _make_agent(tmp_path, build_fn, agent_name="build", read_only=False)
    runner = HarnessRunner(plan_agent)

    _collect_turn(runner, "Make a plan")
    assert len(runner.todos) == 2

    # Switch agent: plan -> build (build has empty history)
    runner.agent = build_ag
    assert len(runner.todos) == 2

    _collect_turn(runner, "Now build it")
    last_req = build_requests[-1][-1]
    assert isinstance(last_req, ModelRequest)
    sys_texts = [p.content for p in last_req.parts if isinstance(p, SystemPromptPart)]
    assert any(
        TODO_CARRYOVER_HEADER in s and "Implement handler" in s for s in sys_texts
    )
    assert extract_todos_from_messages(build_ag.message_history) == runner.todos


# ---------------------------------------------------------------------------
# 8. Resume in TUI, Web UI, and Zed ACP
# ---------------------------------------------------------------------------


def test_tui_session_resume_restores_todos_from_history(tmp_path: Path) -> None:
    call = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call
        call += 1
        if call == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Item 1", "status": "completed"},
                                {"text": "Item 2", "status": "in_progress"},
                            ]
                        },
                        tool_call_id="tu1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Saved")])

    agent = _make_agent(tmp_path, model_fn)
    runner = HarnessRunner(agent)
    _collect_turn(runner, "Start TUI task")

    mgr = TuiSessionManager(db_path=tmp_path / "tui_sessions.db")
    sid = mgr.generate_session_id()
    mgr.save_session(
        StoredSession(
            session_id=sid,
            title="Start TUI task",
            agent_name="build",
            model_spec="openai:gpt-4o-mini",
            sandbox_type="local",
            workspace_root=str(tmp_path),
            permission_mode="supervised",
            turns=1,
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            requests=2,
            conversation_json=serialize_messages(agent.message_history),
        )
    )

    loaded_rec = mgr.get_session(sid)
    assert loaded_rec is not None
    loaded_msgs = load_session_history(loaded_rec)
    fresh_agent = _make_agent(tmp_path, model_fn)
    fresh_agent.message_history = loaded_msgs
    resumed_runner = HarnessRunner(fresh_agent)
    assert [t.text for t in resumed_runner.todos] == ["Item 1", "Item 2"]
    assert resumed_runner.todos[1].status == "in_progress"

    # F45: clearing without sending another turn persists clear note immediately
    resumed_runner.clear_todos()
    assert resumed_runner.todos == []
    assert extract_todos_from_messages(fresh_agent.message_history) == []
    mgr.save_session(
        StoredSession(
            session_id=sid,
            title="Start TUI task",
            agent_name="build",
            model_spec="openai:gpt-4o-mini",
            sandbox_type="local",
            workspace_root=str(tmp_path),
            permission_mode="supervised",
            turns=1,
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            requests=2,
            conversation_json=serialize_messages(fresh_agent.message_history),
        )
    )
    reloaded = mgr.get_session(sid)
    assert reloaded is not None
    seen_after_resume: list[list[ModelMessage]] = []

    def after_resume_fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen_after_resume.append(list(msgs))
        return ModelResponse(parts=[TextPart(content="After clear resume")])

    resumed_agent_2 = _make_agent(tmp_path, after_resume_fn)
    resumed_agent_2.message_history = load_session_history(reloaded)
    resumed_runner_2 = HarnessRunner(resumed_agent_2)
    assert resumed_runner_2.todos == []

    # Next turn after clear+resume merges the user prompt cleanly with the clear note once
    _collect_turn(resumed_runner_2, "Continue fresh")
    last_req = seen_after_resume[-1][-1]
    assert isinstance(last_req, ModelRequest)
    req_texts = [
        str(p.content)
        for p in last_req.parts
        if isinstance(p, (SystemPromptPart, UserPromptPart))
    ]
    assert any(TODO_CLEARED_NOTE in t for t in req_texts)
    assert any("Continue fresh" in t for t in req_texts)
    mgr.close()


def test_web_api_todos_live_clear_and_resume_hydration(tmp_path: Path) -> None:
    call = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call
        call += 1
        if call == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Check endpoint", "status": "in_progress"},
                                {"text": "Ship fix", "status": "pending"},
                            ]
                        },
                        tool_call_id="w1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Web turn complete")])

    def builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return _make_agent(
            kwargs.get("workspace_root") or tmp_path,
            model_fn,
            agent_name=agent_name,
        )

    db_path = tmp_path / "sessions.db"
    store1 = SessionStore(db_path)
    app1 = create_app(
        traces_dir=tmp_path / "traces",
        agent_builder=builder,
        api_token="test-token",
        default_workspace_root=tmp_path,
        session_store=store1,
        mcp_enabled=False,
        trace_sessions=False,
    )
    headers = {"Authorization": "Bearer test-token"}

    with TestClient(app1, base_url="http://127.0.0.1:8420") as client:
        r = client.post(
            "/api/sessions",
            json={"agent_name": "build", "auto_approve": False},
            headers=headers,
        )
        assert r.status_code == 200
        sid = r.json()["session_id"]

        # Run a turn that calls todo_write
        r_turn = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Work on task"},
            headers=headers,
        )
        assert r_turn.status_code == 200
        assert "TodoUpdated" in r_turn.text

        # SessionInfo includes todos
        info = client.get(f"/api/sessions/{sid}", headers=headers).json()
        assert info["todos"] == [
            {"text": "Check endpoint", "status": "in_progress"},
            {"text": "Ship fix", "status": "pending"},
        ]

        # /todos slash command in chat returns formatted list without calling model
        r_cmd = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "/todos"},
            headers=headers,
        )
        assert r_cmd.status_code == 200
        assert "Check endpoint" in r_cmd.text

    store1.close()

    # Reopen in a brand-new app instance (simulating server restart / hydration)
    store2 = SessionStore(db_path)
    app2 = create_app(
        traces_dir=tmp_path / "traces",
        agent_builder=builder,
        api_token="test-token",
        default_workspace_root=tmp_path,
        session_store=store2,
        mcp_enabled=False,
        trace_sessions=False,
    )
    with TestClient(app2, base_url="http://127.0.0.1:8420") as client2:
        info2 = client2.get(f"/api/sessions/{sid}", headers=headers).json()
        assert info2["todos"] == [
            {"text": "Check endpoint", "status": "in_progress"},
            {"text": "Ship fix", "status": "pending"},
        ]

        # Clear todos via dedicated POST endpoint
        r_clear = client2.post(f"/api/sessions/{sid}/todos/clear", headers=headers)
        assert r_clear.status_code == 200
        clear_body = r_clear.json()
        assert clear_body["session"]["todos"] == []
        assert clear_body["event"]["event_type"] == "TodoUpdated"
        assert clear_body["event"]["source"] == "user"
        assert clear_body["event"]["items"] == []

        info3 = client2.get(f"/api/sessions/{sid}", headers=headers).json()
        assert info3["todos"] == []
    store2.close()

    # F45: Reopen a 3rd time with NO turn after clear -> cleared list stays empty
    store3 = SessionStore(db_path)
    app3 = create_app(
        traces_dir=tmp_path / "traces",
        agent_builder=builder,
        api_token="test-token",
        default_workspace_root=tmp_path,
        session_store=store3,
        mcp_enabled=False,
        trace_sessions=False,
    )
    with TestClient(app3, base_url="http://127.0.0.1:8420") as client3:
        info4 = client3.get(f"/api/sessions/{sid}", headers=headers).json()
        assert info4["todos"] == []
    store3.close()


def test_zed_acp_plan_updates_resume_and_clear(tmp_path: Path) -> None:
    call = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call
        call += 1
        if call == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Audit module", "status": "completed"},
                                {"text": "Refactor loop", "status": "in_progress"},
                            ]
                        },
                        tool_call_id="acp1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="ACP reply")])

    def builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return _make_agent(
            kwargs.get("workspace_root") or tmp_path,
            model_fn,
            agent_name=agent_name,
        )

    sent_updates: list[Any] = []

    class _FakeConn:
        async def session_update(self, session_id: str, update: Any) -> None:
            sent_updates.append((session_id, update))

        async def request_permission(self, **_kwargs: Any) -> Any:
            raise AssertionError("todo_write must not request permission")

    acp_db = tmp_path / "acp_sessions.db"

    async def _run() -> None:
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            agent_builder=builder,
            acp_db_path=acp_db,
            mcp_enabled=False,
            trace_sessions=False,
        )
        acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]

        created = await acp_agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        sid = created.session_id

        from acp import schema as s

        await acp_agent.prompt(
            prompt=[s.TextContentBlock(type="text", text="Run")], session_id=sid
        )

        plan_updates = [u for _, u in sent_updates if isinstance(u, s.AgentPlanUpdate)]
        assert len(plan_updates) == 1
        assert [(e.content, e.status, e.priority) for e in plan_updates[0].entries] == [
            ("Audit module", "completed", "medium"),
            ("Refactor loop", "in_progress", "medium"),
        ]

        # Fresh ACP agent resuming the thread emits AgentPlanUpdate from saved history
        sent_updates.clear()
        acp_agent2 = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            agent_builder=builder,
            acp_db_path=acp_db,
            mcp_enabled=False,
            trace_sessions=False,
        )
        acp_agent2.on_connect(_FakeConn())  # type: ignore[arg-type]
        await acp_agent2.load_session(cwd=str(tmp_path), session_id=sid, mcp_servers=[])
        resumed_plans = [u for _, u in sent_updates if isinstance(u, s.AgentPlanUpdate)]
        assert len(resumed_plans) == 1
        assert [(e.content, e.status) for e in resumed_plans[0].entries] == [
            ("Audit module", "completed"),
            ("Refactor loop", "in_progress"),
        ]

        # /todos clear empties plan and emits empty AgentPlanUpdate
        sent_updates.clear()
        await acp_agent2.prompt(
            prompt=[s.TextContentBlock(type="text", text="/todos clear")],
            session_id=sid,
        )
        cleared_plans = [u for _, u in sent_updates if isinstance(u, s.AgentPlanUpdate)]
        assert len(cleared_plans) == 1
        assert cleared_plans[0].entries == []
        await acp_agent.close_all()
        await acp_agent2.close_all()

        # F45: Reopen ACP session with NO turn after /todos clear -> stays empty
        sent_updates.clear()
        acp_agent3 = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            agent_builder=builder,
            acp_db_path=acp_db,
            mcp_enabled=False,
            trace_sessions=False,
        )
        acp_agent3.on_connect(_FakeConn())  # type: ignore[arg-type]
        await acp_agent3.load_session(cwd=str(tmp_path), session_id=sid, mcp_servers=[])
        reloaded_plans = [
            u for _, u in sent_updates if isinstance(u, s.AgentPlanUpdate)
        ]
        assert acp_agent3._sessions[sid].runner.todos == []
        assert reloaded_plans == []
        await acp_agent3.close_all()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 9. Trace logging, metrics, dropped/rewrites, completed_but_verify_failed
# ---------------------------------------------------------------------------


def test_trace_and_metrics_with_drops_rewrites_and_verify_failed(
    tmp_path: Path,
) -> None:
    trace_file = tmp_path / "todo_run.jsonl"
    tracer = TraceLogger(trace_file)

    # Create a real file so verify runs when agent edits it
    target = tmp_path / "calc.py"
    target.write_text("x = 1\n", encoding="utf-8")

    call = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call
        call += 1
        if call == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Edit calc.py", "status": "in_progress"},
                                {"text": "Drop me later", "status": "pending"},
                                {"text": "Run tets", "status": "pending"},
                            ]
                        },
                        tool_call_id="m1",
                    )
                ]
            )
        if call == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "calc.py", "content": "x = 2\n"},
                        tool_call_id="m2",
                    )
                ]
            )
        if call == 3:
            # F44: fix wording "Run tets" -> "Run tests" at same index (not a drop/rewrite)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Edit calc.py", "status": "completed"},
                                {"text": "Drop me later", "status": "pending"},
                                {"text": "Run tests", "status": "in_progress"},
                            ]
                        },
                        tool_call_id="m3",
                    )
                ]
            )
        if call == 4:
            # Real drop: remove open "Drop me later" while keeping "Run tests"
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="todo_write",
                        args={
                            "items": [
                                {"text": "Edit calc.py", "status": "completed"},
                                {"text": "Run tests", "status": "completed"},
                            ]
                        },
                        tool_call_id="m4",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="All done")])

    agent = _make_agent(tmp_path, model_fn, max_steps=15)
    runner = HarnessRunner(
        agent,
        verify_command="python3 -c 'import sys; sys.exit(1)'",
        verify_max_fix_attempts=0,
    )
    events = _collect_turn(runner, "Update calc.py")
    for ev in events:
        tracer.log_event(ev)

    loaded = load_trace(trace_file)
    analysis = analyze_trace(loaded)
    assert analysis.todos_created == 3
    assert analysis.todos_completed == 2
    assert analysis.todos_open_at_end == 0
    assert analysis.todo_dropped == 1
    assert analysis.todo_rewrites == 1
    assert analysis.completed_but_verify_failed is True
    by_text = {e.text: e for e in analysis.todo_timeline}
    assert by_text["Edit calc.py"].started_step is not None
    assert by_text["Edit calc.py"].completed_step is not None
    assert by_text["Drop me later"].dropped is True
    assert by_text["Drop me later"].completed_step is None
    assert "Run tests" in by_text
    assert "Run tets" not in by_text
    assert by_text["Run tests"].dropped is False
    assert by_text["Run tests"].completed_step is not None

    # F44 direct check: pure wording fix at the same index has 0 drops and 0 rewrites
    renamed_metrics = compute_todo_metrics(
        [
            {
                "items": [
                    {"text": "Write code", "status": "completed"},
                    {"text": "Run tets", "status": "pending"},
                ],
                "source": "model",
                "step": 1,
            },
            {
                "items": [
                    {"text": "Write code", "status": "completed"},
                    {"text": "Run tests", "status": "in_progress"},
                ],
                "source": "model",
                "step": 2,
            },
            {
                "items": [
                    {"text": "Write code", "status": "completed"},
                    {"text": "Run tests", "status": "completed"},
                ],
                "source": "model",
                "step": 3,
            },
        ]
    )
    assert renamed_metrics.todos_created == 2
    assert renamed_metrics.todos_completed == 2
    assert renamed_metrics.todos_open_at_end == 0
    assert renamed_metrics.todo_dropped == 0
    assert renamed_metrics.todo_rewrites == 0
    assert [e.text for e in renamed_metrics.todo_timeline] == [
        "Write code",
        "Run tests",
    ]
    assert renamed_metrics.todo_timeline[1].created_step == 1
    assert renamed_metrics.todo_timeline[1].started_step == 2
    assert renamed_metrics.todo_timeline[1].completed_step == 3

    # F46: replacing an open item at the same index with an unrelated task counts as dropped + rewrite
    replaced_metrics = compute_todo_metrics(
        [
            {
                "items": [
                    {"text": "a", "status": "completed"},
                    {"text": "b", "status": "pending"},
                ],
                "source": "model",
                "step": 1,
            },
            {
                "items": [
                    {"text": "a", "status": "completed"},
                    {"text": "totally new", "status": "in_progress"},
                ],
                "source": "model",
                "step": 2,
            },
        ]
    )
    assert replaced_metrics.todos_created == 3
    assert replaced_metrics.todo_dropped == 1
    assert replaced_metrics.todo_rewrites == 1
    rep_by_text = {e.text: e for e in replaced_metrics.todo_timeline}
    assert rep_by_text["b"].dropped is True
    assert rep_by_text["totally new"].dropped is False
    assert rep_by_text["totally new"].created_step == 2

    # Verify mining sets expect_todos_done=True when completed_but_verify_failed
    mined = mine_trace_events(loaded, trace_label="todo_run.jsonl")
    assert mined.case.expect_todos_done is True
    serialized_case = serialize_eval_case(mined.case)
    assert serialized_case["expect_todos_done"] is True
    EvalCase.model_validate(serialized_case)

    # Also test compute_todo_metrics directly on open todos at end
    metrics_open = compute_todo_metrics(
        [
            {
                "items": [
                    {"text": "A", "status": "completed"},
                    {"text": "B", "status": "in_progress"},
                ],
                "source": "model",
                "step": 2,
            }
        ]
    )
    assert metrics_open.todos_created == 2
    assert metrics_open.todos_completed == 1
    assert metrics_open.todos_open_at_end == 1
    assert metrics_open.completed_but_verify_failed is False


# ---------------------------------------------------------------------------
# 10. Eval grader (expect_todos_done), CLI Todos column, and offline fixture
# ---------------------------------------------------------------------------


def test_eval_expect_todos_done_and_fixture_suite(tmp_path: Path) -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "todo_evals.json"
    cases = load_eval_suite(fixture_path)
    assert len(cases) == 1
    case = cases[0]
    assert case.expect_todos_done is True
    assert case.min_compactions >= 1
    assert case.reference is not None
    by_id = {c.id: c for c in cases}

    def _build_ref_agent(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Any = None,
        mcp_session: Any = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        c = by_id[task.id]
        assert c.reference is not None
        ag = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o-mini",
            max_steps_override=task.max_steps,
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
            mcp_session=mcp_session,
        )
        ag._agent.model = make_reference_model(c.reference)
        return ag

    runner = EvalRunner(
        suite_name="todo_evals",
        default_model="openai:gpt-4o-mini",
        workspace=Path.cwd(),
        traces_dir=tmp_path / "eval_traces",
        agent_factory=_build_ref_agent,
        mcp_enabled=False,
        isolation="copy",
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 1
    res = report.results[0]
    assert res.passed is True
    assert any(c.name.startswith("min_compactions") and c.passed for c in res.checks)
    assert res.todos_created == 3
    assert res.todos_completed == 3
    assert res.todos_open_at_end == 0
    assert res.todo_dropped == 0
    assert res.completed_but_verify_failed is False
    assert any(c.name == "expect_todos_done" and c.passed for c in res.checks)

    # Negative check: open todo fails expect_todos_done
    open_case = EvalCase(
        id="open-todo-fail",
        prompt="Start a task",
        agent_name="explore",
        expect_todos_done=True,
    )

    def _open_agent(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Any = None,
        mcp_session: Any = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        step = 0

        def fn(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="todo_write",
                            args={
                                "items": [
                                    {"text": "Halfway", "status": "in_progress"},
                                ]
                            },
                            tool_call_id="o1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Stopped early")])

        ag = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o-mini",
            max_steps_override=task.max_steps,
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
            mcp_session=mcp_session,
        )
        ag._agent.model = FunctionModel(fn)
        return ag

    open_runner = EvalRunner(
        suite_name="open_todo",
        default_model="openai:gpt-4o-mini",
        workspace=tmp_path,
        traces_dir=tmp_path / "open_traces",
        agent_factory=_open_agent,
        mcp_enabled=False,
        isolation="copy",
    )
    open_report = asyncio.run(open_runner.run([open_case]))
    assert open_report.passed_count == 0
    assert open_report.results[0].todos_open_at_end == 1
    assert any(
        c.name == "expect_todos_done" and not c.passed
        for c in open_report.results[0].checks
    )
