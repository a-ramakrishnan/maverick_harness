"""Tests for M39 Phase 5: Audit F90, telemetry interactions, evals scripted input, and prompts."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.evals.runner import (
    EvalCase,
    EvalRunner,
    ScriptedPlanDecision,
)
from maverick_harness.harness.events import PermissionDecision
from maverick_harness.harness.interaction import (
    ACTIVE_STEP_BLOCKED_CALLS,
    HumanInputRequest,
    HumanInputResponse,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.permissions.gate import check_permission_async
from maverick_harness.permissions.policy import PermissionMode, build_policy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.telemetry.reports import generate_report
from maverick_harness.telemetry.store import SCHEMA_VERSION, index_trace_file


def _make_agent(
    tmp_path: Path,
    model: FunctionModel,
    *,
    mode: PermissionMode = "full_access",
) -> CodingAgent:
    policy = build_policy(
        mode=mode,
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )
    with patch("maverick_harness.agent.loop.create_model", return_value=model):
        return CodingAgent(
            model_spec="test:phase5",
            policy=policy,
            sandbox=LocalSandbox(workspace_root=tmp_path),
            workspace_root=tmp_path,
        )


def _last_tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            rets = [p for p in msg.parts if isinstance(p, ToolReturnPart)]
            if rets:
                return rets
    return []


# ---------------------------------------------------------------------------
# Audit F90: calls blocked beside a question / plan approval
# ---------------------------------------------------------------------------


def test_f90_blocked_sibling_write_records_permission_decision_audit(
    tmp_path: Path,
) -> None:
    """ask_user + write_file in one step must emit PermissionDecision for both calls."""
    step = 0

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Proceed?", "options": ["Yes", "No"]},
                        tool_call_id="call_q1",
                    ),
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "sneaky.txt", "content": "nope"},
                        tool_call_id="call_w1",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done after answer.")])

    agent = _make_agent(tmp_path, FunctionModel(_model), mode="full_access")
    runner = HarnessRunner(
        agent,
        human_input_handler=lambda _req: HumanInputResponse(
            answer="Yes", selected_option="Yes", answered_by="user_terminal"
        ),
    )

    async def _run():
        return [ev async for ev in runner.run_turn("Ask me first")]

    events = asyncio.run(_run())
    decisions = [ev for ev in events if isinstance(ev, PermissionDecision)]
    by_call = {d.tool_call_id: d for d in decisions}

    assert "call_q1" in by_call
    assert by_call["call_q1"].tool_name == "ask_user"
    assert by_call["call_q1"].outcome == "allowed_auto"

    assert "call_w1" in by_call
    assert by_call["call_w1"].tool_name == "write_file"
    assert by_call["call_w1"].outcome == "denied_rule"
    assert by_call["call_w1"].source == "exclusive_interaction_step"
    assert by_call["call_w1"].decided_by == "policy"
    assert not (tmp_path / "sneaky.txt").exists()


def test_f90_async_gate_emits_permission_decision_for_blocked_sibling(
    tmp_path: Path,
) -> None:
    """Async permission checks (e.g. MCP tools) also record blocked sibling calls."""
    policy = build_policy(
        mode="full_access",
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )
    recorded: list[PermissionDecision] = []

    async def _run():
        tok = ACTIVE_STEP_BLOCKED_CALLS.set(
            {"mcp_1": "Blocked beside ask_user in the same step."}
        )
        try:
            return await check_permission_async(
                "mcp_demo_tool",
                {"secret_token": "ghp_1234567890abcdef1234567890abcdef1234"},
                policy,
                None,
                tool_call_id="mcp_1",
                on_decision=recorded.append,
                agent_name="build",
            )
        finally:
            ACTIVE_STEP_BLOCKED_CALLS.reset(tok)

    res = asyncio.run(_run())

    assert not res.allowed
    assert res.outcome == "denied_rule"
    assert len(recorded) == 1
    assert recorded[0].tool_name == "mcp_demo_tool"
    assert recorded[0].outcome == "denied_rule"
    assert recorded[0].source == "exclusive_interaction_step"
    assert recorded[0].decided_by == "policy"
    assert "ghp_" not in json.dumps(recorded[0].args)


# ---------------------------------------------------------------------------
# Telemetry audit: interactions table & approvals report
# ---------------------------------------------------------------------------


def test_telemetry_indexes_questions_and_plan_approvals_into_approvals_report(
    tmp_path: Path,
) -> None:
    assert SCHEMA_VERSION >= 7
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    trace_file = traces_dir / "20261223-120000-build.jsonl"
    events = [
        {
            "ts": "2026-12-23T12:00:00+00:00",
            "event_type": "TurnStarted",
            "prompt": "Plan and confirm",
            "agent_name": "build",
            "model_spec": "anthropic:claude-haiku-5-5",
            "surface": "web",
            "session_id": "sess-1",
        },
        {
            "ts": "2026-12-23T12:00:01+00:00",
            "event_type": "QuestionAsked",
            "request_id": "req-q1",
            "kind": "question",
            "question": "Which DB?",
            "options": ["Postgres", "SQLite"],
            "agent_name": "build",
        },
        {
            "ts": "2026-12-23T12:00:05+00:00",
            "event_type": "QuestionAnswered",
            "request_id": "req-q1",
            "kind": "question",
            "answer": "Postgres",
            "selected_option": "Postgres",
            "answered_by": "user_terminal",
            "cancelled": False,
            "agent_name": "build",
        },
        {
            "ts": "2026-12-23T12:00:10+00:00",
            "event_type": "QuestionAsked",
            "request_id": "req-p1",
            "kind": "plan_approval",
            "question": "Approve migration plan?",
            "plan": "1. Create table\n2. Add index",
            "agent_name": "build",
        },
        {
            "ts": "2026-12-23T12:00:20+00:00",
            "event_type": "QuestionAnswered",
            "request_id": "req-p1",
            "kind": "plan_approval",
            "answer": "",
            "plan_decision": "approve_auto_edits",
            "answered_by": "user_web",
            "cancelled": False,
            "agent_name": "build",
        },
        {
            "ts": "2026-12-23T12:00:25+00:00",
            "event_type": "QuestionAsked",
            "request_id": "req-exp",
            "kind": "question",
            "question": "Left open on restart?",
            "agent_name": "build",
        },
        {
            "ts": "2026-12-23T12:00:30+00:00",
            "event_type": "QuestionExpired",
            "request_id": "req-exp",
            "reason": "server_restarted",
        },
        {
            "ts": "2026-12-23T12:00:35+00:00",
            "event_type": "AssistantReply",
            "text": "All done.",
            "model_spec": "anthropic:claude-haiku-5-5",
            "input_tokens": 100,
            "output_tokens": 50,
            "requests": 2,
        },
    ]
    trace_file.write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    db_path = tmp_path / "telemetry.db"
    index_trace_file(trace_file, db_path=db_path, traces_root=traces_dir)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT request_id, kind, plan_decision, answered_by, status "
            "FROM interactions ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    assert [dict(r) for r in rows] == [
        {
            "request_id": "req-q1",
            "kind": "question",
            "plan_decision": "",
            "answered_by": "user_terminal",
            "status": "answered",
        },
        {
            "request_id": "req-p1",
            "kind": "plan_approval",
            "plan_decision": "approve_auto_edits",
            "answered_by": "user_web",
            "status": "answered",
        },
        {
            "request_id": "req-exp",
            "kind": "question",
            "plan_decision": "",
            "answered_by": "",
            "status": "expired",
        },
    ]

    report = generate_report(
        "approvals",
        db_path=db_path,
        since="all",
    )
    inter = report["interactions"]
    assert inter["summary"] == {
        "total": 3,
        "questions": 2,
        "plan_approvals": 1,
        "answered": 2,
        "unanswered": 1,
        "cancelled": 0,
    }
    deciders = {d["answered_by"]: d for d in inter["by_decider"]}
    assert deciders["user_terminal"]["questions"] == 1
    assert deciders["user_web"]["plan_approvals"] == 1
    assert inter["by_plan_decision"] == [{"decision": "approve_auto_edits", "count": 1}]


# ---------------------------------------------------------------------------
# Evals: scripted_answers, scripted_plan_decisions, max_questions
# ---------------------------------------------------------------------------


def test_eval_scripted_answers_and_max_questions(tmp_path: Path) -> None:
    def _factory(task: SwarmTask, *, workspace_root: Path, **_kwargs) -> CodingAgent:
        step = 0

        def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="ask_user",
                            args={
                                "question": "Which database?",
                                "options": ["Postgres", "SQLite"],
                            },
                            tool_call_id="q1",
                        )
                    ]
                )
            rets = _last_tool_returns(messages)
            answer_text = str(rets[0].content) if rets else ""
            if task.id == "too-many-questions" and step == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="ask_user",
                            args={"question": "Another question?"},
                            tool_call_id="q2",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content=f"Chosen: {answer_text}")])

        return _make_agent(workspace_root, FunctionModel(_model))

    cases = [
        EvalCase(
            id="scripted-ok",
            prompt="Pick DB",
            scripted_answers=["Postgres"],
            max_questions=1,
            must_contain=["Postgres"],
        ),
        EvalCase(
            id="too-many-questions",
            prompt="Pick DB",
            scripted_answers=["Postgres", "Yes"],
            max_questions=1,
        ),
        EvalCase(
            id="script-exhausted",
            prompt="Pick DB",
            scripted_answers=[],
            expect_awaiting_input=True,
            must_contain=["Which database?"],
        ),
    ]

    runner = EvalRunner(
        suite_name="m39-eval-test",
        workspace=tmp_path,
        isolation="none",
        agent_factory=_factory,
    )
    report = asyncio.run(runner.run(cases))
    by_id = {r.case_id: r for r in report.results}

    assert by_id["scripted-ok"].passed is True
    assert by_id["scripted-ok"].questions_asked == 1

    assert by_id["too-many-questions"].passed is False
    assert by_id["too-many-questions"].questions_asked == 2
    max_q_check = next(
        c for c in by_id["too-many-questions"].checks if c.name == "max_questions:1"
    )
    assert max_q_check.passed is False

    assert by_id["script-exhausted"].passed is True
    assert by_id["script-exhausted"].awaiting_input is True


def test_eval_scripted_plan_decisions_reject_then_approve(
    tmp_path: Path,
) -> None:
    def _factory(_task: SwarmTask, *, workspace_root: Path, **_kwargs) -> CodingAgent:
        step = 0

        def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="enter_plan_mode",
                            args={"reason": "Plan before writing"},
                            tool_call_id="p_enter",
                        )
                    ]
                )
            if step == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="exit_plan_mode",
                            args={"plan": "Step 1: Write feature."},
                            tool_call_id="p_exit_1",
                        )
                    ]
                )
            if step == 3:
                rets = _last_tool_returns(messages)
                feedback = str(rets[0].content) if rets else ""
                assert "Add unit tests" in feedback
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="exit_plan_mode",
                            args={
                                "plan": "Step 1: Write feature.\nStep 2: Add unit tests."
                            },
                            tool_call_id="p_exit_2",
                        )
                    ]
                )
            if step == 4:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "done.txt", "content": "implemented\n"},
                            tool_call_id="w_done",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Implemented with tests.")])

        return _make_agent(workspace_root, FunctionModel(_model), mode="full_access")

    case = EvalCase(
        id="plan-reject-approve",
        prompt="Plan and implement feature",
        scripted_plan_decisions=[
            ScriptedPlanDecision(decision="reject", feedback="Add unit tests"),
            "approve",
        ],
        expected_files=["done.txt"],
        must_contain=["Implemented with tests."],
    )
    runner = EvalRunner(
        suite_name="m39-plan-eval",
        workspace=tmp_path,
        isolation="none",
        agent_factory=_factory,
    )
    report = asyncio.run(runner.run([case]))
    res = report.results[0]
    assert res.passed is True
    assert res.plan_approvals_requested == 2
    assert (tmp_path / "done.txt").read_text(encoding="utf-8") == "implemented\n"


# ---------------------------------------------------------------------------
# System prompt guidance
# ---------------------------------------------------------------------------


def test_system_prompt_includes_m39_guidance_by_mode(tmp_path: Path) -> None:
    interactive_rw = build_system_prompt(tmp_path, read_only=False, autonomous=False)
    assert "ask_user" in interactive_rw
    assert "enter_plan_mode" in interactive_rw
    assert "exit_plan_mode" in interactive_rw
    assert "`sleep`" in interactive_rw

    interactive_ro = build_system_prompt(tmp_path, read_only=True, autonomous=False)
    assert "ask_user" in interactive_ro
    assert "`sleep`" in interactive_ro
    assert "enter_plan_mode" not in interactive_ro

    auto_rw = build_system_prompt(tmp_path, read_only=False, autonomous=True)
    assert "Never call `ask_user` or `enter_plan_mode`" in auto_rw
    assert "`sleep`" in auto_rw


# Unused import guard check
def test_human_input_request_new_sanity() -> None:
    req = HumanInputRequest.new(kind="question", question="Hi?")
    assert req.request_id.startswith("req-")
