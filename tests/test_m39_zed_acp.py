"""Tests for M39 PR 2 Step 5 — Zed ACP form vs buttons interaction and /plan."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

from acp import schema as s
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent


def _make_acp_builder(model_fn: Any) -> Any:
    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            return CodingAgent(
                model_spec="anthropic:claude-sonnet-5-5",
                policy=kwargs["policy"],
                approver=kwargs.get("approver"),
                sandbox=kwargs["sandbox"],
                workspace_root=kwargs["workspace_root"],
                agent_name=agent_name,
            )

    return _builder


def test_zed_with_form_support_uses_elicitation_for_questions_and_plans(
    tmp_path: Path,
) -> None:
    calls = 0
    seen_answers: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for p in msg.parts:
                    if getattr(p, "part_kind", "") == "tool-return":
                        seen_answers.append(str(p.content))
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={
                            "question": "Which DB?",
                            "options": ["Postgres", "SQLite"],
                        },
                        tool_call_id="q1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode", args={}, tool_call_id="ep1"
                    )
                ]
            )
        if calls == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={"summary": "DB plan", "plan": "1. Create schema"},
                        tool_call_id="xp1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="All done via form!")])

    elicit_calls: list[dict[str, Any]] = []
    perm_calls: list[Any] = []

    class _FormClient:
        async def session_update(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def create_elicitation(
            self, message: str, mode: Any, **kwargs: Any
        ) -> Any:
            elicit_calls.append({"message": message, "mode": mode, **kwargs})
            if len(elicit_calls) == 1:
                return s.AcceptElicitationResponse(
                    action="accept", content={"answer": "DuckDB custom"}
                )
            return s.AcceptElicitationResponse(
                action="accept", content={"decision": "approve_auto_edits"}
            )

        async def request_permission(self, *args: Any, **kwargs: Any) -> Any:
            perm_calls.append(kwargs)
            raise AssertionError(
                "Should not fall back to request_permission when form supported"
            )

    async def _run() -> None:
        agent = MelAcpAgent(
            default_model="anthropic:claude-sonnet-5-5",
            agent_builder=_make_acp_builder(fn),
            acp_db_path=tmp_path / "acp.db",
            mcp_enabled=False,
            trace_sessions=False,
        )
        agent.on_connect(_FormClient())  # type: ignore[arg-type]
        await agent.initialize(
            protocol_version=1,
            client_capabilities=s.ClientCapabilities(
                elicitation=s.ElicitationCapabilities(
                    form=s.ElicitationFormCapabilities()
                )
            ),
        )
        resp = await agent.new_session(cwd=str(tmp_path))
        sid = resp.session_id
        p_resp = await agent.prompt(
            session_id=sid,
            prompt=[s.TextContentBlock(type="text", text="Build DB layer")],
        )
        assert p_resp.stop_reason == "end_turn"
        sess = agent._sessions[sid]
        assert sess.runner.agent.policy.plan_mode is False
        assert sess.runner.agent.policy.mode == "auto_edits"

    asyncio.run(_run())
    assert len(elicit_calls) == 2
    assert len(perm_calls) == 0
    assert any("DuckDB custom" in a for a in seen_answers)


def test_zed_without_form_support_uses_buttons_and_next_message_fallback(
    tmp_path: Path,
) -> None:
    calls = 0
    seen_user_prompts: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for p in msg.parts:
                    if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                        seen_user_prompts.append(p.content)
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Pick option", "options": ["Fast", "Safe"]},
                        tool_call_id="q1",
                    )
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Custom detail?", "options": ["Default"]},
                        tool_call_id="q2",
                    )
                ]
            )
        if calls == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode", args={}, tool_call_id="ep1"
                    )
                ]
            )
        if calls == 4:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={"summary": "Plan v1", "plan": "1. Do X"},
                        tool_call_id="xp1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Revised after feedback")])

    perm_responses = iter(
        [
            # 1. Pick button "Safe" (opt_1)
            s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(outcome="selected", option_id="opt_1")
            ),
            # 2. Click "Type my answer" -> ends turn so next message supplies answer
            s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(outcome="selected", option_id="type_answer")
            ),
            # 3. Click "Reject with feedback" -> ends turn, stays in plan mode, next message is feedback
            s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(
                    outcome="selected", option_id="reject_feedback"
                )
            ),
        ]
    )

    class _ButtonClient:
        async def session_update(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def request_permission(self, **kwargs: Any) -> Any:
            return next(perm_responses)

    async def _run() -> None:
        agent = MelAcpAgent(
            default_model="anthropic:claude-sonnet-5-5",
            agent_builder=_make_acp_builder(fn),
            acp_db_path=tmp_path / "acp.db",
            mcp_enabled=False,
            trace_sessions=False,
        )
        agent.on_connect(_ButtonClient())  # type: ignore[arg-type]
        await agent.initialize(
            protocol_version=1, client_capabilities=s.ClientCapabilities()
        )
        resp = await agent.new_session(cwd=str(tmp_path))
        sid = resp.session_id

        # Turn 1: picks "Safe", then clicks "Type my answer" -> ends turn cleanly
        r1 = await agent.prompt(
            session_id=sid,
            prompt=[s.TextContentBlock(type="text", text="Start")],
        )
        assert r1.stop_reason == "end_turn"
        assert agent._sessions[sid].awaiting_freeform_input is not None

        # Turn 2: user types custom answer -> enters plan mode -> rejects with feedback -> ends turn, stays in plan mode
        r2 = await agent.prompt(
            session_id=sid,
            prompt=[s.TextContentBlock(type="text", text="Use custom port 9090")],
        )
        assert r2.stop_reason == "end_turn"
        assert agent._sessions[sid].runner.agent.policy.plan_mode is True
        assert agent._sessions[sid].awaiting_freeform_input is not None

        # Turn 3: user sends feedback -> delivered as plan feedback, still in plan mode
        r3 = await agent.prompt(
            session_id=sid,
            prompt=[s.TextContentBlock(type="text", text="Add rollback step")],
        )
        assert r3.stop_reason == "end_turn"
        assert agent._sessions[sid].runner.agent.policy.plan_mode is True

    asyncio.run(_run())
    assert any("Use custom port 9090" in p for p in seen_user_prompts)
    assert any(
        "Feedback on your rejected plan" in p and "Add rollback step" in p
        for p in seen_user_prompts
    )


def test_zed_slash_plan_and_session_config_option(tmp_path: Path) -> None:
    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="ok")])

    updates: list[Any] = []

    class _Client:
        async def session_update(self, session_id: str, update: Any) -> None:
            updates.append(update)

    async def _run() -> None:
        agent = MelAcpAgent(
            default_model="anthropic:claude-sonnet-5-5",
            agent_builder=_make_acp_builder(fn),
            acp_db_path=tmp_path / "acp.db",
            mcp_enabled=False,
            trace_sessions=False,
        )
        agent.on_connect(_Client())  # type: ignore[arg-type]
        resp = await agent.new_session(cwd=str(tmp_path))
        sid = resp.session_id
        opt_ids = [o.id for o in (resp.config_options or [])]
        assert "plan_mode" in opt_ids

        # Toggle via session config option
        set_resp = await agent.set_config_option("plan_mode", sid, "on")
        pm_opt = next(o for o in (set_resp.config_options or []) if o.id == "plan_mode")
        assert pm_opt.current_value == "on"
        assert agent._sessions[sid].runner.agent.policy.plan_mode is True

        # Toggle off via /plan off
        await agent.prompt(
            session_id=sid,
            prompt=[s.TextContentBlock(type="text", text="/plan off")],
        )
        assert agent._sessions[sid].runner.agent.policy.plan_mode is False

    asyncio.run(_run())
