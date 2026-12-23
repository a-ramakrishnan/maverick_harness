"""Tests for M39 PR 2 Step 2 — Terminal question/plan UI, /plan, and F88."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.events import AssistantReply
from maverick_harness.harness.interaction import HumanInputRequest
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionMode, PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.store.tui_sessions import TuiSessionManager
from maverick_harness.tui.app import make_terminal_input_handler, run_tui


def _make_agent(
    tmp_path: Path,
    model: FunctionModel,
    *,
    mode: PermissionMode = "full_access",
    approver: Any = None,
) -> CodingAgent:
    policy = PermissionPolicy(mode=mode, workspace_root=tmp_path)
    with patch("maverick_harness.agent.loop.create_model", return_value=model):
        return CodingAgent(
            model_spec="anthropic:claude-sonnet-5-5",
            policy=policy,
            approver=approver,
            sandbox=LocalSandbox(workspace_root=tmp_path),
            workspace_root=tmp_path,
        )


def test_terminal_input_handler_choices_custom_plan_and_spinner_stop() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    events_log: list[str] = []

    def before_prompt() -> None:
        events_log.append("spinner_stopped")

    answers = iter(
        [
            "2",  # pick option #2
            "Custom reply",  # type custom answer
            "1",  # plan approve
            "2",  # plan approve_auto_edits
            "3",  # plan reject
            "Use SQLite instead",  # reject feedback
        ]
    )

    def fake_input(prompt: str) -> str:
        events_log.append(f"prompt:{prompt}")
        return next(answers)

    handler = make_terminal_input_handler(
        console, before_prompt=before_prompt, input_fn=fake_input
    )

    # 1. Pick numbered choice
    q_req = HumanInputRequest.new(
        kind="question", question="Which DB?", options=("Postgres", "SQLite")
    )
    r1 = handler(q_req)
    assert not asyncio.iscoroutine(r1)
    assert r1.answer == "SQLite"
    assert r1.selected_option == "SQLite"
    assert r1.answered_by == "user_terminal"
    assert events_log[0] == "spinner_stopped"
    assert events_log[1].startswith("prompt:")

    # 2. Type custom answer
    r2 = handler(q_req)
    assert not asyncio.iscoroutine(r2)
    assert r2.answer == "Custom reply"
    assert r2.selected_option is None

    # 3. Approve plan
    p_req = HumanInputRequest.new(
        kind="plan_approval", question="Auth refactor", plan="1. Step one\n2. Step two"
    )
    r3 = handler(p_req)
    assert not asyncio.iscoroutine(r3)
    assert r3.plan_decision == "approve"
    assert r3.answered_by == "user_terminal"

    # 4. Approve with auto-edits
    r4 = handler(p_req)
    assert not asyncio.iscoroutine(r4)
    assert r4.plan_decision == "approve_auto_edits"

    # 5. Reject with feedback
    r5 = handler(p_req)
    assert not asyncio.iscoroutine(r5)
    assert r5.plan_decision == "reject"
    assert r5.answer == "Use SQLite instead"


def test_terminal_ctrl_c_cancels_question_and_repairs_history(tmp_path: Path) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Proceed?"},
                        tool_call_id="q-cc",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Recovered after Ctrl-C")])

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)

    def raise_ctrl_c(_prompt: str) -> str:
        raise KeyboardInterrupt

    handler = make_terminal_input_handler(console, input_fn=raise_ctrl_c)

    async def _run() -> list[Any]:
        agent = _make_agent(tmp_path, FunctionModel(fn))
        runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)
        try:
            async for _ in runner.run_turn("First"):
                pass
            raise AssertionError("Expected CancelledError")
        except asyncio.CancelledError:
            pass
        return [ev async for ev in runner.run_turn("Second")]

    events2 = asyncio.run(_run())
    replies = [e for e in events2 if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert "Recovered after Ctrl-C" in replies[0].text


def test_terminal_slash_plan_prompt_label_and_model_notifications(
    tmp_path: Path,
) -> None:
    seen_system_notes: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(
                        part.content, str
                    ):
                        seen_system_notes.append(part.content)
        return ModelResponse(parts=[TextPart(content="Acknowledged")])

    prompts_seen: list[str] = []
    inputs = iter(
        ["/plan on", "hello in plan", "/plan off", "hello after plan", "/exit"]
    )

    class _FakePromptSession:
        async def prompt_async(self, prompt_text: str) -> str:
            prompts_seen.append(prompt_text)
            return next(inputs)

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    mgr = TuiSessionManager(tmp_path / "tui.db")
    try:
        agent = _make_agent(tmp_path, FunctionModel(fn), mode="auto_edits")
        runner = HarnessRunner(agent, verify_enabled=False)
        with patch(
            "maverick_harness.tui.app.PromptSession", return_value=_FakePromptSession()
        ):
            asyncio.run(
                run_tui(
                    runner,
                    console=console,
                    session_manager=mgr,
                    provenance_db_path=tmp_path / "prov.db",
                )
            )
    finally:
        mgr.close()

    # Prompt displays [planning] only while plan mode is active
    assert prompts_seen[0] == "\nyou > "
    assert prompts_seen[1] == "\n[planning] you > "
    assert prompts_seen[2] == "\n[planning] you > "
    assert prompts_seen[3] == "\nyou > "
    assert any("turned plan mode ON" in n for n in seen_system_notes)
    assert any("turned plan mode OFF" in n for n in seen_system_notes)


def test_f88_terminal_full_access_agent_switch_then_plan_mode_asks_for_bash(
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
                        tool_name="run_bash",
                        args={"command": "echo hi_from_plan"},
                        tool_call_id="b1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Bash ran")])

    dummy_model = FunctionModel(fn)
    inputs = iter(["/agent build", "/plan on", "run echo", "/exit"])

    class _FakePromptSession:
        async def prompt_async(self, _prompt_text: str) -> str:
            return next(inputs)

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    approval_prompts: list[str] = []

    def fake_console_input(prompt_text: str = "") -> str:
        approval_prompts.append(str(prompt_text))
        return "y"

    console.input = fake_console_input  # type: ignore[method-assign]

    mgr = TuiSessionManager(tmp_path / "tui.db")
    try:
        agent = _make_agent(tmp_path, dummy_model, mode="full_access")
        runner = HarnessRunner(agent, verify_enabled=False)
        with (
            patch(
                "maverick_harness.tui.app.PromptSession",
                return_value=_FakePromptSession(),
            ),
            patch(
                "maverick_harness.agent.loop.create_model",
                return_value=dummy_model,
            ),
        ):
            asyncio.run(
                run_tui(
                    runner,
                    console=console,
                    session_manager=mgr,
                    provenance_db_path=tmp_path / "prov.db",
                )
            )
    finally:
        mgr.close()

    # F88: after /agent in full_access + /plan on, run_bash MUST prompt the user (not refuse!)
    assert len(approval_prompts) == 1
    assert "Allow once?" in approval_prompts[0]
    assert "hi_from_plan" in buf.getvalue()
