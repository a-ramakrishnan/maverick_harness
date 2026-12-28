"""Tests for F187: GeneratorExit during busy caller saves partial turn history and kills running command."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from contextlib import aclosing
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.events import AssistantReply, ToolCallFinished
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_f187_stop_busy_caller_after_tool_finished_kills_second_command_and_preserves_history(
    tmp_path: Path,
) -> None:
    """F187: stopping a caller busy after ToolCallFinished while a second command runs must
    kill the running command, save the prompt and finished step in history, and pass both to
    the next turn's model."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "notes.txt").write_text("SECRET_FACT_42\n", encoding="utf-8")
    pid_file = ws / "sleeper.pid"
    py = sys.executable
    sleep_cmd = (
        f'{py} -c "import os, pathlib, time; '
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f'time.sleep(60)"'
    )

    seen_turn2_messages: list[ModelMessage] = []
    step = {"n": 0}

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            # First step: quick read_file + long-running run_bash in the same turn step
            return ModelResponse(
                parts=[
                    ToolCallPart("read_file", {"path": "notes.txt"}, "call_read"),
                    ToolCallPart("run_bash", {"command": sleep_cmd}, "call_sleep"),
                ]
            )
        # Next turn: capture all messages the model receives
        seen_turn2_messages.extend(messages)
        return ModelResponse(parts=[TextPart(content="saw previous turn")])

    async def _scenario() -> None:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(_model_fn),
        ):
            agent = CodingAgent(
                model_spec="openai:gpt-4o",
                policy=PermissionPolicy(mode="full_access", workspace_root=ws),
                sandbox=LocalSandbox(workspace_root=ws),
                workspace_root=ws,
                include_lsp=False,
            )
        runner = HarnessRunner(agent)

        caller_busy = asyncio.Event()

        async def _busy_consumer() -> None:
            async with aclosing(
                runner.run_turn("Remember SECRET_FACT_42 and run slow command")
            ) as events:
                async for ev in events:
                    if isinstance(ev, ToolCallFinished) and ev.tool_name == "read_file":
                        caller_busy.set()
                        # Caller is busy saving chat when Stop cancels it!
                        await asyncio.sleep(30)

        consumer_task = asyncio.create_task(_busy_consumer())
        await asyncio.wait_for(caller_busy.wait(), timeout=10.0)

        # Wait until the second command (sleep 60) has actually started and written its PID
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not pid_file.is_file():
            await asyncio.sleep(0.02)
        assert pid_file.is_file(), "Expected second command to start before Stop"
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _is_pid_alive(child_pid)

        # Cancel the busy caller -> closes run_turn() with GeneratorExit!
        consumer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer_task, timeout=10.0)

        # 1. The running second command MUST be gone promptly!
        kill_deadline = time.monotonic() + 5.0
        while time.monotonic() < kill_deadline and _is_pid_alive(child_pid):
            await asyncio.sleep(0.05)
        assert not _is_pid_alive(child_pid), (
            f"Second command PID {child_pid} still alive after GeneratorExit!"
        )

        # 2. History holds the user prompt AND the finished read_file step!
        hist = list(agent.message_history)
        assert len(hist) >= 2, f"Expected saved partial history, got {hist}"
        user_texts = [
            str(p.content)
            for m in hist
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart)
        ]
        tool_returns = [
            (p.tool_name, str(p.content))
            for m in hist
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        ]
        assert any("Remember SECRET_FACT_42" in t for t in user_texts), user_texts
        assert any(
            name == "read_file" and "SECRET_FACT_42" in content
            for name, content in tool_returns
        ), tool_returns
        assert any(
            name == "run_bash" and "Cancelled by user." in content
            for name, content in tool_returns
        ), tool_returns

        # 3. Next turn's model sees BOTH the original prompt AND the finished step!
        replies: list[AssistantReply] = []
        async with aclosing(runner.run_turn("What did you just read?")) as evs2:
            async for ev in evs2:
                if isinstance(ev, AssistantReply):
                    replies.append(ev)
        assert len(replies) == 1

        turn2_user_texts = [
            str(p.content)
            for m in seen_turn2_messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart)
        ]
        turn2_tool_returns = [
            (p.tool_name, str(p.content))
            for m in seen_turn2_messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        ]
        assert any("Remember SECRET_FACT_42" in t for t in turn2_user_texts)
        assert any(
            name == "read_file" and "SECRET_FACT_42" in content
            for name, content in turn2_tool_returns
        )

    asyncio.run(_scenario())
