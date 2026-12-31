"""Tests for M39 PR 2 Step 2 — Terminal question/plan UI, /plan, and F88."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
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

    async def fake_read_line(
        _console: Console, prompt_text: str, **_kwargs: Any
    ) -> str:
        approval_prompts.append(str(prompt_text))
        return "y"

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
                "maverick_harness.tui.app._async_read_line",
                side_effect=fake_read_line,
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


def test_real_pty_single_ctrl_c_at_question_plan_approval_and_sleep_recovers_cleanly(
    tmp_path: Path,
) -> None:
    """Real PTY terminal session: single Ctrl-C at question, plan, approval, and sleep
    must cancel cleanly on the first press, leave no leaked stdin reader, and let the
    very next typed message get a real reply."""
    import os
    import pty
    import re
    import select
    import subprocess
    import sys
    import time

    if not hasattr(pty, "openpty"):
        pytest.skip("PTY not supported on this platform")

    driver = tmp_path / "pty_tui_driver.py"
    driver.write_text(
        """\
import asyncio
import fcntl
import sys
import termios
from pathlib import Path
from unittest.mock import patch

fcntl.ioctl(0, termios.TIOCSCTTY, 0)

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
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.store.tui_sessions import TuiSessionManager
from maverick_harness.tui.app import make_terminal_approver, run_tui


def _last_user_prompt(messages: list[ModelMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in reversed(msg.parts):
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    if not part.content.startswith(("[Mel note:", "[Current date:")):
                        return part.content.strip()
    return ""


ws = Path(sys.argv[1])
console = Console(force_terminal=True, width=100)
policy = PermissionPolicy(mode="supervised", workspace_root=ws)
approver = make_terminal_approver(console, policy, async_prompt=True)

state = {"plan_entered": False}


def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompt = _last_user_prompt(messages)
    if prompt == "do-question":
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="ask_user",
                    args={"question": "Pick color?", "options": ["Red", "Blue"]},
                    tool_call_id="pty-q1",
                )
            ]
        )
    if prompt == "do-plan":
        if not state["plan_entered"]:
            state["plan_entered"] = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="enter_plan_mode",
                        args={"reason": "Plan test"},
                        tool_call_id="pty-pe",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="exit_plan_mode",
                    args={"plan": "Step 1: Do work."},
                    tool_call_id="pty-px",
                )
            ]
        )
    if prompt == "do-approval":
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "touch should_not_exist.txt"},
                    tool_call_id="pty-b1",
                )
            ]
        )
    if prompt == "do-sleep":
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 30, "reason": "wait-check"},
                    tool_call_id="pty-s1",
                )
            ]
        )
    return ModelResponse(parts=[TextPart(content=f"REPLY:{prompt}")])


with patch("maverick_harness.agent.loop.create_model", return_value=FunctionModel(model_fn)):
    agent = CodingAgent(
        model_spec="anthropic:claude-sonnet-5-5",
        policy=policy,
        approver=approver,
        sandbox=LocalSandbox(workspace_root=ws),
        workspace_root=ws,
    )

runner = HarnessRunner(agent, verify_enabled=False)
mgr = TuiSessionManager(ws / "tui.db")
try:
    asyncio.run(
        run_tui(
            runner,
            console=console,
            session_manager=mgr,
            provenance_db_path=ws / "prov.db",
        )
    )
finally:
    mgr.close()
""",
        encoding="utf-8",
    )

    ansi_re = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
    master_fd, slave_fd = pty.openpty()
    env = dict(os.environ)
    env["TERM"] = "xterm-256color"
    env["COLUMNS"] = "100"
    env["LINES"] = "30"
    # Ensure repo root is importable
    repo_root = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_root
    )

    proc = subprocess.Popen(
        [sys.executable, str(driver), str(tmp_path)],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        start_new_session=True,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)

    captured = bytearray()

    def _read_until(needle: str, *, start_pos: int = 0, timeout: float = 15.0) -> int:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            clean = ansi_re.sub(
                "", captured[start_pos:].decode("utf-8", errors="replace")
            )
            if needle in clean:
                return len(captured)
            if proc.poll() is not None:
                break
            r, _, _ = select.select([master_fd], [], [], 0.1)
            if r:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                captured.extend(chunk)
        clean_all = ansi_re.sub("", captured.decode("utf-8", errors="replace"))
        raise AssertionError(
            f"Timed out waiting for {needle!r} (rc={proc.poll()}).\n--- PTY output ---\n{clean_all[-2000:]}"
        )

    def _send(data: bytes) -> None:
        os.write(master_fd, data)

    try:
        pos = _read_until("you >")

        # 1. Single Ctrl-C at a question prompt, then verify next message gets a reply
        _send(b"do-question\r")
        pos = _read_until("Your answer >", start_pos=pos)
        _send(b"\x03")
        pos = _read_until("Interrupted.", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)
        _send(b"after-question\r")
        pos = _read_until("REPLY:after-question", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)

        # 2. Single Ctrl-C at a plan approval prompt, then verify next message gets a reply
        _send(b"do-plan\r")
        pos = _read_until("Decision [", start_pos=pos)
        _send(b"\x03")
        pos = _read_until("Interrupted.", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)
        _send(b"/plan off\r")
        pos = _read_until("you >", start_pos=pos)
        _send(b"after-plan\r")
        pos = _read_until("REPLY:after-plan", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)

        # 3. Single Ctrl-C at a tool approval prompt, then verify next message gets a reply
        _send(b"do-approval\r")
        pos = _read_until("Allow? [y", start_pos=pos)
        _send(b"\x03")
        pos = _read_until("Interrupted.", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)
        _send(b"after-approval\r")
        pos = _read_until("REPLY:after-approval", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)

        # 4. Single Ctrl-C during sleep, then verify next message gets a reply
        _send(b"do-sleep\r")
        pos = _read_until("waiting 30s", start_pos=pos)
        _send(b"\x03")
        pos = _read_until("Interrupted.", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)
        _send(b"after-sleep\r")
        pos = _read_until("REPLY:after-sleep", start_pos=pos)
        pos = _read_until("you >", start_pos=pos)

        _send(b"/exit\r")
        proc.wait(timeout=10)
        assert proc.returncode == 0
        assert not (tmp_path / "should_not_exist.txt").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)


def test_f93_multiple_approvals_in_one_step_are_shown_one_at_a_time(
    tmp_path: Path,
) -> None:
    """F93: 3 concurrent write_file calls in one step must show one approval panel at a time,
    apply each y/n answer to the exact panel shown, and honor 'a' (always) for queued calls."""
    from maverick_harness.tui.app import make_terminal_approver

    step = 0

    def fn_three_writes(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "f1.txt", "content": "one\n"},
                        tool_call_id="w1",
                    ),
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "f2.txt", "content": "two\n"},
                        tool_call_id="w2",
                    ),
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "f3.txt", "content": "three\n"},
                        tool_call_id="w3",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Finished writes.")])

    # Case 1: y, n, y — panels appear strictly one at a time, and only f1 & f3 are written
    ws1 = tmp_path / "ws1"
    ws1.mkdir()
    buf1 = io.StringIO()
    console1 = Console(file=buf1, force_terminal=False, width=100)
    policy1 = PermissionPolicy(mode="supervised", workspace_root=ws1)
    spinner_pauses: list[int] = []
    approver1 = make_terminal_approver(
        console1,
        policy1,
        before_prompt=lambda: spinner_pauses.append(1),
        async_prompt=True,
    )

    answers1 = iter(["y", "n", "y"])
    snapshots_before_answer: list[str] = []
    in_flight = 0
    max_concurrent = 0

    async def fake_read1(_console: Console, _prompt: str, **_kwargs: Any) -> str:
        nonlocal in_flight, max_concurrent
        in_flight += 1
        max_concurrent = max(max_concurrent, in_flight)
        try:
            # Yield to the event loop to prove queued calls stay blocked on the lock
            await asyncio.sleep(0.01)
            snapshots_before_answer.append(buf1.getvalue())
            return next(answers1)
        finally:
            in_flight -= 1

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(fn_three_writes),
        ),
        patch(
            "maverick_harness.tui.app._async_read_line",
            side_effect=fake_read1,
        ),
    ):
        agent1 = CodingAgent(
            model_spec="anthropic:claude-sonnet-5-5",
            policy=policy1,
            approver=approver1,
            sandbox=LocalSandbox(workspace_root=ws1),
            workspace_root=ws1,
        )
        runner1 = HarnessRunner(agent1, verify_enabled=False)

        async def _run1() -> list[Any]:
            return [ev async for ev in runner1.run_turn("Write 3 files")]

        asyncio.run(_run1())

    assert max_concurrent == 1
    assert len(snapshots_before_answer) == 3
    assert len(spinner_pauses) == 3
    # When answering prompt 1, ONLY f1.txt's panel has been drawn (not f2 or f3)
    assert "f1.txt" in snapshots_before_answer[0]
    assert "f2.txt" not in snapshots_before_answer[0]
    assert "f3.txt" not in snapshots_before_answer[0]
    # When answering prompt 2, f2.txt has appeared but NOT f3.txt
    assert "f2.txt" in snapshots_before_answer[1]
    assert "f3.txt" not in snapshots_before_answer[1]
    # When answering prompt 3, f3.txt has appeared
    assert "f3.txt" in snapshots_before_answer[2]
    # Exact files matching y, n, y
    assert (ws1 / "f1.txt").read_text(encoding="utf-8") == "one\n"
    assert not (ws1 / "f2.txt").exists()
    assert (ws1 / "f3.txt").read_text(encoding="utf-8") == "three\n"

    # Case 2: 'a' on the first panel auto-approves the remaining 2 queued panels without re-prompting
    step = 0
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    buf2 = io.StringIO()
    console2 = Console(file=buf2, force_terminal=False, width=100)
    policy2 = PermissionPolicy(mode="supervised", workspace_root=ws2)
    approver2 = make_terminal_approver(console2, policy2, async_prompt=True)
    prompt_count2 = 0

    async def fake_read2(_console: Console, _prompt: str, **_kwargs: Any) -> str:
        nonlocal prompt_count2
        prompt_count2 += 1
        await asyncio.sleep(0.01)
        return "a"

    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(fn_three_writes),
        ),
        patch(
            "maverick_harness.tui.app._async_read_line",
            side_effect=fake_read2,
        ),
    ):
        agent2 = CodingAgent(
            model_spec="anthropic:claude-sonnet-5-5",
            policy=policy2,
            approver=approver2,
            sandbox=LocalSandbox(workspace_root=ws2),
            workspace_root=ws2,
        )
        runner2 = HarnessRunner(agent2, verify_enabled=False)

        async def _run2() -> list[Any]:
            return [ev async for ev in runner2.run_turn("Write 3 files")]

        asyncio.run(_run2())

    assert prompt_count2 == 1
    assert (ws2 / "f1.txt").exists()
    assert (ws2 / "f2.txt").exists()
    assert (ws2 / "f3.txt").exists()
