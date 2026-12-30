"""M45 Phase 3 & F94 tests: live terminal input (steer, /queue, modal draft restore, Ctrl-C recovery, F94)."""

from __future__ import annotations

import asyncio
import io
import os
import pty
import re
import select
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.store.tui_sessions import TuiSessionManager
from maverick_harness.tui.app import run_tui

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")


class _PtyDriver:
    """Small real-PTY runner for exercising `run_tui` end-to-end."""

    def __init__(self, script_path: Path, workspace: Path) -> None:
        self._master_fd, slave_fd = pty.openpty()
        env = dict(os.environ)
        env["TERM"] = "xterm-256color"
        env["COLUMNS"] = "120"
        env["LINES"] = "30"
        env["PROMPT_TOOLKIT_NO_CPR"] = "1"
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = (
            f"{repo_src}{os.pathsep}{env['PYTHONPATH']}"
            if env.get("PYTHONPATH")
            else repo_src
        )
        self.proc = subprocess.Popen(
            [sys.executable, str(script_path), str(workspace)],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            start_new_session=True,
            env=env,
            close_fds=True,
        )
        os.close(slave_fd)
        self.captured = bytearray()

    def clean_slice(self, start_pos: int = 0) -> str:
        return _ANSI_RE.sub(
            "", self.captured[start_pos:].decode("utf-8", errors="replace")
        )

    def _match_end_byte_pos(self, needle: str, start_pos: int) -> int | None:
        """Return the exact byte offset in `self.captured` immediately after `needle`
        (matching on ANSI-stripped text), or None if `needle` has not appeared yet."""
        raw_text = bytes(self.captured[start_pos:]).decode("utf-8", errors="replace")
        clean_chars: list[str] = []
        raw_end_for_clean: list[int] = []
        idx = 0
        for m in _ANSI_RE.finditer(raw_text):
            for c_idx in range(idx, m.start()):
                clean_chars.append(raw_text[c_idx])
                raw_end_for_clean.append(c_idx + 1)
            idx = m.end()
        for c_idx in range(idx, len(raw_text)):
            clean_chars.append(raw_text[c_idx])
            raw_end_for_clean.append(c_idx + 1)
        clean_text = "".join(clean_chars)
        found = clean_text.find(needle)
        if found == -1:
            return None
        if not needle:
            return start_pos
        raw_end_char = raw_end_for_clean[found + len(needle) - 1]
        return start_pos + len(raw_text[:raw_end_char].encode("utf-8"))

    def read_until(
        self, needle: str, *, start_pos: int = 0, timeout: float = 20.0
    ) -> int:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            match_end = self._match_end_byte_pos(needle, start_pos)
            if match_end is not None:
                return match_end
            if self.proc.poll() is not None:
                # Drain any remaining bytes on exit
                while True:
                    r, _, _ = select.select([self._master_fd], [], [], 0.05)
                    if not r:
                        break
                    try:
                        chunk = os.read(self._master_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    self.captured.extend(chunk)
                match_end = self._match_end_byte_pos(needle, start_pos)
                if match_end is not None:
                    return match_end
                break
            r, _, _ = select.select([self._master_fd], [], [], 0.05)
            if r:
                try:
                    chunk = os.read(self._master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                self.captured.extend(chunk)
        clean_all = self.clean_slice(0)
        raise AssertionError(
            f"Timed out waiting for {needle!r} (rc={self.proc.poll()}).\n"
            f"--- PTY output ---\n{clean_all[-3000:]}"
        )

    def drain_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            r, _, _ = select.select([self._master_fd], [], [], 0.05)
            if r:
                try:
                    chunk = os.read(self._master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                self.captured.extend(chunk)

    def send(self, data: bytes) -> None:
        os.write(self._master_fd, data)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        os.close(self._master_fd)


def _write_pty_driver(
    tmp_path: Path, *, mode: str, model_code: str, extra_setup: str = ""
) -> Path:
    driver = tmp_path / "driver.py"
    driver.write_text(
        f"""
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
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import is_date_note
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.store.tui_sessions import TuiSessionManager
from maverick_harness.tui.app import make_terminal_approver, run_tui

ws = Path(sys.argv[1])
console = Console(width=120)
policy = PermissionPolicy(mode={mode!r}, workspace_root=ws)
approver = make_terminal_approver(console, policy, async_prompt=True)

def _user_prompts(messages: list[ModelMessage]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and not is_date_note(part.content)
                ):
                    out.append(part.content)
    return out

def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    out: list[ToolReturnPart] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    out.append(part)
    return out

{model_code}
{extra_setup}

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
    return driver


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_steer_during_command_and_queue_separate_turns(
    tmp_path: Path,
) -> None:
    """Live terminal: Enter steers without cancelling a running command, and /queue runs as a new turn."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="full_access",
        model_code="""
state = {"did_bash": False}

def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    last = prompts[-1] if prompts else ""
    if last == "run-slow" and not state["did_bash"]:
        state["did_bash"] = True
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": "sleep 0.6 && echo DONE_CMD > cmd_done.txt && echo CMD_OK"},
                    tool_call_id="bash-1",
                )
            ]
        )
    return ModelResponse(parts=[TextPart(content=f"REPLY:{'|'.join(prompts)}")])
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")
        pty_drv.send(b"run-slow\r")
        pos = pty_drv.read_until("run_bash", start_pos=pos)
        # Wait briefly so the live prompt is actively accepting input
        pty_drv.drain_for(0.15)
        # Send a steer AND a /queue message while bash is running
        pty_drv.send(b"steer-banana\r")
        pty_drv.drain_for(0.1)
        pty_drv.send(b"/queue queued-second\r")

        # First turn must finish WITH the steer delivered and WITHOUT cancelling bash,
        # and the queued message must run as a separate second turn with its own reply.
        after_send = pos
        pty_drv.read_until(
            "REPLY:run-slow|steer-banana|queued-second", start_pos=after_send
        )
        pos = pty_drv.read_until("you >", start_pos=after_send)
        turn_seg = pty_drv.clean_slice(after_send)
        assert "REPLY:run-slow|steer-banana" in turn_seg
        assert "Running queued message: queued-second" in turn_seg
        assert (ws / "cmd_done.txt").read_text(encoding="utf-8").strip() == "DONE_CMD"

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_approval_takes_over_and_restores_half_typed_draft(
    tmp_path: Path,
) -> None:
    """Half-typed text in the live steer prompt is preserved across an approval modal and restored after."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="supervised",
        model_code="""
state = {"step": 0}

def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    state["step"] += 1
    if state["step"] == 1:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 0.45, "reason": "pre-approval"},
                    tool_call_id="s-pre",
                )
            ]
        )
    if state["step"] == 2:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "draft_check.txt", "content": "ok\\n"},
                    tool_call_id="w-1",
                )
            ]
        )
    if state["step"] == 3:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 0.55, "reason": "post-approval"},
                    tool_call_id="s-post",
                )
            ]
        )
    return ModelResponse(parts=[TextPart(content=f"FINAL:{prompts[-1]}")])
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")
        pty_drv.send(b"start-draft-test\r")
        pos = pty_drv.read_until("steer >", start_pos=pos)
        # Type half a message (NO Enter) while sleep #1 is running
        pty_drv.send(b"my half draft")
        # Wait for the approval panel to take over the input line
        pos = pty_drv.read_until("Allow? [y/N/a", start_pos=pos)
        pty_drv.send(b"y\r")
        # Wait for sleep #2 to start and the live steer prompt to resume with the restored draft
        pos = pty_drv.read_until("post-approval", start_pos=pos)
        pty_drv.drain_for(0.15)
        # Finish the restored draft and press Enter
        after_finish = pos
        pty_drv.send(b" finished\r")
        pty_drv.read_until("FINAL:my half draft finished", start_pos=after_finish)
        pos = pty_drv.read_until("you >", start_pos=after_finish)

        assert (ws / "draft_check.txt").read_text(encoding="utf-8") == "ok\n"

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_ctrl_c_returns_waiting_messages_and_busy_commands(
    tmp_path: Path,
) -> None:
    """Ctrl-C returns undelivered steers + queued messages to the input box and runs nothing;
    while busy, /status works, disallowed slash commands print a hint, and /exit warns."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="full_access",
        model_code="""
def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    last = prompts[-1] if prompts else ""
    if last == "long-wait":
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 30, "reason": "ctrlc-test"},
                    tool_call_id="s-long",
                )
            ]
        )
    return ModelResponse(parts=[TextPart(content="RECOVERED:" + last.replace("\\n", " // "))])
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")
        pty_drv.send(b"long-wait\r")
        pos = pty_drv.read_until("steer >", start_pos=pos)
        pty_drv.drain_for(0.15)

        # /status works while busy
        pty_drv.send(b"/status\r")
        pos = pty_drv.read_until("Status:", start_pos=pos)

        # Other slash commands are refused with a helpful hint while busy
        pty_drv.send(b"/compact\r")
        pos = pty_drv.read_until("Only /queue and /status work", start_pos=pos)

        # Queue a steer and a /queue message
        pty_drv.send(b"waiting steer one\r")
        pos = pty_drv.read_until("Steer queued", start_pos=pos)
        pty_drv.send(b"/queue waiting queue two\r")
        pos = pty_drv.read_until("Queued (#1)", start_pos=pos)

        # /exit while busy warns about waiting messages and does not exit
        pty_drv.send(b"/exit\r")
        pos = pty_drv.read_until("2 waiting message(s)", start_pos=pos)

        # Ctrl-C stops the turn, returns both messages to the input box, and runs nothing
        cancel_start = pos
        pty_drv.send(b"\x03")
        pos = pty_drv.read_until("you >", start_pos=cancel_start)
        cancel_seg = pty_drv.clean_slice(cancel_start)
        assert "Interrupted." in cancel_seg
        assert "Returned 2 waiting message(s)" in cancel_seg
        assert "RECOVERED:" not in cancel_seg

        # Pressing Enter at the pre-filled idle prompt sends the recovered messages
        pty_drv.drain_for(0.15)
        submit_start = len(pty_drv.captured)
        pty_drv.send(b"\r")
        pty_drv.read_until(
            "RECOVERED:waiting steer one // waiting queue two",
            start_pos=submit_start,
        )
        pos = pty_drv.read_until("you >", start_pos=submit_start)

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_f94_ctrl_c_multi_approval_does_not_flash_next_panel(
    tmp_path: Path,
) -> None:
    """F94: Ctrl-C while multiple approvals are waiting must NOT flash the 2nd/3rd panel before Interrupted."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="supervised",
        model_code="""
def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    last = prompts[-1] if prompts else ""
    if last == "three-writes":
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "f1_first.txt", "content": "one\\n"},
                    tool_call_id="w1",
                ),
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "f2_second.txt", "content": "two\\n"},
                    tool_call_id="w2",
                ),
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "f3_third.txt", "content": "three\\n"},
                    tool_call_id="w3",
                ),
            ]
        )
    return ModelResponse(parts=[TextPart(content=f"AFTER:{last}")])
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")
        pty_drv.send(b"three-writes\r")
        prompt_start = pos
        pty_drv.read_until("f1_first.txt", start_pos=prompt_start)
        pos = pty_drv.read_until("Allow? [y/N/a", start_pos=prompt_start)
        after_first_prompt = pos

        # Single Ctrl-C while f2_second and f3_third are waiting on the prompt lock
        pty_drv.send(b"\x03")
        pos = pty_drv.read_until("you >", start_pos=after_first_prompt)
        cancel_segment = pty_drv.clean_slice(after_first_prompt)
        assert "Interrupted." in cancel_segment

        full_turn_segment = pty_drv.clean_slice(prompt_start)
        assert full_turn_segment.count("Approval Required") == 1, (
            f"F94 regression: more than one approval panel rendered!\n{full_turn_segment}"
        )
        assert "Approval Required" not in cancel_segment, (
            f"F94 regression: another approval panel flashed on Ctrl-C!\n{cancel_segment}"
        )
        cancel_non_tool_lines = "\n".join(
            line for line in cancel_segment.splitlines() if "⚡ write_file" not in line
        )
        assert "f2_second.txt" not in cancel_non_tool_lines, (
            f"F94 regression: second approval panel flashed on Ctrl-C!\n{cancel_segment}"
        )
        assert "f3_third.txt" not in cancel_non_tool_lines, (
            f"F94 regression: third approval panel flashed on Ctrl-C!\n{cancel_segment}"
        )
        assert not (ws / "f1_first.txt").exists()
        assert not (ws / "f2_second.txt").exists()
        assert not (ws / "f3_third.txt").exists()

        # Verify session recovers cleanly on next message
        recover_start = len(pty_drv.captured)
        pty_drv.send(b"still-alive\r")
        pty_drv.read_until("AFTER:still-alive", start_pos=recover_start)
        pos = pty_drv.read_until("you >", start_pos=recover_start)

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


def test_tui_idle_queue_command_shows_helpful_message(tmp_path: Path) -> None:
    """When Mel is idle, `/queue <text>` tells the user to send directly and `/queue` shows empty."""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="ok")])

    inputs = iter(["/queue", "/queue hello", "/exit"])

    class _FakePromptSession:
        async def prompt_async(self, _prompt_text: str) -> str:
            return next(inputs)

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    mgr = TuiSessionManager(tmp_path / "tui.db")
    try:
        policy = PermissionPolicy(mode="auto_edits", workspace_root=tmp_path)
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(fn),
        ):
            agent = CodingAgent(
                model_spec="anthropic:claude-sonnet-5-5",
                policy=policy,
                sandbox=LocalSandbox(workspace_root=tmp_path),
                workspace_root=tmp_path,
            )
        runner = HarnessRunner(agent, verify_enabled=False)
        with patch(
            "maverick_harness.tui.app.PromptSession",
            return_value=_FakePromptSession(),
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

    out = buf.getvalue()
    assert "No queued messages." in out
    assert "Mel is idle" in out


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_model_error_returns_steer_to_input_box_and_ctrl_d_keeps_prompt(
    tmp_path: Path,
) -> None:
    """Model error returns waiting steer to the input box (like Stop); Ctrl-D while busy keeps live prompt (F95)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="full_access",
        model_code="""
state = {"err_step": 0}

def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    last = prompts[-1] if prompts else ""
    if last == "fail-after-tool" and state["err_step"] == 0:
        state["err_step"] = 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 1.0, "reason": "pre-err"},
                    tool_call_id="s-err",
                )
            ]
        )
    if state["err_step"] == 1:
        state["err_step"] = 2
        raise RuntimeError("simulated model crash")
    return ModelResponse(parts=[TextPart(content=f"RECOVERED_ERR:{last}")])
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")
        err_turn_start = pos
        pty_drv.send(b"fail-after-tool\r")
        pty_drv.read_until("steer >", start_pos=err_turn_start)
        pos = pty_drv.read_until("pre-err", start_pos=err_turn_start)

        # F95: Ctrl-D while busy prints a hint and keeps the live steer prompt alive
        pty_drv.send(b"\x04")
        pos = pty_drv.read_until("Mel is still working.", start_pos=pos)

        # Still able to type a steer on the same live input line before the error hits.
        # F141: wait explicitly for the crash message and returned-message notice before
        # waiting for the idle prompt (read_until returns the position right after each
        # match so lines arriving in the same PTY chunk are never skipped).
        err_start = pos
        pty_drv.send(b"save-this-steer\r")
        crash_pos = pty_drv.read_until("simulated model crash", start_pos=err_start)
        returned_pos = pty_drv.read_until(
            "Returned 1 waiting message(s) to the input box.", start_pos=crash_pos
        )
        prompt_pos = pty_drv.read_until("you >", start_pos=returned_pos)
        pos = pty_drv.read_until("save-this-steer", start_pos=prompt_pos)
        err_seg = pty_drv.clean_slice(err_start)
        assert "simulated model crash" in err_seg
        assert "Returned 1 waiting message(s) to the input box." in err_seg

        # Pre-filled idle prompt has rendered the returned steer text; pressing Enter submits it
        submit_start = pos
        pty_drv.send(b"\r")
        recovered_pos = pty_drv.read_until(
            "RECOVERED_ERR:save-this-steer", start_pos=submit_start
        )
        pos = pty_drv.read_until("you >", start_pos=recovered_pos)

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_ctrl_c_while_reading_steer_never_duplicates_or_leaks(
    tmp_path: Path,
) -> None:
    """Real PTY: Ctrl-C while the model is reading a steer strips it from history so
    deleting it doesn't leak it and pressing Enter on the returned text sends it once."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="full_access",
        model_code="""
import asyncio as _aio

state = {"phase": ""}

async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    last = prompts[-1] if prompts else ""
    if last == "case-delete":
        state["phase"] = "delete_wait"
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 0.35, "reason": "prep-del"},
                    tool_call_id="sd1",
                )
            ]
        )
    if state["phase"] == "delete_wait" and last == "keep-or-drop":
        state["phase"] = ""
        print("MODEL_READING_STEER_DEL", flush=True)
        await _aio.sleep(10)
        return ModelResponse(parts=[TextPart(content="unreachable")])
    if last == "case-resend":
        state["phase"] = "resend_wait"
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 0.35, "reason": "prep-res"},
                    tool_call_id="sr1",
                )
            ]
        )
    if state["phase"] == "resend_wait" and last == "send-once-text":
        state["phase"] = ""
        print("MODEL_READING_STEER_RESEND", flush=True)
        await _aio.sleep(10)
        return ModelResponse(parts=[TextPart(content="unreachable")])
    return ModelResponse(parts=[TextPart(content="PROMPTS:" + "|".join(prompts))])
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")

        # Turn 1: earlier identical message "keep-or-drop" (must survive later steer strip)
        t1_start = pos
        pty_drv.send(b"keep-or-drop\r")
        pty_drv.read_until("PROMPTS:keep-or-drop", start_pos=t1_start)
        pos = pty_drv.read_until("you >", start_pos=t1_start)

        # Case A: steer "keep-or-drop", Ctrl-C while model is reading it, then delete and ask something else
        case_a_start = pos
        pty_drv.send(b"case-delete\r")
        # F182: wait until both the live steer prompt and the sleep tool call are on screen
        # rather than sleeping a fixed 0.08s (avoids racing before the first model call).
        pty_drv.read_until("steer >", start_pos=case_a_start)
        pos = pty_drv.read_until("prep-del", start_pos=case_a_start)
        pty_drv.send(b"keep-or-drop\r")
        pos = pty_drv.read_until("MODEL_READING_STEER_DEL", start_pos=pos)
        cancel_a = pos
        pty_drv.send(b"\x03")
        pos = pty_drv.read_until("you >", start_pos=cancel_a)
        assert "Returned 1 waiting message(s)" in pty_drv.clean_slice(cancel_a)

        # Delete the returned steer (Ctrl-U) and send a completely different question
        pty_drv.drain_for(0.1)
        ask_a = len(pty_drv.captured)
        pty_drv.send(b"\x15other-question\r")
        pty_drv.read_until(
            "PROMPTS:keep-or-drop|case-delete|other-question", start_pos=ask_a
        )
        pos = pty_drv.read_until("you >", start_pos=ask_a)

        # Case B: steer "send-once-text", Ctrl-C while model is reading it, then press Enter on returned text
        case_b_start = pos
        pty_drv.send(b"case-resend\r")
        pty_drv.read_until("steer >", start_pos=case_b_start)
        pos = pty_drv.read_until("prep-res", start_pos=case_b_start)
        pty_drv.send(b"send-once-text\r")
        pos = pty_drv.read_until("MODEL_READING_STEER_RESEND", start_pos=pos)
        cancel_b = pos
        pty_drv.send(b"\x03")
        pos = pty_drv.read_until("you >", start_pos=cancel_b)
        assert "Returned 1 waiting message(s)" in pty_drv.clean_slice(cancel_b)

        # Press Enter on the pre-filled returned steer: Mel must see "send-once-text" ONCE, not twice!
        pty_drv.drain_for(0.1)
        ask_b = len(pty_drv.captured)
        pty_drv.send(b"\r")
        pty_drv.read_until(
            "PROMPTS:keep-or-drop|case-delete|other-question|case-resend|send-once-text",
            start_pos=ask_b,
        )
        pos = pty_drv.read_until("you >", start_pos=ask_b)

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


@pytest.mark.skipif(sys.platform == "win32", reason="PTY test requires POSIX")
def test_real_pty_f124_repeated_ctrl_c_in_cooked_gap_between_prompts_never_exits(
    tmp_path: Path,
) -> None:
    """F124: pressing Ctrl-C in the cooked-mode gap after submitting a steer (before the next
    live steer prompt enters raw mode) must cancel only the running turn every time, never
    crashing or exiting Mel on the 2nd or 3rd occurrence in the same session."""
    ws = tmp_path / "ws"
    ws.mkdir()
    driver = _write_pty_driver(
        tmp_path,
        mode="full_access",
        model_code="""
import asyncio as _aio

async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    prompts = _user_prompts(messages)
    last = prompts[-1] if prompts else ""
    if last.startswith("gap-turn-"):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="sleep",
                    args={"seconds": 15, "reason": "gap-wait"},
                    tool_call_id=f"s-{last}",
                )
            ]
        )
    return ModelResponse(parts=[TextPart(content="ALIVE:" + last)])
""",
        extra_setup="""
from maverick_harness.tui.app import _LiveTerminalController as _LiveCtrl

_orig_live_init = _LiveCtrl.__init__

def _wrapped_live_init(self, *args, **kwargs):
    _orig_live_init(self, *args, **kwargs)
    _orig_prompt_async = self._live_session.prompt_async
    _calls = {"n": 0}

    async def _delayed_prompt_async(*p_args, **p_kwargs):
        _calls["n"] += 1
        if _calls["n"] >= 2:
            # Stretch the cooked-mode gap right after submitting a steer, before raw mode re-enters
            print("IN_COOKED_GAP", flush=True)
            await _aio.sleep(1.0)
        return await _orig_prompt_async(*p_args, **p_kwargs)

    self._live_session.prompt_async = _delayed_prompt_async

_LiveCtrl.__init__ = _wrapped_live_init
""",
    )
    pty_drv = _PtyDriver(driver, ws)
    try:
        pos = pty_drv.read_until("you >")

        # Trigger Ctrl-C in the cooked-mode gap THREE times in the same session.
        # Before F124, the 1st worked via asyncio.run's one-shot handler and the 2nd exited with a traceback.
        for idx in (1, 2, 3):
            pty_drv.send(f"gap-turn-{idx}\r".encode())
            pos = pty_drv.read_until("steer >", start_pos=pos)
            pty_drv.drain_for(0.08)
            pty_drv.send(f"gap-steer-{idx}\r".encode())
            pos = pty_drv.read_until("IN_COOKED_GAP", start_pos=pos)
            cancel_start = pos
            pty_drv.send(b"\x03")
            pos = pty_drv.read_until("you >", start_pos=cancel_start)
            seg = pty_drv.clean_slice(cancel_start)
            assert "Interrupted." in seg
            assert "Returned 1 waiting message(s)" in seg
            assert "Traceback" not in seg
            # Clear the pre-filled returned steer before starting the next turn
            pty_drv.drain_for(0.08)
            pty_drv.send(b"\x15")

        # Confirm the session is still alive and answers normally after 3 cooked-gap Ctrl-Cs
        final_start = len(pty_drv.captured)
        pty_drv.send(b"still-healthy\r")
        pty_drv.read_until("ALIVE:still-healthy", start_pos=final_start)
        pos = pty_drv.read_until("you >", start_pos=final_start)

        pty_drv.send(b"/exit\r")
        pty_drv.proc.wait(timeout=10)
        assert pty_drv.proc.returncode == 0
    finally:
        pty_drv.close()


def test_f216_raw_preserving_input_skips_cooked_mode_during_stdout_flush() -> None:
    """F216: live steer input keeps raw mode across run_in_terminal() stdout flushes so Ctrl-D is not eaten by ICANON."""
    from contextlib import contextmanager

    from prompt_toolkit.input.defaults import DummyInput

    from maverick_harness.tui.app import _RawPreservingInput

    events: list[str] = []

    class _TrackingInput(DummyInput):
        @contextmanager
        def raw_mode(self):
            events.append("raw_enter")
            try:
                yield
            finally:
                events.append("raw_exit")

        @contextmanager
        def cooked_mode(self):
            events.append("cooked_enter")
            try:
                yield
            finally:
                events.append("cooked_exit")

    wrapped = _RawPreservingInput(_TrackingInput())
    with wrapped.raw_mode(), wrapped.cooked_mode():
        events.append("stdout_write")
    assert events == ["raw_enter", "stdout_write", "raw_exit"]
