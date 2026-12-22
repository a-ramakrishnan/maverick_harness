"""Tests for M5: Verify before finishing (config, approval, runner loop, UI/API/CLI, evals & mining)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main as cli_main
from maverick_harness.evals.mine import mine_trace_events, serialize_eval_case
from maverick_harness.evals.replay import analyze_trace
from maverick_harness.evals.runner import (
    EvalCase,
    EvalRunner,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.events import (
    AssistantReply,
    RunError,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.harness.verify import (
    DEFAULT_VERIFY_MAX_FIX_ATTEMPTS,
    DEFAULT_VERIFY_TIMEOUT_SECONDS,
    VerifyConfigError,
    VerifyFingerprintMismatchError,
    format_verify_output,
    format_verify_toml,
    load_verify_toml,
    record_verify_approval,
    resolve_verify_config,
    revoke_verify_approval,
    suggest_verify_command,
    trim_start_and_end,
    verify_approval_state,
    verify_config_path,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.base import CommandResult, SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "verify_evals.json"


# ---------------------------------------------------------------------------
# 1. Config, validation, suggestion & fingerprint approval
# ---------------------------------------------------------------------------


def test_verify_toml_load_and_validation(tmp_path: Path) -> None:
    cfg_path = verify_config_path(tmp_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text('command = "pytest -q"\n', encoding="utf-8")

    cfg = load_verify_toml(cfg_path)
    assert cfg.command == "pytest -q"
    assert cfg.timeout_seconds == DEFAULT_VERIFY_TIMEOUT_SECONDS
    assert cfg.max_fix_attempts == DEFAULT_VERIFY_MAX_FIX_ATTEMPTS
    assert cfg.source == "file"
    assert len(cfg.fingerprint) == 64

    # Empty command fails
    cfg_path.write_text('command = "   "\n', encoding="utf-8")
    with pytest.raises(VerifyConfigError, match="non-empty"):
        load_verify_toml(cfg_path)

    # Timeout out of bounds fails
    cfg_path.write_text('command = "pytest"\ntimeout_seconds = 0\n', encoding="utf-8")
    with pytest.raises(VerifyConfigError, match="timeout_seconds"):
        load_verify_toml(cfg_path)

    cfg_path.write_text(
        'command = "pytest"\ntimeout_seconds = 1801\n', encoding="utf-8"
    )
    with pytest.raises(VerifyConfigError, match="1800"):
        load_verify_toml(cfg_path)

    # Bad max_fix_attempts fails
    cfg_path.write_text('command = "pytest"\nmax_fix_attempts = -1\n', encoding="utf-8")
    with pytest.raises(VerifyConfigError, match="max_fix_attempts"):
        load_verify_toml(cfg_path)

    # Invalid TOML fails clearly
    cfg_path.write_text("command = [unclosed\n", encoding="utf-8")
    with pytest.raises(VerifyConfigError, match="Invalid TOML"):
        load_verify_toml(cfg_path)


def test_suggest_verify_command_and_no_runtime_guessing(tmp_path: Path) -> None:
    # Empty dir: no suggestion, and resolve_verify_config never guesses
    assert suggest_verify_command(tmp_path) is None
    res = resolve_verify_config(tmp_path)
    assert res.config is None
    assert res.error is None

    # pyproject.toml + uv.lock suggests uv run pytest -q, but resolve_verify_config STILL returns None
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'x'\n", encoding="utf-8"
    )
    assert suggest_verify_command(tmp_path) == "pytest -q"
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    assert suggest_verify_command(tmp_path) == "uv run pytest -q"
    assert resolve_verify_config(tmp_path).config is None


def test_verify_approval_store_lifecycle_and_fingerprint_change(tmp_path: Path) -> None:
    approvals = tmp_path / "verify_approvals.json"
    ws = tmp_path / "repo"
    ws.mkdir()
    cfg_path = verify_config_path(ws)
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(format_verify_toml("echo ok"), encoding="utf-8")

    # Initially unknown -> not approved
    res0 = resolve_verify_config(ws, store_path=approvals)
    assert res0.config is not None
    assert res0.is_approved is False
    assert res0.approval_state == "unknown"

    # Approve with matching fingerprint
    rec = record_verify_approval(
        cfg_path,
        "approved",
        expected_fingerprint=res0.config.fingerprint,
        store_path=approvals,
    )
    assert rec["fingerprint"] == res0.config.fingerprint
    if os.name == "posix":
        mode = stat.S_IMODE(approvals.stat().st_mode)
        assert mode == 0o600

    res1 = resolve_verify_config(ws, store_path=approvals)
    assert res1.is_approved is True
    assert res1.approval_state == "approved"

    # Editing verify.toml invalidates the approval -> state == "changed"
    cfg_path.write_text(format_verify_toml("echo modified"), encoding="utf-8")
    res2 = resolve_verify_config(ws, store_path=approvals)
    assert res2.is_approved is False
    assert res2.approval_state == "changed"
    assert verify_approval_state(cfg_path, store_path=approvals) == "changed"

    # TOCTOU guard: recording with stale fingerprint raises VerifyFingerprintMismatchError
    with pytest.raises(VerifyFingerprintMismatchError):
        record_verify_approval(
            cfg_path,
            "approved",
            expected_fingerprint=res0.config.fingerprint,
            store_path=approvals,
        )

    # Revoke removes entry
    assert revoke_verify_approval(cfg_path, store_path=approvals) is True
    assert revoke_verify_approval(cfg_path, store_path=approvals) is False
    assert verify_approval_state(cfg_path, store_path=approvals) == "unknown"

    # Explicit --verify flag is always trusted without approval
    flag_res = resolve_verify_config(
        ws, explicit_command="echo from-flag", store_path=approvals
    )
    assert flag_res.config is not None
    assert flag_res.is_approved is True
    assert flag_res.config.source == "flag"


def test_output_trim_start_and_end_and_secret_redaction() -> None:
    head = "HEAD-MARKER\n" + ("a" * 3000) + "\n"
    middle = "MIDDLE-DROPPED\n" + ("m" * 5000) + "\n"
    tail = ("z" * 3000) + "\nTAIL-MARKER"
    trimmed = trim_start_and_end(head + middle + tail, max_chars=2000)
    assert "HEAD-MARKER" in trimmed
    assert "TAIL-MARKER" in trimmed
    assert "MIDDLE-DROPPED" not in trimmed
    assert "omitted" in trimmed

    # Secret redaction uses allowlisted fake token from .gitleaks.toml
    raw = "key=sk-proj-1234567890abcdef1234567890\nPGPASSWORD=hunter2 psql"
    redacted = format_verify_output(raw, "", max_chars=2000)
    assert "sk-proj-1234567890abcdef1234567890" not in redacted
    assert "hunter2" not in redacted
    assert "[REDACTED]" in redacted


# ---------------------------------------------------------------------------
# 2. Turn-end runner loop: gating, fail->fix->pass, exhaust, timeout, cancel, sandbox
# ---------------------------------------------------------------------------


def _make_scripted_agent(
    ws: Path,
    handler: Any,
    *,
    agent_name: str = "build",
    mode: str = "auto_edits",
    max_steps: int = 12,
    sandbox: SandboxBackend | None = None,
) -> CodingAgent:
    agent = build_agent_from_spec(
        agent_name,
        model_spec="openai:gpt-4o",
        max_steps_override=max_steps,
        policy=PermissionPolicy(mode=mode, workspace_root=ws),  # type: ignore[arg-type]
        sandbox=sandbox or LocalSandbox(workspace_root=ws),
        workspace_root=ws,
        autonomous=True,
    )
    agent._agent.model = FunctionModel(handler)
    return agent


def test_verify_skips_when_no_files_changed_or_readonly_or_subagent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    marker = tmp_path / "verify_ran.txt"
    cmd = f"echo ran > {marker}"

    # 1) No files changed in build turn -> skipped_no_changes, verify command NOT executed
    def _no_edit_handler(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="No changes needed.")])

    agent1 = _make_scripted_agent(tmp_path, _no_edit_handler)
    runner1 = HarnessRunner(agent1, verify_command=cmd)
    events1 = asyncio.run(_collect(runner1.run_turn("Explain the code")))
    agent1.close()

    assert not marker.exists()
    assert not any(isinstance(e, VerifyStarted) for e in events1)
    replies1 = [e for e in events1 if isinstance(e, AssistantReply)]
    assert len(replies1) == 1
    assert replies1[0].verify_status == "skipped_no_changes"

    # 2) Read-only agent (explore) never runs verify
    agent2 = _make_scripted_agent(tmp_path, _no_edit_handler, agent_name="explore")
    runner2 = HarnessRunner(agent2, verify_command=cmd)
    events2 = asyncio.run(_collect(runner2.run_turn("Inspect")))
    agent2.close()
    assert not marker.exists()
    assert next(e for e in events2 if isinstance(e, AssistantReply)).verify_status == ""

    # 3) Subagent never runs verify even after editing a file
    called = {"n": 0}

    def _edit_once(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and called["n"] == 0:
            called["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "sub.txt", "content": "hi"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Subagent done.")])

    agent3 = _make_scripted_agent(tmp_path, _edit_once)
    runner3 = HarnessRunner(agent3, verify_command=cmd, is_subagent=True)
    events3 = asyncio.run(_collect(runner3.run_turn("Write sub.txt")))
    agent3.close()
    assert (tmp_path / "sub.txt").exists()
    assert not marker.exists()
    assert not any(isinstance(e, VerifyStarted) for e in events3)


def test_verify_unapproved_project_config_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    approvals = tmp_path / "approvals.json"
    ws = tmp_path / "proj"
    ws.mkdir()
    marker = ws / "should_not_exist.txt"
    cfg_path = verify_config_path(ws)
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(format_verify_toml(f"echo bad > {marker}"), encoding="utf-8")

    step = {"n": 0}

    def _handler(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "a.txt", "content": "1"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    agent = _make_scripted_agent(ws, _handler)
    runner = HarnessRunner(agent, verify_approvals_path=approvals)
    events = asyncio.run(_collect(runner.run_turn("Create a.txt")))
    agent.close()

    assert not marker.exists()
    assert not any(isinstance(e, VerifyStarted) for e in events)
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    assert len(finished) == 1
    assert finished[0].status == "not_approved"
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert replies[0].verify_status == "not_approved"


def test_verify_fail_then_fix_then_pass_in_same_turn_and_history_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    (tmp_path / "test_demo.py").write_text(
        "import unittest\n"
        "from demo import add\n"
        "class T(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )

    seen_verify_system_note = {"yes": False}
    phase = {"stage": 0}

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Check whether Mel injected the harness-level verify failure note
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    content = getattr(part, "content", "")
                    if isinstance(content, str) and "[Mel verify failed" in content:
                        seen_verify_system_note["yes"] = True
        if phase["stage"] == 0 and info.function_tools:
            phase["stage"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "demo.py",
                            "content": "def add(a, b):\n    return a - b\n",
                        },
                        tool_call_id="c_buggy",
                    )
                ]
            )
        if phase["stage"] == 1:
            phase["stage"] = 2
            return ModelResponse(parts=[TextPart(content="Wrote initial add().")])
        if phase["stage"] == 2 and info.function_tools:
            phase["stage"] = 3
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "demo.py",
                            "content": "def add(a, b):\n    return a + b\n",
                        },
                        tool_call_id="c_fixed",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Fixed add() to sum a and b.")])

    trace_path = tmp_path / "verify_trace.jsonl"
    tracer = TraceLogger(trace_path)
    agent = _make_scripted_agent(tmp_path, _handler)
    runner = HarnessRunner(
        agent,
        verify_command="python3 -B -m unittest discover -s . -p test_demo.py",
    )
    events = asyncio.run(_collect(runner.run_turn("Implement add(a, b)")))
    for ev in events:
        tracer.log_event(ev)

    assert seen_verify_system_note["yes"] is True
    started = [e for e in events if isinstance(e, VerifyStarted)]
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert [s.attempt for s in started] == [1, 2]
    assert [f.status for f in finished] == ["failed", "passed"]
    assert len(replies) == 1
    assert replies[0].verify_status == "passed"
    assert "Fixed add()" in replies[0].text
    assert not errors
    assert (
        (tmp_path / "demo.py")
        .read_text(encoding="utf-8")
        .strip()
        .endswith("return a + b")
    )

    # Conversation history preserved (including Mel's SystemPromptPart note) & valid for Anthropic mapping
    assert len(agent.message_history) >= 4
    assert any(
        isinstance(p, SystemPromptPart) and "[Mel verify failed" in p.content
        for m in agent.message_history
        if isinstance(m, ModelRequest)
        for p in m.parts
    )
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    # Ensure Anthropic message mapping succeeds cleanly with the verify fix history
    m = AnthropicModel(
        "claude-haiku-4-5", provider=AnthropicProvider(api_key="test-key")
    )
    sys_prompt, anth_msgs = asyncio.run(
        m._map_message(agent.message_history, ModelRequestParameters(), {})  # type: ignore[arg-type]
    )
    assert isinstance(sys_prompt, (str, list))
    assert len(anth_msgs) >= 2
    agent.close()

    # Trace analysis sees 2 runs, 1 fix, passed
    trace_records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    analysis = analyze_trace(trace_records)
    assert analysis.verify_runs == 2
    assert analysis.verify_fixes == 1
    assert analysis.verify_status == "passed"
    assert "test_demo.py" in analysis.verify_command


def test_verify_exhausts_max_fix_attempts_returns_verify_failed_without_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    step = {"n": 0}

    def _always_buggy(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] in {0, 2, 4}:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "bad.txt", "content": f"v{step['n']}"},
                        tool_call_id=f"c{step['n']}",
                    )
                ]
            )
        step["n"] += 1
        return ModelResponse(parts=[TextPart(content=f"Attempt reply {step['n']}")])

    agent = _make_scripted_agent(tmp_path, _always_buggy)
    runner = HarnessRunner(
        agent,
        verify_command="python3 -c 'import sys; print(\"boom\"); sys.exit(1)'",
        verify_max_fix_attempts=2,
    )
    events = asyncio.run(_collect(runner.run_turn("Edit bad.txt")))
    agent.close()

    started = [e for e in events if isinstance(e, VerifyStarted)]
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    # 1 initial check + 2 fix attempts = 3 total verify runs
    assert [s.attempt for s in started] == [1, 2, 3]
    assert [f.status for f in finished] == ["failed", "failed", "failed"]
    assert not errors
    assert len(replies) == 1
    assert replies[0].verify_status == "verify_failed"


def test_verify_timeout_stops_immediately_without_fix_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    step = {"n": 0}

    def _edit_once(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "t.txt", "content": "hello"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Edited t.txt.")])

    agent = _make_scripted_agent(tmp_path, _edit_once)
    runner = HarnessRunner(
        agent,
        verify_command="python3 -c 'import time; time.sleep(10)'",
        verify_timeout_seconds=1,
    )
    events = asyncio.run(_collect(runner.run_turn("Edit t.txt")))
    agent.close()

    finished = [e for e in events if isinstance(e, VerifyFinished)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert len(finished) == 1
    assert finished[0].status == "timeout"
    assert not errors
    assert len(replies) == 1
    assert replies[0].verify_status == "timeout"


def test_verify_cancel_kills_running_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    step = {"n": 0}

    def _edit_once(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "c.txt", "content": "hello"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    marker = tmp_path / "verify_started.txt"
    agent = _make_scripted_agent(tmp_path, _edit_once)
    runner = HarnessRunner(
        agent,
        verify_command=(
            'python3 -c "from pathlib import Path; import time; '
            f"Path('{marker.name}').write_text('running'); time.sleep(30)\""
        ),
        verify_timeout_seconds=30,
    )

    async def _run_and_cancel() -> bool:
        saw_started = False
        canceller: asyncio.Task[None] | None = None

        async def _cancel_once_spawned() -> None:
            deadline = asyncio.get_running_loop().time() + 5.0
            while not marker.exists() and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.02)
            task.cancel()

        async def _consume() -> None:
            nonlocal saw_started, canceller
            async for ev in runner.run_turn("Edit c.txt"):
                if isinstance(ev, VerifyStarted):
                    saw_started = True
                    # Schedule cancellation in a separate task so run_turn actually
                    # resumes and spawns the verify subprocess before cancel fires.
                    canceller = asyncio.create_task(_cancel_once_spawned())

        task = asyncio.create_task(_consume())
        with pytest.raises(asyncio.CancelledError):
            await task
        if canceller is not None:
            await canceller
        return saw_started

    import time as _time

    t0 = _time.monotonic()
    saw = asyncio.run(_run_and_cancel())
    elapsed = _time.monotonic() - t0
    agent.close()
    assert saw is True
    assert marker.exists()
    assert elapsed < 10.0, (
        f"Cancel did not kill running verify command ({elapsed:.1f}s)"
    )


def test_verify_executes_inside_agents_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    recorded_calls: list[tuple[str, str, int]] = []

    class _MockDockerSandbox(SandboxBackend):
        name = "docker:mock"

        def run(
            self,
            command: str,
            workdir: str = ".",
            timeout_seconds: int = 120,
        ) -> CommandResult:
            recorded_calls.append((command, workdir, timeout_seconds))
            return CommandResult(exit_code=0, stdout="mock-docker-ok\n", stderr="")

        def cancel_running(self) -> bool:
            return False

        def close(self) -> None:
            pass

    step = {"n": 0}

    def _edit_once(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "d.txt", "content": "hi"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    agent = _make_scripted_agent(tmp_path, _edit_once, sandbox=_MockDockerSandbox())
    runner = HarnessRunner(
        agent,
        verify_command="pytest -q",
        verify_timeout_seconds=45,
    )
    events = asyncio.run(_collect(runner.run_turn("Write d.txt")))
    agent.close()

    assert recorded_calls == [("pytest -q", str(tmp_path.resolve()), 45)]
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    assert len(finished) == 1
    assert finished[0].status == "passed"
    assert "mock-docker-ok" in finished[0].output_preview


def test_verify_persistent_shell_runs_in_workspace_root_after_cd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F42: persistent shell (--container-mode) cd'ing to a subdir must not shift verify's cwd."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    subdir = tmp_path / "tests"
    subdir.mkdir()
    sandbox = LocalSandbox(
        workspace_root=tmp_path,
        allow_outside_workspace=True,
        persistent=True,
    )
    try:
        # Agent moves persistent shell into tests/
        cd_res = sandbox.run("cd tests && pwd")
        assert cd_res.exit_code == 0
        assert Path(cd_res.stdout.strip()).resolve() == subdir.resolve()

        # Verify must run in workspace_root, not tests/
        from maverick_harness.harness.verify import (
            build_flag_verify_config,
            run_verify_command,
        )

        vres = run_verify_command(
            build_flag_verify_config("pwd"),
            sandbox,
            workspace_root=tmp_path,
        )
        assert vres.status == "passed"
        assert Path(vres.output.strip()).resolve() == tmp_path.resolve()
    finally:
        sandbox.close()


# ---------------------------------------------------------------------------
# 3. CLI commands (mel verify, init, approve, revoke, show, doctor, --verify)
# ---------------------------------------------------------------------------


def test_cli_verify_commands_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\n", encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    approvals = tmp_path / "verify_approvals.json"
    runner = CliRunner()

    # mel verify init --yes suggests uv run pytest -q and writes .maverick/verify.toml
    r_init = runner.invoke(
        cli_main, ["verify", "init", "--workspace", str(tmp_path), "--yes"]
    )
    assert r_init.exit_code == 0, r_init.output
    cfg_path = verify_config_path(tmp_path)
    assert cfg_path.is_file()
    assert "uv run pytest -q" in cfg_path.read_text(encoding="utf-8")

    # Replace with fast command for actual run test
    cfg_path.write_text(format_verify_toml("echo verify-cli-pass"), encoding="utf-8")

    # mel verify show -> unknown
    r_show = runner.invoke(
        cli_main,
        [
            "verify",
            "show",
            "--workspace",
            str(tmp_path),
            "--approvals-file",
            str(approvals),
        ],
    )
    assert r_show.exit_code == 0
    assert "unknown" in r_show.output

    # mel verify fails while unapproved
    r_unapproved = runner.invoke(
        cli_main,
        [
            "verify",
            "--workspace",
            str(tmp_path),
            "--approvals-file",
            str(approvals),
        ],
    )
    assert r_unapproved.exit_code == 1
    assert "not approved" in r_unapproved.output

    # mel verify approve --yes
    r_approve = runner.invoke(
        cli_main,
        [
            "verify",
            "approve",
            "--workspace",
            str(tmp_path),
            "--yes",
            "--approvals-file",
            str(approvals),
        ],
    )
    assert r_approve.exit_code == 0, r_approve.output

    # mel verify now passes
    r_run = runner.invoke(
        cli_main,
        [
            "verify",
            "--workspace",
            str(tmp_path),
            "--approvals-file",
            str(approvals),
        ],
    )
    assert r_run.exit_code == 0, r_run.output
    assert "verify-cli-pass" in r_run.output

    # mel verify --command with failing exit code exits 1
    r_fail = runner.invoke(
        cli_main,
        [
            "verify",
            "--workspace",
            str(tmp_path),
            "--command",
            "python3 -c 'import sys; sys.exit(2)'",
        ],
    )
    assert r_fail.exit_code == 1

    # mel verify revoke
    r_revoke = runner.invoke(
        cli_main,
        [
            "verify",
            "revoke",
            "--workspace",
            str(tmp_path),
            "--approvals-file",
            str(approvals),
        ],
    )
    assert r_revoke.exit_code == 0
    assert "Revoked" in r_revoke.output

    # Empty --verify flag rejected cleanly
    r_bad_flag = runner.invoke(cli_main, ["--verify", "   "])
    assert r_bad_flag.exit_code == 2

    # mel doctor includes Verify row
    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp"])
    assert "Verify" in r_doc.output


# ---------------------------------------------------------------------------
# 4. Web API endpoints (/api/sessions/{id}/verify, /verify slash commands, eval guard)
# ---------------------------------------------------------------------------


def test_web_api_verify_endpoint_slash_commands_and_eval_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "sessions.db"

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        agent._agent.model = FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="model reply")])
        )
        return agent

    app = create_app(
        traces_dir=traces_dir,
        sessions_db_path=db_path,
        default_workspace_root=tmp_path,
        agent_builder=_builder,
        api_token="test-token",
        mcp_enabled=False,
        allow_api_auto_approve=False,
        verify_command="echo web-verify-ok",
    )
    headers = {"Authorization": "Bearer test-token", "Host": "127.0.0.1"}

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1", headers=headers
        ) as client:
            r_create = await client.post(
                "/api/sessions",
                json={"agent_name": "build", "sandbox": "local", "auto_approve": False},
            )
            assert r_create.status_code == 200
            info = r_create.json()
            sid = info["session_id"]
            assert info["verify_enabled"] is True

            # POST /api/sessions/{id}/verify runs verify and records events + trace
            r_ver = await client.post(f"/api/sessions/{sid}/verify")
            assert r_ver.status_code == 200, r_ver.text
            payload = r_ver.json()
            types = [e["event_type"] for e in payload["events"]]
            assert types == ["VerifyStarted", "VerifyFinished"]
            assert payload["events"][1]["status"] == "passed"
            assert "web-verify-ok" in payload["events"][1]["output_preview"]

            # PATCH verify_enabled=false
            r_patch = await client.patch(
                f"/api/sessions/{sid}", json={"verify_enabled": False}
            )
            assert r_patch.status_code == 200
            assert r_patch.json()["verify_enabled"] is False

            # /verify on via turns SSE endpoint re-enables without calling model
            r_turn = await client.post(
                f"/api/sessions/{sid}/turns", json={"prompt": "/verify on"}
            )
            assert r_turn.status_code == 200
            assert "Verify enabled" in r_turn.text

            r_get = await client.get(f"/api/sessions/{sid}")
            assert r_get.json()["verify_enabled"] is True

            # /api/evals/run rejects verify without --allow-api-auto-approve
            suite_file = tmp_path / "mini_evals.json"
            suite_file.write_text(
                json.dumps([{"id": "c1", "prompt": "hi"}]), encoding="utf-8"
            )
            r_eval = await client.post(
                "/api/evals/run",
                json={"eval_file": "mini_evals.json", "verify": "echo hi"},
            )
            assert r_eval.status_code == 403

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# 5. Evals fixture (tests/fixtures/verify_evals.json) & mining preservation
# ---------------------------------------------------------------------------


def test_verify_eval_fixture_passes_reference_and_records_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    cases = load_eval_suite(VERIFY_FIXTURE)
    assert len(cases) == 1
    by_id = {c.id: c for c in cases}

    def _factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Any = None,
        mcp_session: Any = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        case = by_id[task.id]
        assert case.reference is not None
        agent = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o",
            max_steps_override=task.max_steps,
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
            mcp_session=mcp_session,
        )
        agent._agent.model = make_reference_model(case.reference)
        return agent

    traces_dir = tmp_path / "eval_traces"
    runner = EvalRunner(
        suite_name="verify_evals",
        default_model="openai:gpt-4o",
        workspace=REPO_ROOT,
        traces_dir=traces_dir,
        agent_factory=_factory,
        mcp_enabled=False,
        isolation="copy",
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 1
    assert report.regression_broken is False
    assert report.total_verify_runs == 2
    assert report.total_verify_fixes == 1

    res = report.results[0]
    assert res.passed is True
    assert res.verify_runs == 2
    assert res.verify_fixes == 1
    assert res.verify_status == "passed"
    assert res.trace_path is not None

    # Mining from the produced trace preserves the verify command
    trace_events = [
        json.loads(line)
        for line in Path(res.trace_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    draft = mine_trace_events(trace_events, trace_label="verify_trace.jsonl")
    assert (
        draft.case.verify
        == "python3 -B -m unittest discover -s . -p test_verify_demo.py"
    )
    serialized = serialize_eval_case(draft.case)
    assert serialized["verify"] == draft.case.verify
    # Round-trip validation
    EvalCase.model_validate(serialized)


def test_verify_fix_attempts_share_max_steps_and_acp_slash_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # 1) Shared max_steps: max_steps=2 allows write_file (step 1) + reply (step 2);
    # verify fails -> fix attempt hits max_steps cleanly without unlimited loop.
    step = {"n": 0}

    def _edit_and_reply(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "s.txt", "content": "1"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    agent = _make_scripted_agent(tmp_path, _edit_and_reply, max_steps=2)
    runner = HarnessRunner(
        agent,
        verify_command="python3 -c 'import sys; sys.exit(1)'",
        verify_max_fix_attempts=2,
    )
    events = asyncio.run(_collect(runner.run_turn("Edit s.txt")))
    agent.close()
    assert any(isinstance(e, VerifyFinished) and e.status == "failed" for e in events)
    assert any(
        isinstance(e, RunError) and "step limit" in e.message.lower() for e in events
    )

    # 2) Zed ACP /verify slash commands & /status Verify line
    from maverick_harness.acp.server import MelAcpAgent

    sent_chunks: list[str] = []

    class _FakeConn:
        async def session_update(self, session_id: str, update: Any) -> None:
            del session_id
            content = getattr(update, "content", None)
            text = getattr(content, "text", None)
            if isinstance(text, str):
                sent_chunks.append(text)

    acp_agent = MelAcpAgent(
        default_model="openai:gpt-4o",
        acp_db_path=tmp_path / "acp.db",
        mcp_enabled=False,
        trace_sessions=False,
        verify_command="echo acp-verify-ok",
    )
    acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]

    async def _run_acp() -> None:
        resp = await acp_agent.new_session(cwd=str(tmp_path))
        sid = resp.session_id
        sess = acp_agent._sessions[sid]
        assert sess.runner.verify_enabled is True

        await acp_agent._maybe_handle_slash_command(sess, "/verify off")
        assert sess.runner.verify_enabled is False

        await acp_agent._maybe_handle_slash_command(sess, "/verify on")
        assert sess.runner.verify_enabled is True

        await acp_agent._maybe_handle_slash_command(sess, "/verify now")
        await acp_agent._maybe_handle_slash_command(sess, "/status")
        await acp_agent.close_all()

    asyncio.run(_run_acp())
    combined = "\n".join(sent_chunks)
    assert "disabled for this session" in combined
    assert "enabled for this session" in combined
    assert "acp-verify-ok" in combined
    assert "Verify:" in combined


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _collect(gen: Any) -> list[Any]:
    out: list[Any] = []
    async for ev in gen:
        out.append(ev)
    return out
