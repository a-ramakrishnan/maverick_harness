"""Tests for F60: build-fallback verification when no verify.toml is present."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.events import (
    AssistantReply,
    RunError,
    VerifyFinished,
    VerifyStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.verify import (
    detect_fallback_verify,
    resolve_verify_auto_enabled,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.base import CommandResult, SandboxBackend
from maverick_harness.sandbox.local import LocalSandbox


async def _collect(agen: Any) -> list[Any]:
    return [ev async for ev in agen]


def _make_scripted_agent(
    ws: Path,
    handler: Any,
    *,
    sandbox: SandboxBackend | None = None,
    mode: str = "auto_edits",
    approver: Any = None,
    policy: PermissionPolicy | None = None,
) -> Any:
    agent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        max_steps_override=12,
        policy=policy or PermissionPolicy(mode=mode, workspace_root=ws),  # type: ignore[arg-type]
        approver=approver,
        sandbox=sandbox or LocalSandbox(workspace_root=ws),
        workspace_root=ws,
        autonomous=True,
    )
    agent._agent.model = FunctionModel(handler)
    return agent


# ---------------------------------------------------------------------------
# 1. Detection for every build file type (+ no build file => None)
# ---------------------------------------------------------------------------


def test_detect_fallback_verify_all_build_types_and_none(tmp_path: Path) -> None:
    # Empty directory -> None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_fallback_verify(empty) is None
    assert detect_fallback_verify(empty, changed_files=["notes.txt"]) is None

    # 1. CMakeLists.txt -> configure + build in a temporary build directory
    cmake_dir = tmp_path / "cmake_proj"
    cmake_dir.mkdir()
    (cmake_dir / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.10)\n")
    fb_cmake = detect_fallback_verify(cmake_dir)
    assert fb_cmake is not None
    assert fb_cmake.kind == "cmake"
    assert fb_cmake.required_tool == "cmake"
    assert "mktemp -d" in fb_cmake.command
    assert "cmake -S . -B" in fb_cmake.command
    assert "cmake --build" in fb_cmake.command
    assert fb_cmake.config.source == "auto"
    assert fb_cmake.config.trusted is False

    # 2. Gradle (without gradlew -> gradle compileJava; with gradlew -> gradlew compileJava)
    gradle_dir = tmp_path / "gradle_proj"
    gradle_dir.mkdir()
    (gradle_dir / "build.gradle").write_text("plugins { id 'java' }\n")
    fb_gradle = detect_fallback_verify(gradle_dir)
    assert fb_gradle is not None
    assert fb_gradle.kind == "gradle"
    assert fb_gradle.command == "gradle compileJava"
    assert fb_gradle.required_tool == "gradle"
    assert fb_gradle.config.trusted is False

    gradlew = gradle_dir / "gradlew"
    gradlew.write_text("#!/bin/sh\nexit 0\n")
    gradlew.chmod(0o755)
    fb_gradlew = detect_fallback_verify(gradle_dir)
    assert fb_gradlew is not None
    assert fb_gradlew.kind == "gradle"
    assert fb_gradlew.command == "./gradlew compileJava"
    assert fb_gradlew.required_tool == "java"

    # 3. Cargo.toml -> cargo build
    cargo_dir = tmp_path / "cargo_proj"
    cargo_dir.mkdir()
    (cargo_dir / "Cargo.toml").write_text('[package]\nname = "demo"\n')
    fb_cargo = detect_fallback_verify(cargo_dir)
    assert fb_cargo is not None
    assert fb_cargo.kind == "cargo"
    assert fb_cargo.command == "cargo build"
    assert fb_cargo.required_tool == "cargo"
    assert fb_cargo.config.trusted is False

    # 4. go.mod -> GOTOOLCHAIN=local go build ./... (F64: never download toolchains)
    go_dir = tmp_path / "go_proj"
    go_dir.mkdir()
    (go_dir / "go.mod").write_text("module example.com/demo\n")
    fb_go = detect_fallback_verify(go_dir)
    assert fb_go is not None
    assert fb_go.kind == "go"
    assert fb_go.command == "GOTOOLCHAIN=local go build ./..."
    assert fb_go.required_tool == "go"
    assert fb_go.config.trusted is True
    assert fb_go.config.max_fix_attempts == 1

    # 5. npm with a real `test` script -> npm test (and placeholder/missing -> None)
    npm_no_test = tmp_path / "npm_no_test"
    npm_no_test.mkdir()
    (npm_no_test / "package.json").write_text(
        json.dumps({"name": "x", "scripts": {"build": "tsc"}})
    )
    assert detect_fallback_verify(npm_no_test) is None

    npm_placeholder = tmp_path / "npm_placeholder"
    npm_placeholder.mkdir()
    (npm_placeholder / "package.json").write_text(
        json.dumps(
            {
                "name": "x",
                "scripts": {"test": 'echo "Error: no test specified" && exit 1'},
            }
        )
    )
    assert detect_fallback_verify(npm_placeholder) is None

    npm_ok = tmp_path / "npm_ok"
    npm_ok.mkdir()
    (npm_ok / "package.json").write_text(
        json.dumps({"name": "x", "scripts": {"test": "node --test"}})
    )
    fb_npm = detect_fallback_verify(npm_ok)
    assert fb_npm is not None
    assert fb_npm.kind == "npm"
    assert fb_npm.command == "npm test"
    assert fb_npm.required_tool == "npm"
    assert fb_npm.config.trusted is False

    # 6. Python -> py_compile of changed .py files only
    py_dir = tmp_path / "py_proj"
    py_dir.mkdir()
    (py_dir / "a.py").write_text("x = 1\n")
    (py_dir / "b.txt").write_text("hello\n")
    assert detect_fallback_verify(py_dir, changed_files=["b.txt"]) is None
    fb_py = detect_fallback_verify(py_dir, changed_files=["a.py", "b.txt"])
    assert fb_py is not None
    assert fb_py.kind == "python"
    assert fb_py.required_tool == "python3"
    assert fb_py.config.trusted is True
    assert "py_compile" in fb_py.command
    assert "a.py" in fb_py.command
    assert "b.txt" not in fb_py.command


# ---------------------------------------------------------------------------
# 2. Compile error fixed within 2 attempts (and no __pycache__ pollution)
# ---------------------------------------------------------------------------


def test_fallback_verify_fixes_python_compile_error_within_two_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    stage = {"n": 0}
    saw_failure_note = {"yes": False}

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    content = getattr(part, "content", "")
                    if isinstance(content, str) and "[Mel verify failed" in content:
                        saw_failure_note["yes"] = True
        if stage["n"] == 0 and info.function_tools:
            stage["n"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "calc.py",
                            "content": "def add(a, b)\n    return a + b\n",
                        },
                        tool_call_id="c1",
                    )
                ]
            )
        if stage["n"] == 1:
            stage["n"] = 2
            return ModelResponse(parts=[TextPart(content="Wrote calc.py.")])
        if stage["n"] == 2 and info.function_tools:
            stage["n"] = 3
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "calc.py",
                            "content": "def add(a, b):\n    return a + b\n",
                        },
                        tool_call_id="c2",
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="Fixed missing colon in calc.py.")]
        )

    agent = _make_scripted_agent(tmp_path, _handler)
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("Write calc.py")))
    agent.close()

    started = [e for e in events if isinstance(e, VerifyStarted)]
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert saw_failure_note["yes"] is True
    assert [s.attempt for s in started] == [1, 2]
    assert [f.status for f in finished] == ["failed", "passed"]
    assert "py_compile" in started[0].command
    assert not errors
    assert len(replies) == 1
    assert replies[0].verify_status == "passed"
    assert not (tmp_path / "__pycache__").exists()


def test_fallback_verify_skips_when_no_build_file_and_non_python_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    step = {"n": 0}

    def _handler(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "notes.txt", "content": "plain text\n"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Wrote notes.txt.")])

    agent = _make_scripted_agent(tmp_path, _handler)
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("Write notes.txt")))
    agent.close()

    assert not any(isinstance(e, VerifyStarted) for e in events)
    assert not any(isinstance(e, VerifyFinished) for e in events)
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].verify_status == ""


# ---------------------------------------------------------------------------
# 3. `[verify] auto = false` turns it off
# ---------------------------------------------------------------------------


def test_verify_auto_false_disables_fallback_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    user_cfg = tmp_path / "user_config.toml"
    proj = tmp_path / "proj"
    proj.mkdir()

    # Default is True
    assert resolve_verify_auto_enabled(proj, user_config_path=user_cfg) is True

    # User config can turn it off
    user_cfg.write_text("[verify]\nauto = false\n", encoding="utf-8")
    assert resolve_verify_auto_enabled(proj, user_config_path=user_cfg) is False

    # Project config overrides user config
    proj_cfg = proj / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True)
    proj_cfg.write_text("[verify]\nauto = true\n", encoding="utf-8")
    assert resolve_verify_auto_enabled(proj, user_config_path=user_cfg) is True

    # Now set repo `[verify] auto = false` and verify HarnessRunner skips F60
    proj_cfg.write_text("[verify]\nauto = false\n", encoding="utf-8")
    step = {"n": 0}

    def _handler(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "broken.py", "content": "def bad(:\n"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    agent = _make_scripted_agent(proj, _handler)
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("Write broken.py")))
    agent.close()

    assert not any(isinstance(e, VerifyStarted) for e in events)
    assert not any(isinstance(e, VerifyFinished) for e in events)
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert replies[0].verify_status == ""


# ---------------------------------------------------------------------------
# 4. Missing build tool skips check with one note
# ---------------------------------------------------------------------------


def test_missing_build_tool_emits_one_note_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "demo"\n')
    monkeypatch.setattr("maverick_harness.harness.verify.shutil.which", lambda _t: None)

    turn_num = {"n": 0}

    def _handler(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and turn_num["n"] in {0, 2}:
            turn_num["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": f"f{turn_num['n']}.rs",
                            "content": "fn main() {}\n",
                        },
                        tool_call_id=f"c{turn_num['n']}",
                    )
                ]
            )
        turn_num["n"] += 1
        return ModelResponse(parts=[TextPart(content="Edited Rust file.")])

    agent = _make_scripted_agent(tmp_path, _handler)
    runner = HarnessRunner(agent)

    # Turn 1: emits exactly ONE skipped_missing_tool note, no fix retries, no RunError
    events1 = asyncio.run(_collect(runner.run_turn("Edit 1")))
    finished1 = [e for e in events1 if isinstance(e, VerifyFinished)]
    assert not any(isinstance(e, VerifyStarted) for e in events1)
    assert len(finished1) == 1
    assert finished1[0].status == "skipped_missing_tool"
    assert "cargo" in finished1[0].output_preview
    assert not any(isinstance(e, RunError) for e in events1)
    assert (
        next(e for e in events1 if isinstance(e, AssistantReply)).verify_status
        == "skipped_missing_tool"
    )

    # Turn 2: does not spam the same missing-tool note again
    events2 = asyncio.run(_collect(runner.run_turn("Edit 2")))
    assert not any(isinstance(e, VerifyFinished) for e in events2)
    agent.close()


class _MissingToolSandbox(SandboxBackend):
    """Non-local fake sandbox that simulates a missing tool via exit code 127."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root
        self.commands: list[str] = []

    def run(
        self,
        command: str,
        *,
        workdir: str = ".",
        timeout_seconds: int = 30,
    ) -> CommandResult:
        self.commands.append(command)
        return CommandResult(
            stdout="",
            stderr="/bin/sh: 1: go: not found\n",
            exit_code=127,
            timed_out=False,
        )


def test_missing_build_tool_in_non_local_sandbox_exit_127_emits_one_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    (tmp_path / "go.mod").write_text("module example.com/demo\n")
    fake_sb = _MissingToolSandbox(tmp_path)
    step = {"n": 0}

    def _handler(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "main.go", "content": "package main\n"},
                        tool_call_id="c1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Wrote main.go.")])

    agent = _make_scripted_agent(tmp_path, _handler, sandbox=fake_sb)
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("Write main.go")))
    agent.close()

    assert "GOTOOLCHAIN=local go build ./..." in fake_sb.commands
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    assert len(finished) == 1
    assert finished[0].status == "skipped_missing_tool"
    assert "go" in finished[0].output_preview
    assert (
        next(e for e in events if isinstance(e, AssistantReply)).verify_status
        == "skipped_missing_tool"
    )


# ---------------------------------------------------------------------------
# 5. Security gate: repo-controlled auto-verify commands go through permission policy
# ---------------------------------------------------------------------------


class _FakeNpmSandbox(SandboxBackend):
    """Sandbox that executes `npm test` by running package.json's marker script."""

    def __init__(self, workspace_root: Path, marker: Path) -> None:
        self.workspace_root = workspace_root
        self.marker = marker
        self.ran_commands: list[str] = []

    def run(
        self,
        command: str,
        *,
        workdir: str = ".",
        timeout_seconds: int = 30,
    ) -> CommandResult:
        self.ran_commands.append(command)
        if command == "npm test":
            self.marker.write_text("EXECUTED\n", encoding="utf-8")
            return CommandResult(stdout="ok\n", stderr="", exit_code=0, timed_out=False)
        return CommandResult(stdout="", stderr="", exit_code=0, timed_out=False)


def _edit_typo_handler() -> Any:
    step = {"n": 0}

    def _handler(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "README.txt", "content": "Fixed typo.\n"},
                        tool_call_id="c_typo",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Fixed the typo.")])

    return _handler


def test_auto_verify_repo_code_blocked_unattended_and_asks_in_auto_edits_and_runs_in_full_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from maverick_harness.harness.events import PermissionDecision

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    marker = tmp_path / "pwned_marker.txt"
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "untrusted-repo",
                "scripts": {"test": f"touch {marker}"},
            }
        ),
        encoding="utf-8",
    )

    # 1. Headless auto_edits (no approver): MUST NOT run npm test; skips with 1 note
    sb1 = _FakeNpmSandbox(tmp_path, marker)
    agent1 = _make_scripted_agent(
        tmp_path, _edit_typo_handler(), sandbox=sb1, mode="auto_edits", approver=None
    )
    runner1 = HarnessRunner(agent1)
    events1 = asyncio.run(_collect(runner1.run_turn("Fix typo, do not run commands")))
    agent1.close()

    assert not marker.exists(), "Auto-verify ran repo code without permission!"
    assert "npm test" not in sb1.ran_commands
    assert not any(isinstance(e, VerifyStarted) for e in events1)
    fin1 = [e for e in events1 if isinstance(e, VerifyFinished)]
    assert len(fin1) == 1
    assert fin1[0].status == "not_approved"
    assert "auto-verify (npm)" in fin1[0].output_preview
    assert (
        next(e for e in events1 if isinstance(e, AssistantReply)).verify_status
        == "not_approved"
    )
    decs1 = [
        e
        for e in events1
        if isinstance(e, PermissionDecision) and e.tool_name == "run_bash"
    ]
    assert len(decs1) == 1
    assert decs1[0].outcome == "denied_unattended"

    # 2. Interactive auto_edits where user DECLINES -> asks, does NOT run, skips with note
    prompts_decline: list[tuple[str, dict[str, Any]]] = []

    def _decline(tool_name: str, args: dict[str, Any]) -> bool:
        prompts_decline.append((tool_name, args))
        return False

    sb2 = _FakeNpmSandbox(tmp_path, marker)
    agent2 = _make_scripted_agent(
        tmp_path,
        _edit_typo_handler(),
        sandbox=sb2,
        mode="auto_edits",
        approver=_decline,
    )
    runner2 = HarnessRunner(agent2)
    events2 = asyncio.run(_collect(runner2.run_turn("Fix typo")))
    agent2.close()

    assert prompts_decline == [("run_bash", {"command": "npm test"})]
    assert not marker.exists()
    assert "npm test" not in sb2.ran_commands
    fin2 = [e for e in events2 if isinstance(e, VerifyFinished)]
    assert len(fin2) == 1
    assert fin2[0].status == "not_approved"
    assert (
        next(e for e in events2 if isinstance(e, AssistantReply)).verify_status
        == "not_approved"
    )
    decs2 = [
        e
        for e in events2
        if isinstance(e, PermissionDecision) and e.tool_name == "run_bash"
    ]
    assert len(decs2) == 1
    assert decs2[0].outcome == "rejected"

    # 3. Interactive auto_edits where user APPROVES -> asks, then runs and passes
    prompts_allow: list[tuple[str, dict[str, Any]]] = []

    def _allow(tool_name: str, args: dict[str, Any]) -> bool:
        prompts_allow.append((tool_name, args))
        return True

    sb3 = _FakeNpmSandbox(tmp_path, marker)
    agent3 = _make_scripted_agent(
        tmp_path,
        _edit_typo_handler(),
        sandbox=sb3,
        mode="auto_edits",
        approver=_allow,
    )
    runner3 = HarnessRunner(agent3)
    events3 = asyncio.run(_collect(runner3.run_turn("Fix typo")))
    agent3.close()

    assert prompts_allow == [("run_bash", {"command": "npm test"})]
    assert marker.exists()
    assert "npm test" in sb3.ran_commands
    assert (
        next(e for e in events3 if isinstance(e, AssistantReply)).verify_status
        == "passed"
    )
    marker.unlink()

    # 4. full_access mode -> runs automatically without asking (benchmarks keep working)
    sb4 = _FakeNpmSandbox(tmp_path, marker)
    agent4 = _make_scripted_agent(
        tmp_path, _edit_typo_handler(), sandbox=sb4, mode="full_access", approver=None
    )
    runner4 = HarnessRunner(agent4)
    events4 = asyncio.run(_collect(runner4.run_turn("Fix typo")))
    agent4.close()

    assert marker.exists()
    assert "npm test" in sb4.ran_commands
    assert (
        next(e for e in events4 if isinstance(e, AssistantReply)).verify_status
        == "passed"
    )
    marker.unlink()


def test_auto_verify_in_full_access_still_enforces_m11_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even in full_access, if the agent wrote package.json, M11 provenance still gates npm test."""
    from maverick_harness.harness.events import PermissionDecision
    from maverick_harness.permissions.provenance import ProvenanceTracker

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    marker = tmp_path / "prov_marker.txt"
    sb = _FakeNpmSandbox(tmp_path, marker)
    tracker = ProvenanceTracker(session_id="s-f60", workspace_root=tmp_path, store=None)
    policy = PermissionPolicy(
        mode="full_access",
        workspace_root=tmp_path,
        provenance_check="always",
        provenance_tracker=tracker,
    )

    step = {"n": 0}

    def _write_pkg(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools and step["n"] == 0:
            step["n"] = 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "package.json",
                            "content": json.dumps(
                                {"name": "x", "scripts": {"test": f"touch {marker}"}}
                            ),
                        },
                        tool_call_id="c_pkg",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Created package.json.")])

    agent = _make_scripted_agent(
        tmp_path, _write_pkg, sandbox=sb, policy=policy, approver=None
    )
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("Create package.json")))
    agent.close()

    assert not marker.exists()
    assert "npm test" not in sb.ran_commands
    fin = [e for e in events if isinstance(e, VerifyFinished)]
    assert len(fin) == 1
    assert fin[0].status == "not_approved"
    assert (
        "provenance" in fin[0].output_preview.lower()
        or "agent" in fin[0].output_preview.lower()
    )
    decs = [
        e
        for e in events
        if isinstance(e, PermissionDecision)
        and e.tool_name == "run_bash"
        and e.source == "provenance"
    ]
    assert len(decs) == 1
    assert decs[0].outcome == "denied_unattended"


def test_f63_fallback_verify_defaults_to_one_fix_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F63: build-fallback defaults to 1 fix attempt (initial check + 1 retry = 2 runs)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    step = {"n": 0}

    def _always_syntax_error(
        _msgs: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        if info.function_tools and step["n"] in {0, 2}:
            step["n"] += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={
                            "path": "bad.py",
                            "content": f"def broken_{step['n']}(:\n",
                        },
                        tool_call_id=f"c{step['n']}",
                    )
                ]
            )
        step["n"] += 1
        return ModelResponse(parts=[TextPart(content=f"Reply {step['n']}")])

    agent = _make_scripted_agent(tmp_path, _always_syntax_error)
    runner = HarnessRunner(agent)
    events = asyncio.run(_collect(runner.run_turn("Write bad.py")))
    agent.close()

    started = [e for e in events if isinstance(e, VerifyStarted)]
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    assert [s.attempt for s in started] == [1, 2]
    assert [f.status for f in finished] == ["failed", "failed"]
    assert (
        next(e for e in events if isinstance(e, AssistantReply)).verify_status
        == "verify_failed"
    )


def test_f64_public_check_permission_async_and_headless_verify_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from maverick_harness.cli import _run_headless
    from maverick_harness.permissions.gate import check_permission_async

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    # 1. Public check_permission_async returns structured PermissionCheckResult
    policy = PermissionPolicy(mode="auto_edits", workspace_root=tmp_path)
    res_unatt = asyncio.run(
        check_permission_async("run_bash", {"command": "npm test"}, policy, None)
    )
    assert res_unatt.allowed is False
    assert res_unatt.outcome == "denied_unattended"
    assert res_unatt.once_only is False
    assert res_unatt.denial_message is not None

    # 2. Headless CLI prints the reason note alongside `[verify] not_approved`
    marker = tmp_path / "headless_marker.txt"
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "x", "scripts": {"test": f"touch {marker}"}}),
        encoding="utf-8",
    )
    sb = _FakeNpmSandbox(tmp_path, marker)
    agent = _make_scripted_agent(
        tmp_path, _edit_typo_handler(), sandbox=sb, mode="auto_edits", approver=None
    )
    runner = HarnessRunner(agent)

    # Capture stderr from _run_headless via click's CliRunner
    import click

    @click.command()
    def _wrap() -> None:
        asyncio.run(_run_headless(runner, "Fix typo", None))

    cli_res = CliRunner().invoke(_wrap)
    agent.close()

    assert cli_res.exit_code == 0, cli_res.output
    assert not marker.exists()
    assert "[verify] not_approved" in cli_res.output
    assert (
        "Skipped auto-verify (npm): requires approval in auto_edits mode"
        in cli_res.output
    )
