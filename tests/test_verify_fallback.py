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
) -> Any:
    agent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        max_steps_override=12,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=ws),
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

    # 2. Gradle (without gradlew -> gradle compileJava; with gradlew -> gradlew compileJava)
    gradle_dir = tmp_path / "gradle_proj"
    gradle_dir.mkdir()
    (gradle_dir / "build.gradle").write_text("plugins { id 'java' }\n")
    fb_gradle = detect_fallback_verify(gradle_dir)
    assert fb_gradle is not None
    assert fb_gradle.kind == "gradle"
    assert fb_gradle.command == "gradle compileJava"
    assert fb_gradle.required_tool == "gradle"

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

    # 4. go.mod -> go build ./...
    go_dir = tmp_path / "go_proj"
    go_dir.mkdir()
    (go_dir / "go.mod").write_text("module example.com/demo\n")
    fb_go = detect_fallback_verify(go_dir)
    assert fb_go is not None
    assert fb_go.kind == "go"
    assert fb_go.command == "go build ./..."
    assert fb_go.required_tool == "go"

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

    assert "go build ./..." in fake_sb.commands
    finished = [e for e in events if isinstance(e, VerifyFinished)]
    assert len(finished) == 1
    assert finished[0].status == "skipped_missing_tool"
    assert "go" in finished[0].output_preview
    assert (
        next(e for e in events if isinstance(e, AssistantReply)).verify_status
        == "skipped_missing_tool"
    )
