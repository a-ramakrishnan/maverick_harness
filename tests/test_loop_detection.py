"""Tests for M4: smarter loop detection, workspace-change reset, summary on stop,
Zed/TUI/trace integration, and eval Repeats metrics.
"""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import make_delegate_tool
from maverick_harness.cli import main as cli_main
from maverick_harness.evals.mine import mine_trace_events
from maverick_harness.evals.replay import analyze_trace, is_model_unreachable_error
from maverick_harness.evals.runner import (
    EvalCase,
    EvalReference,
    EvalRunner,
    ReferenceToolCall,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.events import (
    AssistantReply,
    RepeatedCall,
    RunError,
    ToolCallStarted,
)
from maverick_harness.harness.loop_tracker import (
    REPEAT_NOTE_THRESHOLD,
    REPEAT_STOP_THRESHOLD,
    RepeatTracker,
    canonicalize_tool_args,
    is_readonly_shell_command,
    is_tool_error_result,
    workspace_snapshot,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import build_policy

# ---------------------------------------------------------------------------
# 1. Standalone RepeatTracker unit tests
# ---------------------------------------------------------------------------


def test_loop_tracker_has_zero_maverick_imports() -> None:
    """loop_tracker stays standalone: only the stdlib-only safe_git helper may be imported."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "maverick_harness"
    tracker_path = src_root / "harness" / "loop_tracker.py"
    allowed_internal = {"maverick_harness.vcs.safe_git"}
    tree = ast.parse(tracker_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("maverick_harness") or (
                    alias.name in allowed_internal
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("maverick_harness") or mod in allowed_internal

    # And vcs/safe_git.py itself must remain strictly stdlib-only.
    safe_git_tree = ast.parse(
        (src_root / "vcs" / "safe_git.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(safe_git_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("maverick_harness")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("maverick_harness")


def test_tracker_thresholds_interleaved_and_canonical_args() -> None:
    assert REPEAT_NOTE_THRESHOLD == 3
    assert REPEAT_STOP_THRESHOLD == 4
    tracker = RepeatTracker()

    # 1st call
    d1 = tracker.record_call("read_file", '{"b": 2, "a": 1}')
    assert d1.action == "none"
    assert d1.count == 1

    # Interleaved different call
    other = tracker.record_call("glob_files", {"pattern": "*.py"})
    assert other.action == "none"

    # 2nd identical call (different key ordering & formatting)
    d2 = tracker.record_call("read_file", {"a": 1, "b": 2})
    assert d2.action == "none"
    assert d2.count == 2

    # Interleaved another call
    tracker.record_call("grep_search", {"pattern": "foo"})

    # 3rd identical call -> note
    d3 = tracker.record_call("read_file", '{"a":1,"b":2}')
    assert d3.action == "note"
    assert d3.count == 3
    assert "3 times" in d3.note

    # 4th identical call -> stop
    d4 = tracker.record_call("read_file", {"a": 1, "b": 2})
    assert d4.action == "stop"
    assert d4.count == 4


def test_tracker_resets_after_successful_workspace_change_not_failures() -> None:
    tracker = RepeatTracker()
    tracker.record_call("run_bash", {"command": "pytest -q"})
    tracker.record_call("run_bash", {"command": "pytest -q"})
    assert tracker.count_for("run_bash", {"command": "pytest -q"}) == 2

    # Failed write_file does NOT reset
    assert not tracker.record_tool_result("write_file", succeeded=False)
    assert tracker.count_for("run_bash", {"command": "pytest -q"}) == 2

    # Failed edit_file does NOT reset
    assert not tracker.record_tool_result("edit_file", succeeded=False)
    assert tracker.count_for("run_bash", {"command": "pytest -q"}) == 2

    # Successful edit_file resets other signatures
    assert tracker.record_tool_result(
        "edit_file",
        succeeded=True,
        args={"path": "a.py", "old_text": "1", "new_text": "2"},
    )
    assert tracker.count_for("run_bash", {"command": "pytest -q"}) == 0

    # Successful run_bash with workspace_changed=False does NOT reset
    tracker.record_call("read_file", {"path": "a.py"})
    tracker.record_call("read_file", {"path": "a.py"})
    assert not tracker.record_tool_result(
        "run_bash", succeeded=True, workspace_changed=False, command="touch x"
    )
    assert tracker.count_for("read_file", {"path": "a.py"}) == 2

    # Failed run_bash with workspace_changed=True does NOT reset
    assert not tracker.record_tool_result(
        "run_bash", succeeded=False, workspace_changed=True, command="touch x"
    )
    assert tracker.count_for("read_file", {"path": "a.py"}) == 2

    # Successful run_bash with workspace_changed=True DOES reset
    assert tracker.record_tool_result(
        "run_bash", succeeded=True, workspace_changed=True, command="echo hi > f"
    )
    assert tracker.count_for("read_file", {"path": "a.py"}) == 0


def test_tracker_shell_fallback_and_error_detection() -> None:
    assert is_tool_error_result("Error: file not found")
    assert is_tool_error_result("Permission denied for write_file")
    assert is_tool_error_result("exit_code: 1\n--- stdout ---\nfailed")
    assert not is_tool_error_result("exit_code: 0\n--- stdout ---\nok")

    assert is_readonly_shell_command("pytest -q tests/")
    assert is_readonly_shell_command("git status --short")
    assert is_readonly_shell_command("uv run ruff check src")
    assert not is_readonly_shell_command("echo hi > out.txt")
    assert not is_readonly_shell_command("sed -i 's/a/b/' file.txt")
    assert not is_readonly_shell_command("uv run ruff check --fix src")
    assert not is_readonly_shell_command("touch newfile.txt")

    tracker = RepeatTracker()
    tracker.record_call("read_file", {"path": "a.py"})
    tracker.record_call("read_file", {"path": "a.py"})
    # Snapshot unavailable (None): readonly command does not reset
    assert not tracker.record_tool_result(
        "run_bash", succeeded=True, workspace_changed=None, command="pytest -q"
    )
    assert tracker.count_for("read_file", {"path": "a.py"}) == 2
    # Snapshot unavailable (None): mutating command resets
    assert tracker.record_tool_result(
        "run_bash", succeeded=True, workspace_changed=None, command="touch foo.txt"
    )
    assert tracker.count_for("read_file", {"path": "a.py"}) == 0


def test_workspace_snapshot_detects_changes_in_nongit_and_git(tmp_path: Path) -> None:
    # Non-git directory
    f = tmp_path / "hello.txt"
    f.write_text("v1\n", encoding="utf-8")
    snap1 = workspace_snapshot(tmp_path)
    assert snap1 is not None
    assert workspace_snapshot(tmp_path) == snap1

    f.write_text("v2 longer\n", encoding="utf-8")
    snap2 = workspace_snapshot(tmp_path)
    assert snap2 is not None
    assert snap2 != snap1

    # Git repository
    git_dir = tmp_path / "repo"
    git_dir.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=git_dir, check=True)
    (git_dir / "a.txt").write_text("one\n", encoding="utf-8")
    gs1 = workspace_snapshot(git_dir)
    assert gs1 is not None
    assert workspace_snapshot(git_dir) == gs1
    (git_dir / "a.txt").write_text("two changed\n", encoding="utf-8")
    gs2 = workspace_snapshot(git_dir)
    assert gs2 is not None
    assert gs2 != gs1


def test_canonicalize_tool_args_handles_none_and_invalid_json() -> None:
    assert canonicalize_tool_args(None) == "{}"
    assert canonicalize_tool_args("") == "{}"
    assert canonicalize_tool_args("raw-not-json") == "raw-not-json"


# ---------------------------------------------------------------------------
# 2. Runner integration tests (note, prompt-cache preservation, stop + summary)
# ---------------------------------------------------------------------------


def test_runner_interleaved_3rd_repeat_adds_note_once_without_mutating_earlier_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "data.txt").write_text("secret-value-42\n", encoding="utf-8")

    observed_tool_returns: list[list[str]] = []
    observed_system_notes: list[list[str]] = []
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        returns = [
            str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        ]
        sys_notes = [
            str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if (
                isinstance(p, SystemPromptPart)
                or (isinstance(p, UserPromptPart) and "[Mel note:" in str(p.content))
            )
        ]
        observed_tool_returns.append(returns)
        observed_system_notes.append(sys_notes)
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart("read_file", {"path": "data.txt"}, "c1")]
            )
        if step == 2:
            return ModelResponse(
                parts=[ToolCallPart("glob_files", {"pattern": "*.txt"}, "c2")]
            )
        if step == 3:
            return ModelResponse(
                parts=[ToolCallPart("read_file", {"path": "data.txt"}, "c3")]
            )
        if step == 4:
            return ModelResponse(
                parts=[ToolCallPart("read_file", {"path": "data.txt"}, "c4")]
            )
        if step == 5:
            # Make one more distinct call after the note to confirm earlier return isn't re-noted
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "grep_search", {"pattern": "42", "path": "data.txt"}, "c5"
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Recovered cleanly: 42")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(workspace_root=tmp_path, read_only=True)
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Inspect data.txt")]

    events = asyncio.run(_run())
    repeated = [e for e in events if isinstance(e, RepeatedCall)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert len(repeated) == 1
    assert repeated[0].tool_name == "read_file"
    assert repeated[0].count == 3
    assert repeated[0].action == "noted"
    assert len(replies) == 1
    assert "Recovered cleanly" in replies[0].text
    assert not errors

    # Verify the note appeared on the 3rd read_file return (index 3) on step 5,
    # AND as a harness-level SystemPromptPart in the same request (F40).
    step5_returns = observed_tool_returns[4]
    assert "[Mel note:" in step5_returns[3]
    assert "3 times" in step5_returns[3]
    assert any("[Mel note:" in s and "3 times" in s for s in observed_system_notes[4])
    assert len(observed_system_notes[4]) == 1
    # Earlier returns were never modified
    assert "[Mel note:" not in step5_returns[0]
    assert "[Mel note:" not in step5_returns[1]
    assert "[Mel note:" not in step5_returns[2]

    # On step 6, the 3rd return's note and harness note are unchanged (added once, never duplicated)
    step6_returns = observed_tool_returns[5]
    assert step6_returns[3] == step5_returns[3]
    assert step6_returns[3].count("[Mel note:") == 1
    assert step6_returns[:3] == step5_returns[:3]
    assert observed_system_notes[5] == observed_system_notes[4]

    # Saved history stores the note as a SystemPromptPart on the 3rd-repeat request
    saved_sys_parts = [
        p
        for m in agent.message_history
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, SystemPromptPart) and "[Mel note:" in str(p.content)
    ]
    assert len(saved_sys_parts) == 1
    agent.close()


def test_runner_stops_on_4th_repeat_with_tools_disabled_summary_and_keeps_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "loop.txt").write_text("hello\n", encoding="utf-8")

    call_num = 0
    summary_requests: list[tuple[int, Any]] = []

    def model_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_num
        call_num += 1
        tool_choice = (info.model_settings or {}).get("tool_choice")
        if tool_choice == "none":
            summary_requests.append((len(info.function_tools), tool_choice))
            return ModelResponse(
                parts=[
                    TextPart(
                        content=(
                            "Tried reading loop.txt 4 times.\n"
                            "Nothing changed.\n"
                            "Blocked because no new file was found.\n"
                            "Need user clarification."
                        )
                    )
                ]
            )
        return ModelResponse(
            parts=[ToolCallPart("read_file", {"path": "loop.txt"}, f"loop_{call_num}")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(workspace_root=tmp_path, read_only=True)
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Read loop.txt")]

    events = asyncio.run(_run())
    repeated = [e for e in events if isinstance(e, RepeatedCall)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert [r.action for r in repeated] == ["noted", "stopped"]
    assert [r.count for r in repeated] == [3, 4]
    # Summary request keeps normal tool definitions (required by Anthropic) and sets tool_choice="none"
    assert len(summary_requests) == 1
    assert summary_requests[0][0] > 0
    assert summary_requests[0][1] == "none"
    assert len(replies) == 1
    assert "Tried reading loop.txt 4 times." in replies[0].text
    assert len(errors) == 1
    assert errors[0].kind == "doom_loop"
    assert "Doom-loop detected" in errors[0].message
    # Summary reply carries the usage; companion RunError does not double-count
    assert replies[0].requests >= 5
    assert errors[0].input_tokens == 0
    assert errors[0].output_tokens == 0
    # Summary is preserved in conversation history
    assert isinstance(agent.message_history[-1], ModelResponse)
    last_text = "".join(
        p.content for p in agent.message_history[-1].parts if isinstance(p, TextPart)
    )
    assert "Tried reading loop.txt 4 times." in last_text
    agent.close()


def test_runner_doom_loop_summary_refuses_tool_calls_if_model_ignores_tool_choice_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "loop.txt").write_text("hello\n", encoding="utf-8")
    call_num = 0

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_num
        call_num += 1
        # Deliberately ignores tool_choice="none" and returns a tool call every time
        return ModelResponse(
            parts=[ToolCallPart("read_file", {"path": "loop.txt"}, f"ign_{call_num}")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(workspace_root=tmp_path, read_only=True)
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Read loop.txt")]

    events = asyncio.run(_run())
    tool_executions = sum(1 for e in events if isinstance(e, ToolCallStarted))
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert tool_executions == 4
    assert not replies
    assert len(errors) == 1
    assert errors[0].kind == "doom_loop"
    agent.close()


def test_runner_doom_loop_summary_failure_falls_back_to_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "loop.txt").write_text("hello\n", encoding="utf-8")
    call_num = 0

    def model_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_num
        call_num += 1
        if (info.model_settings or {}).get("tool_choice") == "none":
            assert len(info.function_tools) > 0
            raise RuntimeError("summary endpoint down")
        return ModelResponse(
            parts=[ToolCallPart("read_file", {"path": "loop.txt"}, f"f_{call_num}")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(workspace_root=tmp_path, read_only=True)
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Read loop.txt")]

    events = asyncio.run(_run())
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]
    assert not replies
    assert len(errors) == 1
    assert errors[0].kind == "doom_loop"
    assert "Doom-loop detected" in errors[0].message
    assert errors[0].requests >= 4
    agent.close()


def test_runner_edit_test_cycles_reset_counts_and_turn_window_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "num.txt").write_text("v0\n", encoding="utf-8")

    # Turn 1: 4 identical run_bash calls interleaved with edits -> 0 repeats
    plan = [
        ToolCallPart("run_bash", {"command": "cat num.txt"}, "t1"),
        ToolCallPart(
            "edit_file", {"path": "num.txt", "old_text": "v0", "new_text": "v1"}, "e1"
        ),
        ToolCallPart("run_bash", {"command": "cat num.txt"}, "t2"),
        ToolCallPart(
            "edit_file", {"path": "num.txt", "old_text": "v1", "new_text": "v2"}, "e2"
        ),
        ToolCallPart("run_bash", {"command": "cat num.txt"}, "t3"),
        ToolCallPart(
            "edit_file", {"path": "num.txt", "old_text": "v2", "new_text": "v3"}, "e3"
        ),
        ToolCallPart("run_bash", {"command": "cat num.txt"}, "t4"),
    ]
    idx = 0

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal idx
        if idx < len(plan):
            part = plan[idx]
            idx += 1
            return ModelResponse(parts=[part])
        return ModelResponse(parts=[TextPart(content="all v3 done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    policy = build_policy(mode="full_access", workspace_root=tmp_path)
    agent = CodingAgent(workspace_root=tmp_path, policy=policy)
    runner = HarnessRunner(agent)

    async def _run_two_turns() -> tuple[list[Any], list[Any]]:
        ev1 = [ev async for ev in runner.run_turn("Iterate edits")]
        # Turn 2: call read_file twice; turn 3: call read_file twice -> new turn resets window
        plan.extend(
            [
                ToolCallPart("read_file", {"path": "num.txt"}, "r1"),
                ToolCallPart("read_file", {"path": "num.txt"}, "r2"),
            ]
        )
        ev2 = [ev async for ev in runner.run_turn("Read twice")]
        plan.extend(
            [
                ToolCallPart("read_file", {"path": "num.txt"}, "r3"),
                ToolCallPart("read_file", {"path": "num.txt"}, "r4"),
            ]
        )
        ev3 = [ev async for ev in runner.run_turn("Read twice again")]
        return ev1, ev2 + ev3

    ev1, ev23 = asyncio.run(_run_two_turns())
    assert not [e for e in ev1 if isinstance(e, RepeatedCall)]
    assert not [e for e in ev23 if isinstance(e, RepeatedCall)]
    assert any(isinstance(e, AssistantReply) and "v3" in e.text for e in ev1)
    agent.close()


def test_repeated_call_redacts_secrets_in_event_and_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = 0

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step <= 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "grep_search",
                        {"pattern": "sk-proj-1234567890abcdef1234567890"},
                        f"sec_{step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(workspace_root=tmp_path, read_only=True)
    runner = HarnessRunner(agent)
    trace_file = tmp_path / "trace.jsonl"
    tracer = TraceLogger(trace_file)

    async def _run() -> list[Any]:
        evs: list[Any] = []
        async for ev in runner.run_turn("Search secret"):
            tracer.log_event(ev)
            evs.append(ev)
        return evs

    events = asyncio.run(_run())
    repeated = [e for e in events if isinstance(e, RepeatedCall)]
    assert len(repeated) == 1
    assert "sk-proj-1234567890" not in repeated[0].args_preview
    assert "[REDACTED]" in repeated[0].args_preview

    raw_trace = trace_file.read_text(encoding="utf-8")
    assert "sk-proj-1234567890" not in raw_trace
    assert '"event_type": "RepeatedCall"' in raw_trace
    agent.close()


# ---------------------------------------------------------------------------
# 3. Subagent doom-loop summary forwarding
# ---------------------------------------------------------------------------


def test_subagent_doom_loop_returns_summary_and_forwards_repeated_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "loop.txt").write_text("same\n", encoding="utf-8")
    calls = 0

    def sub_model(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if (info.model_settings or {}).get("tool_choice") == "none":
            assert len(info.function_tools) > 0
            return ModelResponse(
                parts=[TextPart(content="Subagent summary: loop.txt kept repeating.")]
            )
        return ModelResponse(
            parts=[ToolCallPart("read_file", {"path": "loop.txt"}, f"sub_{calls}")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(sub_model),
    )

    seen_repeats: list[RepeatedCall] = []
    delegate = make_delegate_tool(
        workspace_root=tmp_path,
        on_repeated_call=seen_repeats.append,
    )
    result = asyncio.run(delegate("explore", "Read loop.txt"))

    assert "stopped by doom loop" in result
    assert "Doom-loop detected" in result
    assert "Subagent summary: loop.txt kept repeating." in result
    assert [r.action for r in seen_repeats] == ["noted", "stopped"]
    assert all(r.agent_name == "explore" for r in seen_repeats)


# ---------------------------------------------------------------------------
# 4. Zed ACP integration
# ---------------------------------------------------------------------------


def test_acp_emits_repeated_notice_and_summary_on_doom_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "loop.txt").write_text("same\n", encoding="utf-8")
    step = 0

    def model_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if (info.model_settings or {}).get("tool_choice") == "none":
            assert len(info.function_tools) > 0
            return ModelResponse(
                parts=[TextPart(content="Zed summary: stuck reading loop.txt.")]
            )
        return ModelResponse(
            parts=[ToolCallPart("read_file", {"path": "loop.txt"}, f"zed_{step}")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    updates: list[Any] = []

    class FakeConn:
        async def session_update(self, *, session_id: str, update: Any) -> None:
            updates.append(update)

    acp_agent = MelAcpAgent(
        default_model="openai:gpt-4o",
        acp_db_path=tmp_path / "acp.db",
        mcp_enabled=False,
    )
    acp_agent.on_connect(FakeConn())  # type: ignore[arg-type]

    from acp import schema as s

    async def _run_typed() -> s.PromptResponse:
        created = await acp_agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        return await acp_agent.prompt(
            prompt=[s.TextContentBlock(type="text", text="Read loop.txt")],
            session_id=created.session_id,
        )

    resp = asyncio.run(_run_typed())
    assert resp.stop_reason == "max_turn_requests"
    notices = [u for u in updates if isinstance(u, s.SessionUpdateNotice)]
    chunks = [u for u in updates if isinstance(u, s.AgentMessageChunk)]
    assert any(n.title == "Repeated tool call" for n in notices)
    assert any("Zed summary: stuck reading loop.txt." in str(c.content) for c in chunks)
    assert any(
        n.title == "Run error" and "Doom-loop" in (n.description or "") for n in notices
    )


# ---------------------------------------------------------------------------
# 5. Replay analysis, mining kind detection, and CLI Repeats column
# ---------------------------------------------------------------------------


def test_analyze_trace_prefers_run_error_kind_and_counts_repeats() -> None:
    # M4 trace with kind="doom_loop" and custom message (no "doom-loop" phrase)
    events = [
        {"event_type": "TurnStarted", "prompt": "Fix bug", "agent_name": "build"},
        {"event_type": "ToolCallStarted", "tool_name": "read_file", "args": "{}"},
        {
            "event_type": "RepeatedCall",
            "tool_name": "read_file",
            "args_preview": "{}",
            "count": 3,
            "action": "noted",
        },
        {
            "event_type": "RepeatedCall",
            "tool_name": "read_file",
            "args_preview": "{}",
            "count": 4,
            "action": "stopped",
        },
        {
            "event_type": "AssistantReply",
            "text": "Summary of what blocked me.",
            "input_tokens": 500,
            "output_tokens": 80,
            "requests": 5,
        },
        {
            "event_type": "RunError",
            "kind": "doom_loop",
            "message": "Stopped after repeated calls.",
            "input_tokens": 0,
            "output_tokens": 0,
            "requests": 0,
        },
    ]
    analysis = analyze_trace(events)
    assert analysis.failure_kind == "doom_loop"
    assert analysis.repeated_calls == 2
    assert analysis.input_tokens == 500
    assert analysis.output_tokens == 80
    assert analysis.requests == 5

    # Mining picks up failure_kind="doom_loop" and auto-enables must_succeed
    draft = mine_trace_events(events, trace_label="sample.jsonl")
    assert draft.failure_kind == "doom_loop"
    assert draft.case.must_succeed is True

    # Pre-M4 trace without `kind` still falls back to text matching
    legacy_events = [
        {"event_type": "TurnStarted", "prompt": "Old loop", "agent_name": "build"},
        {
            "event_type": "RunError",
            "message": "Doom-loop detected: 'write_file' was called 3 times in a row.",
        },
    ]
    assert analyze_trace(legacy_events).failure_kind == "doom_loop"


def test_eval_cli_prints_repeats_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    suite_file = tmp_path / "mini_loop_evals.json"
    case = EvalCase(
        id="mini-repeat",
        kind="regression",
        agent_name="explore",
        prompt="Read a.txt",
        must_contain=["ok"],
        min_repeated_calls=1,
        reference=EvalReference(
            tool_calls=[
                ReferenceToolCall(tool="read_file", args={"path": "a.txt"}),
                ReferenceToolCall(tool="read_file", args={"path": "a.txt"}),
                ReferenceToolCall(tool="read_file", args={"path": "a.txt"}),
            ],
            reply="ok",
        ),
    )
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    suite_file.write_text(json.dumps([case.model_dump(mode="json")]), encoding="utf-8")

    from maverick_harness.evals.runner import make_reference_model

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: make_reference_model(case.reference),  # type: ignore[arg-type]
    )

    runner = CliRunner(env={"COLUMNS": "160"})
    res = runner.invoke(
        cli_main,
        [
            "--eval-file",
            str(suite_file),
            "--eval-isolation",
            "none",
            "--no-trace",
            "--no-mcp",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Repeats" in res.output
    assert "repeats=1" in res.output


def test_offline_loop_evals_fixture_reference_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 4 offline loop-detection regression cases pass their scripted references."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo_root = Path(__file__).resolve().parents[1]
    suite_path = repo_root / "tests" / "fixtures" / "loop_evals.json"
    cases = load_eval_suite(suite_path)
    assert len(cases) == 4
    by_id = {c.id: c for c in cases}

    from maverick_harness.agents.delegate import build_agent_from_spec
    from maverick_harness.harness.swarm import SwarmTask
    from maverick_harness.permissions.policy import PermissionPolicy

    def _scripted_factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Any = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        case = by_id[task.id]
        assert case.reference is not None
        agent = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o",
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
        )
        agent._agent.model = make_reference_model(case.reference)
        return agent

    runner = EvalRunner(
        suite_name="loop-fixture",
        default_model="openai:gpt-4o",
        workspace=repo_root,
        isolation="copy",
        mcp_enabled=False,
        agent_factory=_scripted_factory,
    )
    report = asyncio.run(runner.run(cases))
    failures = [
        (r.case_id, [(c.name, c.detail) for c in r.checks if not c.passed])
        for r in report.results
        if not r.passed
    ]
    assert not failures, f"Offline loop fixture failures: {failures}"
    assert report.regression_total == 4
    assert report.regression_passed == 4
    assert report.total_repeated_calls == 3


def test_f41_ollama_load_errors_mark_model_unavailable_and_exclude_from_pass_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F41: Ollama memory/load errors mark cases model_unavailable without breaking regression."""
    assert is_model_unreachable_error(
        "model requires 18.1 GiB but only 11.3 GiB are available"
    )
    assert is_model_unreachable_error(
        "status_code: 500, body: {'error': 'model requires more system memory (24.0 GiB) than is available (16.0 GiB)'}"
    )
    assert is_model_unreachable_error(
        "status_code: 404, body: {'message': \"model 'qwen3.8:27b' not found\"}"
    )
    assert is_model_unreachable_error("unable to load model from disk")
    assert is_model_unreachable_error(
        "llama runner process has terminated: exit status 2"
    )

    # Mix one passing regression case and two unavailable regression cases
    cases = [
        EvalCase(
            id="reg-ok",
            kind="regression",
            agent_name="explore",
            prompt="Say ok",
            must_contain=["ok"],
        ),
        EvalCase(
            id="reg-oom",
            kind="regression",
            agent_name="explore",
            prompt="Say hi",
            must_contain=["hi"],
        ),
        EvalCase(
            id="cap-oom",
            kind="capability",
            agent_name="explore",
            prompt="Say hi",
            must_contain=["hi"],
        ),
    ]
    suite_file = tmp_path / "f41_evals.json"
    suite_file.write_text(
        json.dumps([c.model_dump(mode="json") for c in cases]), encoding="utf-8"
    )

    from maverick_harness.harness.swarm import SwarmTask

    def _factory(
        task: SwarmTask, *, workspace_root: Path | None = None, **_kw: Any
    ) -> CodingAgent:
        def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            if task.id == "reg-ok":
                return ModelResponse(parts=[TextPart(content="ok")])
            raise RuntimeError(
                "status_code: 500, model requires more system memory (24 GiB) than available"
            )

        agent = CodingAgent(
            workspace_root=workspace_root or tmp_path,
            read_only=True,
        )
        agent._agent.model = FunctionModel(_model)
        return agent

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    runner = EvalRunner(
        suite_name="f41-test",
        default_model="ollama:qwen3.8:27b",
        workspace=tmp_path,
        isolation="none",
        mcp_enabled=False,
        agent_factory=_factory,
    )
    report = asyncio.run(runner.run(cases))
    by_id = {r.case_id: r for r in report.results}

    assert by_id["reg-ok"].passed is True
    assert by_id["reg-ok"].model_unavailable is False
    assert by_id["reg-oom"].model_unavailable is True
    assert by_id["reg-oom"].passed is False
    assert by_id["reg-oom"].checks[0].name == "model_unavailable"
    assert by_id["cap-oom"].model_unavailable is True

    # Excluded from pass rate, mean score, and regression status
    assert report.total == 3
    assert report.unavailable_count == 2
    assert report.evaluated_total == 1
    assert report.passed_count == 1
    assert report.pass_rate == 1.0
    assert report.mean_score == 1.0
    assert report.regression_total == 1
    assert report.regression_passed == 1
    assert report.regression_failed == 0
    assert report.regression_broken is False

    # CLI prints MODEL UNAVAILABLE (and does NOT print REGRESSION BROKEN)
    def _oom_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        raise RuntimeError(
            "status_code: 500, model requires 18.1 GiB but only 11.3 GiB are available"
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_oom_model),
    )
    cli_res = CliRunner(env={"COLUMNS": "160"}).invoke(
        cli_main,
        [
            "--eval-file",
            str(suite_file),
            "--eval-isolation",
            "none",
            "--no-trace",
            "--no-mcp",
        ],
    )
    assert cli_res.exit_code == 1
    assert "MODEL UNAVAILABLE" in cli_res.output
    assert "REGRESSION BROKEN" not in cli_res.output
    assert "Model unavailable: 3/3" in cli_res.output
