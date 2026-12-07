import asyncio
import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.evals.replay import (
    analyze_trace,
    classify_error_message,
    load_trace,
    replay_trace,
    trace_to_eval_case,
)
from maverick_harness.harness.events import (
    AssistantReply,
    RunError,
    ToolCallFinished,
    TurnStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.permissions.policy import PermissionPolicy


def test_analyze_trace_classifies_all_failure_kinds() -> None:
    doom = analyze_trace(
        [
            {
                "event_type": "TurnStarted",
                "prompt": "Find the bug",
                "agent_name": "explore",
            },
            {"event_type": "ToolCallStarted", "tool_name": "read_file", "args": "{}"},
            {
                "event_type": "RunError",
                "message": "Doom-loop detected: 'read_file'...",
                "input_tokens": 500,
                "cache_read_tokens": 200,
                "requests": 3,
            },
        ]
    )
    assert doom.prompt == "Find the bug"
    assert doom.agent_name == "explore"
    assert doom.failure_kind == "doom_loop"
    assert doom.cache_read_tokens == 200
    assert doom.requests == 3

    limit = analyze_trace(
        [{"event_type": "RunError", "message": "Reached max step limit (80)."}]
    )
    assert limit.failure_kind == "max_steps_exceeded"

    refusal = analyze_trace(
        [
            {
                "event_type": "RunError",
                "message": "code: 'cyber_policy' cybersecurity risk",
            }
        ]
    )
    assert refusal.failure_kind == "policy_refusal"
    assert classify_error_message("boom") == "runtime_error"


def test_replay_regression_for_absolute_glob_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression replay: Lesson 3.5 build-cython-ext crashed on glob_files('/app/**/*.py')."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    trace_file = tmp_path / "build_cython_failure.jsonl"
    recorded = [
        {
            "event_type": "TurnStarted",
            "prompt": "Find python files under tmp",
            "agent_name": "explore",
        },
        {
            "event_type": "ToolCallStarted",
            "tool_name": "glob_files",
            "args": json.dumps({"pattern": f"{tmp_path}/**/*.py"}),
        },
        {
            "event_type": "RunError",
            "message": "Non-relative patterns are unsupported",
        },
    ]
    trace_file.write_text(
        "\n".join(json.dumps(r) for r in recorded) + "\n", encoding="utf-8"
    )

    assert analyze_trace(load_trace(trace_file)).failure_kind == "runtime_error"

    agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        read_only=True,
        policy=PermissionPolicy(auto_approve=True, container_mode=True),
    )
    assert agent.agent_name == "explore"
    original_model = agent._agent.model
    replayed = asyncio.run(replay_trace(trace_file, agent))

    assert agent._agent.model is original_model
    assert isinstance(replayed[0], TurnStarted)
    assert replayed[0].prompt == "Find python files under tmp"
    assert not any(isinstance(e, RunError) for e in replayed)
    assert any(
        isinstance(e, ToolCallFinished) and e.tool_name == "glob_files"
        for e in replayed
    )
    assert any(isinstance(e, AssistantReply) for e in replayed)
    agent.close()


def test_replay_guards_missing_tools_local_mutations_and_stubs_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    mutating_trace = tmp_path / "mutating.jsonl"
    mutating_trace.write_text(
        json.dumps(
            {
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "args": json.dumps({"command": "echo hi"}),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. Read-only agent fails fast with missing-tools error and accurate agent name
    ro_agent = CodingAgent(model_spec="openai:gpt-6.1-terra", read_only=True)
    with pytest.raises(ValueError, match="agent 'explore'.*missing tools"):
        asyncio.run(replay_trace(mutating_trace, ro_agent))
    ro_agent.close()

    # 2. Build agent on LocalSandbox blocks mutating traces by default
    build_agent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-6.1-terra",
        policy=PermissionPolicy(auto_approve=True),
    )
    with pytest.raises(ValueError, match="LocalSandbox"):
        asyncio.run(replay_trace(mutating_trace, build_agent))

    # 3. delegate_task replays full (>200 char) recorded output offline & restores tool
    long_delegate_answer = "SUMMARY: " + ("x" * 300) + " END_MARKER"
    delegate_trace = tmp_path / "delegate.jsonl"
    delegate_records = [
        {
            "event_type": "TurnStarted",
            "prompt": "Explore repo",
            "agent_name": "build",
        },
        {
            "event_type": "ToolCallStarted",
            "tool_name": "delegate_task",
            "args": json.dumps({"agent_name": "explore", "task": "List files"}),
        },
        {
            "event_type": "ToolCallFinished",
            "tool_name": "delegate_task",
            "output_preview": long_delegate_answer[:200] + "...",
            "full_output": long_delegate_answer,
        },
    ]
    delegate_trace.write_text(
        "\n".join(json.dumps(r) for r in delegate_records) + "\n",
        encoding="utf-8",
    )

    orig_delegate_tool = build_agent._agent._function_toolset.tools["delegate_task"]
    orig_model = build_agent._agent.model
    replayed = asyncio.run(replay_trace(delegate_trace, build_agent))

    finished = [
        e
        for e in replayed
        if isinstance(e, ToolCallFinished) and e.tool_name == "delegate_task"
    ]
    assert len(finished) == 1
    assert finished[0].full_output == long_delegate_answer
    assert (
        build_agent._agent._function_toolset.tools["delegate_task"]
        is orig_delegate_tool
    )
    assert build_agent._agent.model is orig_model
    build_agent.close()


def test_trace_to_eval_case_creates_valid_regression_case() -> None:
    case = trace_to_eval_case(
        case_id="reg-abs-glob",
        prompt="List python files under /app",
        agent_name="explore",
        must_not_contain=["NotImplementedError"],
    )
    assert case.id == "reg-abs-glob"
    assert case.must_not_contain == ["NotImplementedError"]

    from_trace = trace_to_eval_case(
        case_id="reg-from-turn-started",
        trace_events=[
            {
                "event_type": "TurnStarted",
                "prompt": "Check pyproject.toml",
                "agent_name": "plan",
            }
        ],
    )
    assert from_trace.prompt == "Check pyproject.toml"
    assert from_trace.agent_name == "plan"


def test_dict_tool_args_record_as_json_and_replay_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dict args from a model must serialize as valid JSON in traces and replay verbatim."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / "sample.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    # 1. Record a real trace from a FunctionModel emitting Python dict arguments
    step = 0

    def dict_args_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "sample.txt", "start_line": 1, "end_line": 2},
                        tool_call_id="c_dict",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Read sample.")])

    agent = CodingAgent(model_spec="openai:gpt-6.1-terra", read_only=True)
    agent._agent.model = FunctionModel(dict_args_model)
    trace_file = tmp_path / "dict_args.jsonl"
    tracer = TraceLogger(trace_file)

    async def record() -> None:
        runner = HarnessRunner(agent)
        async for ev in runner.run_turn("Read first two lines of sample.txt"):
            tracer.log_event(ev)

    asyncio.run(record())

    # Verify recorded args are valid JSON (not single-quoted Python repr)
    started = [
        ev for ev in load_trace(trace_file) if ev.get("event_type") == "ToolCallStarted"
    ]
    assert len(started) == 1
    assert json.loads(started[0]["args"]) == {
        "path": "sample.txt",
        "start_line": 1,
        "end_line": 2,
    }

    # 2. Replay the recorded trace offline and verify exact tool execution
    replayed = asyncio.run(replay_trace(trace_file, agent))
    finished = [
        e
        for e in replayed
        if isinstance(e, ToolCallFinished) and e.tool_name == "read_file"
    ]
    assert len(finished) == 1
    assert "alpha" in finished[0].output_preview
    assert "gamma" not in finished[0].output_preview

    # 3. Malformed single-quoted Python repr must fail loudly instead of silently becoming {}
    bad_trace = tmp_path / "bad_args.jsonl"
    bad_trace.write_text(
        json.dumps(
            {
                "event_type": "ToolCallStarted",
                "tool_name": "read_file",
                "args": "{'path': 'sample.txt'}",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not valid JSON"):
        asyncio.run(replay_trace(bad_trace, agent))
    agent.close()
