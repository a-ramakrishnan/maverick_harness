import asyncio
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agents.catalog import (
    BUILTIN_AGENTS,
    AgentSpec,
    format_subagent_catalog,
    get_agent_spec,
)
from maverick_harness.agents.delegate import (
    MAX_DELEGATE_OUTPUT_CHARS,
    build_agent_from_spec,
    make_delegate_tool,
)
from maverick_harness.evals.replay import analyze_trace
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    ToolCallStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy


async def _collect(runner: HarnessRunner, prompt: str) -> list:
    return [ev async for ev in runner.run_turn(prompt)]


def test_builtin_agents_roles_and_recursion_safety() -> None:
    assert set(BUILTIN_AGENTS) == {"build", "plan", "explore", "reviewer"}

    build = get_agent_spec("build")
    assert build.can_delegate is True
    assert build.read_only is False

    for name in ("plan", "explore", "reviewer"):
        spec = get_agent_spec(name)
        assert spec.can_delegate is False
        assert spec.read_only is True


def test_unknown_agent_raises_helpful_error() -> None:
    with pytest.raises(ValueError, match="Unknown agent 'ghost'"):
        get_agent_spec("ghost")


def test_format_subagent_catalog_excludes_parent() -> None:
    text = format_subagent_catalog(exclude={"build"})
    assert "`build`" not in text
    assert "`explore`" in text
    assert "`plan`" in text
    assert "`reviewer`" in text


def test_custom_domain_catalog_works_seamlessly() -> None:
    fin_catalog = {
        "researcher": AgentSpec(
            name="researcher",
            description="Reads filings and extracts key metrics.",
            role_instructions="Extract exact numbers with citations.",
            read_only=True,
            max_steps=10,
        ),
    }
    spec = get_agent_spec("researcher", catalog=fin_catalog)
    assert spec.name == "researcher"
    assert "`researcher`" in format_subagent_catalog(catalog=fin_catalog)


def test_delegate_blocks_unknown_and_recursive_agents() -> None:
    delegate = make_delegate_tool()
    assert "Unknown agent 'ghost'" in asyncio.run(delegate("ghost", "do something"))
    assert "recursion is disabled" in asyncio.run(delegate("build", "do something"))


def test_delegate_blocks_mutating_subagent_by_default() -> None:
    custom = {
        "writer": AgentSpec(
            name="writer",
            description="Edits files",
            role_instructions="Edit files.",
            read_only=False,
            can_delegate=False,
        )
    }
    delegate = make_delegate_tool(catalog=custom)
    assert "cannot delegate to mutating agent" in asyncio.run(
        delegate("writer", "edit a.py")
    )


def test_delegate_runs_isolated_explore_subagent_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("secret_answer = 42\n", encoding="utf-8")

    step = 0

    def fake_sub_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "notes.txt"},
                        tool_call_id="sub_call_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="Found secret_answer = 42 in notes.txt:1.")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(fake_sub_model),
    )

    delegate = make_delegate_tool()
    result = asyncio.run(delegate("explore", "Find secret_answer in the repo."))
    assert "secret_answer = 42" in result
    assert step == 2


def test_delegate_truncates_oversized_subagent_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(
            lambda _m, _i: ModelResponse(
                parts=[TextPart(content="X" * (MAX_DELEGATE_OUTPUT_CHARS + 500))]
            )
        ),
    )
    delegate = make_delegate_tool()
    result = asyncio.run(delegate("explore", "Dump everything."))
    assert "subagent output truncated" in result
    assert len(result) < MAX_DELEGATE_OUTPUT_CHARS + 100


def test_build_agent_from_spec_wires_delegate_only_for_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    build_agent = build_agent_from_spec("build")
    assert build_agent.agent_name == "build"
    assert build_agent.max_steps == 50
    assert "delegate_task" in build_agent._agent._function_toolset.tools

    plan_agent = build_agent_from_spec("plan")
    assert plan_agent.agent_name == "plan"
    assert plan_agent.max_steps == 20
    assert "delegate_task" not in plan_agent._agent._function_toolset.tools
    assert "run_bash" not in plan_agent._agent._function_toolset.tools
    build_agent.close()
    plan_agent.close()


def test_parent_delegates_to_explore_through_harness_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: build -> HarnessRunner -> async delegate_task -> explore -> read_file + usage rollup."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "clue.txt").write_text("magic_number = 777\n", encoding="utf-8")

    parent_step = 0
    sub_step = 0

    def fake_parent(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={
                            "agent_name": "explore",
                            "task": "Find magic_number in clue.txt",
                        },
                        tool_call_id="parent_del_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="Subagent reported magic_number = 777.")]
        )

    def fake_sub(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal sub_step
        sub_step += 1
        if sub_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "clue.txt"},
                        tool_call_id="sub_read_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="clue.txt:1 has magic_number = 777.")]
        )

    models = iter([FunctionModel(fake_parent), FunctionModel(fake_sub)])
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: next(models),
    )

    parent = build_agent_from_spec("build", policy=PermissionPolicy(auto_approve=True))
    runner = HarnessRunner(parent)
    events = asyncio.run(_collect(runner, "Find magic_number via explore."))

    tool_names = [e.tool_name for e in events if isinstance(e, ToolCallStarted)]
    replies = [e for e in events if isinstance(e, AssistantReply)]

    assert tool_names == ["delegate_task"]
    assert sub_step == 2
    assert len(replies) == 1
    assert "777" in replies[0].text
    assert replies[0].requests == 4  # 2 parent requests + 2 subagent requests
    parent.close()


def test_subagent_runtime_error_returns_tool_result_instead_of_crashing_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_step = 0

    def fake_parent(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "trigger failure"},
                        tool_call_id="p_err_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="Handled subagent failure gracefully.")]
        )

    def exploding_sub(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise RuntimeError("Upstream 503")

    models = iter([FunctionModel(fake_parent), FunctionModel(exploding_sub)])
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: next(models)
    )

    parent = build_agent_from_spec("build", policy=PermissionPolicy(auto_approve=True))
    runner = HarnessRunner(parent)
    events = asyncio.run(_collect(runner, "Try explore."))

    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert "gracefully" in replies[0].text
    parent.close()


def test_subagent_step_limit_usage_still_counted_in_parent_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when explore hits its 15-step limit, all 15 subagent requests count in parent totals."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("hello\n", encoding="utf-8")

    parent_step = 0
    sub_step = 0

    def fake_parent(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "loop until limit"},
                        tool_call_id="p_lim_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Subagent hit step limit.")])

    def looping_sub(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal sub_step
        sub_step += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "f.txt", "start_line": 1, "end_line": sub_step},
                    tool_call_id=f"sub_lim_{sub_step}",
                )
            ]
        )

    models = iter([FunctionModel(fake_parent), FunctionModel(looping_sub)])
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: next(models)
    )

    parent = build_agent_from_spec("build", policy=PermissionPolicy(auto_approve=True))
    runner = HarnessRunner(parent)
    events = asyncio.run(_collect(runner, "Explore forever."))

    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert sub_step == 15
    assert replies[0].requests == 17  # 2 parent requests + 15 subagent requests
    parent.close()


def test_subagent_compacts_mid_turn_inheriting_parent_limits_and_emits_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subagent inherits parent's live max_context_tokens, compacts mid-turn, and surfaces ContextCompacted."""
    monkeypatch.chdir(tmp_path)
    for i in range(6):
        (tmp_path / f"big_{i}.txt").write_text(
            f"file-{i}\n" + ("a" * 6_000) + "\n", encoding="utf-8"
        )

    parent_step = 0
    sub_step = 0

    def fake_parent(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "Read all 6 big files."},
                        tool_call_id="p_comp_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[TextPart(content="Explore finished with compaction.")]
        )

    def fake_sub(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal sub_step
        if sub_step < 6:
            idx = sub_step
            sub_step += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": f"big_{idx}.txt"},
                        tool_call_id=f"sub_big_{idx}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Summarized all 6 big files.")])

    models = iter([FunctionModel(fake_parent), FunctionModel(fake_sub)])
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: next(models)
    )

    parent = build_agent_from_spec("build", policy=PermissionPolicy(auto_approve=True))
    # Set max_context_tokens on HarnessRunner AFTER build_agent_from_spec to verify live inheritance
    runner = HarnessRunner(parent, max_context_tokens=4_000)
    events = asyncio.run(_collect(runner, "Delegate reading 6 big files."))

    replies = [e for e in events if isinstance(e, AssistantReply)]
    compactions = [e for e in events if isinstance(e, ContextCompacted)]
    assert len(replies) == 1
    assert "Explore finished" in replies[0].text
    assert len(compactions) >= 1
    assert all(c.agent_name == "explore" for c in compactions)
    assert all(c.tokens_after <= 2_400 for c in compactions)

    # TraceAnalysis separates subagent compactions from parent compactions and stage counts
    trace_dicts = [{"event_type": type(e).__name__, **e.model_dump()} for e in events]
    summary = analyze_trace(trace_dicts)
    assert summary.compactions == 0
    assert summary.subagent_compactions == len(compactions)
    assert summary.compaction_stages == {}
    assert summary.requests_between_compactions == []
    parent.close()


def test_subagent_doom_loop_stops_early_and_returns_error_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "loop.txt").write_text("same content\n", encoding="utf-8")

    sub_calls = 0

    def stuck_sub(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal sub_calls
        sub_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "loop.txt"},
                    tool_call_id=f"stuck_{sub_calls}",
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(stuck_sub),
    )

    delegate = make_delegate_tool()
    result = asyncio.run(delegate("explore", "Read loop.txt"))
    assert "Doom-loop detected" in result
    # 4 identical tool calls (note on 3rd, stop on 4th) + 1 tools-disabled summary request
    assert sub_calls == 5
