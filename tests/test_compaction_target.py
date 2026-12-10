import asyncio

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import (
    estimate_tokens,
    maybe_compact_with_report,
)
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.evals.replay import analyze_trace
from maverick_harness.harness.events import AssistantReply, ContextCompacted, RunError
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy


def _make_history(turns: int, body_chars: int = 3_000) -> list[TranscriptMessage]:
    msgs: list[TranscriptMessage] = [
        TranscriptMessage(role="request", parts=[TextItem(content="Inspect files")])
    ]
    for i in range(turns):
        cid = f"c_{i}"
        msgs.append(
            TranscriptMessage(
                role="response",
                parts=[
                    ToolCallItem(
                        tool_name="read_file",
                        args={"path": f"file_{i}.py"},
                        tool_call_id=cid,
                    )
                ],
            )
        )
        msgs.append(
            TranscriptMessage(
                role="request",
                parts=[
                    ToolResultItem(
                        tool_name="read_file",
                        content=f"file_{i}: " + ("x" * body_chars),
                        tool_call_id=cid,
                    )
                ],
            )
        )
    return msgs


def test_step1_target_tokens_behavior_and_clamping() -> None:
    history = _make_history(turns=14, body_chars=6_000)

    # With target_tokens=None, behavior aims for max_tokens (12_000)
    res_default, rep_default = maybe_compact_with_report(
        history, max_tokens=12_000, overhead_tokens=0
    )
    assert rep_default.did_compact is True
    assert rep_default.tokens_after <= 12_000

    # With target_tokens > max_tokens, target is clamped to max_tokens (same result)
    res_clamped, rep_clamped = maybe_compact_with_report(
        history, max_tokens=12_000, target_tokens=20_000, overhead_tokens=0
    )
    assert rep_clamped.tokens_after == rep_default.tokens_after
    assert len(res_clamped) == len(res_default)

    # With target_tokens=6_000, compaction shrinks deeper than default
    res_deep, rep_deep = maybe_compact_with_report(
        history, max_tokens=12_000, target_tokens=6_000, overhead_tokens=0
    )
    assert rep_deep.did_compact is True
    assert rep_deep.tokens_after <= 6_000
    assert rep_deep.tokens_after < rep_default.tokens_after
    assert len(res_deep) <= len(res_default)


def test_step2_agent_effective_compaction_target_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # Model table window: openai:gpt-4o has 128k window -> 96k trigger (75%), 57.6k target (45%)
    agent_4o = CodingAgent(model_spec="openai:gpt-4o", tools=[], system_prompt="Hi")
    assert agent_4o.effective_max_context_tokens() == 96_000
    assert agent_4o.effective_compaction_target_tokens() == 57_600

    # Explicit max_context_tokens=12_000 -> 60% target = 7_200
    agent_explicit = CodingAgent(
        model_spec="openai:gpt-4o",
        tools=[],
        system_prompt="Hi",
        max_context_tokens=12_000,
    )
    assert agent_explicit.effective_max_context_tokens() == 12_000
    assert agent_explicit.effective_compaction_target_tokens() == 7_200

    # Explicit compaction_target_tokens clamped to trigger
    agent_clamped = CodingAgent(
        model_spec="openai:gpt-4o",
        tools=[],
        system_prompt="Hi",
        max_context_tokens=12_000,
        compaction_target_tokens=50_000,
    )
    assert agent_clamped.effective_compaction_target_tokens() == 12_000

    # Runner forwards compaction_target_tokens to agent
    runner = HarnessRunner(agent_explicit, compaction_target_tokens=5_000)
    assert agent_explicit.effective_compaction_target_tokens() == 5_000
    assert runner.agent.compaction_target_tokens == 5_000


def test_step3_trace_analysis_requests_between_compactions_and_cache_ratio() -> None:
    synthetic_events = [
        {"event_type": "TurnStarted", "prompt": "Work", "agent_name": "build"},
        {
            "event_type": "ToolCallFinished",
            "tool_name": "read_file",
            "requests": 2,
            "input_tokens": 5_000,
            "cache_read_tokens": 4_000,
        },
        {
            "event_type": "ContextCompacted",
            "before_messages": 10,
            "after_messages": 5,
            "tokens_before": 12_500,
            "tokens_after": 6_200,
            "stages": [{"stage": "compact_keep_4", "tokens_saved": 6_300}],
        },
        {
            "event_type": "ToolCallFinished",
            "tool_name": "read_file",
            "requests": 7,
            "input_tokens": 12_000,
            "cache_read_tokens": 9_600,
        },
        {
            "event_type": "ContextCompacted",
            "before_messages": 12,
            "after_messages": 5,
            "tokens_before": 12_600,
            "tokens_after": 6_400,
            "stages": [{"stage": "compact_keep_4", "tokens_saved": 6_200}],
        },
        {
            "event_type": "ToolCallFinished",
            "tool_name": "read_file",
            "requests": 13,
            "input_tokens": 20_000,
            "cache_read_tokens": 16_000,
        },
        {
            "event_type": "ContextCompacted",
            "before_messages": 12,
            "after_messages": 5,
            "tokens_before": 12_800,
            "tokens_after": 6_500,
            "stages": [{"stage": "compact_keep_4", "tokens_saved": 6_300}],
        },
        {
            "event_type": "AssistantReply",
            "text": "Done",
            "requests": 14,
            "input_tokens": 20_000,
            "output_tokens": 500,
            "cache_read_tokens": 16_000,
        },
    ]

    summary = analyze_trace(synthetic_events)
    assert summary.compactions == 3
    assert summary.requests_between_compactions == [5, 6]
    assert summary.cache_read_ratio == 0.8

    # Older trace without cache_read_tokens or compactions still loads cleanly
    old_summary = analyze_trace(
        [
            {"event_type": "TurnStarted", "prompt": "Hi", "agent_name": "build"},
            {"event_type": "AssistantReply", "text": "Hello", "requests": 1},
        ]
    )
    assert old_summary.requests_between_compactions == []
    assert old_summary.cache_read_ratio == 0.0

    # Multi-turn trace accumulates requests, tokens, compaction gaps, and cache ratio across turns
    multi_turn = [
        {"event_type": "TurnStarted", "prompt": "Turn 1", "agent_name": "build"},
        {
            "event_type": "ToolCallFinished",
            "tool_name": "read_file",
            "requests": 4,
            "input_tokens": 5_000,
            "output_tokens": 100,
            "cache_read_tokens": 1_000,
        },
        {"event_type": "ContextCompacted", "stages": []},
        {
            "event_type": "AssistantReply",
            "text": "T1 done",
            "requests": 7,
            "input_tokens": 10_000,
            "output_tokens": 200,
            "cache_read_tokens": 2_000,
        },
        {"event_type": "TurnStarted", "prompt": "Turn 2", "agent_name": "build"},
        {
            "event_type": "ToolCallFinished",
            "tool_name": "read_file",
            "requests": 7,
            "input_tokens": 8_000,
            "output_tokens": 150,
            "cache_read_tokens": 6_000,
        },
        {"event_type": "ContextCompacted", "stages": []},
        {
            "event_type": "AssistantReply",
            "text": "T2 done",
            "requests": 9,
            "input_tokens": 10_000,
            "output_tokens": 300,
            "cache_read_tokens": 8_000,
        },
    ]
    mt = analyze_trace(multi_turn)
    assert mt.requests == 16
    assert mt.input_tokens == 20_000
    assert mt.output_tokens == 500
    assert mt.cache_read_tokens == 10_000
    assert mt.cache_read_ratio == 0.5
    assert mt.requests_between_compactions == [10]


def test_step4_14_file_fake_model_run_lands_under_target_with_pin_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def read_chunk(idx: int) -> str:
        """Read a synthetic 6,000-char file chunk."""
        return f"chunk-{idx:02d}:\n" + ("a" * 6_000)

    agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        tools=[read_chunk],
        system_prompt="Read chunks and remember pinned rules.",
        policy=PermissionPolicy(auto_approve=True),
        max_steps=30,
    )

    step = 0
    saw_pin_at_end = False

    def fake_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step, saw_pin_at_end
        if step < 14:
            idx = step
            step += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_chunk",
                        args={"idx": idx},
                        tool_call_id=f"rc_{idx}",
                    )
                ]
            )
        joined = "\n".join(str(m) for m in messages)
        saw_pin_at_end = "KEEP-CACHE-77" in joined
        return ModelResponse(parts=[TextPart(content="All 14 chunks processed.")])

    agent._agent.model = FunctionModel(fake_model)
    runner = HarnessRunner(agent, max_context_tokens=12_000)
    assert agent.effective_compaction_target_tokens() == 7_200

    async def _run() -> list[object]:
        return [
            ev
            async for ev in runner.run_turn(
                "!PIN -> Always include KEEP-CACHE-77.\nRead 14 chunks."
            )
        ]

    events = asyncio.run(_run())
    errors = [e for e in events if isinstance(e, RunError)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    compactions = [e for e in events if isinstance(e, ContextCompacted)]

    assert errors == []
    assert len(replies) == 1
    assert len(compactions) >= 1
    for c in compactions:
        assert c.tokens_after <= 7_200
    assert saw_pin_at_end is True
    # Final history estimate is also well below trigger
    assert estimate_tokens([], overhead_tokens=0) == 0
