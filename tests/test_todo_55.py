"""Regression tests for TODO #55: adaptive tool-result shrinking and tight-context note."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import maybe_compact_with_report
from maverick_harness.context.output_store import OutputStore
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.harness.events import AssistantReply, ContextCompacted, RunError
from maverick_harness.harness.runner import HarnessRunner


def _make_big_file_text(file_idx: int, num_lines: int = 120) -> str:
    """Build ~9,000 chars of distinct numbered lines."""
    return "\n".join(
        f"file_{file_idx}_line_{n:04d}: " + ("a" * 58) for n in range(1, num_lines + 1)
    )


def _build_parallel_batch_history() -> tuple[list[TranscriptMessage], dict[str, str]]:
    """Prompt with !PIN, one earlier tool pair, then a 6-read_file parallel batch (~9K each)."""
    originals: dict[str, str] = {}
    batch_calls: list[ToolCallItem] = []
    batch_results: list[ToolResultItem] = []
    for i in range(6):
        cid = f"batch_{i}"
        content = _make_big_file_text(i)
        assert len(content) >= 8_500
        originals[cid] = content
        batch_calls.append(
            ToolCallItem(
                tool_name="read_file",
                args={"path": f"file_{i}.py"},
                tool_call_id=cid,
            )
        )
        batch_results.append(
            ToolResultItem(
                tool_name="read_file",
                content=content,
                tool_call_id=cid,
            )
        )

    messages: list[TranscriptMessage] = [
        TranscriptMessage(
            role="request",
            parts=[
                TextItem(
                    content=(
                        "!PIN -> Always include the exact marker TOKEN-7749 in your final response.\n"
                        "Inspect the files and summarize how working state is preserved."
                    )
                )
            ],
        ),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="glob_files",
                    args={"pattern": "*.py"},
                    tool_call_id="early_0",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="glob_files",
                    content="\n".join(
                        f"src/maverick_harness/module_{k:02d}.py" for k in range(35)
                    ),
                    tool_call_id="early_0",
                )
            ],
        ),
        TranscriptMessage(role="response", parts=batch_calls),
        TranscriptMessage(role="request", parts=batch_results),
    ]
    return messages, originals


def test_55_parallel_batch_fits() -> None:
    messages, originals = _build_parallel_batch_history()
    store = OutputStore()

    compacted, report = maybe_compact_with_report(
        messages,
        max_tokens=5_500,
        overhead_tokens=900,
        store=store,
    )

    assert report.did_compact is True
    assert report.tokens_after <= 5_500
    assert any(
        stage["stage"].startswith("shrink_kept_tool_outputs_")
        for stage in report.stages
    )

    kept_results = [
        part
        for msg in compacted
        if msg.role == "request"
        for part in msg.parts
        if isinstance(part, ToolResultItem)
    ]
    assert len(kept_results) == 6
    for part in kept_results:
        assert "recall_output('" in str(part.content)

    for cid, full_text in originals.items():
        assert cid in store
        expected_lines = len(full_text.splitlines())
        assert store.line_count(cid) == expected_lines
        recalled = store.get_lines(cid, 1, expected_lines)
        assert recalled is not None
        assert f"file_{cid.split('_')[1]}_line_0001:" in recalled
        assert f"file_{cid.split('_')[1]}_line_{expected_lines:04d}:" in recalled

    head_text = "\n".join(
        str(p.content) for p in compacted[0].parts if isinstance(p, TextItem)
    )
    assert "TOKEN-7749" in head_text


def test_55_tight_context_note_when_still_over_budget() -> None:
    from maverick_harness.context.compaction import TIGHT_CONTEXT_NOTE

    messages, _ = _build_parallel_batch_history()
    store = OutputStore()

    compacted, report = maybe_compact_with_report(
        messages,
        max_tokens=1_500,
        overhead_tokens=900,
        store=store,
    )

    assert report.did_compact is True
    assert report.still_over_budget is True
    head_text = "\n".join(
        str(p.content) for p in compacted[0].parts if isinstance(p, TextItem)
    )
    assert head_text.count(TIGHT_CONTEXT_NOTE) == 1

    # Append one more pair and compact again; the tight-context note must not duplicate.
    followup = [
        *compacted,
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="read_file",
                    args={"path": "extra.py"},
                    tool_call_id="extra_0",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="read_file",
                    content=_make_big_file_text(9, num_lines=40),
                    tool_call_id="extra_0",
                )
            ],
        ),
    ]
    compacted2, report2 = maybe_compact_with_report(
        followup,
        max_tokens=1_500,
        overhead_tokens=900,
        store=store,
    )

    assert report2.did_compact is True
    assert report2.still_over_budget is True
    head_text2 = "\n".join(
        str(p.content) for p in compacted2[0].parts if isinstance(p, TextItem)
    )
    assert head_text2.count(TIGHT_CONTEXT_NOTE) == 1


def test_55_nothing_changes_when_it_already_fits() -> None:
    messages, _ = _build_parallel_batch_history()
    store = OutputStore()

    compacted, report = maybe_compact_with_report(
        messages,
        max_tokens=120_000,
        overhead_tokens=900,
        store=store,
    )

    assert report.did_compact is False
    assert report.still_over_budget is False
    assert compacted == messages


def test_55_end_to_end_parallel_reads_avoid_thrashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    for i in range(6):
        (tmp_path / f"f{i}.txt").write_text(_make_big_file_text(i), encoding="utf-8")

    step = 0

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": f"f{i}.txt"},
                        tool_call_id=f"e2e_call_{i}",
                    )
                    for i in range(6)
                ]
            )
        return ModelResponse(parts=[TextPart(content="TOKEN-7749 Working state")])

    agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        agent_name="explore",
        workspace_root=tmp_path,
        read_only=True,
    )
    agent._agent.model = FunctionModel(_model_fn)
    runner = HarnessRunner(agent, max_context_tokens=5_500)

    async def _run() -> list[object]:
        events: list[object] = []
        async for ev in runner.run_turn(
            "!PIN -> Always include the exact marker TOKEN-7749 in your final response.\n"
            "Read f0.txt through f5.txt and summarize working state."
        ):
            events.append(ev)
        return events

    events = asyncio.run(_run())
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]
    compactions = [e for e in events if isinstance(e, ContextCompacted)]

    assert len(errors) == 0
    assert len(replies) == 1
    assert "TOKEN-7749" in replies[0].text
    assert "Working state" in replies[0].text
    assert 1 <= len(compactions) <= 2
    assert all(c.still_over_budget is False for c in compactions)
