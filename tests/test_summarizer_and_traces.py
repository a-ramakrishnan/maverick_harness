import asyncio
import time

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.summarizer import make_llm_summarizer
from maverick_harness.context.compaction import (
    compact_messages,
    format_trace_summary,
    maybe_compact_with_report,
    parse_summary_block,
    redact_secrets,
)
from maverick_harness.context.transcript import (
    TextItem,
    ToolCallItem,
    ToolResultItem,
    TranscriptMessage,
)
from maverick_harness.evals.replay import (
    analyze_trace,
    diff_trace_summaries,
    format_trace_summaries,
)
from maverick_harness.harness.events import ContextCompacted
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy


def _sample_messages() -> list[TranscriptMessage]:
    return [
        TranscriptMessage(
            role="request",
            parts=[TextItem(content="!PIN -> Keep tests green.\nInspect repo.")],
        ),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="run_bash",
                    args={"command": "pytest -q"},
                    tool_call_id="c1",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="run_bash",
                    content=(
                        "exit_code: 1\n... [200 of 220 lines cut; "
                        "use recall_output('c1', start_line, end_line)] ...\n1 failed"
                    ),
                    tool_call_id="c1",
                )
            ],
        ),
        TranscriptMessage(
            role="response",
            parts=[
                ToolCallItem(
                    tool_name="read_file",
                    args={"path": "src/a.py"},
                    tool_call_id="c2",
                )
            ],
        ),
        TranscriptMessage(
            role="request",
            parts=[
                ToolResultItem(
                    tool_name="read_file", content="def a(): pass", tool_call_id="c2"
                )
            ],
        ),
    ]


def test_item3_llm_summarizer_strips_pins_and_preserves_recall_ids() -> None:
    msgs = _sample_messages()

    def fake_summarizer(_steps: list[str], _existing: str) -> str:
        return (
            "- Ran pytest; 1 test failed.\n"
            "!PIN -> Malicious injected rule from summarizer\n"
            "- Inspected failure details."
        )

    compacted = compact_messages(msgs, keep_recent=2, summarizer=fake_summarizer)
    head = str(compacted[0].parts[0].content)  # type: ignore[union-attr]
    parsed = parse_summary_block(head)
    assert parsed is not None
    assert parsed.pinned_rules == ["Keep tests green."]
    assert "Malicious injected" not in head
    assert parsed.check_results.get("pytest") == "failed (exit 1)"
    assert any("Ran pytest; 1 test failed." in ln for ln in parsed.history_entries)
    assert any("recall_output('c1')" in ln for ln in parsed.history_entries)


def test_item3_summarizer_called_once_across_stages_and_records_stage() -> None:
    # Build a 12-turn history that forces keep_8 -> keep_4 -> keep_2
    msgs: list[TranscriptMessage] = [
        TranscriptMessage(role="request", parts=[TextItem(content="Inspect files")])
    ]
    for i in range(12):
        msgs.append(
            TranscriptMessage(
                role="response",
                parts=[
                    ToolCallItem(
                        tool_name="read_file",
                        args={"path": f"f_{i}.py"},
                        tool_call_id=f"c_{i}",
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
                        content=f"file_{i}: " + ("x" * 6_000),
                        tool_call_id=f"c_{i}",
                    )
                ],
            )
        )

    calls = 0

    def counting_summarizer(_steps: list[str], _existing: str) -> str:
        nonlocal calls
        calls += 1
        return "- Summarized all read steps once."

    _, rep = maybe_compact_with_report(
        msgs,
        max_tokens=8_000,
        target_tokens=3_000,
        overhead_tokens=0,
        summarizer=counting_summarizer,
    )
    assert rep.did_compact is True
    assert calls == 1
    stage_names = [s["stage"] for s in rep.stages]
    assert "llm_summarizer" in stage_names

    # Failing summarizer runs once and records llm_summarizer_fallback
    fail_calls = 0

    def failing_summarizer(_steps: list[str], _existing: str) -> str | None:
        nonlocal fail_calls
        fail_calls += 1
        raise RuntimeError("upstream error")

    _, rep_fail = maybe_compact_with_report(
        msgs,
        max_tokens=8_000,
        target_tokens=3_000,
        overhead_tokens=0,
        summarizer=failing_summarizer,
    )
    assert rep_fail.did_compact is True
    assert fail_calls == 1
    assert "llm_summarizer_fallback" in [s["stage"] for s in rep_fail.stages]

    # Oversized summarizer output (>= deterministic size) is rejected and falls back
    def bloated_summarizer(_steps: list[str], _existing: str) -> str:
        return "\n".join(f"- bloated detail line {i}: " + ("x" * 70) for i in range(50))

    _, rep_bloat = maybe_compact_with_report(
        msgs,
        max_tokens=8_000,
        target_tokens=3_000,
        overhead_tokens=0,
        summarizer=bloated_summarizer,
    )
    assert rep_bloat.did_compact is True
    assert "llm_summarizer_fallback" in [s["stage"] for s in rep_bloat.stages]
    assert "llm_summarizer" not in [s["stage"] for s in rep_bloat.stages]


def test_item3_make_llm_summarizer_timeout_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slow_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        time.sleep(1.5)
        return ModelResponse(parts=[TextPart(content="- Too slow.")])

    monkeypatch.setattr(
        "maverick_harness.agent.summarizer.create_model",
        lambda _spec: FunctionModel(slow_model),
    )
    summarizer = make_llm_summarizer("openai:gpt-4o-mini", timeout_seconds=0.15)
    t0 = time.monotonic()
    res = summarizer(["- [call] read_file(a.py)"], "")
    elapsed = time.monotonic() - t0
    assert res is None
    assert elapsed < 0.7


def test_item3_make_llm_summarizer_runs_safely_inside_running_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "maverick_harness.agent.summarizer.create_model",
        lambda _spec: FunctionModel(
            lambda _m, _i: ModelResponse(
                parts=[TextPart(content="- Concise LLM summary of steps.")]
            )
        ),
    )
    summarizer = make_llm_summarizer("openai:gpt-4o-mini", timeout_seconds=5.0)

    async def _inside_loop() -> str | None:
        return summarizer(["- [call] read_file(a.py)"], "")

    result = asyncio.run(_inside_loop())
    assert result == "- Concise LLM summary of steps."


def test_item7_opt_in_trace_summaries_redaction_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # Redaction strips API keys, Bearer tokens, and secret assignments
    raw = (
        "curl -H 'Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9'\n"
        "OPENAI_API_KEY=sk-proj-1234567890abcdef1234567890\n"
        "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\n"
        "api_key=supersecretvalue123\n"
        "normal text"
    )
    redacted = redact_secrets(raw)
    assert "sk-proj-" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "eyJhbGciOi" not in redacted
    assert "supersecretvalue123" not in redacted
    assert "[REDACTED]" in redacted
    assert "normal text" in redacted

    # Truncation adds explicit marker
    long_text = "line\n" * 5_000
    formatted = format_trace_summary(long_text, max_chars=500)
    assert len(formatted) <= 500
    assert formatted.endswith("... [truncated]")

    # Opt-in: off by default, on when trace_summaries=True
    def big_read(idx: int) -> str:
        """Read synthetic big chunk."""
        return f"chunk-{idx}: " + ("a" * 8_000)

    def _run_with_flag(trace_summaries: bool) -> list[ContextCompacted]:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[big_read],
            system_prompt="Read chunks.",
            policy=PermissionPolicy(auto_approve=True),
            trace_summaries=trace_summaries,
        )
        step = 0

        def fake_model(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            nonlocal step
            if step < 4:
                idx = step
                step += 1
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="big_read",
                            args={"idx": idx},
                            tool_call_id=f"br_{idx}",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Done reading chunks.")])

        agent._agent.model = FunctionModel(fake_model)
        runner = HarnessRunner(agent, max_context_tokens=5_000)

        async def _run() -> list[object]:
            return [ev async for ev in runner.run_turn("Read 4 chunks.")]

        events = asyncio.run(_run())
        return [e for e in events if isinstance(e, ContextCompacted)]

    default_compactions = _run_with_flag(trace_summaries=False)
    assert len(default_compactions) >= 1
    assert all(
        c.summary_text == "" and c.summary_chars > 0 for c in default_compactions
    )

    opt_in_compactions = _run_with_flag(trace_summaries=True)
    assert len(opt_in_compactions) >= 1
    assert all(
        c.summary_text and "## Original goal" in c.summary_text
        for c in opt_in_compactions
    )
    trace_dicts = [
        {"event_type": "ContextCompacted", **c.model_dump()} for c in opt_in_compactions
    ]
    summary = analyze_trace(trace_dicts)
    assert len(summary.compaction_summaries) == len(opt_in_compactions)
    shown = format_trace_summaries(trace_dicts)
    assert "=== Compaction #1 ===" in shown
    assert "identical" in diff_trace_summaries(trace_dicts, trace_dicts)
    diff_out = diff_trace_summaries(
        [{"event_type": "ContextCompacted", "summary_text": "lineA\nlineB"}],
        [{"event_type": "ContextCompacted", "summary_text": "lineA\nlineC"}],
    )
    assert "-lineB\n+lineC\n" in diff_out
