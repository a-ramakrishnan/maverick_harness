import asyncio
import json
from pathlib import Path

import pytest
from harbor.models.agent.context import AgentContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from benchmarks.harbor_agent import MaverickHarborAgent, extract_trace_summary
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.events import ToolCallFinished
from maverick_harness.harness.runner import HarnessRunner


def test_extract_trace_summary_returns_none_for_missing_trace(tmp_path: Path) -> None:
    assert extract_trace_summary(tmp_path / "does_not_exist.jsonl") is None


def test_extract_trace_summary_reads_cached_tokens_and_mid_run_timeout_trace(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "maverick_trace.jsonl"
    events = [
        {
            "event_type": "ToolCallFinished",
            "tool_name": "run_bash",
            "output_preview": "ok",
            "input_tokens": 50_000,
            "output_tokens": 1_200,
            "cache_read_tokens": 35_000,
            "requests": 10,
        }
    ]
    trace.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    summary = extract_trace_summary(trace)
    assert summary is not None
    assert summary["n_input_tokens"] == 50_000
    assert summary["n_output_tokens"] == 1_200
    assert summary["n_cache_tokens"] == 35_000
    assert summary["requests"] == 10
    assert summary["error_kind"] is None


def test_populate_context_post_run_sets_tokens_and_policy_refusal(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "maverick_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "event_type": "RunError",
                "message": "status_code: 400, code: 'cyber_policy' cybersecurity risk",
                "input_tokens": 1097,
                "output_tokens": 76,
                "cache_read_tokens": 500,
                "requests": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    adapter = MaverickHarborAgent(logs_dir=tmp_path, model_name="openai/gpt-6.1-terra")
    ctx = AgentContext()
    adapter.populate_context_post_run(ctx)

    assert ctx.n_input_tokens == 1097
    assert ctx.n_output_tokens == 76
    assert ctx.n_cache_tokens == 500
    assert ctx.metadata is not None
    assert ctx.metadata["error_kind"] == "policy_refusal"
    assert ctx.metadata["requests"] == 1


@pytest.mark.parametrize(
    ("message", "expected_kind"),
    [
        ("Reached max step limit (80).", "max_steps_exceeded"),
        ("Doom-loop detected: 'read_file' was called 3 times in a row.", "doom_loop"),
    ],
)
def test_extract_trace_summary_classifies_limit_and_doom_loop(
    tmp_path: Path, message: str, expected_kind: str
) -> None:
    trace = tmp_path / "maverick_trace.jsonl"
    trace.write_text(
        json.dumps({"event_type": "RunError", "message": message}) + "\n",
        encoding="utf-8",
    )
    summary = extract_trace_summary(trace)
    assert summary is not None
    assert summary["error_kind"] == expected_kind
    assert summary["n_input_tokens"] is None


def test_tool_call_finished_emits_running_usage_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")

    step = 0

    def fake_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "a.txt"},
                        tool_call_id="t1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    agent = CodingAgent(model_spec="openai:gpt-6.1-terra", read_only=True)
    agent._agent.model = FunctionModel(fake_model)
    runner = HarnessRunner(agent)

    async def collect() -> list:
        return [ev async for ev in runner.run_turn("Read a.txt")]

    events = asyncio.run(collect())
    finished = [e for e in events if isinstance(e, ToolCallFinished)]
    assert len(finished) == 1
    assert finished[0].requests >= 1
    assert finished[0].input_tokens > 0
    agent.close()
