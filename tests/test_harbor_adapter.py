import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("harbor")

from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory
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


def test_populate_context_post_run_writes_valid_atif_trajectory(tmp_path: Path) -> None:

    logs_dir = tmp_path / "trial-123" / "agent"
    logs_dir.mkdir(parents=True)
    trace = logs_dir / "maverick_trace.jsonl"
    long_delegate = "Subagent report: " + ("a" * 260)
    events = [
        {
            "ts": "2026-12-08T00:00:00+00:00",
            "event_type": "TurnStarted",
            "prompt": "Fix the bug in app.py",
            "agent_name": "build",
        },
        {
            "ts": "2026-12-08T00:00:01+00:00",
            "event_type": "ToolCallStarted",
            "tool_name": "delegate_task",
            "args": json.dumps({"agent_name": "explore", "task": "Find app.py"}),
        },
        {
            "ts": "2026-12-08T00:00:02+00:00",
            "event_type": "ToolCallFinished",
            "tool_name": "delegate_task",
            "output_preview": long_delegate[:200] + "...",
            "full_output": long_delegate,
            "input_tokens": 12_000,
            "output_tokens": 500,
            "cache_read_tokens": 9_000,
            "requests": 2,
        },
        {
            "ts": "2026-12-08T00:00:03+00:00",
            "event_type": "ContextCompacted",
            "before_messages": 20,
            "after_messages": 8,
            "tokens_before": 125_000,
            "tokens_after": 15_000,
        },
        {
            "ts": "2026-12-08T00:00:04+00:00",
            "event_type": "AssistantReply",
            "text": "Fixed app.py and verified tests pass.",
            "input_tokens": 15_000,
            "output_tokens": 800,
            "cache_read_tokens": 11_000,
            "requests": 3,
        },
    ]
    trace.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    adapter = MaverickHarborAgent(logs_dir=logs_dir, model_name="openai/gpt-6.1-terra")
    ctx = AgentContext()
    adapter.populate_context_post_run(ctx)

    traj_file = logs_dir / "trajectory.json"
    assert traj_file.exists()
    traj = Trajectory.model_validate_json(traj_file.read_text(encoding="utf-8"))
    assert traj.session_id == "trial-123"
    assert traj.agent.name == "maverick-harness"
    assert len(traj.steps) == 4
    assert traj.steps[0].source == "user"
    assert traj.steps[1].tool_calls is not None
    assert traj.steps[1].tool_calls[0].function_name == "delegate_task"
    assert traj.steps[1].observation is not None
    assert traj.steps[1].observation.results[0].content == long_delegate
    assert traj.steps[2].source == "system"
    assert traj.steps[3].message == "Fixed app.py and verified tests pass."
    assert traj.final_metrics is not None
    assert traj.final_metrics.total_prompt_tokens == 15_000
    assert traj.final_metrics.total_cached_tokens == 11_000


def test_harbor_resolve_model_spec_handles_ollama_tags_and_forwards_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("benchmarks.harbor_agent.load_dotenv", lambda *_a, **_kw: False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")

    adapter = MaverickHarborAgent(logs_dir=tmp_path, model_name="ollama/qwen3.5:4b")
    assert adapter._resolve_model_spec() == "ollama:qwen3.5:4b"
    assert (
        MaverickHarborAgent(
            logs_dir=tmp_path, model_name="ollama:qwen3.5:4b"
        )._resolve_model_spec()
        == "ollama:qwen3.5:4b"
    )
    assert (
        MaverickHarborAgent(
            logs_dir=tmp_path, model_name="openrouter/anthropic/claude-sonnet-4"
        )._resolve_model_spec()
        == "openrouter:anthropic/claude-sonnet-4"
    )

    assert (
        MaverickHarborAgent(
            logs_dir=tmp_path, model_name="anthropic/claude-sonnet-4-5"
        )._resolve_model_spec()
        == "anthropic:claude-sonnet-4-5"
    )
    with pytest.raises(ValueError, match="Unsupported provider"):
        MaverickHarborAgent(
            logs_dir=tmp_path, model_name="cohere/command-r"
        )._resolve_model_spec()
    with pytest.raises(ValueError, match="Invalid model"):
        MaverickHarborAgent(
            logs_dir=tmp_path, model_name="qwen3.5:4b"
        )._resolve_model_spec()

    captured_env: dict[str, str] = {}

    class _FakeEnv:
        async def exec(
            self, _cmd: str, env: dict[str, str] | None = None, **_kw: object
        ) -> None:
            if env:
                captured_env.update(env)

    asyncio.run(adapter.run("Say hi", _FakeEnv(), AgentContext()))  # type: ignore[arg-type]
    assert captured_env["OLLAMA_BASE_URL"] == "http://host.docker.internal:11434/v1"
    assert captured_env["OLLAMA_NUM_CTX"] == "16384"
    assert "OPENAI_API_KEY" not in captured_env
    assert "OPENROUTER_API_KEY" not in captured_env
