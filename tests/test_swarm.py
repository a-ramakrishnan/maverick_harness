import asyncio
import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask, load_swarm_tasks


def test_swarm_runs_tasks_in_parallel_with_traces_and_preserves_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def make_fake_agent(task: SwarmTask) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[],
            system_prompt="Echo task.",
            agent_name=task.agent_name,
        )
        agent._agent.model = FunctionModel(
            lambda _m, _i, tid=task.id: ModelResponse(
                parts=[TextPart(content=f"Done:{tid}")]
            )
        )
        return agent

    traces_dir = tmp_path / "swarm_traces"
    swarm = SwarmRunner(
        max_concurrency=2,
        traces_dir=traces_dir,
        agent_factory=make_fake_agent,
    )
    tasks = [
        SwarmTask(id="t1", prompt="Analyze AAPL"),
        SwarmTask(id="t2", prompt="Analyze MSFT"),
        SwarmTask(id="t3", prompt="Analyze GOOG"),
    ]

    report = asyncio.run(swarm.run_all(tasks))

    assert [r.task_id for r in report.results] == ["t1", "t2", "t3"]
    assert report.succeeded == 3
    assert report.failed == 0
    assert report.total_requests == 3
    assert [r.output for r in report.results] == ["Done:t1", "Done:t2", "Done:t3"]

    for tid in ("t1", "t2", "t3"):
        trace_file = traces_dir / f"{tid}.jsonl"
        assert trace_file.exists()
        events = [json.loads(ln) for ln in trace_file.read_text().splitlines()]
        assert events[-1]["event_type"] == "AssistantReply"


def test_swarm_isolates_failures_so_other_workers_succeed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def make_fake_agent(task: SwarmTask) -> CodingAgent:
        if task.id == "bad":
            raise RuntimeError("Worker init exploded")
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[],
            system_prompt="Echo task.",
        )

        def model_fn(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart(content=f"OK:{task.id}")])

        agent._agent.model = FunctionModel(model_fn)
        return agent

    swarm = SwarmRunner(max_concurrency=3, agent_factory=make_fake_agent)
    tasks = [
        SwarmTask(id="ok1", prompt="Task 1"),
        SwarmTask(id="bad", prompt="Task 2"),
        SwarmTask(id="ok2", prompt="Task 3"),
    ]

    report = asyncio.run(swarm.run_all(tasks))
    assert report.succeeded == 2
    assert report.failed == 1
    by_id = {r.task_id: r for r in report.results}
    assert by_id["ok1"].status == "ok"
    assert by_id["ok2"].status == "ok"
    assert by_id["bad"].status == "error"
    assert "Worker init exploded" in by_id["bad"].error


def test_swarm_respects_max_concurrency_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    active = 0
    peak = 0

    async def slow_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return ModelResponse(parts=[TextPart(content="ok")])

    def make_fake_agent(_task: SwarmTask) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="x"
        )
        agent._agent.model = FunctionModel(slow_model)
        return agent

    swarm = SwarmRunner(max_concurrency=2, agent_factory=make_fake_agent)
    tasks = [SwarmTask(id=f"w{i}", prompt="go") for i in range(5)]
    report = asyncio.run(swarm.run_all(tasks))

    assert report.succeeded == 5
    assert peak == 2, f"Expected peak concurrency 2, observed {peak}"


def test_load_swarm_tasks_parses_and_validates_json(tmp_path: Path) -> None:
    good = tmp_path / "tasks.json"
    good.write_text(
        json.dumps([{"id": "a1", "prompt": "Check files", "agent_name": "explore"}]),
        encoding="utf-8",
    )
    tasks = load_swarm_tasks(good)
    assert len(tasks) == 1
    assert tasks[0].id == "a1"
    assert tasks[0].agent_name == "explore"

    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(TypeError, match="Expected a JSON list"):
        load_swarm_tasks(bad)


def test_swarm_counts_usage_when_task_hits_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task hitting its 5-step limit must still report all 5 requests in SwarmReport."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / "f.txt").write_text("hi\n", encoding="utf-8")

    step = 0

    def looping_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="read_file",
                    args={"path": "f.txt", "start_line": 1, "end_line": step},
                    tool_call_id=f"c_{step}",
                )
            ]
        )

    def make_agent(task: SwarmTask) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            read_only=True,
            max_steps=task.max_steps or 5,
        )
        agent._agent.model = FunctionModel(looping_model)
        return agent

    swarm = SwarmRunner(max_concurrency=1, agent_factory=make_agent)
    report = asyncio.run(
        swarm.run_all([SwarmTask(id="lim", prompt="loop", max_steps=5)])
    )

    assert report.failed == 1
    assert report.results[0].status == "error"
    assert report.results[0].requests == 5
    assert report.total_requests == 5


def test_swarm_rejects_duplicate_and_unsafe_task_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid task id"):
        SwarmTask(id="../escape", prompt="bad")
    with pytest.raises(ValueError, match="Invalid task id"):
        SwarmTask(id="a/b", prompt="bad")

    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        json.dumps([{"id": "dup", "prompt": "one"}, {"id": "dup", "prompt": "two"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate swarm task id: 'dup'"):
        load_swarm_tasks(dup_file)
