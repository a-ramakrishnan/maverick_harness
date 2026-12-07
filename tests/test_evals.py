import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.evals.runner import (
    CheckResult,
    EvalCase,
    EvalRunner,
    grade_case,
    load_eval_suite,
)
from maverick_harness.harness.swarm import SwarmTask, SwarmTaskResult


def test_grade_case_partial_and_full_checks(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("ok", encoding="utf-8")
    case = EvalCase(
        id="c1",
        prompt="Report status",
        must_contain=["revenue", "12.5%"],
        must_not_contain=["hallucinated"],
        regex_match=[r"\d+\.\d+%"],
        expected_files=["out.txt"],
    )

    good = SwarmTaskResult(
        task_id="c1",
        agent_name="explore",
        status="ok",
        output="Q4 revenue grew 12.5% YoY.",
    )
    res_ok = grade_case(case, good, workspace=tmp_path)
    assert res_ok.passed is True
    assert res_ok.score == 1.0

    partial = SwarmTaskResult(
        task_id="c1",
        agent_name="explore",
        status="ok",
        output="Revenue was flat.",
    )
    res_part = grade_case(case, partial, workspace=tmp_path)
    assert res_part.passed is False
    assert 0.0 < res_part.score < 1.0


def test_eval_runner_end_to_end_with_custom_grader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def fake_factory(task: SwarmTask) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="eval"
        )
        reply = "PASS_TOKEN 42" if task.id == "e1" else "WRONG_ANSWER"
        agent._agent.model = FunctionModel(
            lambda _m, _i, text=reply: ModelResponse(parts=[TextPart(content=text)])
        )
        return agent

    def custom(_case: EvalCase, res: SwarmTaskResult) -> list[CheckResult]:
        return [CheckResult(name="non_empty", passed=bool(res.output.strip()))]

    runner = EvalRunner(
        suite_name="unit-suite",
        max_concurrency=2,
        workspace=tmp_path,
        agent_factory=fake_factory,
        custom_grader=custom,
    )
    cases = [
        EvalCase(
            id="e1", prompt="p1", must_contain=["PASS_TOKEN"], regex_match=[r"\b42\b"]
        ),
        EvalCase(id="e2", prompt="p2", must_contain=["PASS_TOKEN"]),
    ]
    report = asyncio.run(runner.run(cases))

    assert report.total == 2
    assert report.passed_count == 1
    assert report.pass_rate == 0.5
    assert report.mean_score > 0.5
    assert report.total_requests == 2


def test_load_eval_suite_rejects_duplicates_and_non_list(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"id": "x"}', encoding="utf-8")
    with pytest.raises(TypeError, match="Expected a JSON list"):
        load_eval_suite(bad)

    dup = tmp_path / "dup.json"
    dup.write_text(
        json.dumps([{"id": "d1", "prompt": "a"}, {"id": "d1", "prompt": "b"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate eval case id: 'd1'"):
        load_eval_suite(dup)


def test_eval_case_rejects_unsafe_id_and_bad_regex() -> None:
    with pytest.raises(ValueError, match="Invalid eval case id"):
        EvalCase(id="../escape", prompt="bad")
    with pytest.raises(ValueError, match="Invalid regex"):
        EvalCase(id="bad-re", prompt="bad", regex_match=["[unclosed"])


def test_grade_case_handles_verify_command_timeout_and_escape_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="sleep 99", timeout=60)

    monkeypatch.setattr("maverick_harness.evals.runner.subprocess.run", fake_timeout)
    case = EvalCase(
        id="slow",
        prompt="run",
        expected_files=["../outside.txt"],
        verify_command="sleep 99",
    )
    res = grade_case(
        case,
        SwarmTaskResult(
            task_id="slow", agent_name="explore", status="ok", output="done"
        ),
        workspace=tmp_path,
    )
    assert res.passed is False
    details = {c.name: c.detail for c in res.checks}
    assert "escapes workspace" in details["file_exists:../outside.txt"]
    assert "timed out" in details["verify_command"]


def test_eval_report_labels_mixed_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def fake_factory(task: SwarmTask) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra", tools=[], system_prompt="eval"
        )
        agent._agent.model = FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="OK")])
        )
        return agent

    runner = EvalRunner(
        default_model="openai:gpt-6.1-terra", agent_factory=fake_factory
    )
    report = asyncio.run(
        runner.run(
            [
                EvalCase(id="m1", prompt="p1", must_contain=["OK"]),
                EvalCase(
                    id="m2",
                    prompt="p2",
                    model_spec="openrouter:anthropic/claude-sonnet-4",
                    must_contain=["OK"],
                ),
            ]
        )
    )
    assert report.model_spec == "mixed"
    assert [r.model_spec for r in report.results] == [
        "openai:gpt-6.1-terra",
        "openrouter:anthropic/claude-sonnet-4",
    ]
