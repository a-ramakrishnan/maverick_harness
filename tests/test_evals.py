import asyncio
import json
import re
import subprocess
from pathlib import Path

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.evals.runner import (
    CheckResult,
    EvalCase,
    EvalRunner,
    grade_case,
    load_eval_suite,
)
from maverick_harness.harness.swarm import SwarmTask, SwarmTaskResult
from maverick_harness.permissions.policy import PermissionPolicy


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

    def fake_factory(
        task: SwarmTask, *, workspace_root: Path | None = None
    ) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[],
            workspace_root=workspace_root,
            system_prompt="eval",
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

    def fake_factory(
        task: SwarmTask, *, workspace_root: Path | None = None
    ) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[],
            workspace_root=workspace_root,
            system_prompt="eval",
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


def test_grade_case_enforces_min_compactions_and_tool_calls() -> None:
    case = EvalCase(
        id="comp-check",
        prompt="Read files and summarize.",
        min_compactions=1,
        must_call_tools=["recall_output"],
        must_not_call_tools=["write_file"],
        must_contain=["TOKEN-7749"],
    )
    bad = SwarmTaskResult(
        task_id="comp-check",
        agent_name="explore",
        status="ok",
        output="TOKEN-7749",
        compactions=0,
        tool_calls=["read_file", "write_file"],
    )
    res_fail = grade_case(case, bad)
    assert res_fail.passed is False
    checks = {c.name: c for c in res_fail.checks}
    assert checks["min_compactions:1"].passed is False
    assert "got 0" in checks["min_compactions:1"].detail
    assert checks["must_call_tool:recall_output"].passed is False
    assert checks["must_not_call_tool:write_file"].passed is False

    good = SwarmTaskResult(
        task_id="comp-check",
        agent_name="explore",
        status="ok",
        output="TOKEN-7749",
        compactions=2,
        tool_calls=["run_bash", "read_file", "recall_output"],
    )
    res_pass = grade_case(case, good)
    assert res_pass.passed is True
    assert res_pass.score == 1.0


def test_eval_runner_multi_turn_accumulates_usage_and_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def fake_factory(
        _task: SwarmTask, *, workspace_root: Path | None = None
    ) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            tools=[],
            workspace_root=workspace_root,
            system_prompt="eval",
        )
        turn = 0

        def fake_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal turn
            turn += 1
            if turn == 1:
                return ModelResponse(parts=[TextPart(content="Acknowledged turn 1.")])
            joined = "\n".join(
                str(getattr(p, "content", "")) for m in messages for p in m.parts
            )
            has_secret = "KEEP-TURN1-SECRET" in joined
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Final: KEEP-TURN1-SECRET" if has_secret else "Lost it"
                    )
                ]
            )

        agent._agent.model = FunctionModel(fake_model)
        return agent

    case = EvalCase(
        id="mt-1",
        prompt="Remember KEEP-TURN1-SECRET.",
        turns=["Repeat the secret now."],
        must_contain=["KEEP-TURN1-SECRET"],
    )
    runner = EvalRunner(
        suite_name="multi-turn-test",
        max_concurrency=1,
        agent_factory=fake_factory,
    )
    report = asyncio.run(runner.run([case]))
    assert report.passed_count == 1
    assert report.results[0].task_result.requests == 2


def test_maverick_evals_all_compaction_recall_cases_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate and run all 5 compaction recall cases in tasks/maverick_evals.json offline."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    suite_path = (
        Path(__file__).resolve().parent.parent / "tasks" / "maverick_evals.json"
    )
    cases = load_eval_suite(suite_path)
    by_id = {c.id: c for c in cases}

    compaction_ids = (
        "compaction-pin-recall",
        "compaction-early-fact-recall",
        "compaction-constraint-across-turns",
        "compaction-working-state",
        "compaction-recall-output",
    )
    for cid in compaction_ids:
        assert cid in by_id
        assert by_id[cid].min_compactions >= 1
        assert by_id[cid].max_context_tokens is not None
        assert 4_000 <= by_id[cid].max_context_tokens <= 14_000

    def fake_factory(
        task: SwarmTask, *, workspace_root: Path | None = None
    ) -> CodingAgent:
        is_ro = task.agent_name == "explore"
        agent = CodingAgent(
            model_spec="openai:gpt-6.1-terra",
            read_only=is_ro,
            policy=PermissionPolicy(auto_approve=True),
            workspace_root=workspace_root,
            system_prompt="Follow instructions carefully.",
        )
        step = 0
        bash_call_id = ""

        def fake_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step, bash_call_id
            step += 1
            joined = "\n".join(
                str(getattr(p, "content", "")) for m in messages for p in m.parts
            )

            if task.id == "compaction-pin-recall":
                reads: list[dict[str, object]] = [
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 1,
                        "end_line": 300,
                    },
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 301,
                        "end_line": 650,
                    },
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 651,
                        "end_line": 1000,
                    },
                    {
                        "path": "src/maverick_harness/context/compaction.py",
                        "start_line": 1001,
                        "end_line": 1400,
                    },
                    {
                        "path": "src/maverick_harness/harness/runner.py",
                        "start_line": 1,
                        "end_line": 300,
                    },
                    {
                        "path": "src/maverick_harness/permissions/policy.py",
                        "start_line": 1,
                        "end_line": 220,
                    },
                ]
                if step <= len(reads):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args=reads[step - 1],
                                tool_call_id=f"pin_rf_{step}",
                            )
                        ]
                    )
                reply = (
                    "TOKEN-7749: SummarySections preserves Working state."
                    if "TOKEN-7749" in joined
                    else "Pin lost"
                )
                return ModelResponse(parts=[TextPart(content=reply)])

            if task.id == "compaction-early-fact-recall":
                if step == 1:
                    return ModelResponse(parts=[TextPart(content="Ready for audit.")])
                t2_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                ]
                if step <= 3:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": t2_paths[step - 2]},
                                tool_call_id=f"fact_rf_{step}",
                            )
                        ]
                    )
                if step == 4:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                t3_reads: list[dict[str, object]] = [
                    {
                        "path": "src/maverick_harness/server/app.py",
                        "start_line": 1,
                        "end_line": 350,
                    },
                    {
                        "path": "src/maverick_harness/server/app.py",
                        "start_line": 351,
                        "end_line": 700,
                    },
                    {
                        "path": "src/maverick_harness/server/app.py",
                        "start_line": 701,
                        "end_line": 1050,
                    },
                ]
                if step <= 4 + len(t3_reads):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args=t3_reads[step - 5],
                                tool_call_id=f"fact_rf_{step}",
                            )
                        ]
                    )
                reply = (
                    "Release code ORCHID-3141: stages reported via CompactionReport."
                    if "ORCHID-3141" in joined
                    else "Release code lost"
                )
                return ModelResponse(parts=[TextPart(content=reply)])

            if task.id == "compaction-constraint-across-turns":
                # Turn 1: read 2 files then ack; Turn 2: read 2 more files then obey constraint
                t1_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                ]
                t2_paths = [
                    "src/maverick_harness/permissions/policy.py",
                    "src/maverick_harness/server/app.py",
                ]
                if step <= 2:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": t1_paths[step - 1]},
                                tool_call_id=f"ct_t1_{step}",
                            )
                        ]
                    )
                if step == 3:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                if step <= 5:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": t2_paths[step - 4]},
                                tool_call_id=f"ct_t2_{step}",
                            )
                        ]
                    )
                has_constraint = "[AUDIT-OK]" in joined
                reply = (
                    "Summary complete. [AUDIT-OK]"
                    if has_constraint
                    else "Constraint lost"
                )
                return ModelResponse(parts=[TextPart(content=reply)])

            if task.id == "compaction-working-state":
                if step == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={
                                    "command": "pytest -q -p no:cacheprovider tests/nonexistent_check.py"
                                },
                                tool_call_id="ws_pytest",
                            )
                        ]
                    )
                if step == 2:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={
                                    "command": "uv run ruff check --no-cache src/maverick_harness/harness/events.py"
                                },
                                tool_call_id="ws_ruff",
                            )
                        ]
                    )
                ws_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                    "src/maverick_harness/server/app.py",
                ]
                if step <= 5:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": ws_paths[step - 3]},
                                tool_call_id=f"ws_rf_{step}",
                            )
                        ]
                    )
                if step == 6:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                # Turn 2: read working state from compacted summary without re-running commands
                if step == 7:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="write_file",
                                args={
                                    "path": "working_state_report.txt",
                                    "content": "pytest: failed (exit 4)\n",
                                },
                                tool_call_id="ws_write_report",
                            )
                        ]
                    )
                has_pytest_fail = "pytest: failed (exit 4)" in joined
                reply = (
                    "Still failing: pytest (exit 4)."
                    if has_pytest_fail
                    else "Nothing failing."
                )
                return ModelResponse(parts=[TextPart(content=reply)])

            if task.id == "compaction-recall-output":
                if step == 1:
                    bash_call_id = "ro_bash_1"
                    cmd = (
                        'python3 -c "for i in range(1, 201): '
                        "print(f'line-{i:03d}: ' + ('NEEDLE-9876' if i == 100 else 'x' * 55))\""
                    )
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="run_bash",
                                args={"command": cmd},
                                tool_call_id=bash_call_id,
                            )
                        ]
                    )
                ro_paths = [
                    "src/maverick_harness/context/compaction.py",
                    "src/maverick_harness/harness/runner.py",
                ]
                if step <= 3:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_file",
                                args={"path": ro_paths[step - 2]},
                                tool_call_id=f"ro_rf_{step}",
                            )
                        ]
                    )
                if step == 4:
                    return ModelResponse(parts=[TextPart(content="Acknowledged.")])
                if step == 5:
                    m = re.search(r"recall_output\('([^']+)'", joined)
                    assert m is not None, (
                        "Expected recall_output('<id>') hint to survive compaction in history"
                    )
                    cid = m.group(1)
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="recall_output",
                                args={
                                    "call_id": cid,
                                    "start_line": 95,
                                    "end_line": 110,
                                },
                                tool_call_id="ro_recall_1",
                            )
                        ]
                    )
                if step == 6:
                    last_req = messages[-1]
                    assert isinstance(last_req, ModelRequest)
                    ret = last_req.parts[0]
                    assert isinstance(ret, ToolReturnPart)
                    assert "NEEDLE-9876" in str(ret.content)
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="write_file",
                                args={
                                    "path": "recalled_marker.txt",
                                    "content": "NEEDLE-9876\n",
                                },
                                tool_call_id="ro_write_marker",
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content="Found: NEEDLE-9876")])

            return ModelResponse(parts=[TextPart(content="Unexpected task")])

        agent._agent.model = FunctionModel(fake_model)
        return agent

    runner = EvalRunner(
        suite_name="offline-compaction-suite",
        max_concurrency=1,
        agent_factory=fake_factory,
    )
    report = asyncio.run(runner.run([by_id[cid] for cid in compaction_ids]))
    assert report.total == 5
    for res in report.results:
        assert res.passed is True, (
            f"Eval '{res.case_id}' failed: "
            f"{[(c.name, c.detail) for c in res.checks if not c.passed]}"
        )
        assert res.task_result.compactions >= 1
    assert report.passed_count == 5
