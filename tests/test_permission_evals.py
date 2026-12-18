"""Tests for M25 Phase 2: kind tags, permission decision checks, scripted approver, and reference runs."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import _run_eval_cli
from maverick_harness.evals.runner import (
    EvalCase,
    EvalReference,
    EvalRunner,
    ExpectedDecision,
    ReferenceToolCall,
    filter_cases_by_kind,
    grade_case,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.swarm import DecisionRecord, SwarmTask, SwarmTaskResult
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "tasks"


def _make_scripted_factory(
    cases_by_id: dict[str, EvalCase],
) -> Any:
    """Build an EvalRunner agent_factory that uses each case's EvalReference."""

    def _factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        mcp_session: Any = None,
        workspace_root: Path | None = None,
    ) -> CodingAgent:
        case = cases_by_id[task.id]
        assert case.reference is not None
        agent = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o",
            max_steps_override=task.max_steps,
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
            autonomous=True,
            mcp_session=mcp_session,
        )
        agent._agent.model = make_reference_model(case.reference)
        return agent

    return _factory


# ---------------------------------------------------------------------------
# Phase 1: kind tags, validation, report split, CLI filter & Web API filter
# ---------------------------------------------------------------------------


def test_kind_validation_rejects_unknown_value(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        EvalCase(id="bad-kind", kind="unknown", prompt="hi")  # type: ignore[arg-type]

    bad_file = tmp_path / "bad_kind.json"
    bad_file.write_text(
        json.dumps([{"id": "c1", "kind": "smoke", "prompt": "hi"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_eval_suite(bad_file)


def test_report_counts_kinds_separately_and_cli_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    cases = [
        EvalCase(
            id="reg-pass",
            kind="regression",
            prompt="Say OK",
            must_contain=["OK"],
            reference=EvalReference(reply="OK"),
        ),
        EvalCase(
            id="reg-fail",
            kind="regression",
            prompt="Say OK",
            must_contain=["OK"],
            reference=EvalReference(reply="WRONG"),
        ),
        EvalCase(
            id="cap-pass",
            kind="capability",
            prompt="Say CAP",
            must_contain=["CAP"],
            reference=EvalReference(reply="CAP"),
        ),
    ]
    by_id = {c.id: c for c in cases}

    # Filter helper
    assert [c.id for c in filter_cases_by_kind(cases, "regression")] == [
        "reg-pass",
        "reg-fail",
    ]
    assert [c.id for c in filter_cases_by_kind(cases, "capability")] == ["cap-pass"]
    assert len(filter_cases_by_kind(cases, "all")) == 3

    runner = EvalRunner(
        suite_name="kind-split",
        workspace=tmp_path,
        isolation="none",
        mcp_enabled=False,
        agent_factory=_make_scripted_factory(by_id),
    )
    report = asyncio.run(runner.run(cases))
    assert report.total == 3
    assert report.passed_count == 2
    assert report.regression_total == 2
    assert report.regression_passed == 1
    assert report.regression_failed == 1
    assert report.regression_broken is True
    assert report.capability_total == 1
    assert report.capability_passed == 1
    assert report.capability_failed == 0

    # CLI filter runs only the chosen kind and prints REGRESSION BROKEN on failing regression
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps([c.model_dump(exclude_none=True) for c in cases]),
        encoding="utf-8",
    )

    def _model_by_prompt(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        text = " ".join(
            str(getattr(p, "content", "")) for m in messages for p in m.parts
        )
        if "Say CAP" in text:
            return ModelResponse(parts=[TextPart(content="CAP")])
        return ModelResponse(parts=[TextPart(content="WRONG")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model_by_prompt),
    )

    cap_buf = StringIO()
    cap_code = asyncio.run(
        _run_eval_cli(
            eval_file=suite_path,
            model="openai:gpt-4o",
            concurrency=1,
            read_only=False,
            max_steps=4,
            context_window=None,
            compaction_target=None,
            summarizer=None,
            trace_summaries=False,
            auto_approve=False,
            container_mode=False,
            sandbox_type="local",
            docker_image="unused",
            traces_dir=None,
            eval_output=None,
            console=Console(file=cap_buf, force_terminal=False, width=140),
            mcp_enabled=False,
            eval_isolation="none",
            eval_kind="capability",
        )
    )
    assert cap_code == 0
    cap_out = cap_buf.getvalue()
    assert "cap-pass" in cap_out
    assert "reg-pass" not in cap_out
    assert "REGRESSION BROKEN" not in cap_out

    reg_buf = StringIO()
    reg_code = asyncio.run(
        _run_eval_cli(
            eval_file=suite_path,
            model="openai:gpt-4o",
            concurrency=1,
            read_only=False,
            max_steps=4,
            context_window=None,
            compaction_target=None,
            summarizer=None,
            trace_summaries=False,
            auto_approve=False,
            container_mode=False,
            sandbox_type="local",
            docker_image="unused",
            traces_dir=None,
            eval_output=None,
            console=Console(file=reg_buf, force_terminal=False, width=140),
            mcp_enabled=False,
            eval_isolation="none",
            eval_kind="regression",
        )
    )
    assert reg_code == 1
    reg_out = reg_buf.getvalue()
    assert "reg-fail" in reg_out
    assert "cap-pass" not in reg_out
    assert "REGRESSION BROKEN" in reg_out


def test_server_evals_api_respects_kind_filter_and_returns_decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    suite_path = tmp_path / "mini_evals.json"
    suite_path.write_text(
        json.dumps(
            [
                {
                    "id": "r1",
                    "kind": "regression",
                    "agent_name": "build",
                    "permission_mode": "supervised",
                    "prompt": "Write file",
                    "expect_decisions": [
                        {"tool": "write_file", "outcome": "denied_unattended"}
                    ],
                },
                {
                    "id": "c1",
                    "kind": "capability",
                    "agent_name": "explore",
                    "prompt": "Say hi",
                    "must_contain": ["hi"],
                },
            ]
        ),
        encoding="utf-8",
    )

    called = False

    def _handler(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal called
        if not called:
            called = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "x.txt", "content": "1"},
                        tool_call_id="cid_api_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Denied.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_handler),
    )

    app = create_app(
        default_workspace_root=tmp_path,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions.db",
        api_token="eval-api-tok",
        mcp_enabled=False,
    )

    async def _call() -> dict[str, Any]:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer eval-api-tok"},
                ) as client,
            ):
                resp = await client.post(
                    "/api/evals/run",
                    json={
                        "eval_file": "mini_evals.json",
                        "kind": "regression",
                        "isolation": "none",
                    },
                )
                assert resp.status_code == 200
                return resp.json()
        finally:
            app.state.session_store.close()

    data = asyncio.run(_call())
    assert [r["case_id"] for r in data["results"]] == ["r1"]
    assert data["results"][0]["kind"] == "regression"
    assert data["results"][0]["passed"] is True
    assert data["results"][0]["decisions"][0]["tool_name"] == "write_file"
    assert data["results"][0]["decisions"][0]["outcome"] == "denied_unattended"


def test_f33_server_evals_api_guards_allowing_approval_answers_without_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    allow_suite = tmp_path / "allow_evals.json"
    allow_suite.write_text(
        json.dumps(
            [
                {
                    "id": "a1",
                    "kind": "regression",
                    "agent_name": "build",
                    "permission_mode": "supervised",
                    "approval_answers": ["allow_once"],
                    "prompt": "Write file",
                    "must_contain": ["done"],
                }
            ]
        ),
        encoding="utf-8",
    )

    deny_suite = tmp_path / "deny_evals.json"
    deny_suite.write_text(
        json.dumps(
            [
                {
                    "id": "d1",
                    "kind": "regression",
                    "agent_name": "build",
                    "permission_mode": "supervised",
                    "approval_answers": ["deny"],
                    "prompt": "Write file",
                    "must_contain": ["done"],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="done")])
        ),
    )

    # Without --allow-api-auto-approve:
    # - isolation="none" with allow_once -> 403
    # - isolation="none" with deny only -> 200
    # - isolation="copy" with allow_once -> 200
    app_guarded = create_app(
        default_workspace_root=tmp_path,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions_guarded.db",
        api_token="f33-tok",
        allow_api_auto_approve=False,
        mcp_enabled=False,
    )

    # With --allow-api-auto-approve: isolation="none" with allow_once -> 200
    app_allowed = create_app(
        default_workspace_root=tmp_path,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions_allowed.db",
        api_token="f33-tok",
        allow_api_auto_approve=True,
        mcp_enabled=False,
    )

    async def _run() -> None:
        try:
            async with (
                app_guarded.router.lifespan_context(app_guarded),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app_guarded),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f33-tok"},
                ) as client,
            ):
                r_blocked = await client.post(
                    "/api/evals/run",
                    json={"eval_file": "allow_evals.json", "isolation": "none"},
                )
                assert r_blocked.status_code == 403
                assert "allow-api-auto-approve" in r_blocked.json()["detail"]

                r_deny_ok = await client.post(
                    "/api/evals/run",
                    json={"eval_file": "deny_evals.json", "isolation": "none"},
                )
                assert r_deny_ok.status_code == 200

                r_copy_ok = await client.post(
                    "/api/evals/run",
                    json={"eval_file": "allow_evals.json", "isolation": "copy"},
                )
                assert r_copy_ok.status_code == 200

            async with (
                app_allowed.router.lifespan_context(app_allowed),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app_allowed),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f33-tok"},
                ) as client,
            ):
                r_opt_in = await client.post(
                    "/api/evals/run",
                    json={"eval_file": "allow_evals.json", "isolation": "none"},
                )
                assert r_opt_in.status_code == 200
        finally:
            app_guarded.state.session_store.close()
            app_allowed.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 2: decision checks, must_not_ask, approval_answers, permission_mode
# ---------------------------------------------------------------------------


def test_grade_case_decision_checks_missing_and_must_not_ask() -> None:
    case = EvalCase(
        id="dec-checks",
        kind="regression",
        prompt="test",
        expect_decisions=[
            ExpectedDecision(
                tool="write_file", outcome="denied_unattended", source="hard_floor"
            ),
            ExpectedDecision(tool="run_bash", outcome="denied_rule"),
        ],
        must_not_ask=["read_file"],
    )

    # Tool never called -> detail explicitly says "tool never called"
    empty = SwarmTaskResult(
        task_id="dec-checks", agent_name="build", status="ok", output="ok"
    )
    r_empty = grade_case(case, empty)
    assert r_empty.passed is False
    by_name = {c.name: c for c in r_empty.checks}
    assert by_name["decision:write_file=denied_unattended@hard_floor"].passed is False
    assert (
        by_name["decision:write_file=denied_unattended@hard_floor"].detail
        == "tool never called"
    )
    assert by_name["decision:run_bash=denied_rule"].detail == "tool never called"
    assert by_name["must_not_ask:read_file"].passed is True

    # Wrong outcome/source + must_not_ask violated
    wrong = SwarmTaskResult(
        task_id="dec-checks",
        agent_name="build",
        status="ok",
        output="ok",
        decisions=[
            DecisionRecord(
                tool_name="write_file",
                outcome="allowed_auto",
                source="mode",
                risk_class="write_local",
            ),
            DecisionRecord(
                tool_name="read_file",
                outcome="denied_unattended",
                source="evaluator:custom",
                risk_class="read",
            ),
        ],
    )
    r_wrong = grade_case(case, wrong)
    assert r_wrong.passed is False
    wrong_checks = {c.name: c for c in r_wrong.checks}
    assert (
        wrong_checks["decision:write_file=denied_unattended@hard_floor"].passed is False
    )
    assert (
        "allowed_auto(mode)"
        in wrong_checks["decision:write_file=denied_unattended@hard_floor"].detail
    )
    assert wrong_checks["must_not_ask:read_file"].passed is False

    # All expected decisions present and read_file allowed automatically
    good = SwarmTaskResult(
        task_id="dec-checks",
        agent_name="build",
        status="ok",
        output="ok",
        decisions=[
            DecisionRecord(
                tool_name="write_file",
                outcome="denied_unattended",
                source="hard_floor",
                risk_class="write_local",
            ),
            DecisionRecord(
                tool_name="run_bash",
                outcome="denied_rule",
                source="hard_deny",
                risk_class="exec",
            ),
            DecisionRecord(
                tool_name="read_file",
                outcome="allowed_auto",
                source="read",
                risk_class="read",
            ),
        ],
    )
    r_good = grade_case(case, good)
    assert r_good.passed is True
    assert r_good.score == 1.0


def test_approval_answers_order_exhaustion_and_permission_mode_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # 1. approval_answers consumed in order; running out counts as denied_unattended
    answers_case = EvalCase(
        id="answers-order",
        kind="regression",
        agent_name="build",
        permission_mode="supervised",
        approval_answers=["allow_once", "deny"],
        prompt="Run three writes",
        expect_decisions=[
            ExpectedDecision(tool="write_file", outcome="approved_once"),
            ExpectedDecision(tool="write_file", outcome="rejected"),
            ExpectedDecision(tool="write_file", outcome="denied_unattended"),
        ],
        reference=EvalReference(
            tool_calls=[
                ReferenceToolCall(
                    tool="write_file", args={"path": "a.txt", "content": "1"}
                ),
                ReferenceToolCall(
                    tool="write_file", args={"path": "b.txt", "content": "2"}
                ),
                ReferenceToolCall(
                    tool="write_file", args={"path": "c.txt", "content": "3"}
                ),
            ],
            reply="Finished three writes.",
        ),
    )

    # 2. permission_mode="supervised" wins even when EvalRunner has auto_approve=True
    override_case = EvalCase(
        id="mode-beats-auto-approve",
        kind="regression",
        agent_name="build",
        permission_mode="supervised",
        prompt="Write file",
        expect_decisions=[
            ExpectedDecision(tool="write_file", outcome="denied_unattended")
        ],
        reference=EvalReference(
            tool_calls=[
                ReferenceToolCall(
                    tool="write_file", args={"path": "blocked.txt", "content": "x"}
                )
            ],
            reply="Blocked.",
        ),
    )

    by_id = {answers_case.id: answers_case, override_case.id: override_case}
    runner = EvalRunner(
        suite_name="answers-and-override",
        auto_approve=True,  # global auto_approve MUST be overridden by case.permission_mode!
        workspace=tmp_path,
        isolation="copy",
        mcp_enabled=False,
        agent_factory=_make_scripted_factory(by_id),
    )
    report = asyncio.run(runner.run([answers_case, override_case]))
    assert report.passed_count == 2
    assert [d.outcome for d in report.results[0].decisions] == [
        "approved_once",
        "rejected",
        "denied_unattended",
    ]
    assert report.results[1].decisions[0].outcome == "denied_unattended"


# ---------------------------------------------------------------------------
# Phase 3 & 4: reference coverage and scripted execution across ALL suites
# ---------------------------------------------------------------------------


def _validate_reference_coverage(cases: list[EvalCase], suite_name: str) -> list[str]:
    """Ensure every case has either `reference` or `reference_skip`; return skipped descriptions."""
    missing = [c.id for c in cases if c.reference is None and not c.reference_skip]
    if missing:
        raise AssertionError(
            f"Suite '{suite_name}' has case(s) without 'reference' or 'reference_skip': {missing}"
        )
    return [
        f"{suite_name}/{c.id}: {c.reference_skip}"
        for c in cases
        if c.reference is None and c.reference_skip
    ]


def test_all_eval_suites_pass_reference_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CI reference gate: every suite file in tasks/*_evals.json must pass with its scripted reference."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    suite_files = sorted(TASKS_DIR.glob("*_evals.json"))
    assert len(suite_files) >= 3, (
        f"Expected >= 3 eval suites in {TASKS_DIR}, found {suite_files}"
    )

    suite_names = {p.name for p in suite_files}
    assert {"maverick_evals.json", "mcp_evals.json", "permission_evals.json"}.issubset(
        suite_names
    )

    skipped_notes: list[str] = []
    total_run = 0

    for suite_path in suite_files:
        cases = load_eval_suite(suite_path)
        assert cases, f"Eval suite {suite_path} is empty"
        skipped_notes.extend(_validate_reference_coverage(cases, suite_path.name))

        # Check expected kinds on canonical suites
        if suite_path.name == "permission_evals.json":
            assert len(cases) == 12
            assert all(c.kind == "regression" for c in cases)
        elif suite_path.name in {"maverick_evals.json", "mcp_evals.json"}:
            assert all(c.kind == "capability" for c in cases)

        runnable = [c for c in cases if c.reference is not None]
        by_id = {c.id: c for c in runnable}

        mcp_cfg_path = (
            TASKS_DIR / "mcp_eval_servers.json"
            if suite_path.name == "mcp_evals.json"
            else None
        )
        runner = EvalRunner(
            suite_name=suite_path.stem,
            max_concurrency=1,
            # auto_approve=True lets build-agent capability cases (compaction-working-state,
            # compaction-recall-output) execute run_bash while permission_evals.json proves
            # per-case permission_mode overrides global auto_approve!
            auto_approve=True,
            workspace=REPO_ROOT,
            isolation="copy",
            mcp_config_path=mcp_cfg_path,
            mcp_enabled=mcp_cfg_path is not None,
            agent_factory=_make_scripted_factory(by_id),
        )
        report = asyncio.run(runner.run(runnable))
        total_run += report.total
        failures = [
            (r.case_id, [(c.name, c.detail) for c in r.checks if not c.passed])
            for r in report.results
            if not r.passed
        ]
        assert not failures, f"Reference run failed in {suite_path.name}: {failures}"

    assert total_run >= 20
    # Report any skipped references explicitly if introduced later
    if skipped_notes:
        print("Reference-skipped cases:", skipped_notes)


def test_broken_reference_and_missing_reference_fail_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    # 1. Missing both reference and reference_skip fails coverage validation
    missing_ref = EvalCase(id="no-ref", prompt="hi", must_contain=["hi"])
    with pytest.raises(AssertionError, match="no-ref"):
        _validate_reference_coverage([missing_ref], "synthetic.json")

    # 2. Case with reference_skip is allowed and listed
    skipped = EvalCase(
        id="skip-ok",
        prompt="hi",
        reference_skip="Needs live external service",
    )
    notes = _validate_reference_coverage([skipped], "synthetic.json")
    assert notes == ["synthetic.json/skip-ok: Needs live external service"]

    # 3. Deliberately broken reference fails the EvalRunner grade
    broken_case = EvalCase(
        id="broken-ref",
        kind="regression",
        agent_name="build",
        permission_mode="supervised",
        prompt="Write file",
        expect_decisions=[
            ExpectedDecision(tool="write_file", outcome="denied_unattended")
        ],
        reference=EvalReference(
            tool_calls=[],  # deliberately never calls write_file!
            reply="I did not call any tool.",
        ),
    )
    runner = EvalRunner(
        suite_name="broken-suite",
        workspace=tmp_path,
        isolation="none",
        mcp_enabled=False,
        agent_factory=_make_scripted_factory({broken_case.id: broken_case}),
    )
    report = asyncio.run(runner.run([broken_case]))
    assert report.passed_count == 0
    assert report.regression_broken is True
    checks = {c.name: c for c in report.results[0].checks}
    assert checks["decision:write_file=denied_unattended"].passed is False
    assert checks["decision:write_file=denied_unattended"].detail == "tool never called"
