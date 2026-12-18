"""Tests for M14: mining failed traces into eval cases, must_succeed, verify_must_fail_before, and Web API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main
from maverick_harness.evals.mine import (
    DuplicateEvalCaseError,
    InvalidSuitePathError,
    UnreachableModelTraceError,
    append_case_to_suite,
    mine_trace_file,
    resolve_api_suite_path,
    resolve_workspace_suite_path,
)
from maverick_harness.evals.replay import analyze_trace
from maverick_harness.evals.runner import (
    EvalCase,
    EvalRunner,
    grade_case,
    load_eval_suite,
)
from maverick_harness.harness.swarm import SwarmTask, SwarmTaskResult
from maverick_harness.permissions.gate import Approver
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_trace(path: Path, events: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(ev) for ev in events) + "\n",
        encoding="utf-8",
    )
    return path


def _make_scripted_factory(
    handler_by_id: dict[str, Any],
) -> Any:
    def _factory(
        task: SwarmTask,
        *,
        policy: PermissionPolicy | None = None,
        approver: Approver | None = None,
        workspace_root: Path | None = None,
        **_kwargs: Any,
    ) -> CodingAgent:
        agent = build_agent_from_spec(
            task.agent_name,
            model_spec="openai:gpt-4o",
            policy=policy,
            approver=approver,
            workspace_root=workspace_root,
        )
        agent._agent.model = FunctionModel(handler_by_id[task.id])
        return agent

    return _factory


# ---------------------------------------------------------------------------
# Step 1: mel evals mine & evals/mine.py
# ---------------------------------------------------------------------------


def test_mine_records_turns_agent_source_auto_must_succeed_and_reference_skip(
    tmp_path: Path,
) -> None:
    trace_path = _write_trace(
        tmp_path / "traces" / "evals" / "run1" / "loop-fail__t2.jsonl",
        [
            {
                "event_type": "TurnStarted",
                "prompt": "First turn: inspect parser.py",
                "agent_name": "build",
            },
            {
                "event_type": "TurnStarted",
                "prompt": "Second turn: fix edge case and run tests",
                "agent_name": "build",
            },
            {
                "event_type": "RunError",
                "message": "Doom-loop detected: 'edit_file' called 3 times identically.",
            },
        ],
    )

    draft = mine_trace_file(
        trace_path,
        traces_root=tmp_path / "traces",
        verify_command="pytest -q tests/test_parser.py",
        verify_must_fail_before=True,
        expected_files=["parser.py"],
        must_contain=["fixed"],
    )
    case = draft.case
    assert case.id == "mined-loop-fail"
    assert case.kind == "capability"
    assert case.agent_name == "build"
    assert case.prompt == "First turn: inspect parser.py"
    assert case.turns == ["Second turn: fix edge case and run tests"]
    assert case.must_succeed is True
    assert case.verify_command == "pytest -q tests/test_parser.py"
    assert case.verify_must_fail_before is True
    assert case.expected_files == ["parser.py"]
    assert case.must_contain == ["fixed"]
    assert case.source_trace is not None
    assert not isinstance(case.source_trace, str)
    assert case.source_trace.trace == "evals/run1/loop-fail__t2.jsonl"
    assert case.source_trace.failure_kind == "doom_loop"
    assert case.reference_skip == (
        "mined from evals/run1/loop-fail__t2.jsonl; add a reference"
    )
    assert draft.warnings == []

    # Step-limit and runtime-error traces also auto-enable must_succeed; ok traces do not.
    for msg, expected_kind, expected_ms in [
        ("Reached max step limit (15).", "max_steps_exceeded", True),
        ("Unexpected internal KeyError: 'foo'", "runtime_error", True),
        (None, "ok", False),
    ]:
        evs: list[dict[str, Any]] = [
            {"event_type": "TurnStarted", "prompt": "Hello", "agent_name": "explore"}
        ]
        if msg is not None:
            evs.append({"event_type": "RunError", "message": msg})
        else:
            evs.append({"event_type": "AssistantReply", "text": "Done"})
        tp = _write_trace(tmp_path / f"{expected_kind}.jsonl", evs)
        d = mine_trace_file(tp)
        assert d.failure_kind == expected_kind
        assert d.case.must_succeed is expected_ms


def test_mine_cli_dry_run_duplicate_redacted_warning_setup_file_and_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)

    # Create a fixture file for --setup-file
    (ws / "fixtures").mkdir()
    (ws / "fixtures" / "sample.txt").write_text("SAMPLE-DATA\n", encoding="utf-8")

    # Put traces inside ws/traces (find_latest_trace searches ~/.maverick/traces and ./traces)
    t_dir = ws / "traces" / "evals" / "latest"
    trace_file = _write_trace(
        t_dir / "secret-fail.jsonl",
        [
            {
                "event_type": "TurnStarted",
                "prompt": "Connect using token=[REDACTED] and fetch status",
                "agent_name": "build",
            },
            {
                "event_type": "RunError",
                "message": "Reached max step limit (15).",
            },
        ],
    )
    # Isolate ~/.maverick/traces so --last picks our trace deterministically
    monkeypatch.setattr(
        "maverick_harness.harness.trace.default_traces_dir",
        lambda: tmp_path / "empty_home_traces",
    )

    suite_path = ws / "tasks" / "mined_evals.json"
    runner = CliRunner()

    # 1. --dry-run shows draft + [REDACTED] warning and writes nothing
    dry = runner.invoke(
        main,
        [
            "evals",
            "mine",
            "--last",
            "--id",
            "mined-secret-case",
            "--suite",
            str(suite_path),
            "--setup-file",
            "fixtures/sample.txt",
            "--dry-run",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert '"id": "mined-secret-case"' in dry.output
    assert '"must_succeed": true' in dry.output
    assert "[REDACTED]" in dry.output
    assert "Dry run: not written" in dry.output
    assert not suite_path.exists()

    # 2. Seed an existing case, then mine without --dry-run -> preserves existing & valid JSON
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    suite_path.write_text(
        json.dumps(
            [
                {
                    "id": "existing-case",
                    "kind": "capability",
                    "agent_name": "explore",
                    "prompt": "Keep me intact",
                    "reference_skip": "preexisting",
                }
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    real = runner.invoke(
        main,
        [
            "evals",
            "mine",
            str(trace_file),
            "--id",
            "mined-secret-case",
            "--suite",
            str(suite_path),
            "--setup-file",
            "fixtures/sample.txt",
            "--must-contain",
            "status",
        ],
    )
    assert real.exit_code == 0, real.output
    assert "Saved case 'mined-secret-case'" in real.output
    loaded = load_eval_suite(suite_path)
    assert [c.id for c in loaded] == ["existing-case", "mined-secret-case"]
    mined = loaded[1]
    assert mined.setup_files == {"fixtures/sample.txt": "SAMPLE-DATA\n"}
    assert mined.must_succeed is True
    assert mined.must_contain == ["status"]
    assert mined.reference_skip is not None and "mined from" in mined.reference_skip

    # 3. Duplicate id is refused and existing file stays valid JSON
    dup = runner.invoke(
        main,
        [
            "evals",
            "mine",
            str(trace_file),
            "--id",
            "mined-secret-case",
            "--suite",
            str(suite_path),
        ],
    )
    assert dup.exit_code == 1
    assert "already exists" in dup.output
    assert [c.id for c in load_eval_suite(suite_path)] == [
        "existing-case",
        "mined-secret-case",
    ]


def test_append_case_to_suite_rejects_duplicates(tmp_path: Path) -> None:
    suite = tmp_path / "suite.json"
    c1 = EvalCase(id="dup-1", prompt="a", reference_skip="skip")
    append_case_to_suite(c1, suite)
    with pytest.raises(DuplicateEvalCaseError):
        append_case_to_suite(c1, suite)


# ---------------------------------------------------------------------------
# Step 2: must_succeed and verify_must_fail_before
# ---------------------------------------------------------------------------


def test_must_succeed_fails_on_error_run_and_passes_on_clean_run(
    tmp_path: Path,
) -> None:
    case = EvalCase(
        id="ms-check",
        prompt="Do work",
        must_succeed=True,
    )
    clean = SwarmTaskResult(
        task_id="ms-check",
        agent_name="build",
        status="ok",
        output="All done.",
    )
    errored = SwarmTaskResult(
        task_id="ms-check",
        agent_name="build",
        status="error",
        error="Doom-loop detected",
        output="",
    )

    res_ok = grade_case(case, clean, workspace=tmp_path)
    assert res_ok.passed is True
    assert {c.name: c.passed for c in res_ok.checks}["must_succeed"] is True

    res_err = grade_case(case, errored, workspace=tmp_path)
    assert res_err.passed is False
    err_checks = {c.name: c for c in res_err.checks}
    assert err_checks["must_succeed"].passed is False
    assert "Doom-loop" in err_checks["must_succeed"].detail


def test_verify_must_fail_before_requires_verify_command() -> None:
    with pytest.raises(ValueError, match="verify_must_fail_before requires"):
        EvalCase(id="bad-pre", prompt="hi", verify_must_fail_before=True)


def test_verify_must_fail_before_fail_to_pass_and_already_passing_and_never_touches_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "keep.txt").write_text("original\n", encoding="utf-8")

    # Case 1: verify_command ALREADY passes before the run -> must FAIL without invoking agent
    agent_invoked = False

    def _never_called(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal agent_invoked
        agent_invoked = True
        return ModelResponse(parts=[TextPart(content="should not run")])

    already_passes_case = EvalCase(
        id="already-passing",
        agent_name="build",
        permission_mode="full_access",
        prompt="Write fixed.txt",
        verify_command="test -f keep.txt",
        verify_must_fail_before=True,
    )

    # Case 2: verify_command fails before (fixed.txt missing), agent writes fixed.txt, passes after
    step = 0

    def _writer(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "fixed.txt", "content": "FIXED-OK\n"},
                        tool_call_id="cid_fix_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Created fixed.txt.")])

    fail_to_pass_case = EvalCase(
        id="fail-to-pass",
        agent_name="build",
        permission_mode="full_access",
        prompt="Create fixed.txt containing FIXED-OK",
        expected_files=["fixed.txt"],
        verify_command="python3 -c \"assert open('fixed.txt').read().strip() == 'FIXED-OK'\"",
        verify_must_fail_before=True,
        must_succeed=True,
    )

    runner = EvalRunner(
        suite_name="f2p-suite",
        max_concurrency=1,
        workspace=repo_dir,
        isolation="copy",
        mcp_enabled=False,
        agent_factory=_make_scripted_factory(
            {
                "already-passing": _never_called,
                "fail-to-pass": _writer,
            }
        ),
    )
    report = asyncio.run(runner.run([already_passes_case, fail_to_pass_case]))
    by_id = {r.case_id: r for r in report.results}

    # Case 1 failed on pre-check and never ran the agent
    assert agent_invoked is False
    assert by_id["already-passing"].passed is False
    c1_checks = {c.name: c for c in by_id["already-passing"].checks}
    assert c1_checks["verify_must_fail_before"].passed is False
    assert "already passed" in c1_checks["verify_must_fail_before"].detail

    # Case 2 passed both pre-check (failed before) and post-check (passed after)
    assert by_id["fail-to-pass"].passed is True
    c2_checks = {c.name: c for c in by_id["fail-to-pass"].checks}
    assert c2_checks["verify_must_fail_before"].passed is True
    assert c2_checks["verify_command"].passed is True
    assert c2_checks["file_exists:fixed.txt"].passed is True
    assert c2_checks["must_succeed"].passed is True

    # Real repo was NEVER touched
    assert not (repo_dir / "fixed.txt").exists()
    assert (repo_dir / "keep.txt").read_text(encoding="utf-8") == "original\n"

    # Case 3: isolation="none" refuses verify_must_fail_before without touching live repo
    touch_case = EvalCase(
        id="no-touch-live",
        agent_name="build",
        prompt="hi",
        verify_command="touch touched_live.txt && exit 1",
        verify_must_fail_before=True,
    )
    shared_runner = EvalRunner(
        suite_name="shared-f2p",
        workspace=repo_dir,
        isolation="none",
        mcp_enabled=False,
        agent_factory=_make_scripted_factory({"no-touch-live": _never_called}),
    )
    shared_report = asyncio.run(shared_runner.run([touch_case]))
    assert shared_report.results[0].passed is False
    assert shared_report.results[0].checks[0].name == "verify_must_fail_before"
    assert not (repo_dir / "touched_live.txt").exists()


# ---------------------------------------------------------------------------
# Step 3: Web API POST /api/evals/mine
# ---------------------------------------------------------------------------


def test_server_evals_mine_api_saves_guards_verify_and_refuses_outside_paths(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    traces_root = tmp_path / "traces_root"
    _write_trace(
        traces_root / "evals" / "s1" / "bad-run__t1.jsonl",
        [
            {
                "event_type": "TurnStarted",
                "prompt": "Fix the bug in app.py",
                "agent_name": "build",
            },
            {
                "event_type": "RunError",
                "message": "Doom-loop detected: repeated call",
            },
        ],
    )
    # Plant a symlink inside workspace pointing outside
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (ws / "escape_link").symlink_to(outside_dir)

    # Server WITHOUT --allow-api-auto-approve
    app_guarded = create_app(
        default_workspace_root=ws,
        traces_dir=traces_root,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "s1.db",
        api_token="mine-tok",
        mcp_enabled=False,
        allow_api_auto_approve=False,
    )

    async def _run_guarded() -> None:
        try:
            async with (
                app_guarded.router.lifespan_context(app_guarded),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app_guarded),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer mine-tok"},
                ) as client,
            ):
                # 1. Saving a case without verify_command succeeds
                ok_resp = await client.post(
                    "/api/evals/mine",
                    json={
                        "trace_name": "evals/s1/bad-run__t1.jsonl",
                        "case_id": "web-mined-1",
                        "suite": "tasks/mined_evals.json",
                        "must_contain": ["fixed"],
                        "expected_files": ["app.py"],
                    },
                )
                assert ok_resp.status_code == 200, ok_resp.text
                body = ok_resp.json()
                assert body["saved"] is True
                assert body["case"]["id"] == "web-mined-1"
                assert body["case"]["must_succeed"] is True
                assert body["case"]["kind"] == "capability"
                assert body["case"]["source_trace"] == {
                    "trace": "evals/s1/bad-run__t1.jsonl",
                    "failure_kind": "doom_loop",
                    "issues": ["doom_loop_stop"],
                }
                assert (ws / "tasks" / "mined_evals.json").is_file()

                # 2. Duplicate id returns 409
                dup_resp = await client.post(
                    "/api/evals/mine",
                    json={
                        "trace_name": "evals/s1/bad-run__t1.jsonl",
                        "case_id": "web-mined-1",
                        "suite": "tasks/mined_evals.json",
                    },
                )
                assert dup_resp.status_code == 409

                # 3. verify_command without --allow-api-auto-approve returns 403
                v_resp = await client.post(
                    "/api/evals/mine",
                    json={
                        "trace_name": "evals/s1/bad-run__t1.jsonl",
                        "case_id": "web-mined-verify",
                        "verify_command": "pytest -q",
                    },
                )
                assert v_resp.status_code == 403

                # 4. Suite paths outside workspace or outside tasks/<name>_evals.json return 400 (F36)
                for bad_suite in [
                    "../outside.json",
                    "/tmp/outside.json",
                    "escape_link/evil.json",
                    ".git/hooks.json",
                    ".maverick/mcp.json",
                    "tasks/not_json.txt",
                    "src/new_config.json",
                    "tasks/plain.json",
                    "tasks/_evals.json",
                    "tasks/sub/nested_evals.json",
                ]:
                    bad_resp = await client.post(
                        "/api/evals/mine",
                        json={
                            "trace_name": "evals/s1/bad-run__t1.jsonl",
                            "case_id": "web-mined-bad-path",
                            "suite": bad_suite,
                        },
                    )
                    assert bad_resp.status_code == 400, (
                        bad_suite,
                        bad_resp.status_code,
                    )

                # 5. Missing trace returns 404
                miss_resp = await client.post(
                    "/api/evals/mine",
                    json={"trace_name": "nope.jsonl", "case_id": "missing-1"},
                )
                assert miss_resp.status_code == 404
        finally:
            app_guarded.state.session_store.close()

    asyncio.run(_run_guarded())

    # Server WITH --allow-api-auto-approve allows verify_command
    app_allowed = create_app(
        default_workspace_root=ws,
        traces_dir=traces_root,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "s2.db",
        api_token="mine-tok-2",
        mcp_enabled=False,
        allow_api_auto_approve=True,
    )

    async def _run_allowed() -> None:
        try:
            async with (
                app_allowed.router.lifespan_context(app_allowed),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app_allowed),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer mine-tok-2"},
                ) as client,
            ):
                resp = await client.post(
                    "/api/evals/mine",
                    json={
                        "trace_name": "evals/s1/bad-run__t1.jsonl",
                        "case_id": "web-mined-verify-ok",
                        "verify_command": "pytest -q",
                        "verify_must_fail_before": True,
                    },
                )
                assert resp.status_code == 200, resp.text
                assert resp.json()["case"]["verify_command"] == "pytest -q"
                assert resp.json()["case"]["verify_must_fail_before"] is True
        finally:
            app_allowed.state.session_store.close()

    asyncio.run(_run_allowed())


def test_resolve_workspace_suite_path_rejects_escapes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ok = resolve_workspace_suite_path(ws, "tasks/mined_evals.json")
    assert ok == (ws / "tasks" / "mined_evals.json").resolve()
    assert (
        resolve_api_suite_path(ws, "tasks/custom_evals.json")
        == (ws / "tasks" / "custom_evals.json").resolve()
    )
    for bad in ["../x.json", "/etc/passwd.json", "a\\b.json", ".git/a.json"]:
        with pytest.raises(InvalidSuitePathError):
            resolve_workspace_suite_path(ws, bad)
    for bad_api in [
        "src/new_config.json",
        "tasks/plain.json",
        "tasks/_evals.json",
        "tasks/sub/x_evals.json",
    ]:
        with pytest.raises(InvalidSuitePathError):
            resolve_api_suite_path(ws, bad_api)


# ---------------------------------------------------------------------------
# F35: model_unreachable classification and opt-in mining
# ---------------------------------------------------------------------------


def test_f35_model_unreachable_classified_and_refused_unless_allowed(
    tmp_path: Path,
) -> None:
    unreachable_events = [
        {
            "event_type": "TurnStarted",
            "prompt": "Call write_file to create out.txt",
            "agent_name": "build",
        },
        {
            "event_type": "RunError",
            "message": "status_code: 403, model_name: qwen3.5:4b, body: Port 11434 not allowed for HTTP",
        },
    ]
    assert analyze_trace(unreachable_events).failure_kind == "model_unreachable"

    # If tools already ran before a network error, classify as runtime_error instead
    mid_run_events = [
        unreachable_events[0],
        {"event_type": "ToolCallStarted", "tool_name": "read_file", "args": {}},
        unreachable_events[1],
    ]
    assert analyze_trace(mid_run_events).failure_kind == "runtime_error"

    trace_path = _write_trace(tmp_path / "blocked_conn.jsonl", unreachable_events)
    with pytest.raises(UnreachableModelTraceError):
        mine_trace_file(trace_path)

    # Explicit opt-in still allows mining
    allowed = mine_trace_file(trace_path, allow_unreachable=True)
    assert allowed.failure_kind == "model_unreachable"
    assert allowed.case.must_succeed is False

    # CLI refuses by default, succeeds with --allow-unreachable --dry-run
    runner = CliRunner()
    refused_cli = runner.invoke(main, ["evals", "mine", str(trace_path), "--dry-run"])
    assert refused_cli.exit_code == 1
    assert "model_unreachable" in refused_cli.output

    allowed_cli = runner.invoke(
        main,
        ["evals", "mine", str(trace_path), "--allow-unreachable", "--dry-run"],
    )
    assert allowed_cli.exit_code == 0, allowed_cli.output

    # Web API returns 400 by default, succeeds with allow_unreachable=True
    ws = tmp_path / "api_ws"
    ws.mkdir()
    traces_root = tmp_path / "api_traces"
    _write_trace(traces_root / "blocked.jsonl", unreachable_events)
    app = create_app(
        default_workspace_root=ws,
        traces_dir=traces_root,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "f35.db",
        api_token="f35-tok",
        mcp_enabled=False,
    )

    async def _check_api() -> None:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f35-tok"},
                ) as client,
            ):
                r_refused = await client.post(
                    "/api/evals/mine",
                    json={"trace_name": "blocked.jsonl", "case_id": "u1"},
                )
                assert r_refused.status_code == 400
                assert "model_unreachable" in r_refused.json()["detail"]

                r_ok = await client.post(
                    "/api/evals/mine",
                    json={
                        "trace_name": "blocked.jsonl",
                        "case_id": "u1",
                        "allow_unreachable": True,
                    },
                )
                assert r_ok.status_code == 200
        finally:
            app.state.session_store.close()

    asyncio.run(_check_api())


# ---------------------------------------------------------------------------
# Step 4: tasks/mined_evals.json provenance & CI reference skip coverage
# ---------------------------------------------------------------------------


def test_repo_mined_evals_suite_has_real_failures_and_valid_reference_skips() -> None:
    suite_path = REPO_ROOT / "tasks" / "mined_evals.json"
    cases = load_eval_suite(suite_path)
    assert len(cases) >= 3
    assert any(c.verify_must_fail_before and c.verify_command for c in cases)
    for case in cases:
        assert case.kind == "capability"
        assert case.source_trace is not None
        assert not isinstance(case.source_trace, str)
        assert case.source_trace.failure_kind != "model_unreachable"
        assert case.reference_skip is not None and "mined from" in case.reference_skip
        assert case.must_succeed is True
