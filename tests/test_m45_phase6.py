"""Tests for M45 Phase 6: Telemetry steer tracking and scripted steer evals."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import main as cli_main
from maverick_harness.evals.runner import (
    EvalCase,
    EvalRunner,
    ScriptedSteer,
    load_eval_suite,
    make_reference_model,
)
from maverick_harness.harness.swarm import SwarmTask
from maverick_harness.permissions.policy import build_policy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.telemetry.reports import generate_report
from maverick_harness.telemetry.store import SCHEMA_VERSION, index_trace_file


def _write_trace(path: Path, events: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(ev) for ev in events]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_agent(
    workspace_root: Path,
    model: FunctionModel,
) -> CodingAgent:
    policy = build_policy(
        mode="full_access",
        workspace_root=workspace_root,
        load_user_file=False,
        load_plugins=False,
    )
    with patch("maverick_harness.agent.loop.create_model", return_value=model):
        return CodingAgent(
            model_spec="test:m45-phase6",
            policy=policy,
            sandbox=LocalSandbox(workspace_root=workspace_root),
            workspace_root=workspace_root,
        )


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    out.append(part.content)
    return out


# ---------------------------------------------------------------------------
# Telemetry: steers table, wait_ms, delivered/returned outcomes & auto-rebuild
# ---------------------------------------------------------------------------


def test_telemetry_records_delivered_and_returned_steers_with_wait_ms(
    tmp_path: Path,
) -> None:
    assert SCHEMA_VERSION >= 8

    traces_root = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    trace_path = traces_root / "web" / "20261224-100000-build-sess-st1.jsonl"

    _write_trace(
        trace_path,
        [
            {
                "ts": "2026-12-24T10:00:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "web",
                "session_id": "sess-st1",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "prompt": "Refactor module",
            },
            # Delivered steer after 1.5s
            {
                "ts": "2026-12-24T10:00:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-1",
                "text": "also add type hints",
            },
            {
                "ts": "2026-12-24T10:00:02.500+00:00",
                "event_type": "SteerDelivered",
                "steer_id": "st-1",
                "text": "also add type hints",
            },
            {
                "ts": "2026-12-24T10:00:04.000+00:00",
                "event_type": "AssistantReply",
                "text": "Done.",
                "input_tokens": 100,
                "output_tokens": 20,
                "requests": 2,
            },
            # Turn 2: steer queued, then Stop returns it (explicit SteerReturned)
            {
                "ts": "2026-12-24T10:01:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "web",
                "session_id": "sess-st1",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "prompt": "Run full suite",
            },
            {
                "ts": "2026-12-24T10:01:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-2",
                "text": "skip slow tests",
            },
            {
                "ts": "2026-12-24T10:01:03.250+00:00",
                "event_type": "SteerReturned",
                "steer_id": "st-2",
                "text": "skip slow tests",
                "reason": "cancelled",
            },
            # Turn 3: steer delivered-but-unconfirmed, then RunError returns it
            {
                "ts": "2026-12-24T10:02:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "web",
                "session_id": "sess-st1",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "prompt": "Deploy check",
            },
            {
                "ts": "2026-12-24T10:02:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-3",
                "text": "use staging env",
            },
            {
                "ts": "2026-12-24T10:02:01.400+00:00",
                "event_type": "SteerDelivered",
                "steer_id": "st-3",
                "text": "use staging env",
            },
            {
                "ts": "2026-12-24T10:02:02.000+00:00",
                "event_type": "RunError",
                "message": "provider_error: 503",
                "returned_messages": ["use staging env"],
            },
        ],
    )

    stats = index_trace_file(
        trace_path, db_path=db_path, traces_root=traces_root, run_checks=False
    )
    assert stats.files_indexed == 1

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT steer_id, outcome, wait_ms, reason FROM steers ORDER BY id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    assert rows == [
        {"steer_id": "st-1", "outcome": "delivered", "wait_ms": 1500, "reason": ""},
        {
            "steer_id": "st-2",
            "outcome": "returned",
            "wait_ms": 2250,
            "reason": "cancelled",
        },
        {
            "steer_id": "st-3",
            "outcome": "returned",
            "wait_ms": 400,
            "reason": "error",
        },
    ]

    overview = generate_report("overview", db_path=db_path, since="all")
    steer_summary = overview["summary"]["steers"]
    assert steer_summary == {
        "total": 3,
        "delivered": 1,
        "returned": 2,
        "avg_wait_ms": 1500,
    }


def test_telemetry_auto_rebuilds_older_schema_version_database(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    # Create a legacy schema_version=7 DB without the steers table.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO meta(key, value) VALUES ('schema_version', '7')")
        conn.commit()
    finally:
        conn.close()

    traces_root = tmp_path / "traces"
    trace_path = traces_root / "20261224-100000-build-sess-old.jsonl"
    _write_trace(
        trace_path,
        [
            {
                "ts": "2026-12-24T10:00:00+00:00",
                "event_type": "TurnStarted",
                "surface": "tui",
                "session_id": "sess-old",
                "prompt": "hi",
            },
            {
                "ts": "2026-12-24T10:00:01+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-old",
                "text": "keep it brief",
            },
            {
                "ts": "2026-12-24T10:00:01.500+00:00",
                "event_type": "SteerDelivered",
                "steer_id": "st-old",
                "text": "keep it brief",
            },
            {
                "ts": "2026-12-24T10:00:02+00:00",
                "event_type": "AssistantReply",
                "text": "ok",
            },
        ],
    )

    stats = index_trace_file(
        trace_path, db_path=db_path, traces_root=traces_root, run_checks=False
    )
    assert stats.schema_rebuilt is True
    assert stats.files_indexed == 1

    conn = sqlite3.connect(str(db_path))
    try:
        ver = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
        cnt = conn.execute(
            "SELECT COUNT(*) FROM steers WHERE outcome = 'delivered'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert int(ver) == SCHEMA_VERSION
    assert cnt == 1


def test_telemetry_auto_rebuilds_v8_database_missing_explicit_return_column(
    tmp_path: Path,
) -> None:
    """Opening a schema_version=8 DB without `explicit_return` rebuilds to v9 and counts 1 returned steer."""
    assert SCHEMA_VERSION >= 9
    db_path = tmp_path / "telemetry.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO meta(key, value) VALUES ('schema_version', '8')")
        conn.execute(
            """
            CREATE TABLE steers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id INTEGER NOT NULL,
                turn_index INTEGER NOT NULL DEFAULT 0,
                steer_id TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL DEFAULT '',
                ts_queued TEXT NOT NULL DEFAULT '',
                ts_delivered TEXT NOT NULL DEFAULT '',
                wait_ms INTEGER,
                outcome TEXT NOT NULL DEFAULT 'pending',
                reason TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    traces_root = tmp_path / "traces"
    trace_path = traces_root / "20261224-130000-build-sess-v8.jsonl"
    _write_trace(
        trace_path,
        [
            {
                "ts": "2026-12-24T13:00:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "tui",
                "session_id": "sess-v8",
                "prompt": "Run checks",
            },
            {
                "ts": "2026-12-24T13:00:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-v8",
                "text": "skip lint",
            },
            {
                "ts": "2026-12-24T13:00:02.000+00:00",
                "event_type": "RunError",
                "message": "provider_error: 503",
                "returned_messages": ["skip lint"],
            },
            {
                "ts": "2026-12-24T13:00:02.010+00:00",
                "event_type": "SteerReturned",
                "text": "skip lint",
                "reason": "error",
            },
        ],
    )

    stats = index_trace_file(
        trace_path, db_path=db_path, traces_root=traces_root, run_checks=False
    )
    assert stats.schema_rebuilt is True
    assert stats.files_indexed == 1

    conn = sqlite3.connect(str(db_path))
    try:
        ver = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
        cnt = conn.execute(
            "SELECT COUNT(*) FROM steers WHERE outcome = 'returned'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert int(ver) == SCHEMA_VERSION
    assert cnt == 1


def test_telemetry_returned_steers_not_double_counted_after_model_error(
    tmp_path: Path,
) -> None:
    """Two steers + RunError + two SteerReturned events produce exactly two returned rows
    (both with distinct texts and with identical texts)."""
    traces_root = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    trace_path = traces_root / "web" / "20261224-110000-build-sess-err.jsonl"

    _write_trace(
        trace_path,
        [
            # Turn 1: two distinct steers, then RunError, then two SteerReturned events
            {
                "ts": "2026-12-24T11:00:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "web",
                "session_id": "sess-err",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "prompt": "Task 1",
            },
            {
                "ts": "2026-12-24T11:00:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-a",
                "text": "first steer",
            },
            {
                "ts": "2026-12-24T11:00:02.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-b",
                "text": "second steer",
            },
            {
                "ts": "2026-12-24T11:00:03.000+00:00",
                "event_type": "RunError",
                "message": "provider_error: 503",
                "returned_messages": ["first steer", "second steer"],
            },
            {
                "ts": "2026-12-24T11:00:03.010+00:00",
                "event_type": "SteerReturned",
                "text": "first steer",
                "reason": "error",
            },
            {
                "ts": "2026-12-24T11:00:03.020+00:00",
                "event_type": "SteerReturned",
                "text": "second steer",
                "reason": "error",
            },
            # Turn 2: two steers with IDENTICAL text, then RunError, then two SteerReturned events
            {
                "ts": "2026-12-24T11:01:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "web",
                "session_id": "sess-err",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "prompt": "Task 2",
            },
            {
                "ts": "2026-12-24T11:01:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-dup-1",
                "text": "check edge cases",
            },
            {
                "ts": "2026-12-24T11:01:01.500+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-dup-2",
                "text": "check edge cases",
            },
            {
                "ts": "2026-12-24T11:01:02.000+00:00",
                "event_type": "RunError",
                "message": "provider_error: 503",
                "returned_messages": ["check edge cases", "check edge cases"],
            },
            {
                "ts": "2026-12-24T11:01:02.010+00:00",
                "event_type": "SteerReturned",
                "text": "check edge cases",
                "reason": "error",
            },
            {
                "ts": "2026-12-24T11:01:02.020+00:00",
                "event_type": "SteerReturned",
                "text": "check edge cases",
                "reason": "error",
            },
        ],
    )

    index_trace_file(
        trace_path, db_path=db_path, traces_root=traces_root, run_checks=False
    )

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        t1_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT steer_id, text, outcome, reason FROM steers WHERE turn_index = 1 ORDER BY id ASC"
            ).fetchall()
        ]
        t2_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT steer_id, text, outcome, reason FROM steers WHERE turn_index = 2 ORDER BY id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    assert t1_rows == [
        {
            "steer_id": "st-a",
            "text": "first steer",
            "outcome": "returned",
            "reason": "error",
        },
        {
            "steer_id": "st-b",
            "text": "second steer",
            "outcome": "returned",
            "reason": "error",
        },
    ]
    assert t2_rows == [
        {
            "steer_id": "st-dup-1",
            "text": "check edge cases",
            "outcome": "returned",
            "reason": "error",
        },
        {
            "steer_id": "st-dup-2",
            "text": "check edge cases",
            "outcome": "returned",
            "reason": "error",
        },
    ]


def test_cli_telemetry_overview_prints_steer_counts(tmp_path: Path) -> None:
    traces_root = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    trace_path = traces_root / "20261224-120000-build-sess-cli.jsonl"

    _write_trace(
        trace_path,
        [
            {
                "ts": "2026-12-24T12:00:00.000+00:00",
                "event_type": "TurnStarted",
                "surface": "tui",
                "session_id": "sess-cli",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "prompt": "Fix bug",
            },
            {
                "ts": "2026-12-24T12:00:01.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-cli-1",
                "text": "add test",
            },
            {
                "ts": "2026-12-24T12:00:02.500+00:00",
                "event_type": "SteerDelivered",
                "steer_id": "st-cli-1",
                "text": "add test",
            },
            {
                "ts": "2026-12-24T12:00:03.000+00:00",
                "event_type": "SteerQueued",
                "steer_id": "st-cli-2",
                "text": "unused steer",
            },
            {
                "ts": "2026-12-24T12:00:04.000+00:00",
                "event_type": "SteerReturned",
                "steer_id": "st-cli-2",
                "text": "unused steer",
                "reason": "cancelled",
            },
            {
                "ts": "2026-12-24T12:00:05.000+00:00",
                "event_type": "AssistantReply",
                "text": "Done.",
                "input_tokens": 50,
                "output_tokens": 10,
                "requests": 2,
            },
        ],
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_main,
        [
            "telemetry",
            "overview",
            "--since",
            "all",
            "--db",
            str(db_path),
            "--path",
            str(traces_root),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "steers=2 (delivered=1, returned=1, avg_wait=1.50s)" in res.output


# ---------------------------------------------------------------------------
# Evals: scripted_steers injection, reference suite & grading
# ---------------------------------------------------------------------------


def test_steer_eval_fixture_suite_passes_with_reference_models(tmp_path: Path) -> None:
    suite_path = Path(__file__).resolve().parent / "fixtures" / "steer_evals.json"
    cases = load_eval_suite(suite_path)
    assert [c.id for c in cases] == [
        "steer-follows-change",
        "steer-keeps-original-task",
        "steer-drops-cancelled-work",
    ]
    by_id = {c.id: c for c in cases}

    def _ref_factory(
        task: SwarmTask, *, workspace_root: Path, **_kwargs
    ) -> CodingAgent:
        ref = by_id[task.id].reference
        assert ref is not None
        return _make_agent(workspace_root, make_reference_model(ref))

    runner = EvalRunner(
        suite_name="m45-steer-ref",
        workspace=tmp_path,
        isolation="copy",
        agent_factory=_ref_factory,
    )
    report = asyncio.run(runner.run(cases))
    assert report.passed_count == 3
    for res in report.results:
        assert res.passed is True, f"{res.case_id} failed: {res.checks}"
        assert res.steers_delivered >= 1


def test_scripted_steer_reaches_model_mid_turn_and_forbidden_files_fails_if_created(
    tmp_path: Path,
) -> None:
    seen_steers: list[str] = []

    def _factory(task: SwarmTask, *, workspace_root: Path, **_kwargs) -> CodingAgent:
        step = 0

        def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="read_file",
                            args={"path": "seed.txt"},
                            tool_call_id="tc_r1",
                        )
                    ]
                )
            prompts = _user_texts(messages)
            seen_steers.extend(prompts)
            if task.id == "obeys-steer" and step == 2:
                assert any("WRITE_BETA" in p for p in prompts)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "out.txt", "content": "BETA\n"},
                            tool_call_id="tc_w1",
                        )
                    ]
                )
            if step == 2:
                # Ignores steer and creates the forbidden file.
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "skip.txt", "content": "bad\n"},
                            tool_call_id="tc_w2",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="BETA done")])

        return _make_agent(workspace_root, FunctionModel(_model))

    cases = [
        EvalCase(
            id="obeys-steer",
            agent_name="build",
            permission_mode="full_access",
            setup_files={"seed.txt": "alpha\n"},
            prompt="Read seed.txt then write out.txt.",
            scripted_steers=[
                ScriptedSteer(
                    text="Change to WRITE_BETA instead.",
                    after_tool_calls=1,
                    on_tool="read_file",
                )
            ],
            min_steers_delivered=1,
            expected_files=["out.txt"],
            forbidden_files=["skip.txt"],
        ),
        EvalCase(
            id="creates-forbidden",
            agent_name="build",
            permission_mode="full_access",
            setup_files={"seed.txt": "alpha\n"},
            prompt="Read seed.txt then create skip.txt.",
            scripted_steers=[
                ScriptedSteer(
                    text="Cancel skip.txt!",
                    after_tool_calls=1,
                    on_tool="read_file",
                )
            ],
            min_steers_delivered=1,
            forbidden_files=["skip.txt"],
        ),
    ]

    runner = EvalRunner(
        suite_name="m45-steer-unit",
        workspace=tmp_path,
        isolation="copy",
        agent_factory=_factory,
    )
    report = asyncio.run(runner.run(cases))
    res_map = {r.case_id: r for r in report.results}

    assert res_map["obeys-steer"].passed is True
    assert res_map["obeys-steer"].steers_delivered == 1
    assert any("WRITE_BETA" in s for s in seen_steers)

    assert res_map["creates-forbidden"].passed is False
    forb = next(
        c
        for c in res_map["creates-forbidden"].checks
        if c.name == "file_absent:skip.txt"
    )
    assert forb.passed is False
