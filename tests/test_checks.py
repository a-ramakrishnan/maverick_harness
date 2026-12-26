"""Tests for M13: data-driven trace checks ("issues"), engine, CLI, Web API, Zed, and evals."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from maverick_harness.cli import main as cli_main
from maverick_harness.evals.mine import mine_trace_events
from maverick_harness.evals.runner import (
    EvalCase,
    EvalReference,
    EvalRunner,
    ReferenceToolCall,
    make_reference_model,
)
from maverick_harness.harness.events import AssistantReply, TurnStarted
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore
from maverick_harness.telemetry import (
    CheckSpec,
    InvalidCheckQueryError,
    UnsafeQueryError,
    ensure_issues_current,
    evaluate_checks_for_trace,
    evaluate_checks_on_trace_file,
    format_turn_issues_note,
    index_and_check_trace_safe,
    index_trace_file,
    load_checks,
    recompute_all_issues,
    refresh_index,
)
from maverick_harness.telemetry.checks import _execute_check_sql


def _ts(offset_seconds: int = 0) -> str:
    return (
        datetime.now(UTC) - timedelta(minutes=5) + timedelta(seconds=offset_seconds)
    ).isoformat()


def _write_jsonl(path: Path, events: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(ev, ensure_ascii=False) for ev in events]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _clean_trace_events() -> list[dict[str, Any]]:
    return [
        {
            "ts": _ts(0),
            "event_type": "TurnStarted",
            "prompt": "Read README.md",
            "agent_name": "explore",
            "model_spec": "ollama:qwen3.5:9b",
            "surface": "tui",
            "session_id": "sess-clean",
        },
        {
            "ts": _ts(1),
            "event_type": "ToolCallStarted",
            "tool_name": "read_file",
            "tool_call_id": "tc_clean_1",
            "args": json.dumps({"path": "README.md"}),
        },
        {
            "ts": _ts(2),
            "event_type": "ToolCallFinished",
            "tool_name": "read_file",
            "tool_call_id": "tc_clean_1",
            "output_preview": "# Mel Harness",
            "is_error": False,
        },
        {
            "ts": _ts(3),
            "event_type": "AssistantReply",
            "text": "Read README.md.",
            "model_spec": "ollama:qwen3.5:9b",
            "input_tokens": 500,
            "output_tokens": 80,
            "cache_read_tokens": 0,
            "requests": 2,
            "duration_ms": 600,
            "verify_status": "",
        },
    ]


# ---------------------------------------------------------------------------
# 1. Loading, overrides, and validation errors
# ---------------------------------------------------------------------------


def test_builtin_checks_are_valid_and_overrides_work(tmp_path: Path) -> None:
    """All 15 built-in checks load cleanly; user/project files override by id and disable."""
    loaded = load_checks(include_user=False, include_project=False)
    assert loaded.errors == []
    assert len(loaded.checks) == 17
    assert len(loaded.active_checks) == 17
    expected_ids = {
        "repeated_step",
        "doom_loop_stop",
        "max_steps_hit",
        "context_still_full",
        "many_compactions",
        "tool_error_burst",
        "bad_tool_call",
        "recall_miss",
        "verify_failed_at_end",
        "todos_done_but_verify_failed",
        "changed_without_verify",
        "user_rejected_action",
        "denied_unattended",
        "expensive_turn",
        "ran_agent_made_file",
        "budget_stop",
        "unknown_cache_break",
    }
    assert {c.id for c in loaded.checks} == expected_ids
    assert all(c.source == "builtin" for c in loaded.checks)

    user_toml = tmp_path / "user_checks.toml"
    user_toml.write_text(
        """
[[checks]]
id = "expensive_turn"
title = "Strict expensive turn"
severity = "error"
description = "Lower threshold"
sql = "SELECT trace_id, turn_index, 'expensive' AS detail FROM turns WHERE input_tokens >= 1000"

[[checks]]
id = "user_custom"
title = "User custom check"
severity = "info"
description = "Custom user check"
sql = "SELECT trace_id, turn_index, 'hello' AS detail FROM turns WHERE 1 = 0"
""",
        encoding="utf-8",
    )

    project_toml = tmp_path / "project_checks.toml"
    project_toml.write_text(
        """
[[checks]]
id = "expensive_turn"
enabled = false

[[checks]]
id = "project_custom"
title = "Project custom check"
severity = "warn"
description = "Custom project check"
sql = "SELECT trace_id, turn_index, 'proj' AS detail FROM turns WHERE 1 = 0"
""",
        encoding="utf-8",
    )

    merged = load_checks(
        user_path=user_toml,
        project_path=project_toml,
        include_user=True,
        include_project=True,
    )
    assert merged.errors == []
    exp = merged.get("expensive_turn")
    assert exp is not None
    assert exp.enabled is False
    assert exp.source == "project"
    assert exp.title == "Strict expensive turn"  # inherited from user override
    assert merged.get("user_custom") is not None
    assert merged.get("user_custom").source == "user"  # type: ignore[union-attr]
    assert merged.get("project_custom") is not None
    assert merged.get("project_custom").source == "project"  # type: ignore[union-attr]
    assert "expensive_turn" not in {c.id for c in merged.active_checks}
    assert merged.fingerprint != loaded.fingerprint


def test_loader_reports_clear_errors_naming_file_and_check_id(tmp_path: Path) -> None:
    """Bad TOML, missing fields, bad severity, non-SELECT SQL, and duplicate id all report clearly."""
    bad_toml = tmp_path / "bad_syntax.toml"
    bad_toml.write_text("[[checks]\nid = 'broken'\n", encoding="utf-8")
    res_syntax = load_checks(
        include_user=False, project_path=bad_toml, include_project=True
    )
    assert len(res_syntax.errors) == 1
    assert str(bad_toml) in res_syntax.errors[0].format()
    assert "invalid TOML" in res_syntax.errors[0].format()

    bad_entries = tmp_path / "bad_entries.toml"
    bad_entries.write_text(
        """
[[checks]]
id = "missing_sql"
title = "Missing SQL"
severity = "warn"
description = "No SQL field"

[[checks]]
id = "bad_sev"
title = "Bad severity"
severity = "critical"
description = "Not allowed"
sql = "SELECT trace_id, turn_index, 'x' AS detail FROM turns"

[[checks]]
id = "not_select"
title = "Non select"
severity = "error"
description = "Tries to delete"
sql = "DELETE FROM turns"

[[checks]]
id = "dup_id"
title = "First"
severity = "info"
description = "First copy"
sql = "SELECT trace_id, turn_index, 'a' AS detail FROM turns"

[[checks]]
id = "dup_id"
title = "Second"
severity = "info"
description = "Duplicate copy"
sql = "SELECT trace_id, turn_index, 'b' AS detail FROM turns"
""",
        encoding="utf-8",
    )
    res_entries = load_checks(
        include_user=False, project_path=bad_entries, include_project=True
    )
    formatted = [e.format() for e in res_entries.errors]
    assert len(formatted) == 4
    assert any(
        str(bad_entries) in m and "missing_sql" in m and "sql" in m for m in formatted
    )
    assert any(
        str(bad_entries) in m and "bad_sev" in m and "severity" in m for m in formatted
    )
    assert any(
        str(bad_entries) in m and "not_select" in m and "SELECT" in m for m in formatted
    )
    assert any(
        str(bad_entries) in m and "dup_id" in m and "duplicate" in m.lower()
        for m in formatted
    )
    # First copy of dup_id still loaded cleanly; built-ins unaffected
    assert res_entries.get("dup_id") is not None
    assert res_entries.get("missing_sql") is None


# ---------------------------------------------------------------------------
# 2. All 14 built-in checks fire on fixtures and stay quiet on clean trace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("check_id", "extra_events"),
    [
        (
            "repeated_step",
            [
                {
                    "ts": _ts(1),
                    "event_type": "RepeatedCall",
                    "tool_name": "read_file",
                    "args_preview": "foo.py",
                    "count": 3,
                    "action": "noted",
                    "agent_name": "build",
                }
            ],
        ),
        (
            "doom_loop_stop",
            [
                {
                    "ts": _ts(1),
                    "event_type": "RepeatedCall",
                    "tool_name": "read_file",
                    "args_preview": "foo.py",
                    "count": 4,
                    "action": "stopped",
                    "agent_name": "build",
                },
                {
                    "ts": _ts(2),
                    "event_type": "RunError",
                    "kind": "doom_loop",
                    "message": "Doom-loop detected: repeated read_file 4 times",
                },
            ],
        ),
        (
            "max_steps_hit",
            [
                {
                    "ts": _ts(1),
                    "event_type": "RunError",
                    "kind": "max_steps",
                    "message": "Reached max step limit (12)",
                    "requests": 12,
                }
            ],
        ),
        (
            "context_still_full",
            [
                {
                    "ts": _ts(1),
                    "event_type": "ContextCompacted",
                    "before_messages": 20,
                    "after_messages": 8,
                    "tokens_before": 95000,
                    "tokens_after": 82000,
                    "still_over_budget": True,
                }
            ],
        ),
        (
            "many_compactions",
            [
                {
                    "ts": _ts(k),
                    "event_type": "ContextCompacted",
                    "before_messages": 10,
                    "after_messages": 5,
                    "tokens_before": 50000,
                    "tokens_after": 20000,
                    "still_over_budget": False,
                }
                for k in (1, 2, 3)
            ],
        ),
        (
            "tool_error_burst",
            [
                ev
                for k in (1, 2, 3)
                for ev in (
                    {
                        "ts": _ts(k * 2),
                        "event_type": "ToolCallStarted",
                        "tool_name": "run_bash",
                        "tool_call_id": f"err_{k}",
                        "args": json.dumps({"command": "false"}),
                    },
                    {
                        "ts": _ts(k * 2 + 1),
                        "event_type": "ToolCallFinished",
                        "tool_name": "run_bash",
                        "tool_call_id": f"err_{k}",
                        "output_preview": "Error: exit code 1",
                        "is_error": True,
                    },
                )
            ],
        ),
        (
            "bad_tool_call",
            [
                {
                    "ts": _ts(1),
                    "event_type": "ToolCallStarted",
                    "tool_name": "write_file",
                    "tool_call_id": "bad_1",
                    "args": json.dumps({"wrong_arg": "x"}),
                },
                {
                    "ts": _ts(2),
                    "event_type": "ToolCallFinished",
                    "tool_name": "write_file",
                    "tool_call_id": "bad_1",
                    "output_preview": "Validation error: Field required 'path'",
                    "is_error": True,
                },
            ],
        ),
        (
            "recall_miss",
            [
                {
                    "ts": _ts(1),
                    "event_type": "ToolCallStarted",
                    "tool_name": "recall_output",
                    "tool_call_id": "rc_1",
                    "args": json.dumps({"ref_id": "missing_1"}),
                },
                {
                    "ts": _ts(2),
                    "event_type": "ToolCallFinished",
                    "tool_name": "recall_output",
                    "tool_call_id": "rc_1",
                    "output_preview": "Output 'missing_1' is no longer available.",
                    "is_error": False,
                },
            ],
        ),
        (
            "verify_failed_at_end",
            [
                {
                    "ts": _ts(1),
                    "event_type": "VerifyFinished",
                    "command": "pytest -q",
                    "status": "failed",
                    "exit_code": 1,
                    "duration_ms": 200,
                    "attempt": 1,
                    "output_preview": "1 failed",
                },
                {
                    "ts": _ts(2),
                    "event_type": "AssistantReply",
                    "text": "Done",
                    "model_spec": "ollama:qwen3.5:9b",
                    "input_tokens": 200,
                    "output_tokens": 50,
                    "requests": 2,
                    "verify_status": "verify_failed",
                },
            ],
        ),
        (
            "todos_done_but_verify_failed",
            [
                {
                    "ts": _ts(1),
                    "event_type": "TodoUpdated",
                    "items": [
                        {"text": "Fix bug", "status": "completed"},
                        {"text": "Run tests", "status": "completed"},
                    ],
                    "source": "model",
                    "step": 2,
                    "tool_calls": 2,
                },
                {
                    "ts": _ts(2),
                    "event_type": "VerifyFinished",
                    "command": "pytest -q",
                    "status": "failed",
                    "exit_code": 1,
                    "duration_ms": 150,
                    "attempt": 1,
                    "output_preview": "FAIL",
                },
                {
                    "ts": _ts(3),
                    "event_type": "AssistantReply",
                    "text": "All done",
                    "model_spec": "ollama:qwen3.5:9b",
                    "input_tokens": 300,
                    "output_tokens": 40,
                    "requests": 2,
                    "verify_status": "verify_failed",
                },
            ],
        ),
        (
            "changed_without_verify",
            [
                {
                    "ts": _ts(1),
                    "event_type": "ToolCallStarted",
                    "tool_name": "write_file",
                    "tool_call_id": "wf_1",
                    "args": json.dumps({"path": "a.py", "content": "x = 1\n"}),
                },
                {
                    "ts": _ts(2),
                    "event_type": "ToolCallFinished",
                    "tool_name": "write_file",
                    "tool_call_id": "wf_1",
                    "output_preview": "Wrote a.py",
                    "is_error": False,
                },
                {
                    "ts": _ts(3),
                    "event_type": "AssistantReply",
                    "text": "Updated a.py",
                    "model_spec": "ollama:qwen3.5:9b",
                    "input_tokens": 200,
                    "output_tokens": 30,
                    "requests": 2,
                    "verify_status": "",
                },
            ],
        ),
        (
            "user_rejected_action",
            [
                {
                    "ts": _ts(1),
                    "event_type": "PermissionDecision",
                    "tool_name": "run_bash",
                    "tool_call_id": "pd_1",
                    "args": {"command": "rm foo.txt"},
                    "risk_class": "exec",
                    "outcome": "rejected",
                    "source": "mode:supervised",
                    "reason": "Requires approval",
                    "decided_by": "user_terminal",
                    "agent_name": "build",
                }
            ],
        ),
        (
            "denied_unattended",
            [
                {
                    "ts": _ts(1),
                    "event_type": "PermissionDecision",
                    "tool_name": "write_file",
                    "tool_call_id": "pd_2",
                    "args": {"path": "x.txt"},
                    "risk_class": "write_local",
                    "outcome": "denied_unattended",
                    "source": "mode:supervised",
                    "reason": "No approver",
                    "decided_by": "unattended",
                    "agent_name": "build",
                }
            ],
        ),
        (
            "expensive_turn",
            [
                {
                    "ts": _ts(1),
                    "event_type": "AssistantReply",
                    "text": "Long analysis",
                    "model_spec": "ollama:qwen3.5:9b",
                    "input_tokens": 110000,
                    "output_tokens": 5000,
                    "requests": 4,
                    "verify_status": "",
                }
            ],
        ),
        (
            "ran_agent_made_file",
            [
                {
                    "ts": _ts(1),
                    "event_type": "PermissionDecision",
                    "tool_name": "run_bash",
                    "tool_call_id": "pd_prov_1",
                    "args": {"command": "python hello.py"},
                    "risk_class": "exec",
                    "outcome": "approved_once",
                    "source": "provenance",
                    "reason": "Runs `hello.py`, written by the agent just now, not reviewed",
                    "decided_by": "user_terminal",
                    "agent_name": "build",
                }
            ],
        ),
    ],
)
def test_every_builtin_check_fires_on_fixture_and_quiet_on_clean_trace(
    tmp_path: Path, check_id: str, extra_events: list[dict[str, Any]]
) -> None:
    """Each of the 15 built-in checks fires on its fixture trace and stays quiet on a clean trace."""
    loaded = load_checks(include_user=False, include_project=False)

    clean_path = _write_jsonl(tmp_path / "clean.jsonl", _clean_trace_events())
    clean_issues = evaluate_checks_on_trace_file(clean_path, loaded=loaded)
    assert clean_issues == []

    fixture_events = [
        {
            "ts": _ts(0),
            "event_type": "TurnStarted",
            "prompt": f"Trigger {check_id}",
            "agent_name": "build",
            "model_spec": "ollama:qwen3.5:9b",
            "surface": "tui",
            "session_id": f"sess-{check_id}",
        },
        *extra_events,
    ]
    fix_path = _write_jsonl(tmp_path / f"{check_id}.jsonl", fixture_events)
    fired = evaluate_checks_on_trace_file(fix_path, loaded=loaded)
    assert check_id in {i.check_id for i in fired}


# ---------------------------------------------------------------------------
# 3. Engine: per-trace recompute, fingerprint recompute, timeouts, columns, cascade delete
# ---------------------------------------------------------------------------


def test_engine_per_trace_fingerprint_timeout_columns_and_cascade(
    tmp_path: Path,
) -> None:
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    proj_dir = tmp_path / "repo"
    proj_dir.mkdir()

    t1 = _write_jsonl(
        traces_dir / "20261218-100000-build-s1.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "t1",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "tui",
                "session_id": "s1",
                "workspace": str(proj_dir),
            },
            {
                "ts": _ts(1),
                "event_type": "RepeatedCall",
                "tool_name": "read_file",
                "count": 3,
                "action": "noted",
            },
        ],
    )
    t2 = _write_jsonl(
        traces_dir / "20261218-100100-build-s2.jsonl",
        [
            {
                "ts": _ts(10),
                "event_type": "TurnStarted",
                "prompt": "t2",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "tui",
                "session_id": "s2",
                "workspace": str(proj_dir),
            },
            {
                "ts": _ts(11),
                "event_type": "RunError",
                "kind": "max_steps",
                "message": "max steps hit",
            },
        ],
    )

    refresh_index(db_path=db_path, traces_dir=traces_dir, workspace_root=proj_dir)

    # Check both traces have their issues
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, trace_id, check_id FROM issues ORDER BY trace_id, check_id"
    ).fetchall()
    assert len(rows) == 2
    by_trace = {int(r["trace_id"]): (int(r["id"]), str(r["check_id"])) for r in rows}
    tid1, tid2 = sorted(by_trace.keys())
    orig_issue_id_t2 = by_trace[tid2][0]

    # Recompute ONLY trace 1 -> trace 2's row id must remain untouched
    evaluate_checks_for_trace(db_path, tid1, workspace_root=proj_dir)
    t2_row_after = conn.execute(
        "SELECT id, check_id FROM issues WHERE trace_id = ?", (tid2,)
    ).fetchone()
    assert t2_row_after is not None
    assert int(t2_row_after["id"]) == orig_issue_id_t2

    # Edit project checks.toml -> project fingerprint changes -> ensure_issues_current recomputes
    # ONLY traces belonging to proj_dir (not a full recompute across unrelated repos)
    proj_checks = proj_dir / ".maverick" / "checks.toml"
    proj_checks.parent.mkdir(parents=True, exist_ok=True)
    proj_checks.write_text(
        """
[[checks]]
id = "custom_all_turns"
title = "Flag every turn"
severity = "info"
description = "Test project recompute"
sql = "SELECT trace_id, turn_index, 'flagged' AS detail FROM turns"
""",
        encoding="utf-8",
    )
    recomp = ensure_issues_current(db_path, workspace_root=proj_dir)
    assert recomp.full_recompute is False
    assert recomp.traces_checked == 2
    custom_rows = conn.execute(
        "SELECT trace_id, source FROM issues WHERE check_id = 'custom_all_turns'"
    ).fetchall()
    assert len(custom_rows) == 2
    assert all(str(r["source"]) == "project" for r in custom_rows)

    # Slow recursive query is stopped at timeout and skipped without breaking other checks
    slow_check = CheckSpec(
        id="slow_recursive",
        title="Slow",
        severity="warn",
        description="Infinite recursion",
        sql=(
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 50000000) "
            "SELECT 1 AS trace_id, 1 AS turn_index, CAST(MAX(x) AS TEXT) AS detail FROM cnt"
        ),
        source="project",
        source_path=str(proj_checks),
    )
    # Missing required columns is rejected
    bad_cols_check = CheckSpec(
        id="missing_turn_col",
        title="Missing turn_index",
        severity="warn",
        description="Missing column",
        sql="SELECT trace_id, 'oops' AS detail FROM traces",
        source="project",
        source_path=str(proj_checks),
    )
    loaded_with_bad = load_checks(workspace_root=proj_dir)
    from maverick_harness.telemetry.checks import LoadedChecks

    custom_bundle = LoadedChecks(
        checks=[*loaded_with_bad.checks, slow_check, bad_cols_check],
        active_checks=[*loaded_with_bad.active_checks, slow_check, bad_cols_check],
        errors=loaded_with_bad.errors,
        fingerprint="custom-fp-timeout-test",
    )
    res_bad = recompute_all_issues(
        db_path,
        workspace_root=proj_dir,
        loaded=custom_bundle,
        per_check_timeout=0.15,
    )
    assert res_bad.checks_skipped >= 2
    assert any("slow_recursive" in w and "time limit" in w for w in res_bad.warnings)
    assert any("missing_turn_col" in w and "turn_index" in w for w in res_bad.warnings)
    # Good checks still succeeded
    assert res_bad.issues_written >= 4

    # Deleting trace file t1 and refreshing cascades and deletes t1's issues
    t1.unlink()
    refresh_index(db_path=db_path, traces_dir=traces_dir, workspace_root=proj_dir)
    rem_t1 = conn.execute(
        "SELECT COUNT(*) FROM issues WHERE trace_id = ?", (tid1,)
    ).fetchone()[0]
    rem_t2 = conn.execute(
        "SELECT COUNT(*) FROM issues WHERE trace_id = ?", (tid2,)
    ).fetchone()[0]
    assert rem_t1 == 0
    assert rem_t2 >= 1
    assert t2.is_file()
    conn.close()


# ---------------------------------------------------------------------------
# 4. Safety: project INSERT / ATTACH / PRAGMA blocked; secrets redacted
# ---------------------------------------------------------------------------


def test_safety_project_write_sql_blocked_and_no_secret_leak(tmp_path: Path) -> None:
    proj_dir = tmp_path / "repo"
    proj_toml = proj_dir / ".maverick" / "checks.toml"
    proj_toml.parent.mkdir(parents=True, exist_ok=True)
    proj_toml.write_text(
        """
[[checks]]
id = "try_insert"
title = "Insert"
severity = "error"
description = "Blocked"
sql = "INSERT INTO meta(key, value) VALUES ('pwn', '1')"

[[checks]]
id = "try_attach"
title = "Attach"
severity = "error"
description = "Blocked"
sql = "ATTACH DATABASE '/tmp/evil.db' AS evil"

[[checks]]
id = "try_pragma"
title = "Pragma"
severity = "error"
description = "Blocked"
sql = "PRAGMA writable_schema = ON"
""",
        encoding="utf-8",
    )
    loaded = load_checks(include_user=False, workspace_root=proj_dir)
    assert len(loaded.errors) == 3
    err_ids = {e.check_id for e in loaded.errors}
    assert err_ids == {"try_insert", "try_attach", "try_pragma"}
    assert not (err_ids & {c.id for c in loaded.active_checks})

    # Even if someone constructs a CheckSpec directly with disallowed SQL function/statement,
    # _execute_check_sql blocks it at runtime via read-only authorizer.
    db_path = tmp_path / "telemetry.db"
    t_path = _write_jsonl(
        tmp_path / "secret_trace.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Use key sk-ant-api03-SECRETTOKEN12345678901234567890",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(1),
                "event_type": "RunError",
                "kind": "max_steps",
                "message": "Failed with Bearer secret_bearer_token_99999",
            },
        ],
    )
    index_trace_file(t_path, db_path=db_path, traces_root=tmp_path)
    conn = sqlite3.connect(f"file:{quote(str(db_path))}?mode=ro", uri=True)
    rows = conn.execute("SELECT detail, evidence_json FROM issues").fetchall()
    conn.close()
    assert rows
    joined = "\n".join(f"{r[0]} {r[1]}" for r in rows)
    assert "SECRETTOKEN12345678901234567890" not in joined
    assert "secret_bearer_token_99999" not in joined

    # Direct runtime check on disallowed function
    evil_fn_check = CheckSpec(
        id="evil_load_ext",
        title="Load ext",
        severity="error",
        description="Blocked by authorizer",
        sql="SELECT 1 AS trace_id, 1 AS turn_index, load_extension('x') AS detail",
    )
    with pytest.raises((UnsafeQueryError, InvalidCheckQueryError)):
        _execute_check_sql(db_path, evil_fn_check)


# ---------------------------------------------------------------------------
# 5. Surfaces: CLI, issues report, doctor, Web API auth/422/badges, turn notes
# ---------------------------------------------------------------------------


def test_cli_checks_commands_report_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    proj_dir = tmp_path / "repo"
    proj_dir.mkdir()
    _write_jsonl(
        traces_dir / "web" / "20261218-110000-build-sess-cli.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Edit file without verify",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "web",
                "session_id": "sess-cli",
            },
            {
                "ts": _ts(1),
                "event_type": "ToolCallStarted",
                "tool_name": "write_file",
                "tool_call_id": "wf_cli",
                "args": json.dumps({"path": "hello.py", "content": "print(1)\n"}),
            },
            {
                "ts": _ts(2),
                "event_type": "ToolCallFinished",
                "tool_name": "write_file",
                "tool_call_id": "wf_cli",
                "output_preview": "Wrote hello.py",
                "is_error": False,
            },
            {
                "ts": _ts(3),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "ollama:qwen3.5:9b",
                "input_tokens": 120,
                "output_tokens": 20,
                "requests": 2,
                "verify_status": "",
            },
        ],
    )

    runner = CliRunner()
    res_list = runner.invoke(
        cli_main, ["checks", "list", "--project", str(proj_dir), "--json"]
    )
    assert res_list.exit_code == 0, res_list.output
    listed = json.loads(res_list.output)
    assert len(listed["checks"]) == 17

    res_show = runner.invoke(
        cli_main,
        ["checks", "show", "changed_without_verify", "--project", str(proj_dir)],
    )
    assert res_show.exit_code == 0, res_show.output
    assert "changed_without_verify" in res_show.output
    assert "write_file" in res_show.output

    res_run = runner.invoke(
        cli_main,
        [
            "checks",
            "run",
            "--all",
            "--path",
            str(traces_dir),
            "--db",
            str(db_path),
            "--project",
            str(proj_dir),
            "--json",
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    run_payload = json.loads(res_run.output)
    assert run_payload["report"]["summary"]["warn_count"] == 1
    assert run_payload["report"]["by_check"][0]["check_id"] == "changed_without_verify"

    res_tel = runner.invoke(
        cli_main,
        [
            "telemetry",
            "issues",
            "--path",
            str(traces_dir),
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert res_tel.exit_code == 0, res_tel.output
    tel_payload = json.loads(res_tel.output)
    assert tel_payload["report"] == "issues"
    assert tel_payload["summary"]["total_issues"] == 1

    # mel doctor shows Checks row (and WARN if broken project checks exist)
    monkeypatch.chdir(proj_dir)
    res_doc_ok = runner.invoke(cli_main, ["doctor"])
    assert "Checks" in res_doc_ok.output
    assert "17 active" in res_doc_ok.output

    bad_proj = proj_dir / ".maverick" / "checks.toml"
    bad_proj.parent.mkdir(parents=True, exist_ok=True)
    bad_proj.write_text("[[checks]\nbroken", encoding="utf-8")
    res_doc_warn = runner.invoke(cli_main, ["doctor"])
    assert "Checks" in res_doc_warn.output
    assert "1 skipped" in res_doc_warn.output


def test_web_api_issues_report_auth_422_and_trace_badges(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    sessions_db = tmp_path / "sessions.db"
    _write_jsonl(
        traces_dir / "web" / "20261218-120000-build-sess-web1.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Edit",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "web",
                "session_id": "sess-web1",
            },
            {
                "ts": _ts(1),
                "event_type": "ToolCallStarted",
                "tool_name": "edit_file",
                "tool_call_id": "ef_1",
                "args": json.dumps({"path": "a.py"}),
            },
            {
                "ts": _ts(2),
                "event_type": "ToolCallFinished",
                "tool_name": "edit_file",
                "tool_call_id": "ef_1",
                "output_preview": "Edited a.py",
                "is_error": False,
            },
            {
                "ts": _ts(3),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "ollama:qwen3.5:9b",
                "input_tokens": 100,
                "output_tokens": 20,
                "requests": 2,
                "verify_status": "",
            },
        ],
    )

    token = "test-secret-token"
    app = create_app(
        default_workspace_root=tmp_path,
        api_token=token,
        session_store=SessionStore(sessions_db),
        traces_dir=traces_dir,
        telemetry_db_path=db_path,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": f"Bearer {token}"}

    # Unauthenticated -> 401
    assert client.get("/api/telemetry/reports/issues").status_code == 401
    assert client.get("/api/checks").status_code == 401

    # Bad filter -> 422
    assert (
        client.get(
            "/api/telemetry/reports/issues?since=not-a-range", headers=headers
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/telemetry/reports/issues?surface=mars", headers=headers
        ).status_code
        == 422
    )

    # Valid issues report
    r_iss = client.get("/api/telemetry/reports/issues?since=30d", headers=headers)
    assert r_iss.status_code == 200
    body = r_iss.json()
    assert body["report"] == "issues"
    assert body["summary"]["warn_count"] == 1
    assert body["by_check"][0]["check_id"] == "changed_without_verify"

    # Traces list includes issue badge counts
    r_traces = client.get("/api/traces", headers=headers)
    assert r_traces.status_code == 200
    traces_list = r_traces.json()
    assert len(traces_list) == 1
    assert traces_list[0]["issues"]["warn"] == 1
    assert traces_list[0]["issues"]["total"] == 1

    # Trace analyze includes issues list
    tname = traces_list[0]["name"]
    r_an = client.get(f"/api/traces/{tname}/analyze", headers=headers)
    assert r_an.status_code == 200
    an_body = r_an.json()
    assert len(an_body["issues"]) == 1
    assert an_body["issues"][0]["check_id"] == "changed_without_verify"


def test_turn_note_severity_filtering_broken_checks_and_slash_checks(
    tmp_path: Path,
) -> None:
    """Turn note shows warn/error only (not info), broken checks never fail a turn, and /checks off hides it."""
    db_path = tmp_path / "telemetry.db"
    proj_dir = tmp_path / "repo"
    proj_dir.mkdir()

    # Trace with ONLY an `info` issue (user_rejected_action) -> note is None
    info_trace = _write_jsonl(
        tmp_path / "info_only.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Run bash",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(1),
                "event_type": "PermissionDecision",
                "tool_name": "run_bash",
                "risk_class": "exec",
                "outcome": "rejected",
                "source": "mode:supervised",
                "reason": "User said no",
                "decided_by": "user_terminal",
            },
        ],
    )
    info_issues = index_and_check_trace_safe(
        info_trace, db_path=db_path, traces_root=tmp_path, workspace_root=proj_dir
    )
    assert any(i.check_id == "user_rejected_action" for i in info_issues)
    assert format_turn_issues_note(info_issues) is None

    # Trace with a `warn` issue -> note is produced
    warn_trace = _write_jsonl(
        tmp_path / "warn_only.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Edit",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(1),
                "event_type": "ToolCallStarted",
                "tool_name": "write_file",
                "tool_call_id": "wf_w1",
                "args": json.dumps({"path": "x.py"}),
            },
            {
                "ts": _ts(2),
                "event_type": "ToolCallFinished",
                "tool_name": "write_file",
                "tool_call_id": "wf_w1",
                "output_preview": "Wrote x.py",
                "is_error": False,
            },
            {
                "ts": _ts(3),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "ollama:qwen3.5:9b",
                "verify_status": "",
            },
        ],
    )
    # Plant a broken project checks.toml -> must NOT raise or break turn-end checks!
    bad_proj = proj_dir / ".maverick" / "checks.toml"
    bad_proj.parent.mkdir(parents=True, exist_ok=True)
    bad_proj.write_text("[[checks]\nnot valid toml!!!", encoding="utf-8")

    warn_issues = index_and_check_trace_safe(
        warn_trace, db_path=db_path, traces_root=tmp_path, workspace_root=proj_dir
    )
    note = format_turn_issues_note(warn_issues)
    assert note is not None
    assert "changed_without_verify" in note

    # Verify /checks off hides ChecksNote in Web UI session turns
    token = "checks-toggle-token"
    sessions_db = tmp_path / "sessions.db"
    traces_dir = tmp_path / "web_traces"
    app = create_app(
        default_workspace_root=proj_dir,
        api_token=token,
        session_store=SessionStore(sessions_db),
        traces_dir=traces_dir,
        telemetry_db_path=db_path,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    headers = {"Authorization": f"Bearer {token}"}
    s_res = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "model_spec": "ollama:qwen3.5:9b",
            "sandbox": "local",
            "auto_approve": False,
        },
        headers=headers,
    )
    assert s_res.status_code == 200
    sid = s_res.json()["session_id"]

    # Toggle /checks off
    off_res = client.post(
        f"/api/sessions/{sid}/turns",
        json={"prompt": "/checks off"},
        headers=headers,
    )
    assert off_res.status_code == 200
    assert "disabled" in off_res.text.lower()

    # Toggle /checks status
    st_res = client.post(
        f"/api/sessions/{sid}/turns",
        json={"prompt": "/checks status"},
        headers=headers,
    )
    assert st_res.status_code == 200
    assert "checks: off" in st_res.text.lower()

    # Toggle /checks on
    on_res = client.post(
        f"/api/sessions/{sid}/turns",
        json={"prompt": "/checks on"},
        headers=headers,
    )
    assert on_res.status_code == 200
    assert "enabled" in on_res.text.lower()


# ---------------------------------------------------------------------------
# 6. Evals: expect_no_issues, max_issues, report fields, and M14 mined issues
# ---------------------------------------------------------------------------


def test_evals_expect_no_issues_max_issues_and_mined_issues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """expect_no_issues and max_issues grade trace issues; M14 mining records issue ids."""
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi\n", encoding="utf-8")
    monkeypatch.chdir(ws)

    # Case 1: writes a file without verify -> triggers changed_without_verify (warn)
    # -> fails expect_no_issues=["changed_without_verify"] and max_issues={"warn": 0}
    ref_edit = EvalReference(
        tool_calls=[
            ReferenceToolCall(
                tool="write_file", args={"path": "out.txt", "content": "hello\n"}
            )
        ],
        reply="Wrote out.txt",
    )
    case_fail = EvalCase(
        id="case-forbid-unverified-edit",
        agent_name="build",
        prompt="Write out.txt",
        permission_mode="full_access",
        must_contain=["out.txt"],
        expect_no_issues=["changed_without_verify"],
        max_issues={"warn": 0},
        reference=ref_edit,
    )
    # Case 2: read-only clean run -> 0 issues -> passes both expect_no_issues and max_issues
    ref_clean = EvalReference(
        tool_calls=[ReferenceToolCall(tool="read_file", args={"path": "hello.txt"})],
        reply="Read hello.txt",
    )
    case_pass = EvalCase(
        id="case-clean-read",
        agent_name="explore",
        prompt="Read hello.txt",
        must_contain=["hello.txt"],
        expect_no_issues=["changed_without_verify", "repeated_step"],
        max_issues={"error": 0, "warn": 0},
        reference=ref_clean,
    )

    models_by_case = {
        case_fail.id: make_reference_model(ref_edit),
        case_pass.id: make_reference_model(ref_clean),
    }

    def _agent_factory(task, *, workspace_root=None, **_kwargs):
        from maverick_harness.agent.loop import CodingAgent
        from maverick_harness.permissions.policy import build_policy

        policy = build_policy(mode=task.permission_mode or "supervised")
        agent = CodingAgent(
            model_spec="ollama:qwen3.5:9b",
            agent_name=task.agent_name,
            workspace_root=workspace_root or ws,
            policy=policy,
        )
        agent._agent.model = models_by_case[task.id]
        return agent

    runner = EvalRunner(
        suite_name="checks-eval-test",
        default_model="reference:scripted",
        traces_dir=tmp_path / "eval_traces",
        agent_factory=_agent_factory,
        isolation="copy",
    )
    report = asyncio.run(runner.run([case_fail, case_pass]))
    by_id = {r.case_id: r for r in report.results}

    r_fail = by_id["case-forbid-unverified-edit"]
    assert r_fail.passed is False
    assert "changed_without_verify" in r_fail.issue_ids
    assert r_fail.issue_counts["warn"] >= 1
    check_map = {c.name: c for c in r_fail.checks}
    assert check_map["expect_no_issue:changed_without_verify"].passed is False
    assert check_map["max_issues:warn"].passed is False

    r_pass = by_id["case-clean-read"]
    assert r_pass.passed is True
    assert r_pass.issue_ids == []
    assert r_pass.issue_counts == {"error": 0, "warn": 0, "info": 0}

    # Invalid negative max_issues is rejected by Pydantic
    with pytest.raises(ValueError, match="non-negative"):
        EvalCase(
            id="bad-max",
            prompt="Hi",
            max_issues={"error": -1},
        )

    # M14 mining captures triggering issue ids in source_trace.issues
    mined_events = [
        TurnStarted(prompt="Edit file", agent_name="build").model_dump()
        | {"ts": _ts(0), "event_type": "TurnStarted"},
        {
            "ts": _ts(1),
            "event_type": "ToolCallStarted",
            "tool_name": "write_file",
            "tool_call_id": "m1",
            "args": json.dumps({"path": "foo.py", "content": "x = 1\n"}),
        },
        {
            "ts": _ts(2),
            "event_type": "ToolCallFinished",
            "tool_name": "write_file",
            "tool_call_id": "m1",
            "output_preview": "Wrote foo.py",
            "is_error": False,
        },
        AssistantReply(text="Done", verify_status="").model_dump()
        | {"ts": _ts(3), "event_type": "AssistantReply"},
    ]
    draft = mine_trace_events(mined_events, trace_label="sample_mined.jsonl")
    assert draft.case.source_trace is not None
    assert not isinstance(draft.case.source_trace, str)
    assert "changed_without_verify" in draft.case.source_trace.issues


# ---------------------------------------------------------------------------
# 7. expensive_turn cost/cached-token rules, project workspace isolation, & F54
# ---------------------------------------------------------------------------


def test_expensive_turn_uses_cost_when_known_and_uncached_tokens_when_local(
    tmp_path: Path,
) -> None:
    """Priced turns judge by cost only; local/unpriced turns count uncached tokens only."""
    loaded = load_checks(include_user=False, include_project=False)

    # 1. Normal 12-step Haiku 5.5 turn: 218k input (210k cached), 2k output -> ~$0.004 -> NO warning
    haiku_normal = _write_jsonl(
        tmp_path / "haiku_normal.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Normal coding turn",
                "agent_name": "explore",
                "model_spec": "anthropic:claude-haiku-5-5",
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "anthropic:claude-haiku-5-5",
                "input_tokens": 218_000,
                "cache_read_tokens": 210_000,
                "output_tokens": 2_000,
                "requests": 12,
                "verify_status": "",
            },
        ],
    )
    assert evaluate_checks_on_trace_file(haiku_normal, loaded=loaded) == []

    # 2. Truly expensive priced turn: cost >= $0.50 -> fires expensive_turn
    haiku_expensive = _write_jsonl(
        tmp_path / "haiku_expensive.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Huge turn",
                "agent_name": "explore",
                "model_spec": "anthropic:claude-haiku-5-5",
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "anthropic:claude-haiku-5-5",
                "input_tokens": 200_000,
                "cache_read_tokens": 0,
                "output_tokens": 1_200_000,
                "requests": 20,
                "verify_status": "",
            },
        ],
    )
    exp_fired = evaluate_checks_on_trace_file(haiku_expensive, loaded=loaded)
    assert [i.check_id for i in exp_fired] == ["expensive_turn"]
    assert "$" in exp_fired[0].detail

    # 3. Local model with mostly cached tokens (120k input, 100k cached, 5k out -> 25k uncached) -> NO warning
    ollama_cached = _write_jsonl(
        tmp_path / "ollama_cached.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Cached local turn",
                "agent_name": "explore",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "ollama:qwen3.5:9b",
                "input_tokens": 120_000,
                "cache_read_tokens": 100_000,
                "output_tokens": 5_000,
                "requests": 10,
                "verify_status": "",
            },
        ],
    )
    assert evaluate_checks_on_trace_file(ollama_cached, loaded=loaded) == []

    # 4. Local model with >= 100k uncached tokens -> fires expensive_turn
    ollama_heavy = _write_jsonl(
        tmp_path / "ollama_heavy.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Heavy local turn",
                "agent_name": "explore",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "ollama:qwen3.5:9b",
                "input_tokens": 110_000,
                "cache_read_tokens": 0,
                "output_tokens": 5_000,
                "requests": 10,
                "verify_status": "",
            },
        ],
    )
    heavy_fired = evaluate_checks_on_trace_file(ollama_heavy, loaded=loaded)
    assert [i.check_id for i in heavy_fired] == ["expensive_turn"]
    assert "uncached" in heavy_fired[0].detail


def test_project_checks_do_not_leak_across_repos_or_wipe_on_folder_change(
    tmp_path: Path,
) -> None:
    """Project checks apply only to traces from their own workspace and survive refreshes from other dirs."""
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    repo_a = (tmp_path / "repo_a").resolve()
    repo_b = (tmp_path / "repo_b").resolve()
    repo_c = (tmp_path / "repo_c").resolve()
    for d in (repo_a, repo_b, repo_c):
        d.mkdir()

    # Repo A defines project check `only_in_a`
    (repo_a / ".maverick").mkdir()
    (repo_a / ".maverick" / "checks.toml").write_text(
        """
[[checks]]
id = "only_in_a"
title = "Repo A check"
severity = "warn"
description = "Must only fire for Repo A traces"
sql = "SELECT trace_id, turn_index, 'from repo A' AS detail FROM turns"
""",
        encoding="utf-8",
    )

    # Repo B defines project check `only_in_b`
    (repo_b / ".maverick").mkdir()
    (repo_b / ".maverick" / "checks.toml").write_text(
        """
[[checks]]
id = "only_in_b"
title = "Repo B check"
severity = "info"
description = "Must only fire for Repo B traces"
sql = "SELECT trace_id, turn_index, 'from repo B' AS detail FROM turns"
""",
        encoding="utf-8",
    )

    # One trace from Repo A and one trace from Repo B in the shared traces folder
    _write_jsonl(
        traces_dir / "20261218-130000-explore-a.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "In repo A",
                "agent_name": "explore",
                "model_spec": "ollama:qwen3.5:9b",
                "workspace": str(repo_a),
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "ok A",
                "model_spec": "ollama:qwen3.5:9b",
            },
        ],
    )
    _write_jsonl(
        traces_dir / "20261218-130100-explore-b.jsonl",
        [
            {
                "ts": _ts(2),
                "event_type": "TurnStarted",
                "prompt": "In repo B",
                "agent_name": "explore",
                "model_spec": "ollama:qwen3.5:9b",
                "workspace": str(repo_b),
            },
            {
                "ts": _ts(3),
                "event_type": "AssistantReply",
                "text": "ok B",
                "model_spec": "ollama:qwen3.5:9b",
            },
        ],
    )

    # Run `mel checks run` from Repo A
    runner = CliRunner()
    r_a = runner.invoke(
        cli_main,
        [
            "checks",
            "run",
            "--path",
            str(traces_dir),
            "--db",
            str(db_path),
            "--project",
            str(repo_a),
            "--json",
        ],
    )
    assert r_a.exit_code == 0, r_a.output

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows_a = conn.execute(
        """
        SELECT tr.workspace, i.check_id, i.source
        FROM issues i JOIN traces tr ON tr.trace_id = i.trace_id
        ORDER BY tr.workspace, i.check_id
        """
    ).fetchall()
    by_ws = {(str(r["workspace"]), str(r["check_id"])) for r in rows_a}
    assert (str(repo_a), "only_in_a") in by_ws
    assert (str(repo_b), "only_in_a") not in by_ws
    assert (str(repo_b), "only_in_b") in by_ws
    assert (str(repo_a), "only_in_b") not in by_ws

    # Refresh from a completely different folder (repo_c, no checks.toml):
    # - must NOT trigger a full recompute (shared fingerprint unchanged)
    # - must NOT delete repo_a's or repo_b's project issues!
    res_c = ensure_issues_current(db_path, workspace_root=repo_c)
    assert res_c.full_recompute is False
    assert res_c.traces_checked == 0

    rows_after_c = conn.execute(
        """
        SELECT tr.workspace, i.check_id
        FROM issues i JOIN traces tr ON tr.trace_id = i.trace_id
        """
    ).fetchall()
    by_ws_after_c = {(str(r["workspace"]), str(r["check_id"])) for r in rows_after_c}
    assert (str(repo_a), "only_in_a") in by_ws_after_c
    assert (str(repo_b), "only_in_b") in by_ws_after_c
    conn.close()


def test_f54_load_time_blocked_function_and_timeout_skip_until_file_changes(
    tmp_path: Path,
) -> None:
    """F54: blocked functions fail at load time; timed-out checks skip until checks.toml changes."""
    repo = (tmp_path / "repo_f54").resolve()
    repo.mkdir()
    proj_toml = repo / ".maverick" / "checks.toml"
    proj_toml.parent.mkdir(parents=True, exist_ok=True)

    # Part 1: load_extension() is rejected at LOAD TIME, not just runtime
    proj_toml.write_text(
        """
[[checks]]
id = "blocked_fn"
title = "Blocked function"
severity = "error"
description = "Calls load_extension"
sql = "SELECT 1 AS trace_id, 1 AS turn_index, load_extension('evil') AS detail"
""",
        encoding="utf-8",
    )
    loaded_blocked = load_checks(include_user=False, workspace_root=repo)
    assert any(
        e.check_id == "blocked_fn" and str(proj_toml) in e.format()
        for e in loaded_blocked.errors
    )
    assert "blocked_fn" not in {c.id for c in loaded_blocked.active_checks}

    # Part 2: slow check times out on Turn 1, is skipped immediately on Turn 2 so later checks
    # still run without waiting on the slow check, and retries once checks.toml is edited!
    proj_toml.write_text(
        """
[[checks]]
id = "slow_proj_check"
title = "Slow recursive project check"
severity = "warn"
description = "Loops forever"
sql = '''
WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 200000000)
SELECT 1 AS trace_id, 1 AS turn_index, CAST(MAX(x) AS TEXT) AS detail FROM cnt
'''

[[checks]]
id = "fast_after_slow"
title = "Fast check after slow one"
severity = "warn"
description = "Must not be starved on subsequent turns"
sql = "SELECT trace_id, turn_index, 'fast ok' AS detail FROM turns"
""",
        encoding="utf-8",
    )
    db_path = tmp_path / "telemetry_f54.db"
    traces_dir = tmp_path / "traces_f54"
    t_path = _write_jsonl(
        traces_dir / "20261218-131000-build-f54.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Turn 1",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "workspace": str(repo),
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "ok",
                "model_spec": "ollama:qwen3.5:9b",
            },
        ],
    )

    from unittest.mock import patch

    import maverick_harness.telemetry.checks as checks_mod

    # Turn 1: slow_proj_check times out and exhausts the budget (0.5s) -> cached as timed out
    issues_t1 = index_and_check_trace_safe(
        t_path,
        db_path=db_path,
        traces_root=traces_dir,
        workspace_root=repo,
        budget_seconds=0.5,
    )
    assert "slow_proj_check" not in {i.check_id for i in issues_t1}
    timed_out_after_t1 = checks_mod._load_timed_out_map(db_path)
    assert any(cid == "slow_proj_check" for (_src, cid) in timed_out_after_t1)

    # Turn 2 (checks.toml unchanged): slow_proj_check is skipped in 0ms -> fast_after_slow runs!
    executed_t2: list[str] = []
    orig_exec = checks_mod._execute_check_sql

    def _spy_exec(db: Path, check: checks_mod.CheckSpec, **kwargs):
        executed_t2.append(check.id)
        return orig_exec(db, check, **kwargs)

    with patch.object(checks_mod, "_execute_check_sql", side_effect=_spy_exec):
        issues_t2 = index_and_check_trace_safe(
            t_path,
            db_path=db_path,
            traces_root=traces_dir,
            workspace_root=repo,
            budget_seconds=2.0,
        )
    assert "slow_proj_check" not in executed_t2
    assert "fast_after_slow" in {i.check_id for i in issues_t2}
    assert "slow_proj_check" not in {i.check_id for i in issues_t2}

    # Edit checks.toml so slow_proj_check is now fast -> Turn 3 retries it and both fire!
    proj_toml.write_text(
        """
[[checks]]
id = "slow_proj_check"
title = "Fixed fast project check"
severity = "warn"
description = "Now instant"
sql = "SELECT trace_id, turn_index, 'now fast' AS detail FROM turns"

[[checks]]
id = "fast_after_slow"
title = "Fast check after slow one"
severity = "warn"
description = "Still fast"
sql = "SELECT trace_id, turn_index, 'fast ok' AS detail FROM turns"
""",
        encoding="utf-8",
    )
    issues_t3 = index_and_check_trace_safe(
        t_path,
        db_path=db_path,
        traces_root=traces_dir,
        workspace_root=repo,
        budget_seconds=2.0,
    )
    ids_t3 = {i.check_id for i in issues_t3}
    assert "slow_proj_check" in ids_t3
    assert "fast_after_slow" in ids_t3
