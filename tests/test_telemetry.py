"""Tests for M32 Phase 1: telemetry SQLite index, reports, read-only SQL, CLI, and Web API."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import _run_headless
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore
from maverick_harness.telemetry import (
    QueryTimeoutError,
    UnsafeQueryError,
    describe_schema,
    extract_shell_command_key,
    generate_report,
    get_telemetry_status,
    index_trace_file,
    index_trace_file_safe,
    infer_surface_and_session,
    refresh_index,
    run_readonly_query,
)


def _write_jsonl(path: Path, records: list[dict[str, Any] | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for rec in records:
        if isinstance(rec, str):
            lines.append(rec)
        else:
            lines.append(json.dumps(rec, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ts(offset_seconds: int = 0, *, days_ago: int = 0) -> str:
    base = datetime.now(UTC) - timedelta(days=days_ago)
    return (base + timedelta(seconds=offset_seconds)).isoformat()


def test_indexing_all_event_types_incremental_truncate_delete_broken_and_legacy_paths(
    tmp_path: Path,
) -> None:
    """Every event type lands in the right table; incremental, rewrite, delete, broken lines, legacy paths."""
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"

    # 1. Rich trace with every event type + broken line + secret in prompt + full_output omitted
    web_trace = traces_dir / "web" / "20261218-090000-build-sess-web-001.jsonl"
    _write_jsonl(
        web_trace,
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Check db with sk-ant-api03-1234567890abcdef1234567890abcdef",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
            },
            "{not valid json at all",
            {
                "ts": _ts(1),
                "event_type": "PermissionDecision",
                "tool_name": "run_bash",
                "tool_call_id": "c1",
                "args": {"command": "git status"},
                "risk_class": "exec",
                "outcome": "approved_once",
                "source": "mode:supervised",
                "reason": "Requires approval",
                "decided_by": "user_web",
                "agent_name": "build",
            },
            {
                "ts": _ts(2),
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "args": json.dumps({"command": "git status --short"}),
                "tool_call_id": "c1",
            },
            {
                "ts": _ts(4),
                "event_type": "ToolCallFinished",
                "tool_name": "run_bash",
                "output_preview": "M README.md",
                "full_output": "SHOULD_NOT_BE_STORED_IN_SQLITE_FULL_BODY",
                "tool_call_id": "c1",
                "is_error": False,
                "output_ref": {
                    "path": "web/sess-web-001/c1.txt",
                    "size_bytes": 4096,
                    "line_count": 120,
                    "sha256": "a" * 64,
                },
            },
            {
                "ts": _ts(5),
                "event_type": "ContextCompacted",
                "before_messages": 20,
                "after_messages": 6,
                "tokens_before": 50_000,
                "tokens_after": 12_000,
                "decision_tokens": 50_000,
                "decision_source": "usage",
                "summary_chars": 800,
                "agent_name": "build",
            },
            {
                "ts": _ts(6),
                "event_type": "RepeatedCall",
                "tool_name": "read_file",
                "args_preview": '{"path": "a.py"}',
                "count": 3,
                "action": "noted",
                "agent_name": "build",
            },
            {
                "ts": _ts(7),
                "event_type": "VerifyFinished",
                "command": "uv run pytest -q",
                "status": "failed",
                "exit_code": 1,
                "duration_ms": 1500,
                "attempt": 1,
                "output_preview": "1 failed",
            },
            {
                "ts": _ts(9),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "anthropic:claude-haiku-5-5",
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_tokens": 300,
                "requests": 2,
                "duration_ms": 9000,
                "verify_status": "verify_failed",
            },
        ],
    )

    # 2. Legacy Zed trace + legacy TUI trace + eval trace
    zed_trace = traces_dir / "zed" / "20261218-091000-explore-acp-xyz99.jsonl"
    _write_jsonl(
        zed_trace,
        [
            {
                "ts": _ts(10),
                "event_type": "TurnStarted",
                "prompt": "Explore repo",
                "agent_name": "explore",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(12),
                "event_type": "RunError",
                "kind": "doom_loop",
                "message": "Doom-loop detected",
                "input_tokens": 500,
                "output_tokens": 50,
            },
        ],
    )
    tui_trace = traces_dir / "20261218-092000-build.jsonl"
    _write_jsonl(
        tui_trace,
        [
            {
                "ts": _ts(20),
                "event_type": "TurnStarted",
                "prompt": "Hello TUI",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(21),
                "event_type": "AssistantReply",
                "text": "Hi",
                "input_tokens": 200,
                "output_tokens": 40,
            },
        ],
    )
    eval_trace = traces_dir / "evals" / "suite-20261218" / "case1__t1.jsonl"
    _write_jsonl(
        eval_trace,
        [
            {
                "ts": _ts(30),
                "event_type": "TurnStarted",
                "prompt": "Eval case",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
            },
            {
                "ts": _ts(31),
                "event_type": "AssistantReply",
                "text": "Eval ok",
                "input_tokens": 100,
                "output_tokens": 20,
            },
        ],
    )

    stats1 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert stats1.files_scanned == 4
    assert stats1.files_indexed == 4
    assert stats1.broken_lines == 1

    # DB permissions must be 0600 on POSIX
    if os.name == "posix":
        mode = stat.S_IMODE(db_path.stat().st_mode)
        assert mode == 0o600

    # Verify every table got exact rows and secret was redacted + full_output not stored
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        traces = {
            r["rel_path"]: dict(r)
            for r in conn.execute("SELECT * FROM traces").fetchall()
        }
        assert len(traces) == 4
        assert (
            traces["web/20261218-090000-build-sess-web-001.jsonl"]["surface"] == "web"
        )
        assert (
            traces["web/20261218-090000-build-sess-web-001.jsonl"]["session_id"]
            == "sess-web-001"
        )
        assert (
            traces["web/20261218-090000-build-sess-web-001.jsonl"]["broken_lines"] == 1
        )
        assert traces["zed/20261218-091000-explore-acp-xyz99.jsonl"]["surface"] == "zed"
        assert (
            traces["zed/20261218-091000-explore-acp-xyz99.jsonl"]["session_id"]
            == "acp-xyz99"
        )
        assert traces["20261218-092000-build.jsonl"]["surface"] == "tui"
        assert (
            traces["20261218-092000-build.jsonl"]["session_id"]
            == "20261218-092000-build"
        )
        assert traces["evals/suite-20261218/case1__t1.jsonl"]["surface"] == "eval"

        # Secret redaction in turns.prompt
        web_turn = conn.execute(
            "SELECT prompt FROM turns WHERE session_id = 'sess-web-001'"
        ).fetchone()
        assert web_turn is not None
        assert "sk-ant-" not in web_turn["prompt"]
        assert "[REDACTED]" in web_turn["prompt"]

        # Tool call paired with duration_ms=2000, output_ref_path, size_bytes=4096, no full_output
        tc = conn.execute("SELECT * FROM tool_calls").fetchone()
        assert tc is not None
        assert tc["tool_name"] == "run_bash"
        assert tc["duration_ms"] == 2000
        assert tc["shell_key"] == "git status"
        assert tc["output_ref_path"] == "web/sess-web-001/c1.txt"
        assert tc["output_size_bytes"] == 4096
        assert tc["output_line_count"] == 120
        assert "SHOULD_NOT_BE_STORED" not in str(dict(tc))

        assert (
            conn.execute("SELECT COUNT(*) FROM permission_decisions").fetchone()[0] == 1
        )
        assert conn.execute("SELECT COUNT(*) FROM compactions").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM repeated_calls").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM verify_runs").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 1
    finally:
        conn.close()

    # Re-indexing without changes is idempotent (0 files indexed, 4 skipped)
    stats2 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert stats2.files_indexed == 0
    assert stats2.files_skipped == 4

    # Appending a second turn picks up only the new lines without duplicating Turn 1
    with tui_trace.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "ts": _ts(25),
                    "event_type": "TurnStarted",
                    "prompt": "Second turn",
                    "agent_name": "build",
                    "model_spec": "ollama:qwen3.5:9b",
                }
            )
            + "\n"
        )
        f.write(
            json.dumps(
                {
                    "ts": _ts(26),
                    "event_type": "AssistantReply",
                    "text": "Second reply",
                    "input_tokens": 150,
                    "output_tokens": 30,
                }
            )
            + "\n"
        )
    stats3 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert stats3.files_indexed == 1
    assert stats3.files_reindexed == 0
    q_turns = run_readonly_query(
        "SELECT COUNT(*) FROM turns WHERE session_id = '20261218-092000-build'",
        db_path=db_path,
    )
    assert q_turns.rows == [[2]]

    # Truncating/rewriting a file triggers clean re-index
    _write_jsonl(
        tui_trace,
        [
            {
                "ts": _ts(28),
                "event_type": "TurnStarted",
                "prompt": "Rewritten single turn",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            }
        ],
    )
    stats4 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert stats4.files_reindexed == 1
    q_rewritten = run_readonly_query(
        "SELECT prompt FROM turns WHERE session_id = '20261218-092000-build'",
        db_path=db_path,
    )
    assert q_rewritten.rows == [["Rewritten single turn"]]

    # Deleting a file removes its rows (ON DELETE CASCADE)
    zed_trace.unlink()
    stats5 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert stats5.files_deleted == 1
    q_zed = run_readonly_query(
        "SELECT COUNT(*) FROM errors",
        db_path=db_path,
    )
    assert q_zed.rows == [[0]]

    # Schema version mismatch triggers automatic rebuild
    conn2 = sqlite3.connect(str(db_path))
    conn2.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
    conn2.commit()
    conn2.close()
    stats6 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert stats6.schema_rebuilt is True
    assert stats6.files_indexed == 3


def test_readonly_sql_safety_row_limit_and_timeout(tmp_path: Path) -> None:
    """Query engine refuses writes/ATTACH/PRAGMA/load_extension and enforces row & time caps."""
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    tpath = traces_dir / "20261218-100000-build.jsonl"
    _write_jsonl(
        tpath,
        [
            {
                "ts": _ts(i),
                "event_type": "TurnStarted",
                "prompt": f"Turn {i}",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            }
            for i in range(15)
        ],
    )
    refresh_index(db_path=db_path, traces_dir=traces_dir)

    blocked_queries = [
        "INSERT INTO traces (file_path, rel_path, source_root, surface, session_id) VALUES ('a','a','a','tui','s')",
        "UPDATE turns SET prompt = 'hacked'",
        "DELETE FROM turns",
        "DROP TABLE turns",
        "ATTACH DATABASE '/tmp/evil.db' AS evil",
        "PRAGMA journal_mode = DELETE",
        "PRAGMA user_version = 42",
        "SELECT 1; DELETE FROM turns",
        "SELECT load_extension('/tmp/evil.so')",
        "SELECT randomblob(10000000)",
    ]
    for bad_sql in blocked_queries:
        with pytest.raises(UnsafeQueryError):
            run_readonly_query(bad_sql, db_path=db_path)

    # Row limit caps results and marks truncated=True
    limited = run_readonly_query(
        "SELECT turn_index FROM turns ORDER BY turn_index", db_path=db_path, limit=5
    )
    assert len(limited.rows) == 5
    assert limited.truncated is True

    # Timeout aborts runaway recursive CTE
    with pytest.raises(QueryTimeoutError):
        run_readonly_query(
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 100000000) SELECT SUM(x) FROM cnt",
            db_path=db_path,
            timeout_seconds=0.05,
        )

    # Schema inspection lists all core tables
    schema = describe_schema(db_path=db_path)
    names = {t["table"] for t in schema}
    assert {
        "traces",
        "turns",
        "tool_calls",
        "permission_decisions",
        "errors",
        "compactions",
        "verify_runs",
        "repeated_calls",
    }.issubset(names)


def test_concurrent_tui_and_web_indexing_no_lock_errors(tmp_path: Path) -> None:
    """Simultaneous indexing from TUI and Web threads causes no database-is-locked errors."""
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"
    files: list[Path] = []
    for i in range(12):
        subdir = traces_dir / ("web" if i % 2 == 0 else "")
        fp = subdir / f"20261218-1000{i:02d}-build-sess-{i}.jsonl"
        _write_jsonl(
            fp,
            [
                {
                    "ts": _ts(i),
                    "event_type": "TurnStarted",
                    "prompt": f"Concurrent prompt {i}",
                    "agent_name": "build",
                    "model_spec": "ollama:qwen3.5:9b",
                    "surface": "web" if i % 2 == 0 else "tui",
                    "session_id": f"sess-{i}",
                },
                {
                    "ts": _ts(i + 1),
                    "event_type": "AssistantReply",
                    "text": f"Reply {i}",
                    "input_tokens": 100,
                    "output_tokens": 20,
                },
            ],
        )
        files.append(fp)

    errors: list[Exception] = []

    def _worker(batch: list[Path]) -> None:
        try:
            for fp in batch:
                index_trace_file(fp, db_path=db_path, traces_root=traces_dir)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(files[0::2],)),
        threading.Thread(target=_worker, args=(files[1::2],)),
        threading.Thread(
            target=lambda: refresh_index(db_path=db_path, traces_dir=traces_dir)
        ),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert errors == []
    st = get_telemetry_status(db_path)
    assert st.trace_count == 12
    assert st.turn_count == 12


def test_all_six_reports_exact_values_shell_candidates_and_eval_exclusion(
    tmp_path: Path,
) -> None:
    """Fixture traces produce exact metrics across all 6 reports; evals excluded by default."""
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"

    # Session 1 (web, cloud model): 2x `git status`, 1x one-off `ls`, 1 error tool, 1 verify fail, 1 recall miss
    _write_jsonl(
        traces_dir / "web" / "20261218-080000-build-sess-1.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Fix bug",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
                "surface": "web",
                "session_id": "sess-1",
            },
            {
                "ts": _ts(1),
                "event_type": "PermissionDecision",
                "tool_name": "run_bash",
                "risk_class": "exec",
                "outcome": "approved_once",
                "source": "mode:supervised",
            },
            {
                "ts": _ts(1),
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "tool_call_id": "s1_c1",
                "args": json.dumps({"command": "git status --short"}),
            },
            {
                "ts": _ts(2),
                "event_type": "ToolCallFinished",
                "tool_name": "run_bash",
                "tool_call_id": "s1_c1",
                "output_preview": "M a.py",
                "is_error": False,
            },
            {
                "ts": _ts(3),
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "tool_call_id": "s1_c2",
                "args": json.dumps({"command": "cd sub && git status"}),
            },
            {
                "ts": _ts(6),
                "event_type": "ToolCallFinished",
                "tool_name": "run_bash",
                "tool_call_id": "s1_c2",
                "output_preview": "Error: exit 1",
                "is_error": True,
            },
            {
                "ts": _ts(7),
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "tool_call_id": "s1_c3",
                "args": json.dumps({"command": "ls -la"}),
            },
            {
                "ts": _ts(8),
                "event_type": "ToolCallFinished",
                "tool_name": "run_bash",
                "tool_call_id": "s1_c3",
                "output_preview": "file.txt",
                "is_error": False,
            },
            {
                "ts": _ts(9),
                "event_type": "ToolCallStarted",
                "tool_name": "recall_output",
                "tool_call_id": "s1_c4",
                "args": json.dumps({"call_id": "gone"}),
            },
            {
                "ts": _ts(10),
                "event_type": "ToolCallFinished",
                "tool_name": "recall_output",
                "tool_call_id": "s1_c4",
                "output_preview": "Output for gone is no longer available.",
                "is_error": False,
            },
            {
                "ts": _ts(11),
                "event_type": "VerifyFinished",
                "command": "uv run pytest -q",
                "status": "failed",
                "exit_code": 1,
                "duration_ms": 500,
                "attempt": 1,
            },
            {
                "ts": _ts(12),
                "event_type": "AssistantReply",
                "text": "Done",
                "model_spec": "anthropic:claude-haiku-5-5",
                "input_tokens": 100_000,
                "output_tokens": 10_000,
                "cache_read_tokens": 20_000,
                "requests": 3,
                "duration_ms": 12_000,
            },
        ],
    )

    # Session 2 (tui, local model): 1x `git status` (total 3 across 2 sessions -> tool candidate!)
    # + 3x `pytest` in ONLY 1 session (NOT a candidate because sessions == 1) + denied decision + doom_loop error
    _write_jsonl(
        traces_dir / "20261218-081500-build.jsonl",
        [
            {
                "ts": _ts(20),
                "event_type": "TurnStarted",
                "prompt": "Run tests",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "tui",
                "session_id": "sess-2",
            },
            {
                "ts": _ts(21),
                "event_type": "PermissionDecision",
                "tool_name": "run_bash",
                "risk_class": "exec",
                "outcome": "denied_rule",
                "source": "hard_deny",
            },
            {
                "ts": _ts(22),
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "tool_call_id": "s2_c1",
                "args": json.dumps({"command": "git status"}),
            },
            {
                "ts": _ts(23),
                "event_type": "ToolCallFinished",
                "tool_name": "run_bash",
                "tool_call_id": "s2_c1",
                "output_preview": "clean",
                "is_error": False,
            },
            *[
                ev
                for k in range(3)
                for ev in (
                    {
                        "ts": _ts(24 + k * 2),
                        "event_type": "ToolCallStarted",
                        "tool_name": "run_bash",
                        "tool_call_id": f"s2_p{k}",
                        "args": json.dumps({"command": "pytest -q"}),
                    },
                    {
                        "ts": _ts(25 + k * 2),
                        "event_type": "ToolCallFinished",
                        "tool_name": "run_bash",
                        "tool_call_id": f"s2_p{k}",
                        "output_preview": "ok",
                        "is_error": False,
                    },
                )
            ],
            {
                "ts": _ts(35),
                "event_type": "RunError",
                "kind": "doom_loop",
                "message": "Doom-loop detected",
                "input_tokens": 5000,
                "output_tokens": 400,
            },
        ],
    )

    # Eval trace (should be EXCLUDED by default!)
    _write_jsonl(
        traces_dir / "evals" / "perm-20261218" / "case_a__t1.jsonl",
        [
            {
                "ts": _ts(40),
                "event_type": "TurnStarted",
                "prompt": "Eval turn",
                "agent_name": "build",
                "model_spec": "anthropic:claude-haiku-5-5",
            },
            {
                "ts": _ts(41),
                "event_type": "AssistantReply",
                "text": "Eval ok",
                "input_tokens": 9999,
                "output_tokens": 999,
            },
        ],
    )

    refresh_index(db_path=db_path, traces_dir=traces_dir)

    # 1. Overview (excludes evals by default)
    ov = generate_report("overview", db_path=db_path, since="30d")
    assert ov["summary"]["runs"] == 2
    assert ov["summary"]["sessions"] == 2
    assert ov["summary"]["turns"] == 2
    assert ov["summary"]["tool_calls"] == 8
    assert ov["summary"]["errors"] == 1
    assert ov["summary"]["verify_runs"] == 1
    assert ov["summary"]["cost_usd"] is not None and ov["summary"]["cost_usd"] > 0

    ov_with_evals = generate_report(
        "overview", db_path=db_path, since="30d", include_evals=True
    )
    assert ov_with_evals["summary"]["runs"] == 3
    assert ov_with_evals["summary"]["turns"] == 3

    # 2. Tools
    tools = generate_report("tools", db_path=db_path, since="30d")
    by_tool = {t["tool_name"]: t for t in tools["tools"]}
    assert by_tool["run_bash"]["calls"] == 7
    assert by_tool["run_bash"]["errors"] == 1
    assert by_tool["run_bash"]["p50_duration_ms"] == 1000
    assert by_tool["run_bash"]["p95_duration_ms"] >= 2000

    # 3. Shell
    shell = generate_report("shell", db_path=db_path, since="30d")
    by_cmd = {c["command_key"]: c for c in shell["commands"]}
    assert by_cmd["git status"]["uses"] == 3
    assert by_cmd["git status"]["sessions"] == 2
    assert by_cmd["git status"]["tool_candidate"] is True
    assert by_cmd["pytest"]["uses"] == 3
    assert by_cmd["pytest"]["sessions"] == 1
    assert by_cmd["pytest"]["tool_candidate"] is False
    assert by_cmd["ls"]["uses"] == 1
    assert by_cmd["ls"]["tool_candidate"] is False
    assert shell["summary"]["tool_candidates"] == 1

    # 4. Approvals
    appr = generate_report("approvals", db_path=db_path, since="30d")
    assert appr["summary"]["total"] == 2
    assert appr["summary"]["asked"] == 1
    assert appr["summary"]["approved_once"] == 1
    assert appr["summary"]["denied_rule"] == 1

    # 5. Failures
    fail = generate_report("failures", db_path=db_path, since="30d")
    assert fail["summary"]["total_errors"] == 1
    assert fail["summary"]["verify_failures"] == 1
    assert fail["summary"]["recall_misses"] == 1
    assert fail["error_kinds"][0]["kind"] == "doom_loop"

    # 6. Cost (cloud priced, local ollama shows cost_usd=None)
    cost = generate_report("cost", db_path=db_path, since="30d")
    by_model = {m["model_spec"]: m for m in cost["by_model"]}
    assert by_model["anthropic:claude-haiku-5-5"]["cost_usd"] is not None
    assert by_model["ollama:qwen3.5:9b"]["cost_usd"] is None
    assert by_model["ollama:qwen3.5:9b"]["is_local"] is True
    assert by_model["ollama:qwen3.5:9b"]["input_tokens"] == 5000

    # Extra normalization sanity checks
    assert extract_shell_command_key("FOO=1 uv run pytest -q tests/") == "uv run pytest"
    assert extract_shell_command_key("python3 -m ruff check src") == "python -m ruff"


def test_cli_telemetry_commands_doctor_and_web_api_security(
    tmp_path: Path,
) -> None:
    """CLI reports, query (json/csv), schema, rebuild, doctor row, and Web API auth/422/no-SQL."""
    fake_home = Path.home()
    traces_dir = fake_home / ".maverick" / "traces"
    db_path = fake_home / ".maverick" / "telemetry.db"
    extra_repo_traces = tmp_path / "repo_traces"

    _write_jsonl(
        traces_dir / "20261218-110000-build.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Check status",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            },
            {
                "ts": _ts(1),
                "event_type": "AssistantReply",
                "text": "ok",
                "input_tokens": 123,
                "output_tokens": 45,
            },
        ],
    )
    _write_jsonl(
        extra_repo_traces / "20261218-110500-build.jsonl",
        [
            {
                "ts": _ts(5),
                "event_type": "TurnStarted",
                "prompt": "Extra repo trace",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
            }
        ],
    )

    runner = CliRunner()

    # Default overview indexes only ~/.maverick/traces (1 run)
    r_ov = runner.invoke(cli_main, ["telemetry", "overview", "--json"])
    assert r_ov.exit_code == 0, r_ov.output
    ov_data = json.loads(r_ov.output)
    assert ov_data["summary"]["runs"] == 1

    # Passing --path includes extra repo traces too (2 runs)
    r_extra = runner.invoke(
        cli_main,
        ["telemetry", "overview", "--path", str(extra_repo_traces), "--json"],
    )
    assert r_extra.exit_code == 0, r_extra.output
    assert json.loads(r_extra.output)["summary"]["runs"] == 2

    # All other CLI report subcommands run cleanly
    for sub in ("tools", "shell", "approvals", "failures", "cost"):
        res = runner.invoke(cli_main, ["telemetry", sub, "--json"])
        assert res.exit_code == 0, f"{sub}: {res.output}"
        assert json.loads(res.output)["report"] == sub

    # Rebuild + schema + query (json & csv) + unsafe query rejected
    r_reb = runner.invoke(cli_main, ["telemetry", "rebuild", "--json"])
    assert r_reb.exit_code == 0
    assert json.loads(r_reb.output)["files_indexed"] == 1

    r_sch = runner.invoke(cli_main, ["telemetry", "schema", "--json"])
    assert r_sch.exit_code == 0
    assert any(t["table"] == "tool_calls" for t in json.loads(r_sch.output))

    r_q_json = runner.invoke(
        cli_main, ["telemetry", "query", "SELECT COUNT(*) AS n FROM turns", "--json"]
    )
    assert r_q_json.exit_code == 0
    assert json.loads(r_q_json.output)["rows"] == [{"n": 1}]

    r_q_csv = runner.invoke(
        cli_main, ["telemetry", "query", "SELECT COUNT(*) AS n FROM turns", "--csv"]
    )
    assert r_q_csv.exit_code == 0
    assert r_q_csv.output.splitlines() == ["n", "1"]

    r_bad = runner.invoke(cli_main, ["telemetry", "query", "DELETE FROM turns"])
    assert r_bad.exit_code != 0

    # mel doctor includes the Telemetry row
    r_doc = runner.invoke(cli_main, ["doctor", "--no-mcp"])
    assert "Telemetry" in r_doc.output
    assert "1 trace(s)" in r_doc.output

    # Web API: auth required, valid report works, 422 on bad range/surface, 404 on unknown report & NO SQL endpoint
    app = create_app(
        api_token="tok-m32",
        default_workspace_root=tmp_path,
        traces_dir=traces_dir,
        telemetry_db_path=db_path,
        session_store=SessionStore(tmp_path / "web_m32.db"),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    headers = {"Authorization": "Bearer tok-m32"}

    # Missing auth -> 401
    assert client.get("/api/telemetry/reports/overview").status_code == 401

    # Valid report -> 200
    r_api = client.get("/api/telemetry/reports/overview?since=30d", headers=headers)
    assert r_api.status_code == 200
    assert r_api.json()["summary"]["runs"] == 1

    # Bad range & bad surface -> 422
    assert (
        client.get(
            "/api/telemetry/reports/overview?since=not-a-range", headers=headers
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/telemetry/reports/overview?since=0d", headers=headers
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/telemetry/reports/overview?surface=bogus", headers=headers
        ).status_code
        == 422
    )

    # Unknown report -> 404
    assert client.get("/api/telemetry/reports/nope", headers=headers).status_code == 404

    # No SQL endpoint in Phase 1 -> 404 (GET) / 404 or 405 (POST)
    assert client.post(
        "/api/telemetry/query",
        json={"sql": "SELECT 1"},
        headers=headers,
    ).status_code in {404, 405}
    assert (
        client.get("/api/telemetry/query?sql=SELECT+1", headers=headers).status_code
        == 404
    )


def test_turn_path_nonfatal_on_unwritable_db_and_fast_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn still finishes cleanly when telemetry DB cannot be written, and indexing is fast."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    ws = tmp_path / "ws"
    ws.mkdir()
    trace_path = tmp_path / "traces" / "20261218-120000-build.jsonl"

    # Point db_path to an existing directory so SQLite open fails -> must NEVER raise!
    unwritable_db = tmp_path / "not_a_file_dir"
    unwritable_db.mkdir()

    def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="Still succeeded!")])

    agent = CodingAgent(
        model_spec="openai:gpt-4o-mini",
        workspace_root=ws,
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
    )
    agent._agent.model = FunctionModel(_model)
    runner = HarnessRunner(agent, surface="cli", session_id="nonfatal-1")

    rc = asyncio.run(
        _run_headless(
            runner,
            "Say hello",
            trace_path=trace_path,
            telemetry_db_path=unwritable_db,
        )
    )
    assert rc == 0
    assert trace_path.is_file()

    # Check TurnStarted emitted surface & session_id
    first_ev = json.loads(trace_path.read_text(encoding="utf-8").splitlines()[0])
    assert first_ev["event_type"] == "TurnStarted"
    assert first_ev["surface"] == "cli"
    assert first_ev["session_id"] == "nonfatal-1"

    # Non-fatal direct wrapper also swallows errors cleanly
    index_trace_file_safe(trace_path, db_path=unwritable_db)

    # Measure normal indexing overhead on a real DB (generous ceiling under parallel xdist)
    good_db = tmp_path / "good_telemetry.db"
    t0 = time.perf_counter()
    index_trace_file(trace_path, db_path=good_db, traces_root=trace_path.parent)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 2000.0, (
        f"Single-turn indexing took too long: {elapsed_ms:.1f}ms"
    )
    assert get_telemetry_status(good_db).turn_count == 1


def test_infer_surface_and_session_helper(tmp_path: Path) -> None:
    """Path inference handles web, zed, evals, and root TUI trace files."""
    root = tmp_path / "traces"
    assert infer_surface_and_session(
        root / "web" / "20261218-120000-build-sess-abc123.jsonl", root
    ) == ("web", "sess-abc123", "web/20261218-120000-build-sess-abc123.jsonl")
    assert infer_surface_and_session(
        root / "zed" / "20261218-120000-plan-acp-999.jsonl", root
    ) == ("zed", "acp-999", "zed/20261218-120000-plan-acp-999.jsonl")
    assert infer_surface_and_session(
        root / "evals" / "suite-1" / "case_x__t1.jsonl", root
    ) == ("eval", "suite-1/case_x__t1", "evals/suite-1/case_x__t1.jsonl")
    assert infer_surface_and_session(root / "20261218-120000-build.jsonl", root) == (
        "tui",
        "20261218-120000-build",
        "20261218-120000-build.jsonl",
    )


def test_half_written_last_line_and_haiku_55_pricing(tmp_path: Path) -> None:
    """Half-written lines without trailing newline are deferred cleanly; Haiku 5.5 uses official pricing."""
    from maverick_harness.agent.factory import estimate_cost_usd
    from maverick_harness.telemetry import rebuild_index

    # Official Haiku 5.5 rates: $0.10/M input, $0.01/M cache read, $0.50/M output
    haiku_cost = estimate_cost_usd(
        "anthropic:claude-haiku-5-5",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=500_000,
    )
    assert haiku_cost is not None
    assert haiku_cost == pytest.approx(0.05 + 0.005 + 0.50)

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir(parents=True)
    db_path = tmp_path / "telemetry.db"
    tpath = traces_dir / "20261218-130000-build.jsonl"

    line1 = json.dumps(
        {
            "ts": _ts(0),
            "event_type": "TurnStarted",
            "prompt": "First turn",
            "agent_name": "build",
            "model_spec": "anthropic:claude-haiku-5-5",
        }
    )
    line2 = json.dumps(
        {
            "ts": _ts(1),
            "event_type": "AssistantReply",
            "text": "First reply",
            "input_tokens": 1000,
            "output_tokens": 100,
        }
    )
    line3 = json.dumps(
        {
            "ts": _ts(2),
            "event_type": "TurnStarted",
            "prompt": "Second turn split mid-write",
            "agent_name": "build",
            "model_spec": "anthropic:claude-haiku-5-5",
        }
    )
    line4 = json.dumps(
        {
            "ts": _ts(3),
            "event_type": "AssistantReply",
            "text": "Second reply",
            "input_tokens": 2000,
            "output_tokens": 200,
        }
    )

    # First-line partial write (no newline yet) -> 0 turns, 0 broken lines
    half1 = line1[: len(line1) // 2]
    tpath.write_text(half1, encoding="utf-8")
    s0 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert s0.broken_lines == 0
    assert get_telemetry_status(db_path).turn_count == 0

    # Complete Turn 1 + half of Turn 2 (no trailing newline on line3)
    split_at = len(line3) // 2
    tpath.write_text(f"{line1}\n{line2}\n{line3[:split_at]}", encoding="utf-8")
    s1 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert s1.broken_lines == 0
    assert get_telemetry_status(db_path).turn_count == 1
    assert get_telemetry_status(db_path).broken_lines == 0

    # Refreshing again while still half-written keeps 0 broken lines and 1 turn
    s1b = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert s1b.broken_lines == 0
    assert get_telemetry_status(db_path).turn_count == 1

    # Append the rest of line3 + newline + line4 + newline
    with tpath.open("a", encoding="utf-8") as f:
        f.write(f"{line3[split_at:]}\n{line4}\n")
    s2 = refresh_index(db_path=db_path, traces_dir=traces_dir)
    assert s2.broken_lines == 0
    ov_inc = generate_report("overview", db_path=db_path, since="30d")
    assert ov_inc["summary"]["turns"] == 2
    assert ov_inc["summary"]["broken_lines"] == 0
    assert ov_inc["summary"]["input_tokens"] == 3000
    assert ov_inc["summary"]["output_tokens"] == 300

    # Rebuild produces identical counts and 0 broken lines
    reb = rebuild_index(db_path=db_path, traces_dir=traces_dir)
    assert reb.broken_lines == 0
    ov_reb = generate_report("overview", db_path=db_path, since="30d")
    assert ov_reb["summary"] == ov_inc["summary"]


def test_f51_query_string_length_limit_and_f52_compound_shell_commands(
    tmp_path: Path,
) -> None:
    """F51 caps SQL string/blob size at 10 MB; F52 records every part of compound shell commands."""
    from maverick_harness.telemetry import extract_shell_command_parts

    # F52: unit-level compound command extraction (including quotes and pipes)
    assert extract_shell_command_parts("git status . && wc -l app.log") == [
        ("git status", "git status ."),
        ("wc", "wc -l app.log"),
    ]
    assert extract_shell_command_parts("cd sub && git status . && wc -l app.log") == [
        ("git status", "git status ."),
        ("wc", "wc -l app.log"),
    ]
    assert extract_shell_command_parts("grep 'a && b' app.log | wc -l") == [
        ("grep", "grep 'a && b' app.log"),
        ("wc", "wc -l"),
    ]
    # F53: command substitutions ($(...) and backticks) are not split; standalone cd/export ignored
    assert extract_shell_command_parts("echo $(ls; pwd)") == [
        ("echo", "echo $(ls; pwd)")
    ]
    assert extract_shell_command_parts("echo `ls; pwd`") == [("echo", "echo `ls; pwd`")]
    assert extract_shell_command_parts("echo $(ls && pwd) && wc -l app.log") == [
        ("echo", "echo $(ls && pwd)"),
        ("wc", "wc -l app.log"),
    ]
    assert extract_shell_command_parts("cd foo") == []
    assert extract_shell_command_parts("cd foo && export FOO=1") == []

    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "telemetry.db"

    # Session 1: 2 compound calls `git status . && wc -l app.log`
    _write_jsonl(
        traces_dir / "web" / "20261218-140000-build-sess-c1.jsonl",
        [
            {
                "ts": _ts(0),
                "event_type": "TurnStarted",
                "prompt": "Check repo and log lines",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "web",
                "session_id": "sess-c1",
            },
            *[
                ev
                for k in range(2)
                for ev in (
                    {
                        "ts": _ts(1 + k * 2),
                        "event_type": "ToolCallStarted",
                        "tool_name": "run_bash",
                        "tool_call_id": f"c1_{k}",
                        "args": json.dumps(
                            {"command": "git status . && wc -l app.log"}
                        ),
                    },
                    {
                        "ts": _ts(2 + k * 2),
                        "event_type": "ToolCallFinished",
                        "tool_name": "run_bash",
                        "tool_call_id": f"c1_{k}",
                        "output_preview": "ok",
                        "is_error": False,
                    },
                )
            ],
        ],
    )

    # Session 2: 1 compound call `git status . && wc -l app.log`
    _write_jsonl(
        traces_dir / "20261218-140500-build.jsonl",
        [
            {
                "ts": _ts(10),
                "event_type": "TurnStarted",
                "prompt": "Check again",
                "agent_name": "build",
                "model_spec": "ollama:qwen3.5:9b",
                "surface": "tui",
                "session_id": "sess-c2",
            },
            {
                "ts": _ts(11),
                "event_type": "ToolCallStarted",
                "tool_name": "run_bash",
                "tool_call_id": "c2_0",
                "args": json.dumps({"command": "git status . && wc -l app.log"}),
            },
            {
                "ts": _ts(12),
                "event_type": "ToolCallFinished",
                "tool_name": "run_bash",
                "tool_call_id": "c2_0",
                "output_preview": "ok",
                "is_error": False,
            },
        ],
    )

    refresh_index(db_path=db_path, traces_dir=traces_dir)

    # F52: BOTH `git status` and `wc` appear with 3 uses across 2 sessions -> both tool candidates!
    shell = generate_report("shell", db_path=db_path, since="30d")
    by_cmd = {c["command_key"]: c for c in shell["commands"]}
    assert shell["summary"]["total_shell_calls"] == 3
    assert shell["summary"]["tool_candidates"] == 2
    assert by_cmd["git status"]["uses"] == 3
    assert by_cmd["git status"]["sessions"] == 2
    assert by_cmd["git status"]["tool_candidate"] is True
    assert by_cmd["wc"]["uses"] == 3
    assert by_cmd["wc"]["sessions"] == 2
    assert by_cmd["wc"]["tool_candidate"] is True

    # F51: SQLITE_LIMIT_LENGTH (10 MB) prevents building huge strings:
    # - printf('%.*c', 300000000, 'x') either returns NULL or raises sqlite3.DataError
    #   depending on the libsqlite3 build (never allocates 300 MB)
    # - replace() expanding past 10 MB always raises sqlite3.DataError
    try:
        res_printf = run_readonly_query(
            "SELECT printf('%.*c', 300000000, 'x')", db_path=db_path
        )
        assert res_printf.rows == [[None]]
    except sqlite3.DataError:
        pass

    with pytest.raises(sqlite3.DataError):
        run_readonly_query(
            "SELECT replace(printf('%.*c', 5000000, 'x'), 'x', 'xxx')",
            db_path=db_path,
        )

    cli_res = CliRunner().invoke(
        cli_main,
        [
            "telemetry",
            "query",
            "SELECT replace(printf('%.*c', 5000000, 'x'), 'x', 'xxx')",
            "--db",
            str(db_path),
        ],
    )
    assert cli_res.exit_code != 0
    assert "too big" in cli_res.output.lower() or "failed" in cli_res.output.lower()


def test_f58_concurrent_schema_init_and_version_upgrade_no_table_race(
    tmp_path: Path,
) -> None:
    """F58: concurrent writers initializing or upgrading telemetry.db never drop tables mid-flight."""
    traces_dir = tmp_path / "traces"
    files: list[Path] = []
    for i in range(8):
        fp = traces_dir / "web" / f"20261219-10{i:02d}00-build-sess-{i}.jsonl"
        _write_jsonl(
            fp,
            [
                {
                    "ts": _ts(i),
                    "event_type": "TurnStarted",
                    "prompt": f"Race prompt {i}",
                    "agent_name": "build",
                    "model_spec": "ollama:qwen3.5:9b",
                    "surface": "web",
                    "session_id": f"sess-race-{i}",
                },
                {
                    "ts": _ts(i + 1),
                    "event_type": "ToolCallStarted",
                    "tool_name": "read_file",
                    "tool_call_id": f"tc-{i}",
                    "args": '{"path": "a.py"}',
                },
                {
                    "ts": _ts(i + 2),
                    "event_type": "ToolCallFinished",
                    "tool_name": "read_file",
                    "tool_call_id": f"tc-{i}",
                    "output_preview": "ok",
                },
                {
                    "ts": _ts(i + 3),
                    "event_type": "AssistantReply",
                    "text": f"Done {i}",
                    "input_tokens": 100,
                    "output_tokens": 20,
                },
            ],
        )
        files.append(fp)

    # Stress both fresh creation and schema-version upgrade under barrier-synchronized concurrency
    for mode in ("fresh", "upgrade"):
        db_path = tmp_path / f"telemetry_{mode}.db"
        if mode == "upgrade":
            # Seed a legacy schema_version=1 database so every thread enters _ensure_schema
            # expecting to upgrade, racing at the exact barrier point.
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("CREATE TABLE traces (trace_id INTEGER PRIMARY KEY)")
            conn.execute("INSERT INTO meta(key, value) VALUES ('schema_version', '1')")
            conn.commit()
            conn.close()

        barrier = threading.Barrier(len(files))
        errors: list[Exception] = []

        def _worker(
            fp: Path,
            b: threading.Barrier = barrier,
            db: Path = db_path,
            errs: list[Exception] = errors,
        ) -> None:
            try:
                b.wait(timeout=10)
                index_trace_file(fp, db_path=db, traces_root=traces_dir)
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        threads = [threading.Thread(target=_worker, args=(fp,)) for fp in files]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert errors == [], f"Errors in mode={mode}: {errors}"
        st = get_telemetry_status(db_path)
        assert st.trace_count == len(files)
        assert st.turn_count == len(files)
        assert st.tool_call_count == len(files)
