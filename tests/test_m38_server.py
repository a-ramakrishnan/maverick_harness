"""Tests for M38 Phase 1: VS Code extension server support (Python)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main as cli_main
from maverick_harness.server.app import API_VERSION, create_app
from maverick_harness.server.lifecycle import (
    bind_listen_socket,
    emit_ready_json,
    format_ready_payload,
    is_process_alive,
    watch_parent_pid,
)
from maverick_harness.store.sessions import DatabaseLockedError
from maverick_harness.tools.files import (
    PREVIEW_MAX_BYTES,
    build_file_edit_preview,
    make_file_tools,
)

# ---------------------------------------------------------------------------
# 1. Ready JSON line (no token), port 0 binding, and /api/health api_version
# ---------------------------------------------------------------------------


def test_ready_payload_has_no_token_and_port_zero_binds_ephemeral() -> None:
    payload = format_ready_payload(
        host="127.0.0.1",
        port=54321,
        pid=1234,
        version="0.10.1",
        api_version=API_VERSION,
    )
    assert payload == {
        "event": "ready",
        "host": "127.0.0.1",
        "port": 54321,
        "pid": 1234,
        "version": "0.10.1",
        "api_version": API_VERSION,
    }
    assert "token" not in payload
    assert "api_token" not in payload

    import io

    buf = io.StringIO()
    emit_ready_json(
        host="127.0.0.1",
        port=43210,
        pid=999,
        version="0.10.1",
        api_version=API_VERSION,
        stream=buf,
    )
    lines = buf.getvalue().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["event"] == "ready"
    assert parsed["port"] == 43210
    assert "token" not in parsed

    sock, bound_port = bind_listen_socket("127.0.0.1", 0)
    try:
        assert bound_port > 0
        assert sock.getsockname()[1] == bound_port
    finally:
        sock.close()


def test_health_reports_api_version_and_session_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-m38-test")
    app = create_app(
        api_token="tok-health",
        default_model="openai:gpt-4o",
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        session_locks=True,
        mcp_enabled=False,
        trace_sessions=False,
    )
    try:
        client = TestClient(app, base_url="http://127.0.0.1:8420")
        resp = client.get("/api/health", headers={"Authorization": "Bearer tok-health"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["api_version"] == API_VERSION
        assert isinstance(body["version"], str) and body["version"]
        assert body["session_locks"] is True
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


# ---------------------------------------------------------------------------
# 2. Plain --serve takes full DB lock; --session-locks shares DB with 409
# ---------------------------------------------------------------------------


def test_plain_serve_still_takes_full_database_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-m38-db")
    db_path = tmp_path / "sessions.db"

    # Order 1: plain server first -> blocks another plain server AND a --session-locks server
    app1 = create_app(
        api_token="tok-1",
        default_model="openai:gpt-4o",
        default_workspace_root=tmp_path,
        sessions_db_path=db_path,
        mcp_enabled=False,
        trace_sessions=False,
    )
    try:
        with pytest.raises(DatabaseLockedError, match="Another Mel server"):
            create_app(
                api_token="tok-2",
                default_model="openai:gpt-4o",
                default_workspace_root=tmp_path,
                sessions_db_path=db_path,
                mcp_enabled=False,
                trace_sessions=False,
            )
        with pytest.raises(DatabaseLockedError, match="Another Mel server"):
            create_app(
                api_token="tok-shared",
                default_model="openai:gpt-4o",
                default_workspace_root=tmp_path,
                sessions_db_path=db_path,
                session_locks=True,
                mcp_enabled=False,
                trace_sessions=False,
            )
    finally:
        app1.state.session_store.close()

    # Order 2: --session-locks server first -> blocks a plain server, while allowing a 2nd --session-locks server
    app_shared1 = create_app(
        api_token="tok-s1",
        default_model="openai:gpt-4o",
        default_workspace_root=tmp_path,
        sessions_db_path=db_path,
        session_locks=True,
        mcp_enabled=False,
        trace_sessions=False,
    )
    app_shared2 = None
    try:
        with pytest.raises(DatabaseLockedError, match="Another Mel server"):
            create_app(
                api_token="tok-plain",
                default_model="openai:gpt-4o",
                default_workspace_root=tmp_path,
                sessions_db_path=db_path,
                mcp_enabled=False,
                trace_sessions=False,
            )
        app_shared2 = create_app(
            api_token="tok-s2",
            default_model="openai:gpt-4o",
            default_workspace_root=tmp_path,
            sessions_db_path=db_path,
            session_locks=True,
            mcp_enabled=False,
            trace_sessions=False,
        )
    finally:
        app_shared1.state.release_all_session_locks()
        app_shared1.state.session_store.close()
        if app_shared2 is not None:
            app_shared2.state.release_all_session_locks()
            app_shared2.state.session_store.close()


def test_cli_serve_forwards_session_locks_and_plain_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class _DummyState:
        api_token = "tok-cli"
        app_version = "0.10.1"
        api_version = API_VERSION

        class _Store:
            def close(self) -> None:
                pass

        session_store = _Store()

        @staticmethod
        def release_all_session_locks() -> None:
            pass

    class _DummyApp:
        state = _DummyState()
        version = "0.10.1"

    def _fake_create_app(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return _DummyApp()

    monkeypatch.setattr("maverick_harness.server.app.create_app", _fake_create_app)
    monkeypatch.setattr("maverick_harness.server.app.get_static_ui_dir", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.cli._check_port_available", lambda _h, _p: None
    )
    monkeypatch.setattr(
        "maverick_harness.cli._resolve_startup_model",
        lambda _m, **_kw: "openai:gpt-4o",
    )
    monkeypatch.setattr(
        "maverick_harness.server.lifecycle.ReadyNotifyingServer.run",
        lambda *_a, **_kw: None,
    )

    runner = CliRunner()
    r_plain = runner.invoke(cli_main, ["--serve", "--no-browser"])
    assert r_plain.exit_code == 0, r_plain.output
    assert captured[-1]["acquire_db_lock"] is True
    assert captured[-1]["session_locks"] is False

    r_shared = runner.invoke(cli_main, ["--serve", "--no-browser", "--session-locks"])
    assert r_shared.exit_code == 0, r_shared.output
    assert captured[-1]["acquire_db_lock"] is False
    assert captured[-1]["session_locks"] is True


def test_two_servers_share_db_and_second_gets_409_until_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-m38-shared")
    db_path = tmp_path / "sessions.db"
    ws_a = tmp_path / "folder_a"
    ws_b = tmp_path / "folder_b"
    ws_a.mkdir()
    ws_b.mkdir()

    app1 = create_app(
        api_token="tok-w1",
        default_model="openai:gpt-4o",
        default_workspace_root=ws_a,
        sessions_db_path=db_path,
        session_locks=True,
        mcp_enabled=False,
        trace_sessions=False,
    )
    app2 = create_app(
        api_token="tok-w2",
        default_model="openai:gpt-4o",
        default_workspace_root=ws_b,
        sessions_db_path=db_path,
        session_locks=True,
        mcp_enabled=False,
        trace_sessions=False,
    )
    try:
        c1 = TestClient(app1, base_url="http://127.0.0.1:8420")
        c2 = TestClient(app2, base_url="http://127.0.0.1:8421")
        h1 = {"Authorization": "Bearer tok-w1"}
        h2 = {"Authorization": "Bearer tok-w2"}

        # Window 1 creates a session in folder_a
        r_create = c1.post(
            "/api/sessions",
            headers=h1,
            json={"title": "Window 1 chat", "workspace_root": str(ws_a)},
        )
        assert r_create.status_code == 200, r_create.text
        sid = r_create.json()["session_id"]
        assert r_create.json()["locked_by_other"] is False

        # Window 2 lists sessions: sees sid marked locked_by_other=True
        r_list2 = c2.get("/api/sessions", headers=h2)
        assert r_list2.status_code == 200
        by_id = {s["session_id"]: s for s in r_list2.json()}
        assert sid in by_id
        assert by_id[sid]["locked_by_other"] is True

        # Workspace filter works
        r_filter_a = c2.get(
            "/api/sessions", headers=h2, params={"workspace_root": str(ws_a)}
        )
        assert [s["session_id"] for s in r_filter_a.json()] == [sid]
        r_filter_b = c2.get(
            "/api/sessions", headers=h2, params={"workspace_root": str(ws_b)}
        )
        assert r_filter_b.json() == []

        # Read-only event fetch from Window 2 succeeds without acquiring lock
        r_events2 = c2.get(f"/api/sessions/{sid}/events", headers=h2)
        assert r_events2.status_code == 200

        # Opening, modifying, or deleting the session from Window 2 returns 409
        r_open2 = c2.get(f"/api/sessions/{sid}", headers=h2)
        assert r_open2.status_code == 409
        assert "another window" in r_open2.json()["detail"].lower()

        r_patch2 = c2.patch(
            f"/api/sessions/{sid}", headers=h2, json={"title": "Hijack"}
        )
        assert r_patch2.status_code == 409

        r_del2 = c2.delete(f"/api/sessions/{sid}", headers=h2)
        assert r_del2.status_code == 409

        # Window 2 can still create & use its own independent session concurrently
        r_create2 = c2.post(
            "/api/sessions",
            headers=h2,
            json={"title": "Window 2 chat", "workspace_root": str(ws_b)},
        )
        assert r_create2.status_code == 200
        sid2 = r_create2.json()["session_id"]
        assert sid2 != sid

        # A third server starting up while Window 1 holds a "running" session must NOT
        # mark Window 1's active session as crashed/server_restarted.
        stored = app1.state.session_store.get_session(sid)
        assert stored is not None
        stored.status = "running"
        app1.state.session_store.save_session(stored)
        app3 = create_app(
            api_token="tok-w3",
            default_model="openai:gpt-4o",
            default_workspace_root=ws_a,
            sessions_db_path=db_path,
            session_locks=True,
            mcp_enabled=False,
            trace_sessions=False,
        )
        try:
            still_running = app3.state.session_store.get_session(sid)
            assert still_running is not None
            assert still_running.status == "running"
        finally:
            app3.state.release_all_session_locks()
            app3.state.session_store.close()
            stored.status = "idle"
            app1.state.session_store.save_session(stored)

        # Once Window 1 releases sid, Window 2 can open it cleanly (200)
        r_rel1 = c1.post(f"/api/sessions/{sid}/release", headers=h1)
        assert r_rel1.status_code == 200
        r_open2_after = c2.get(f"/api/sessions/{sid}", headers=h2)
        assert r_open2_after.status_code == 200
        assert r_open2_after.json()["session_id"] == sid
        assert r_open2_after.json()["locked_by_other"] is False

        # Now Window 1 gets 409 because Window 2 holds the lock
        r_open1_now = c1.get(f"/api/sessions/{sid}", headers=h1)
        assert r_open1_now.status_code == 409
    finally:
        app1.state.release_all_session_locks()
        app2.state.release_all_session_locks()
        app1.state.session_store.close()
        app2.state.session_store.close()


# ---------------------------------------------------------------------------
# 3. Write / edit approval previews match real tools (new, edit, large, binary)
# ---------------------------------------------------------------------------


def test_file_edit_preview_matches_real_write_and_edit_tools_and_handles_edge_cases(
    tmp_path: Path,
) -> None:
    _ro, rw_tools = make_file_tools(workspace_root=tmp_path)
    tools_by_name = {fn.__name__: fn for fn in rw_tools}
    real_write = tools_by_name["write_file"]
    real_edit = tools_by_name["edit_file"]

    # 1. New file via write_file
    new_content = "def hello(name: str) -> str:\n    return f'hi {name}'\n"
    prev_new = build_file_edit_preview(
        "write_file",
        {"path": "pkg/hello.py", "content": new_content},
        workspace_root=tmp_path,
    )
    assert prev_new is not None
    assert prev_new["is_new"] is True
    assert prev_new["is_binary"] is False
    assert prev_new["too_large"] is False
    assert prev_new["original"] == ""
    assert prev_new["proposed"] == new_content
    assert prev_new["path"] == "pkg/hello.py"
    # Run the real tool and verify byte-for-byte match
    real_write(path="pkg/hello.py", content=new_content)
    assert (tmp_path / "pkg/hello.py").read_text(encoding="utf-8") == prev_new[
        "proposed"
    ]

    # 2. Edit existing file via edit_file
    prev_edit = build_file_edit_preview(
        "edit_file",
        {
            "path": "pkg/hello.py",
            "old_text": "return f'hi {name}'",
            "new_text": "return f'hello, {name}!'",
        },
        workspace_root=tmp_path,
    )
    assert prev_edit is not None
    assert prev_edit["is_new"] is False
    assert prev_edit["original"] == new_content
    assert "hello, {name}!" in prev_edit["proposed"]
    real_edit(
        path="pkg/hello.py",
        old_text="return f'hi {name}'",
        new_text="return f'hello, {name}!'",
    )
    assert (tmp_path / "pkg/hello.py").read_text(encoding="utf-8") == prev_edit[
        "proposed"
    ]

    # 3. Non-matching edit_file reports error without crashing
    prev_miss = build_file_edit_preview(
        "edit_file",
        {"path": "pkg/hello.py", "old_text": "DOES_NOT_EXIST", "new_text": "x"},
        workspace_root=tmp_path,
    )
    assert prev_miss is not None
    assert prev_miss["proposed"] is None
    assert "old_text not found" in prev_miss["error"]

    # 4. File too large (existing file > cap and proposed content > cap)
    big_file = tmp_path / "huge.txt"
    big_file.write_text("a" * (PREVIEW_MAX_BYTES + 100), encoding="utf-8")
    prev_big_existing = build_file_edit_preview(
        "edit_file",
        {"path": "huge.txt", "old_text": "aaa", "new_text": "bbb"},
        workspace_root=tmp_path,
    )
    assert prev_big_existing is not None
    assert prev_big_existing["too_large"] is True
    assert prev_big_existing["truncated"] is True
    assert prev_big_existing["original"] is None
    assert prev_big_existing["proposed"] is None

    prev_big_write = build_file_edit_preview(
        "write_file",
        {"path": "new_huge.txt", "content": "b" * (PREVIEW_MAX_BYTES + 100)},
        workspace_root=tmp_path,
    )
    assert prev_big_write is not None
    assert prev_big_write["too_large"] is True
    assert prev_big_write["truncated"] is True
    assert prev_big_write["proposed"] is None

    # 5. Binary files (null byte and invalid UTF-8)
    bin_file = tmp_path / "blob.bin"
    bin_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    prev_bin = build_file_edit_preview(
        "write_file",
        {"path": "blob.bin", "content": "text"},
        workspace_root=tmp_path,
    )
    assert prev_bin is not None
    assert prev_bin["is_binary"] is True
    assert prev_bin["original"] is None
    assert prev_bin["proposed"] is None

    bad_utf8 = tmp_path / "latin.dat"
    bad_utf8.write_bytes(b"\xff\xfe\xfd\xfc")
    prev_utf8 = build_file_edit_preview(
        "edit_file",
        {"path": "latin.dat", "old_text": "a", "new_text": "b"},
        workspace_root=tmp_path,
    )
    assert prev_utf8 is not None
    assert prev_utf8["is_binary"] is True
    assert prev_utf8["proposed"] is None

    # 6. Secret file and workspace escape are refused cleanly
    (tmp_path / ".env").write_text("SECRET=should_never_leak\n", encoding="utf-8")
    prev_secret = build_file_edit_preview(
        "write_file",
        {"path": ".env", "content": "SECRET=new\n"},
        workspace_root=tmp_path,
    )
    assert prev_secret is not None
    assert prev_secret["original"] is None
    assert prev_secret["proposed"] is None
    assert "blocked" in prev_secret["error"].lower()

    prev_escape = build_file_edit_preview(
        "write_file",
        {"path": "../outside.txt", "content": "nope"},
        workspace_root=tmp_path,
    )
    assert prev_escape is not None
    assert prev_escape["proposed"] is None
    assert "escapes" in prev_escape["error"].lower()

    # 7. CRLF files (F76): edit_file preserves CRLF line endings and preview matches
    #    real edit_file byte-for-byte both for multi-line old_text using '\n' and for
    #    single-line edits on a CRLF file (while LF files remain LF).
    crlf_multi = tmp_path / "crlf_multi.py"
    crlf_multi.write_bytes(b"line1 = 1\r\nline2 = 2\r\nline3 = 3\r\n")
    prev_crlf_multi = build_file_edit_preview(
        "edit_file",
        {
            "path": "crlf_multi.py",
            "old_text": "line1 = 1\nline2 = 2",
            "new_text": "line1 = 10\nline2 = 20",
        },
        workspace_root=tmp_path,
    )
    assert prev_crlf_multi is not None
    assert "error" not in prev_crlf_multi
    assert prev_crlf_multi["original"] == "line1 = 1\r\nline2 = 2\r\nline3 = 3\r\n"
    assert prev_crlf_multi["proposed"] == "line1 = 10\r\nline2 = 20\r\nline3 = 3\r\n"
    res_multi = real_edit(
        path="crlf_multi.py",
        old_text="line1 = 1\nline2 = 2",
        new_text="line1 = 10\nline2 = 20",
    )
    assert "Successfully edited" in res_multi
    assert crlf_multi.read_bytes() == b"line1 = 10\r\nline2 = 20\r\nline3 = 3\r\n"
    assert crlf_multi.read_bytes() == prev_crlf_multi["proposed"].encode("utf-8")

    crlf_single = tmp_path / "crlf_single.py"
    crlf_single.write_bytes(b"a = 1\r\nb = 2\r\n")
    prev_crlf_single = build_file_edit_preview(
        "edit_file",
        {"path": "crlf_single.py", "old_text": "a = 1", "new_text": "a = 99"},
        workspace_root=tmp_path,
    )
    assert prev_crlf_single is not None
    assert "error" not in prev_crlf_single
    assert prev_crlf_single["original"] == "a = 1\r\nb = 2\r\n"
    assert prev_crlf_single["proposed"] == "a = 99\r\nb = 2\r\n"
    res_single = real_edit(path="crlf_single.py", old_text="a = 1", new_text="a = 99")
    assert "Successfully edited" in res_single
    assert crlf_single.read_bytes() == b"a = 99\r\nb = 2\r\n"
    assert crlf_single.read_bytes() == prev_crlf_single["proposed"].encode("utf-8")

    # 8. Mixed line endings (F77): edits never rewrite untouched lines' endings,
    #    multi-line matches span CRLF+LF, inserted lines follow local ending, and
    #    regex metacharacters / backslashes are treated literally.
    mixed_one = tmp_path / "mixed_one.txt"
    mixed_one.write_bytes(b"one\r\ntwo\nthree\n")
    prev_mixed_one = build_file_edit_preview(
        "edit_file",
        {"path": "mixed_one.txt", "old_text": "three", "new_text": "THREE"},
        workspace_root=tmp_path,
    )
    assert prev_mixed_one is not None
    assert "error" not in prev_mixed_one
    assert prev_mixed_one["proposed"] == "one\r\ntwo\nTHREE\n"
    res_mixed_one = real_edit(path="mixed_one.txt", old_text="three", new_text="THREE")
    assert "Successfully edited" in res_mixed_one
    assert mixed_one.read_bytes() == b"one\r\ntwo\nTHREE\n"
    assert mixed_one.read_bytes() == prev_mixed_one["proposed"].encode("utf-8")

    # Multi-line old_text spanning a \r\n and a \n leaves surrounding lines untouched
    mixed_span = tmp_path / "mixed_span.txt"
    mixed_span.write_bytes(b"header\nfirst\r\nsecond\nthird\ntail\r\n")
    prev_mixed_span = build_file_edit_preview(
        "edit_file",
        {
            "path": "mixed_span.txt",
            "old_text": "first\nsecond\nthird",
            "new_text": "FIRST\nSECOND\nTHIRD",
        },
        workspace_root=tmp_path,
    )
    assert prev_mixed_span is not None
    assert "error" not in prev_mixed_span
    # First line ending inside the matched text is \r\n, while header (\n) & tail (\r\n) stay intact
    expected_span = b"header\nFIRST\r\nSECOND\r\nTHIRD\ntail\r\n"
    assert prev_mixed_span["proposed"].encode("utf-8") == expected_span
    res_mixed_span = real_edit(
        path="mixed_span.txt",
        old_text="first\nsecond\nthird",
        new_text="FIRST\nSECOND\nTHIRD",
    )
    assert "Successfully edited" in res_mixed_span
    assert mixed_span.read_bytes() == expected_span

    # Inserted lines: CRLF line inserts \r\n; LF line inserts \n;
    # final line without trailing newline falls back to dominant file ending
    mixed_ins = tmp_path / "mixed_ins.txt"
    mixed_ins.write_bytes(b"win_line\r\nunix_line\n")
    prev_ins_crlf = build_file_edit_preview(
        "edit_file",
        {
            "path": "mixed_ins.txt",
            "old_text": "win_line",
            "new_text": "win_line\nwin_added",
        },
        workspace_root=tmp_path,
    )
    assert prev_ins_crlf is not None
    assert prev_ins_crlf["proposed"] == "win_line\r\nwin_added\r\nunix_line\n"
    real_edit(
        path="mixed_ins.txt",
        old_text="win_line",
        new_text="win_line\nwin_added",
    )
    assert mixed_ins.read_bytes() == b"win_line\r\nwin_added\r\nunix_line\n"
    assert mixed_ins.read_bytes() == prev_ins_crlf["proposed"].encode("utf-8")

    prev_ins_lf = build_file_edit_preview(
        "edit_file",
        {
            "path": "mixed_ins.txt",
            "old_text": "unix_line",
            "new_text": "unix_line\nunix_added",
        },
        workspace_root=tmp_path,
    )
    assert prev_ins_lf is not None
    assert prev_ins_lf["proposed"] == "win_line\r\nwin_added\r\nunix_line\nunix_added\n"
    real_edit(
        path="mixed_ins.txt",
        old_text="unix_line",
        new_text="unix_line\nunix_added",
    )
    assert mixed_ins.read_bytes() == b"win_line\r\nwin_added\r\nunix_line\nunix_added\n"
    assert mixed_ins.read_bytes() == prev_ins_lf["proposed"].encode("utf-8")

    # Last line with no trailing newline uses dominant file ending (\r\n here)
    dominant_crlf = tmp_path / "dominant_crlf.txt"
    dominant_crlf.write_bytes(b"a\r\nb\r\nc\nlast")
    prev_dom = build_file_edit_preview(
        "edit_file",
        {
            "path": "dominant_crlf.txt",
            "old_text": "last",
            "new_text": "last\nextra",
        },
        workspace_root=tmp_path,
    )
    assert prev_dom is not None
    assert prev_dom["proposed"] == "a\r\nb\r\nc\nlast\r\nextra"
    real_edit(path="dominant_crlf.txt", old_text="last", new_text="last\nextra")
    assert dominant_crlf.read_bytes() == b"a\r\nb\r\nc\nlast\r\nextra"
    assert dominant_crlf.read_bytes() == prev_dom["proposed"].encode("utf-8")

    # Special characters: regex metacharacters in old_text and literal \1 / \n in new_text
    special_file = tmp_path / "special.txt"
    special_file.write_bytes(b"pat = .*(foo)\r\nnext\n")
    prev_special = build_file_edit_preview(
        "edit_file",
        {
            "path": "special.txt",
            "old_text": "pat = .*(foo)",
            "new_text": r"pat = \1 and \n literal",
        },
        workspace_root=tmp_path,
    )
    assert prev_special is not None
    assert "error" not in prev_special
    assert prev_special["proposed"] == "pat = \\1 and \\n literal\r\nnext\n"
    res_special = real_edit(
        path="special.txt",
        old_text="pat = .*(foo)",
        new_text=r"pat = \1 and \n literal",
    )
    assert "Successfully edited" in res_special
    assert special_file.read_bytes() == b"pat = \\1 and \\n literal\r\nnext\n"
    assert special_file.read_bytes() == prev_special["proposed"].encode("utf-8")

    # Multiple matches still return the exact ambiguity error
    dup_file = tmp_path / "dup.txt"
    dup_file.write_bytes(b"same\r\nsame\n")
    prev_dup = build_file_edit_preview(
        "edit_file",
        {"path": "dup.txt", "old_text": "same", "new_text": "diff"},
        workspace_root=tmp_path,
    )
    assert prev_dup is not None
    assert prev_dup["proposed"] is None
    assert "matched 2 times" in prev_dup["error"]
    assert "matched 2 times" in real_edit(
        path="dup.txt", old_text="same", new_text="diff"
    )

    # 9. Non-write/edit tools return None
    assert (
        build_file_edit_preview(
            "run_bash", {"command": "echo hi"}, workspace_root=tmp_path
        )
        is None
    )


async def _stream_sse(
    app: FastAPI, path: str, payload: dict[str, Any], *, token: str
) -> AsyncIterator[dict[str, Any]]:
    """Invoke an ASGI SSE POST endpoint chunk-by-chunk."""
    chunks: asyncio.Queue[str | None] = asyncio.Queue()
    body_bytes = json.dumps(payload).encode("utf-8")
    sent_body = False
    done_ev = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await done_ev.wait()
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        if msg["type"] == "http.response.body":
            if msg.get("body"):
                await chunks.put(msg["body"].decode("utf-8"))
            if not msg.get("more_body", False):
                done_ev.set()
                await chunks.put(None)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:8420"),
            (b"authorization", f"Bearer {token}".encode()),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8420),
    }
    task = asyncio.create_task(app(scope, receive, send))
    try:
        while (chunk := await chunks.get()) is not None:
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])
    finally:
        done_ev.set()
        await task


def test_server_approval_required_event_includes_matching_diff_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-m38-preview")
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        step = {"n": 0}

        def _fake_model(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="edit_file",
                            args={
                                "path": "app.py",
                                "old_text": "VALUE = 1",
                                "new_text": "VALUE = 2",
                            },
                            tool_call_id="edit_1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Updated app.py.")])

        agent._agent.model = FunctionModel(_fake_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token="tok-prev",
        default_model="openai:gpt-4o",
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        session_locks=True,
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": "Bearer tok-prev"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420"
        ) as client:
            r_sess = await client.post(
                "/api/sessions",
                headers=headers,
                json={"permission_mode": "supervised", "workspace_root": str(tmp_path)},
            )
            assert r_sess.status_code == 200
            sid = r_sess.json()["session_id"]

            approval_ev: dict[str, Any] = {}
            seen_events: list[dict[str, Any]] = []
            async for ev in _stream_sse(
                app,
                f"/api/sessions/{sid}/turns",
                {"prompt": "Change VALUE to 2"},
                token="tok-prev",
            ):
                seen_events.append(ev)
                if ev.get("event_type") == "ApprovalRequired":
                    approval_ev = ev
                    # Before approving, disk still has original
                    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
                    call_id = ev["call_id"]
                    r_ok = await client.post(
                        f"/api/sessions/{sid}/approvals/{call_id}",
                        headers=headers,
                        json={"decision": "allow"},
                    )
                    assert r_ok.status_code == 200
            assert approval_ev, f"No ApprovalRequired seen; got: {seen_events}"
            return approval_ev

    try:
        ev = asyncio.run(_run())
        assert "preview" in ev
        prev = ev["preview"]
        assert prev["path"] == "app.py"
        assert prev["is_new"] is False
        assert prev["original"] == "VALUE = 1\n"
        assert prev["proposed"] == "VALUE = 2\n"
        # After approval, the real tool wrote the exact proposed text!
        assert target.read_text(encoding="utf-8") == prev["proposed"]
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


# ---------------------------------------------------------------------------
# 4. Parent-PID watcher unit test + real subprocess ready-JSON / port-0 / parent-death
# ---------------------------------------------------------------------------


def test_watch_parent_pid_fires_when_parent_process_exits() -> None:
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    assert is_process_alive(dummy.pid) is True
    fired = threading.Event()
    stop_ev, thread = watch_parent_pid(dummy.pid, fired.set, poll_interval=0.05)
    try:
        assert not fired.is_set()
        dummy.terminate()
        dummy.wait(timeout=15)
        assert fired.wait(timeout=15.0) is True
    finally:
        stop_ev.set()
        thread.join(timeout=10.0)


def test_real_serve_subprocess_ready_json_port_zero_no_token_and_parent_exit(
    tmp_path: Path,
) -> None:
    # Skip gracefully only if loopback bind is disallowed in a restricted sandbox.
    try:
        probe_sock, _ = bind_listen_socket("127.0.0.1", 0)
        probe_sock.close()
    except RuntimeError:
        pytest.skip("Loopback socket bind blocked in current sandbox")

    secret_token = "m38-super-secret-env-token-999"
    dummy_parent = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"]
    )
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    env["MAVERICK_API_TOKEN"] = secret_token
    env["OPENAI_API_KEY"] = "sk-m38-subproc"
    env.pop("ANTHROPIC_API_KEY", None)

    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "maverick_harness.cli",
            "--serve",
            "--port",
            "0",
            "--ready-json",
            "--session-locks",
            "--no-mcp",
            "--no-trace",
            "--parent-pid",
            str(dummy_parent.pid),
        ],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert server_proc.stdout is not None
        ready_line = ""
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            line = server_proc.stdout.readline()
            if line:
                ready_line = line.strip()
                break
            if server_proc.poll() is not None:
                break
            time.sleep(0.05)

        assert ready_line, (
            f"Server did not emit ready JSON (rc={server_proc.poll()}, "
            f"stderr={server_proc.stderr.read() if server_proc.stderr else ''})"
        )
        # Token must NEVER appear in stdout
        assert secret_token not in ready_line
        ready = json.loads(ready_line)
        assert ready["event"] == "ready"
        assert ready["host"] == "127.0.0.1"
        assert isinstance(ready["port"], int) and ready["port"] > 0
        assert ready["pid"] == server_proc.pid
        assert ready["api_version"] == API_VERSION
        assert isinstance(ready["version"], str) and ready["version"]
        assert "token" not in ready

        # Server responds on the assigned port using the env token and rejects wrong token
        base = f"http://127.0.0.1:{ready['port']}"
        with httpx.Client(timeout=15.0, trust_env=False) as client:
            try:
                r_bad = client.get(
                    f"{base}/api/health", headers={"Authorization": "Bearer wrong"}
                )
            except httpx.ConnectError as exc:
                if "Operation not permitted" not in str(exc):
                    raise
            else:
                assert r_bad.status_code == 401
                r_ok = client.get(
                    f"{base}/api/health",
                    headers={"Authorization": f"Bearer {secret_token}"},
                )
                assert r_ok.status_code == 200
                hdata = r_ok.json()
                assert hdata["api_version"] == API_VERSION
                assert hdata["session_locks"] is True

        # Kill the dummy parent -> server exits cleanly on its own
        dummy_parent.terminate()
        dummy_parent.wait(timeout=15)
        rc = server_proc.wait(timeout=20)
        assert rc == 0

        # Double-check remaining stdout & stderr never leaked the token
        rest_out = server_proc.stdout.read() if server_proc.stdout else ""
        rest_err = server_proc.stderr.read() if server_proc.stderr else ""
        assert secret_token not in rest_out
        assert secret_token not in rest_err
        assert rest_out.strip() == ""
    finally:
        if dummy_parent.poll() is None:
            dummy_parent.kill()
            dummy_parent.wait(timeout=5)
        if server_proc.poll() is None:
            server_proc.kill()
            server_proc.wait(timeout=5)


def test_session_diff_returns_base_object_and_repo_root_from_subfolder(
    tmp_path: Path,
) -> None:
    """M38 Changes view: turn diff exposes real git base_object and repo_root for subfolders."""
    from maverick_harness.vcs.checkpoints import create_checkpoint, create_turn_start
    from maverick_harness.vcs.diffs import compute_session_diff

    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    sub = repo / "packages" / "app"
    sub.mkdir(parents=True)
    target = sub / "main.py"
    target.write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo,
        env=git_env,
        check=True,
        capture_output=True,
    )

    create_checkpoint(sub, "sess-sub-diff", turn=0)
    create_turn_start(sub, "sess-sub-diff", turn=1)
    target.write_text("value = 2\n", encoding="utf-8")

    diff = compute_session_diff(sub, "sess-sub-diff", "turn", turn_active=True)
    assert diff.is_git_repo is True
    assert diff.base_ref == "refs/mel/turn-starts/sess-sub-diff/1"
    assert diff.base_object != ""
    assert diff.base_object != diff.base_ref
    assert diff.head_object == ""
    assert Path(diff.repo_root).resolve() == repo.resolve()
    assert len(diff.files) == 1
    assert diff.files[0].path == "packages/app/main.py"

    # git show <base_object>:<rel_path> must return the exact pre-turn content
    shown = subprocess.run(
        ["git", "show", f"{diff.base_object}:{diff.files[0].path}"],
        cwd=diff.repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert shown.stdout == "value = 1\n"


def test_f83_concurrent_first_start_on_brand_new_sessions_db_does_not_crash(
    tmp_path: Path,
) -> None:
    """F83: multiple --session-locks processes initializing a brand-new sessions.db at once all succeed."""
    worker_code = (
        "import sys; from pathlib import Path; "
        "from maverick_harness.store.sessions import SessionStore; "
        "p = Path(sys.argv[1]); "
        "s = SessionStore(p, exclusive_lock=False); "
        "assert s.schema_version() >= 1; "
        "s.close()"
    )
    for trial in range(5):
        db_path = tmp_path / f"brand_new_{trial}" / "sessions.db"
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code, str(db_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(4)
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=30)
            assert proc.returncode == 0, (
                f"Trial {trial} crashed on concurrent DB init: stdout={out!r} stderr={err!r}"
            )
