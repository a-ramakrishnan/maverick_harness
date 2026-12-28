"""Tests for TODOs 41–47: late tool results, ACP persistence/CLI/perms, async save, seq backfill."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import acp
import httpx
import pytest
from acp import schema as s
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent, _always_allow_key
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import main as cli_main
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import (
    SessionStore,
    StoredCheckpoint,
    StoredSession,
)
from tests.test_acp import _wire_acp_pair

AUTH_TOKEN = "test-41-47-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Test User")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test User")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _init_repo(repo: Path, initial_files: dict[str, str] | None = None) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    files = initial_files if initial_files is not None else {"README.md": "hello\n"}
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    return repo


async def _stream_sse_asgi(
    app: FastAPI, path: str, payload: dict[str, Any]
) -> AsyncIterator[dict[str, Any]]:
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
            (b"authorization", f"Bearer {AUTH_TOKEN}".encode()),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8420),
    }
    task = asyncio.create_task(app(scope, receive, send))
    buf = ""
    try:
        while True:
            chunk = await chunks.get()
            if chunk is None:
                break
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if line.startswith("data: "):
                    yield json.loads(line[6:])
    finally:
        done_ev.set()
        await task


# ---------------------------------------------------------------------------
# #46: Offloaded mid-turn save does not block the event loop
# ---------------------------------------------------------------------------


def test_46_mid_turn_save_does_not_block_health_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_46_impl(tmp_path, monkeypatch))


async def _test_46_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path / "repo", {"hello.txt": "hello\n"})
    db_path = tmp_path / ".maverick" / "sessions.db"

    def _tool_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        has_ret = any(
            isinstance(p, ToolReturnPart) and p.tool_call_id == "call_r46_1"
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        )
        if not has_ret:
            # Two parallel tool calls in one step produce two ToolCallFinished
            # events with the same live_messages length; only the first should save.
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "hello.txt"},
                        tool_call_id="call_r46_1",
                    ),
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "hello.txt"},
                        tool_call_id="call_r46_2",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_tool_model),
    )

    created_agents: list[CodingAgent] = []

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        ag = CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="supervised"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )
        created_agents.append(ag)
        return ag

    # Wrap SessionStore.save_session with a release gate on the worker-thread save
    # to stand in for a slow write and prove /api/health returns while it is running.
    orig_save = SessionStore.save_session
    save_entered = threading.Event()
    release_save = threading.Event()
    save_finished = threading.Event()
    save_thread_ids: list[int] = []
    main_tid = threading.get_ident()

    def _slow_save(self: SessionStore, record: StoredSession) -> None:
        tid = threading.get_ident()
        is_worker_big_save = (
            len(record.conversation_json) > 1_000_000 and tid != main_tid
        )
        if len(record.conversation_json) > 1_000_000:
            save_thread_ids.append(tid)
        if is_worker_big_save:
            save_entered.set()
            release_save.wait(timeout=15.0)
        orig_save(self, record)
        if is_worker_big_save:
            save_finished.set()

    monkeypatch.setattr(SessionStore, "save_session", _slow_save)

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "workspace_root": str(repo),
                        "context_window": 4_000_000,
                        "max_context_tokens": 4_000_000,
                    },
                )
            ).json()["session_id"]

            # Seed ~4 MB of prior tool output into the session history
            big_chunk = "A" * (1024 * 1024)
            created_agents[-1].message_history = [
                ModelRequest(parts=[UserPromptPart(content="seed")]),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="read_file",
                            args={"path": f"f{i}.txt"},
                            tool_call_id=f"seed_{i}",
                        )
                        for i in range(4)
                    ]
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="read_file",
                            content=big_chunk,
                            tool_call_id=f"seed_{i}",
                        )
                        for i in range(4)
                    ]
                ),
                ModelResponse(parts=[TextPart(content="seeded")]),
            ]

            turn_events: list[dict[str, Any]] = []

            async def _run_turn() -> None:
                async for ev in _stream_sse_asgi(
                    app, f"/api/sessions/{sid}/turns", {"prompt": "Read hello"}
                ):
                    turn_events.append(ev)

            turn_task = asyncio.create_task(_run_turn())

            try:
                # Wait until the worker thread enters the 4 MB save during ToolCallFinished
                deadline = time.monotonic() + 20.0
                while not save_entered.is_set():
                    assert time.monotonic() < deadline, (
                        "Expected worker-thread 4 MB save"
                    )
                    await asyncio.sleep(0.005)

                t0 = time.monotonic()
                health = await client.get("/api/health")
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                assert health.status_code == 200
                assert elapsed_ms < 2000.0, (
                    f"/api/health blocked for {elapsed_ms:.1f}ms"
                )
                assert not save_finished.is_set(), (
                    "/api/health did not return before the slow background save finished"
                )
            finally:
                release_save.set()

            await asyncio.wait_for(turn_task, timeout=20.0)
            assert save_finished.is_set()
            tool_finished_count = sum(
                1 for ev in turn_events if ev.get("event_type") == "ToolCallFinished"
            )
            assert tool_finished_count == 2
            worker_saves = [tid for tid in save_thread_ids if tid != main_tid]
            assert len(worker_saves) == 1, (
                f"Expected exactly 1 off-loop ToolCallFinished save (second with unchanged history skipped), got {len(worker_saves)}"
            )
    finally:
        app.state.session_store.close()


# ---------------------------------------------------------------------------
# #47: Legacy events without `seq` in JSON backfill `seq` and revert cleanly
# ---------------------------------------------------------------------------


def test_47_legacy_events_without_seq_backfill_and_revert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo")
    db_path = tmp_path / ".maverick" / "sessions.db"

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="supervised"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    app1 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        with TestClient(app1, base_url="http://127.0.0.1:8420") as client1:
            sid = client1.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={"workspace_root": str(repo)},
            ).json()["session_id"]

        # Retrieve turn-0 checkpoint SHA and overwrite events directly in SQLite
        # without any "seq" key inside event_json (simulating pre-#29 rows).
        store = app1.state.session_store
        cp0 = store.get_checkpoint(sid, 0)
        assert cp0 is not None
        store.save_checkpoint(
            StoredCheckpoint(
                session_id=sid,
                turn=0,
                commit_sha=cp0.commit_sha,
                event_count=3,
                conversation_json="[]",
            )
        )
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("DELETE FROM session_events WHERE session_id = ?", (sid,))
            for i in range(1, 6):
                conn.execute(
                    """
                    INSERT INTO session_events (session_id, seq, event_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        sid,
                        i,
                        json.dumps(
                            {
                                "event_type": "TurnStarted",
                                "ts": "2026-12-13T10:00:00Z",
                                "prompt": f"legacy-{i}",
                                "agent_name": "build",
                            }
                        ),
                        "2026-12-13T10:00:00Z",
                    ),
                )
        loaded = store.load_events(sid)
        assert [e["seq"] for e in loaded] == [1, 2, 3, 4, 5]
    finally:
        app1.state.session_store.close()

    # Restart app so session hydrates those legacy rows, then revert to checkpoint 0 (event_count=3)
    app2 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        with TestClient(app2, base_url="http://127.0.0.1:8420") as client2:
            rev = client2.post(
                f"/api/sessions/{sid}/revert/0",
                headers=AUTH_HEADERS,
                json={"force": True},
            )
            assert rev.status_code == 200
            remaining = client2.get(
                f"/api/sessions/{sid}/events", headers=AUTH_HEADERS
            ).json()
            assert [e["prompt"] for e in remaining] == [
                "legacy-1",
                "legacy-2",
                "legacy-3",
            ]
    finally:
        app2.state.session_store.close()


# ---------------------------------------------------------------------------
# #44: `mel acp` exits with code 2 when stdin isn't a pipe
# ---------------------------------------------------------------------------


def test_44_mel_acp_exits_2_when_stdin_is_devnull(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        env.pop(k, None)

    proc = subprocess.run(
        [sys.executable, "-m", "maverick_harness.cli", "acp"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )
    assert proc.returncode == 2
    assert "stdin must be a pipe" in proc.stderr
    assert proc.stdout == ""


# ---------------------------------------------------------------------------
# #43: `mel acp` sends a one-time notice when no API keys are configured
# ---------------------------------------------------------------------------


def test_43_acp_no_api_keys_notice_sent_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_notice"
    ws.mkdir()

    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.cli._resolve_startup_model",
        lambda *_a, **_kw: "ollama:qwen3.5:4b",
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="hi")])
        ),
    )

    class _NoticeClient(acp.Client):
        def __init__(self) -> None:
            self.updates: list[tuple[str, Any]] = []
            self.first_notice_seen = asyncio.Event()

        async def session_update(
            self, session_id: str, update: Any, **_kw: Any
        ) -> None:
            self.updates.append((session_id, update))
            if isinstance(update, s.AgentMessageChunk):
                self.first_notice_seen.set()

    captured_notices: list[str] = []

    async def _fake_run_acp_stdio(**kwargs: Any) -> None:
        agent = MelAcpAgent(acp_db_path=tmp_path / "acp.db", **kwargs)
        client = _NoticeClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            s1 = await client_conn.new_session(cwd=str(ws))
            await asyncio.wait_for(client.first_notice_seen.wait(), timeout=10.0)
            s2 = await client_conn.new_session(cwd=str(ws))
            await asyncio.sleep(0.1)
            assert s1.session_id != s2.session_id
            for _sid, upd in client.updates:
                if isinstance(upd, s.AgentMessageChunk) and isinstance(
                    upd.content, s.TextContentBlock
                ):
                    captured_notices.append(upd.content.text)
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    monkeypatch.setattr(
        "maverick_harness.acp.server.run_acp_stdio", _fake_run_acp_stdio
    )

    runner = CliRunner()
    res = runner.invoke(cli_main, ["acp"])
    assert res.exit_code == 0, res.output
    assert "No API keys found" in res.output
    assert len(captured_notices) == 1
    assert "No API keys found" in captured_notices[0]
    assert "ollama:qwen3.5:4b" in captured_notices[0]


# ---------------------------------------------------------------------------
# #45: Tightened `_always_allow_key` for shell commands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        ("./run_tests.sh", "run_bash:./run_tests.sh"),
        ("scripts/run_tests.sh --fast", "run_bash:./scripts/run_tests.sh"),
        ("/tmp/x/run_tests.sh", None),
        ("python3.12 -c x", None),
        ('"sh" -c x', None),
        ("bash.exe -c x", None),
        ("node20 x.js", None),
        ("pytest -q", "run_bash:pytest"),
        ('echo "unbalanced', None),
    ],
)
def test_45_always_allow_key_cases(
    tmp_path: Path, cmd: str, expected: str | None
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    assert _always_allow_key("run_bash", {"command": cmd}, ws) == expected


def test_45_permission_label_includes_relative_script_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_label"
    ws.mkdir()
    script = ws / "run_tests.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o755)

    called = False

    def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal called
        if not called:
            called = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "./run_tests.sh"},
                        tool_call_id="tc_script_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(_model)
    )

    seen_options: list[s.PermissionOption] = []

    class _PermClient(acp.Client):
        async def session_update(
            self, session_id: str, update: Any, **_kw: Any
        ) -> None:
            del session_id, update

        async def request_permission(
            self,
            options: list[s.PermissionOption],
            session_id: str,
            tool_call: s.ToolCallUpdate,
            **_kw: Any,
        ) -> s.RequestPermissionResponse:
            del session_id, tool_call
            seen_options.extend(options)
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(option_id="allow_once")
            )

    async def _run() -> None:
        agent = MelAcpAgent(acp_db_path=tmp_path / "acp.db")
        client = _PermClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="run script")],
            )
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(_run())
    always_opt = next(o for o in seen_options if o.option_id == "allow_always")
    assert "'./run_tests.sh'" in always_opt.name
    assert "ws_label" in always_opt.name


# ---------------------------------------------------------------------------
# #41: write_file finishing after a steer records its real ToolReturnPart
# ---------------------------------------------------------------------------


def test_41_write_file_finishing_after_steer_records_real_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_41_impl(tmp_path, monkeypatch))


async def _test_41_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path / "repo")
    db_path = tmp_path / ".maverick" / "sessions.db"

    write_started = threading.Event()
    release_write = threading.Event()
    event_order: list[str] = []
    steered_histories: list[list[ModelMessage]] = []

    def slow_write_file(path: str, content: str) -> str:
        write_started.set()
        release_write.wait(timeout=15.0)
        target = (repo / path).resolve()
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    slow_write_file.__name__ = "write_file"

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        last_user = ""
        for m in reversed(messages):
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                        last_user = p.content
                        break
                if last_user:
                    break
        if last_user == "Steered prompt":
            steered_histories.append(list(messages))
            return ModelResponse(parts=[TextPart(content="Saw real write")])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "late.txt", "content": "hello world\n"},
                    tool_call_id="call_late_write",
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model_fn),
    )

    from maverick_harness.harness import runner as runner_mod

    orig_repair = runner_mod.repair_dangling_tool_calls

    def _spy_repair(
        messages: list[ModelMessage],
        *,
        completed_returns: dict[str, ToolReturnPart] | None = None,
    ) -> list[ModelMessage]:
        if completed_returns is not None:
            if "call_late_write" in completed_returns:
                event_order.append("repair_saw_late_result")
            else:
                event_order.append("repair_missing_late_result")
        return orig_repair(messages, completed_returns=completed_returns)

    monkeypatch.setattr(runner_mod, "repair_dangling_tool_calls", _spy_repair)

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        ag = CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="auto_edits"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            tools=[slow_write_file],
        )
        return ag

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "workspace_root": str(repo),
                        "permission_mode": "auto_edits",
                    },
                )
            ).json()["session_id"]

            async def _consume() -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                async for ev in _stream_sse_asgi(
                    app, f"/api/sessions/{sid}/turns", {"prompt": "Write late.txt"}
                ):
                    out.append(ev)
                return out

            stream_task = asyncio.create_task(_consume())

            try:
                deadline = time.monotonic() + 20.0
                while not write_started.is_set():
                    assert time.monotonic() < deadline, "slow write_file never started"
                    await asyncio.sleep(0.02)

                steer_resp = await client.post(
                    f"/api/sessions/{sid}/interrupt", json={"prompt": "Steered prompt"}
                )
                assert steer_resp.status_code == 200
                # Give the cancelled turn task a moment to reach the shielded await before releasing
                await asyncio.sleep(0.05)
            finally:
                release_write.set()
            await asyncio.wait_for(stream_task, timeout=20.0)

            assert (repo / "late.txt").read_text(encoding="utf-8") == "hello world\n"
            assert event_order == ["repair_saw_late_result"], (
                f"Expected CancelledError to reach runner after late result was recorded; got {event_order}"
            )
            assert len(steered_histories) == 1
            write_returns = [
                p
                for m in steered_histories[0]
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, ToolReturnPart) and p.tool_call_id == "call_late_write"
            ]
            assert len(write_returns) == 1
            content = str(write_returns[0].content)
            assert content.startswith("Wrote 12 chars to late.txt")
            assert "Cancelled by user." not in content
    finally:
        app.state.session_store.close()


# ---------------------------------------------------------------------------
# #42: ACP session persistence, session/list, and session/load round-trip
# ---------------------------------------------------------------------------


def test_42_acp_subprocess_roundtrip_list_and_load_session(tmp_path: Path) -> None:
    ws = tmp_path / "ws_reload"
    ws.mkdir()
    other_ws = tmp_path / "ws_other"
    other_ws.mkdir()
    fake_home = tmp_path / "home_reload"
    fake_home.mkdir()

    env = os.environ.copy()
    env["HOME"] = str(fake_home)
    env["OPENAI_API_KEY"] = "sk-dummy"
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("OPENROUTER_API_KEY", None)

    stub_script = Path(__file__).resolve().parent / "acp_stub_agent.py"

    class _AcpSubproc:
        def __init__(self) -> None:
            self.proc = subprocess.Popen(
                [sys.executable, str(stub_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            self.received: list[dict[str, Any]] = []
            self.cond = threading.Condition()
            self.reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self.reader_thread.start()

        def _read_loop(self) -> None:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                if not line.strip():
                    continue
                msg = json.loads(line)
                with self.cond:
                    self.received.append(msg)
                    self.cond.notify_all()

        def send(self, payload: dict[str, Any]) -> None:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()

        def wait_for(
            self, predicate: Any, *, timeout: float = 45.0, start_idx: int = 0
        ) -> dict[str, Any]:
            deadline = time.monotonic() + timeout
            with self.cond:
                while True:
                    for msg in self.received[start_idx:]:
                        if predicate(msg):
                            return msg
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for ACP message; got {self.received}"
                        )
                    self.cond.wait(timeout=remaining)

        def close(self) -> None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
                self.reader_thread.join(timeout=15.0)
                stderr_out = self.proc.stderr.read() if self.proc.stderr else ""
                rc = self.proc.wait(timeout=15.0)
                assert rc == 0, f"stderr={stderr_out}"
            finally:
                if self.proc.poll() is None:
                    self.proc.kill()

    # Process 1: create session, run prompt "hello", stop process
    p1 = _AcpSubproc()
    try:
        p1.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1},
            }
        )
        init1 = p1.wait_for(lambda m: m.get("id") == 1)
        caps = init1["result"]["agentCapabilities"]
        assert caps["loadSession"] is True
        assert "list" in caps["sessionCapabilities"]

        p1.send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": str(ws), "mcpServers": []},
            }
        )
        session_id = p1.wait_for(lambda m: m.get("id") == 2)["result"]["sessionId"]

        p1.send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "hello"}],
                },
            }
        )
        r3 = p1.wait_for(lambda m: m.get("id") == 3)
        assert r3["result"]["stopReason"] == "end_turn"
    finally:
        p1.close()

    assert (fake_home / ".maverick" / "acp_sessions.db").is_file()
    assert not (fake_home / ".maverick" / "sessions.db").exists()

    # Process 2: list sessions, load session (verify replay), send follow-up reading history
    p2 = _AcpSubproc()
    try:
        p2.send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1},
            }
        )
        p2.wait_for(lambda m: m.get("id") == 1)

        # session/list filtered by ws
        p2.send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/list",
                "params": {"cwd": str(ws)},
            }
        )
        list_resp = p2.wait_for(lambda m: m.get("id") == 2)
        listed = list_resp["result"]["sessions"]
        assert len(listed) == 1
        assert listed[0]["sessionId"] == session_id
        assert listed[0]["title"] == "hello"
        assert Path(listed[0]["cwd"]).resolve() == ws.resolve()
        assert list_resp["result"].get("nextCursor") is None

        # session/list for another cwd returns empty
        p2.send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/list",
                "params": {"cwd": str(other_ws)},
            }
        )
        assert p2.wait_for(lambda m: m.get("id") == 3)["result"]["sessions"] == []

        # session/load for unknown session returns JSON-RPC error
        p2.send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/load",
                "params": {
                    "sessionId": "acp-does-not-exist",
                    "cwd": str(ws),
                    "mcpServers": [],
                },
            }
        )
        err_resp = p2.wait_for(lambda m: m.get("id") == 4)
        assert "error" in err_resp

        # session/load replays user & assistant messages before responding
        before_load_idx = len(p2.received)
        p2.send(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session/load",
                "params": {
                    "sessionId": session_id,
                    "cwd": str(ws),
                    "mcpServers": [],
                },
            }
        )
        load_resp = p2.wait_for(lambda m: m.get("id") == 5)
        assert "configOptions" in load_resp["result"]

        load_resp_idx = p2.received.index(load_resp)
        replayed = [
            m["params"]["update"]
            for m in p2.received[before_load_idx:load_resp_idx]
            if m.get("method") == "session/update"
        ]
        user_replays = [
            u["content"]["text"]
            for u in replayed
            if u.get("sessionUpdate") == "user_message_chunk"
        ]
        agent_replays = [
            u["content"]["text"]
            for u in replayed
            if u.get("sessionUpdate") == "agent_message_chunk"
        ]
        assert user_replays == ["hello"]
        assert agent_replays == ["stub:hello"]

        # Follow-up prompt in loaded session sees prior "hello" in model history
        before_prompt_idx = len(p2.received)
        p2.send(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "history?"}],
                },
            }
        )
        r6 = p2.wait_for(lambda m: m.get("id") == 6)
        assert r6["result"]["stopReason"] == "end_turn"
        prompt_chunks = [
            m["params"]["update"]["content"]["text"]
            for m in p2.received[before_prompt_idx:]
            if m.get("method") == "session/update"
            and m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
        ]
        assert any("history:hello|history?" in t for t in prompt_chunks), prompt_chunks
    finally:
        p2.close()
