"""Tests for TODOs 21–29: crash recovery, DB locking, permissions, and checkpoints."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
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
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import main as cli_main
from maverick_harness.commands import TUI_COMMANDS
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import (
    DatabaseLockedError,
    SessionStore,
    StoredSession,
)
from maverick_harness.vcs.checkpoints import (
    CHECKPOINT_REF_PREFIX,
    PRE_REVERT_REF_PREFIX,
    create_checkpoint,
    delete_session_checkpoints,
    has_outside_changes,
    list_checkpoints,
    revert_to_checkpoint,
)

AUTH_TOKEN = "test-21-30-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


async def _stream_sse_asgi(
    app: FastAPI, path: str, payload: dict[str, Any]
) -> AsyncIterator[dict[str, Any]]:
    """Invoke an ASGI SSE POST endpoint with true chunk-by-chunk streaming."""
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


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Test User")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test User")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")


def test_21_restart_marks_crashed_awaiting_approval_session_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_21"
    ws.mkdir()
    db_path = tmp_path / ".maverick" / "sessions.db"

    store = SessionStore(db_path=db_path)
    store.save_session(
        StoredSession(
            session_id="sess-crash",
            title="Crashed session",
            agent_name="build",
            model_spec="openai:gpt-6.1-terra",
            sandbox_type="local",
            workspace_root=str(ws),
            status="awaiting_approval",
        )
    )
    store.append_event(
        "sess-crash",
        {
            "ts": "2026-12-13T00:00:00Z",
            "event_type": "ApprovalRequired",
            "call_id": "appr_1",
            "tool_name": "write_file",
            "args": {"path": "x.txt"},
            "reason": "Needs approval",
        },
    )
    store.close()

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )
    app = create_app(
        api_token=AUTH_TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    try:
        client = TestClient(app, base_url="http://127.0.0.1:8420")
        events = client.get(
            "/api/sessions/sess-crash/events", headers=AUTH_HEADERS
        ).json()
        assert events[-1]["event_type"] == "TurnStopped"
        assert events[-1]["reason"] == "server_restarted"
        sessions = client.get("/api/sessions", headers=AUTH_HEADERS).json()
        assert sessions[0]["status"] == "idle"
    finally:
        app.state.session_store.close()


def test_22_crashed_turn_preserves_conversation_at_approval_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_22_impl(tmp_path, monkeypatch))


async def _test_22_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_22"
    ws.mkdir()
    db_path = tmp_path / ".maverick" / "sessions.db"

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if (
            messages
            and isinstance(messages[-1], ModelRequest)
            and any(isinstance(p, UserPromptPart) for p in messages[-1].parts)
        ):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "draft.txt", "content": "hello"},
                        tool_call_id="tc_crash_write",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_model),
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
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    transport = httpx.ASGITransport(app=app1)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
    ) as client:
        sid = (
            await client.post("/api/sessions", json={"workspace_root": str(ws)})
        ).json()["session_id"]

        async for ev in _stream_sse_asgi(
            app1,
            f"/api/sessions/{sid}/turns",
            {"prompt": "Write draft.txt with interrupted prompt"},
        ):
            if ev.get("event_type") == "ApprovalRequired":
                # Stop at the approval step
                await client.post(f"/api/sessions/{sid}/cancel")
                break

    app1.state.session_store.close()

    # Load session again on a new store/app -> interrupted prompt is in the conversation!
    store2 = SessionStore(db_path=db_path)
    restored = store2.load_conversation(sid)
    user_texts = [
        str(p.content)
        for m in restored
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart)
    ]
    assert any("Write draft.txt with interrupted prompt" in t for t in user_texts)


def test_23_refuses_database_from_newer_mel(tmp_path: Path) -> None:
    db_path = tmp_path / ".maverick" / "sessions.db"
    store = SessionStore(db_path=db_path)
    store.close()

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (99, '2026-12-13T00:00:00Z')"
        )

    with pytest.raises(RuntimeError, match=r"created by a newer Mel \(schema 99"):
        SessionStore(db_path=db_path)


def test_24_only_one_server_per_database_lock(tmp_path: Path) -> None:
    ws = tmp_path / "ws_24"
    ws.mkdir()
    db_path = tmp_path / ".maverick" / "sessions.db"

    app1 = create_app(
        api_token=AUTH_TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    try:
        with pytest.raises(
            DatabaseLockedError, match="Another Mel server is already using"
        ):
            create_app(
                api_token=AUTH_TOKEN,
                default_workspace_root=ws,
                sessions_db_path=db_path,
            )
    finally:
        app1.state.session_store.close()

    # Once released, a second server can acquire the lock cleanly
    app2 = create_app(
        api_token=AUTH_TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    app2.state.session_store.close()


def test_25_allow_session_on_write_upgrades_to_auto_edits_not_full_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_25_impl(tmp_path, monkeypatch))


async def _test_25_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_25"
    ws.mkdir()
    db_path = tmp_path / ".maverick" / "sessions.db"
    step = 0

    def _model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "first.txt", "content": "one"},
                        tool_call_id="tc_w1",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "second.txt", "content": "two"},
                        tool_call_id="tc_w2",
                    )
                ]
            )
        if step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo still-asks"},
                        tool_call_id="tc_bash",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="all done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_model),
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

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        allow_api_auto_approve=True,
        default_workspace_root=ws,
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
                    json={"workspace_root": str(ws), "permission_mode": "supervised"},
                )
            ).json()["session_id"]

            approval_tools: list[str] = []

            async def _run_and_answer() -> None:
                async for ev in _stream_sse_asgi(
                    app, f"/api/sessions/{sid}/turns", {"prompt": "do work"}
                ):
                    if ev.get("event_type") == "ApprovalRequired":
                        tool = ev["tool_name"]
                        approval_tools.append(tool)
                        decision = "allow_session" if tool == "write_file" else "allow"
                        r = await client.post(
                            f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                            json={"decision": decision},
                        )
                        assert r.status_code == 200

            await asyncio.wait_for(_run_and_answer(), timeout=10.0)

            # First write_file asked -> allow_session upgraded to auto_edits ->
            # second write_file ran WITHOUT asking -> run_bash STILL asked!
            assert approval_tools == ["write_file", "run_bash"]
            info = (await client.get("/api/sessions")).json()[0]
            assert info["permission_mode"] == "auto_edits"
            assert (ws / "first.txt").read_text(encoding="utf-8") == "one"
            assert (ws / "second.txt").read_text(encoding="utf-8") == "two"
    finally:
        app.state.session_store.close()


def test_26_cli_permission_mode_auto_edits_and_tui_slash_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert any(cmd == "/mode" for cmd, _desc, _ex in TUI_COMMANDS)

    ws = tmp_path / "ws_26"
    ws.mkdir()
    monkeypatch.chdir(ws)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")

    # Conflicting --auto-approve and --permission-mode raises UsageError
    runner = CliRunner()
    conflict = runner.invoke(
        cli_main,
        ["--auto-approve", "--permission-mode", "auto_edits", "--prompt", "hi"],
    )
    assert conflict.exit_code == 2
    assert "Cannot combine" in conflict.output

    # With --permission-mode auto_edits, write_file runs without asking while run_bash still asks
    step = 0
    seen_bash_result = ""

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step, seen_bash_result
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "auto.txt", "content": "edited"},
                        tool_call_id="tc_auto_write",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo should-ask"},
                        tool_call_id="tc_ask_bash",
                    )
                ]
            )
        # Capture the tool return for run_bash
        if messages and isinstance(messages[-1], ModelRequest):
            seen_bash_result = " ".join(str(p.content) for p in messages[-1].parts)
        return ModelResponse(parts=[TextPart(content="finished")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_model),
    )
    res = runner.invoke(
        cli_main,
        [
            "--model",
            "openai:gpt-6.1-terra",
            "--permission-mode",
            "auto_edits",
            "--no-trace",
            "--prompt",
            "edit and run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (ws / "auto.txt").read_text(encoding="utf-8") == "edited"
    assert "approval required" in seen_bash_result.lower()


def test_27_forced_revert_scoped_to_workspace_and_creates_pre_revert_ref(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo_27"
    _init_git_repo(repo)
    app_dir = repo / "app"
    app_dir.mkdir()
    (app_dir / "inside.txt").write_text("v0\n", encoding="utf-8")
    (repo / "other.txt").write_text("base-other\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add app and other")

    sid = "sess27"
    assert create_checkpoint(app_dir, sid, 0) is not None

    # Turn 1 edits inside app/
    (app_dir / "inside.txt").write_text("v1\n", encoding="utf-8")
    (app_dir / "added.txt").write_text("created-in-turn-1\n", encoding="utf-8")
    assert create_checkpoint(app_dir, sid, 1) is not None

    # Outside edit to other.txt (outside app/) does NOT count as outside change for app/
    (repo / "other.txt").write_text("user-edit-outside-workspace\n", encoding="utf-8")
    changed, paths = has_outside_changes(app_dir, sid)
    assert changed is False
    assert paths == []

    # Now also edit inside app/ and force-revert to turn 0
    (app_dir / "inside.txt").write_text("manual-inside-edit\n", encoding="utf-8")
    res = revert_to_checkpoint(app_dir, sid, 0, force=True)

    # other.txt outside app/ keeps its edit!
    assert (repo / "other.txt").read_text(encoding="utf-8") == (
        "user-edit-outside-workspace\n"
    )
    # app/ files reverted to turn 0
    assert (app_dir / "inside.txt").read_text(encoding="utf-8") == "v0\n"
    assert not (app_dir / "added.txt").exists()

    # Pre-revert snapshot holds what the revert removed and doesn't break list_checkpoints
    assert res.pre_revert_ref.startswith(f"{PRE_REVERT_REF_PREFIX}/{sid}/")
    assert (
        _git(repo, "show", f"{res.pre_revert_ref}:app/added.txt") == "created-in-turn-1"
    )
    assert (
        _git(repo, "show", f"{res.pre_revert_ref}:app/inside.txt")
        == "manual-inside-edit"
    )
    assert [c.turn for c in list_checkpoints(app_dir, sid)] == [0]

    # Deleting session checkpoints cleans up both checkpoints and pre-revert refs
    delete_session_checkpoints(app_dir, sid)
    assert _git(repo, "for-each-ref", f"{CHECKPOINT_REF_PREFIX}/{sid}/") == ""
    assert _git(repo, "for-each-ref", f"{PRE_REVERT_REF_PREFIX}/{sid}/") == ""


def test_28_revert_keeps_correct_events_over_500_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo_28"
    _init_git_repo(repo)
    db_path = tmp_path / ".maverick" / "sessions.db"

    turn_num = 0

    def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal turn_num
        turn_num += 1
        return ModelResponse(parts=[TextPart(content=f"TURN_{turn_num}_REPLY")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_model),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="full_access"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        allow_api_auto_approve=True,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        client = TestClient(app, base_url="http://127.0.0.1:8420")
        sid = client.post(
            "/api/sessions",
            headers=AUTH_HEADERS,
            json={"workspace_root": str(repo), "permission_mode": "full_access"},
        ).json()["session_id"]

        # Seed 120 events before turn 1, then run turn 1 (checkpoint 1),
        # then run turn 2 (checkpoint 2), then push 480 more events (total > 600!)
        for i in range(120):
            client.post(f"/api/sessions/{sid}/compact", headers=AUTH_HEADERS)
        assert (
            client.post(
                f"/api/sessions/{sid}/turns",
                headers=AUTH_HEADERS,
                json={"prompt": "turn 1 prompt"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/turns",
                headers=AUTH_HEADERS,
                json={"prompt": "turn 2 prompt"},
            ).status_code
            == 200
        )
        # Now record 480 more events (total > 600, well past MAX_SESSION_EVENTS=500)
        for _ in range(480):
            client.post(f"/api/sessions/{sid}/compact", headers=AUTH_HEADERS)

        # Revert to turn 2: the last kept event must be TURN_2_REPLY (not any later event!)
        rev = client.post(
            f"/api/sessions/{sid}/revert/2", headers=AUTH_HEADERS, json={"force": True}
        )
        assert rev.status_code == 200
        kept_events = rev.json()["events"]
        assert kept_events
        assert kept_events[-1]["event_type"] == "AssistantReply"
        assert kept_events[-1]["text"] == "TURN_2_REPLY"
    finally:
        app.state.session_store.close()


def test_29_checkpoint_does_not_block_health_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_29_impl(tmp_path, monkeypatch))


async def _test_29_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo_29"
    _init_git_repo(repo)
    db_path = tmp_path / ".maverick" / "sessions.db"

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="done")])
        ),
    )

    real_create_cp = create_checkpoint
    cp_started = asyncio.Event()
    release_cp = threading.Event()
    cp_finished = threading.Event()
    loop = asyncio.get_running_loop()

    def _slow_checkpoint(workspace_root: Path, session_id: str, turn: int) -> Any:
        if turn >= 1:
            loop.call_soon_threadsafe(cp_started.set)
            release_cp.wait(timeout=5.0)
            cp_finished.set()
        return real_create_cp(workspace_root, session_id, turn)

    monkeypatch.setattr(
        "maverick_harness.server.app.create_checkpoint", _slow_checkpoint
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
                await client.post("/api/sessions", json={"workspace_root": str(repo)})
            ).json()["session_id"]

            async def _run_turn() -> None:
                async with client.stream(
                    "POST", f"/api/sessions/{sid}/turns", json={"prompt": "hi"}
                ) as resp:
                    async for _line in resp.aiter_lines():
                        pass

            turn_task = asyncio.create_task(_run_turn())
            try:
                await asyncio.wait_for(cp_started.wait(), timeout=5.0)

                t0 = time.monotonic()
                health_resp = await client.get("/api/health")
                elapsed = time.monotonic() - t0
                assert health_resp.status_code == 200
                assert elapsed < 2.0, (
                    f"/api/health took {elapsed:.3f}s during checkpoint"
                )
                assert not cp_finished.is_set(), (
                    "/api/health did not return while checkpoint was blocked"
                )
            finally:
                release_cp.set()

            await asyncio.wait_for(turn_task, timeout=5.0)
    finally:
        app.state.session_store.close()
