"""Tests for TODOs 31–40: diffs, worktrees, commit dialog, queue limits, and checkpoints."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest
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

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.vcs.diffs import _strip_git_quotes, compute_session_diff

AUTH_TOKEN = "test-31-40-token"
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


def _init_repo(repo: Path, initial_files: dict[str, bytes | str] | None = None) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    files = initial_files if initial_files is not None else {"README.md": "hello\n"}
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    return repo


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


def _stub_builder(monkeypatch: pytest.MonkeyPatch, model: FunctionModel):
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: model,
    )

    def _build(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="supervised"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    return _build


# ---------------------------------------------------------------------------
# Group A: Changes view (#31, #32, #33)
# ---------------------------------------------------------------------------


def test_31_non_ascii_filename_keeps_hunks_and_decodes_git_quotes(
    tmp_path: Path,
) -> None:
    assert _strip_git_quotes('"caf\\303\\251"') == "café"
    assert _strip_git_quotes('"a\\tb\\"c\\\\d"') == 'a\tb"c\\d'

    repo = _init_repo(tmp_path / "repo", {"café notes.md": "line one\n"})
    (repo / "café notes.md").write_text("line one\nline two\n", encoding="utf-8")

    diff = compute_session_diff(repo, "sess-31", "uncommitted")
    by_path = {f.path: f for f in diff.files}
    assert "café notes.md" in by_path
    fd = by_path["café notes.md"]
    assert fd.too_large is False
    assert fd.hunks, "Expected hunks for non-ASCII file path"
    assert any(
        line.kind == "add" and line.text == "line two"
        for hunk in fd.hunks
        for line in hunk.lines
    )


def test_32_secret_files_listed_without_hunks_or_contents(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", {"app.py": "x = 1\n"})
    (repo / "id_rsa").write_text(
        "-----BEGIN PRIVATE KEY-----\nSUPER_SECRET_KEY_VALUE\n", encoding="utf-8"
    )
    (repo / ".env.local").write_text(
        "OPENAI_API_KEY=sk-secret-token-value-999\n", encoding="utf-8"
    )
    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")

    diff = compute_session_diff(repo, "sess-32", "uncommitted")
    by_path = {f.path: f for f in diff.files}
    assert "id_rsa" in by_path
    assert ".env.local" in by_path
    assert "app.py" in by_path

    for secret_name in ("id_rsa", ".env.local"):
        fd = by_path[secret_name]
        assert fd.secret is True
        assert fd.hunks == []

    assert by_path["app.py"].secret is False
    assert by_path["app.py"].hunks

    assert "SUPER_SECRET_KEY_VALUE" not in diff.raw_diff
    assert "sk-secret-token-value-999" not in diff.raw_diff


def test_33_form_feed_and_lone_cr_do_not_split_diff_lines(tmp_path: Path) -> None:
    original = b"first\nctx\x0cpart\nalpha\rbeta\nbefore\nlast\n"
    updated = b"first\nctx\x0cpart\nalpha\rbeta\nafter\nlast\n"
    repo = _init_repo(tmp_path / "repo", {"special.txt": original})
    (repo / "special.txt").write_bytes(updated)

    diff = compute_session_diff(repo, "sess-33", "uncommitted")
    fd = next(f for f in diff.files if f.path == "special.txt")
    assert len(fd.hunks) == 1
    lines = fd.hunks[0].lines

    ff_lines = [ln for ln in lines if "\x0c" in ln.text]
    cr_lines = [ln for ln in lines if "\r" in ln.text]
    assert len(ff_lines) == 1
    assert ff_lines[0].text == "ctx\x0cpart"
    assert ff_lines[0].old_line == 2
    assert ff_lines[0].new_line == 2

    assert len(cr_lines) == 1
    assert cr_lines[0].text == "alpha\rbeta"
    assert cr_lines[0].old_line == 3
    assert cr_lines[0].new_line == 3

    del_line = next(ln for ln in lines if ln.kind == "del")
    add_line = next(ln for ln in lines if ln.kind == "add")
    assert del_line.text == "before" and del_line.old_line == 4
    assert add_line.text == "after" and add_line.new_line == 4


# ---------------------------------------------------------------------------
# Group B: Worktrees (#34, #36, #37)
# ---------------------------------------------------------------------------


def test_34_delete_session_prunes_missing_worktree_and_notes_unmerged_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo")
    model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content="ok")])
    )
    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, model),
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            # Case 1: clean worktree deleted by hand -> pruned + branch removed
            r1 = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={"workspace_root": str(repo), "use_worktree": True},
            )
            assert r1.status_code == 200
            s1 = r1.json()
            wt1 = Path(s1["workspace_root"])
            branch1 = s1["worktree_branch"]
            shutil.rmtree(wt1)

            d1 = client.delete(
                f"/api/sessions/{s1['session_id']}", headers=AUTH_HEADERS
            )
            assert d1.status_code == 200
            assert "note" not in d1.json()
            assert "prunable" not in _git(repo, "worktree", "list", "--porcelain")
            assert branch1 not in _git(repo, "branch", "--list", branch1)

            # Case 2: worktree with an unmerged commit deleted by hand -> pruned, branch kept with note
            r2 = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={"workspace_root": str(repo), "use_worktree": True},
            )
            assert r2.status_code == 200
            s2 = r2.json()
            wt2 = Path(s2["workspace_root"])
            branch2 = s2["worktree_branch"]
            (wt2 / "unmerged.txt").write_text("keep me\n", encoding="utf-8")
            _git(wt2, "add", "unmerged.txt")
            _git(wt2, "commit", "-m", "unmerged work")
            shutil.rmtree(wt2)

            d2 = client.delete(
                f"/api/sessions/{s2['session_id']}", headers=AUTH_HEADERS
            )
            assert d2.status_code == 200
            body2 = d2.json()
            assert "note" in body2
            assert branch2 in body2["note"]
            assert "aren't merged" in body2["note"]
            assert "prunable" not in _git(repo, "worktree", "list", "--porcelain")
            assert branch2 in _git(repo, "branch", "--list", branch2)
    finally:
        app.state.session_store.close()


def test_36_worktree_for_subfolder_preserves_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo", {"app/main.py": "print('hi')\n"})
    sub = repo / "app"
    model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content="ok")])
    )
    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, model),
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            resp = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={"workspace_root": str(sub), "use_worktree": True},
            )
            assert resp.status_code == 200
            info = resp.json()
            ws = Path(info["workspace_root"])
            assert ws.name == "app"
            assert ws != sub.resolve()
            assert (ws / "main.py").is_file()
    finally:
        app.state.session_store.close()


def test_36_uncommitted_subfolder_worktree_returns_400_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo")
    uncommitted_sub = repo / "newapp"
    uncommitted_sub.mkdir()
    (uncommitted_sub / "draft.py").write_text("x = 1\n", encoding="utf-8")

    model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content="ok")])
    )
    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, model),
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            resp = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={"workspace_root": str(uncommitted_sub), "use_worktree": True},
            )
            assert resp.status_code == 400
            detail = resp.json()["detail"]
            assert "newapp" in detail
            assert "isn't committed yet" in detail

            wt_list = _git(repo, "worktree", "list", "--porcelain")
            worktree_entries = [
                line for line in wt_list.splitlines() if line.startswith("worktree ")
            ]
            assert len(worktree_entries) == 1
            assert _git(repo, "branch", "--list", "mel/*").strip() == ""
    finally:
        app.state.session_store.close()


def test_37_worktree_with_docker_sandbox_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo")
    model = FunctionModel(
        lambda _msgs, _info: ModelResponse(parts=[TextPart(content="ok")])
    )
    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, model),
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            resp = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={
                    "workspace_root": str(repo),
                    "use_worktree": True,
                    "sandbox": "docker",
                },
            )
            assert resp.status_code == 400
            assert "Docker" in resp.json()["detail"]
    finally:
        app.state.session_store.close()


# ---------------------------------------------------------------------------
# Group C: Commit dialog, queue limits & dropped queue, stopped checkpoints
# ---------------------------------------------------------------------------


def test_38_draft_commit_ticks_only_agent_written_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo")
    drafter_prompts: list[str] = []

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

        if last_user.startswith("Changed files:"):
            drafter_prompts.append(last_user)
            return ModelResponse(
                parts=[
                    TextPart(
                        content=json.dumps(
                            {
                                "message": "feat: add feature.py",
                                "pr_title": "Add feature.py",
                                "pr_body": "- Added feature.py",
                            }
                        )
                    )
                ]
            )

        has_tool_return = any(
            isinstance(p, ToolReturnPart)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        )
        if not has_tool_return:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "feature.py", "content": "print('feature')\n"},
                        tool_call_id="call_write_feat",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Created feature.py")])

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, FunctionModel(_model_fn)),
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            sid = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={
                    "workspace_root": str(repo),
                    "permission_mode": "auto_edits",
                },
            ).json()["session_id"]

            turn_resp = client.post(
                f"/api/sessions/{sid}/turns",
                headers=AUTH_HEADERS,
                json={"prompt": "Create feature.py"},
            )
            assert turn_resp.status_code == 200

            # User writes an unrelated file AFTER the session started
            (repo / "notes_wip.txt").write_text(
                "PRIVATE_WIP_NOTES_SHOULD_NOT_BE_SENT\n", encoding="utf-8"
            )

            draft_resp = client.post(
                f"/api/sessions/{sid}/git/draft-commit",
                headers=AUTH_HEADERS,
                json={"use_model": True},
            )
            assert draft_resp.status_code == 200
            draft = draft_resp.json()
            entries = {e["path"]: e["selected"] for e in draft["file_entries"]}
            assert entries["feature.py"] is True
            assert entries["notes_wip.txt"] is False

            assert len(drafter_prompts) == 1
            assert "feature.py" in drafter_prompts[0]
            assert "notes_wip.txt" not in drafter_prompts[0]
            assert "PRIVATE_WIP_NOTES_SHOULD_NOT_BE_SENT" not in drafter_prompts[0]
    finally:
        app.state.session_store.close()


def test_39_queue_limits_and_dropped_queue_on_server_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_39_impl(tmp_path, monkeypatch))


async def _test_39_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path / "repo")
    db_path = tmp_path / ".maverick" / "sessions.db"

    # Part A: 413 for >32KB, 429 for 21st queued message (queue & steer)
    turn_started = asyncio.Event()
    release_turn = asyncio.Event()

    async def _blocking_model(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        last_user = ""
        for m in reversed(messages):
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                        last_user = p.content
                        break
                if last_user:
                    break
        if last_user == "Hold":
            turn_started.set()
            await release_turn.wait()
        return ModelResponse(parts=[TextPart(content=f"done:{last_user}")])

    app1 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, FunctionModel(_blocking_model)),
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        transport = httpx.ASGITransport(app=app1)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post("/api/sessions", json={"workspace_root": str(repo)})
            ).json()["session_id"]

            async def _drain() -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                async for ev in _stream_sse_asgi(
                    app1, f"/api/sessions/{sid}/turns", {"prompt": "Hold"}
                ):
                    out.append(ev)
                return out

            stream_task = asyncio.create_task(_drain())
            await asyncio.wait_for(turn_started.wait(), timeout=20.0)

            big = "x" * 40_000
            r_big_q = await client.post(
                f"/api/sessions/{sid}/queue", json={"prompt": big}
            )
            assert r_big_q.status_code == 413
            r_big_s = await client.post(
                f"/api/sessions/{sid}/steer", json={"prompt": big}
            )
            assert r_big_s.status_code == 413

            for i in range(20):
                rq = await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": f"item {i}"}
                )
                assert rq.status_code == 200

            r_21 = await client.post(
                f"/api/sessions/{sid}/queue", json={"prompt": "item 20"}
            )
            assert r_21.status_code == 429

            r_steer_full = await client.post(
                f"/api/sessions/{sid}/interrupt", json={"prompt": "overflow interrupt"}
            )
            assert r_steer_full.status_code == 429

            # Cancel cleanly to end the test turn
            await client.post(f"/api/sessions/{sid}/cancel")
            release_turn.set()
            await asyncio.wait_for(stream_task, timeout=20.0)
    finally:
        app1.state.session_store.close()

    # Part B: Restart drops queued messages and records them on TurnStopped
    def _approval_model(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "x.txt", "content": "hi"},
                    tool_call_id="call_appr_1",
                )
            ]
        )

    app2 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, FunctionModel(_approval_model)),
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    crash_sid = ""
    stream_task2: asyncio.Task[None] | None = None
    try:
        transport2 = httpx.ASGITransport(app=app2)
        async with httpx.AsyncClient(
            transport=transport2, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client2:
            crash_sid = (
                await client2.post("/api/sessions", json={"workspace_root": str(repo)})
            ).json()["session_id"]

            approval_seen = asyncio.Event()

            async def _run_until_approval() -> None:
                async for ev in _stream_sse_asgi(
                    app2, f"/api/sessions/{crash_sid}/turns", {"prompt": "Write x"}
                ):
                    if ev.get("event_type") == "ApprovalRequired":
                        approval_seen.set()

            stream_task2 = asyncio.create_task(_run_until_approval())
            await asyncio.wait_for(approval_seen.wait(), timeout=20.0)

            assert (
                await client2.post(
                    f"/api/sessions/{crash_sid}/queue",
                    json={"prompt": "Queued follow-up 1"},
                )
            ).status_code == 200
            assert (
                await client2.post(
                    f"/api/sessions/{crash_sid}/queue",
                    json={"prompt": "Queued follow-up 2"},
                )
            ).status_code == 200
    finally:
        # Simulate abrupt process exit: snapshot DB state and release lock without running clean shutdown
        app2.state.session_store.close()
        if stream_task2 is not None and not stream_task2.done():
            stream_task2.cancel()
            with suppress(asyncio.CancelledError, RuntimeError):
                await stream_task2

    # Restart server on the same DB
    app3 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(
            monkeypatch,
            FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])),
        ),
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    try:
        with TestClient(app3, base_url="http://127.0.0.1:8420") as client3:
            events = client3.get(
                f"/api/sessions/{crash_sid}/events", headers=AUTH_HEADERS
            ).json()
            assert events[-1]["event_type"] == "TurnStopped"
            assert events[-1]["reason"] == "server_restarted"
            assert events[-1]["dropped_queue"] == [
                "Queued follow-up 1",
                "Queued follow-up 2",
            ]
    finally:
        app3.state.session_store.close()


def test_40_stopped_turn_that_ran_tool_gets_checkpoint_and_reverts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_40_impl(tmp_path, monkeypatch))


async def _test_40_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path / "repo", {"a.txt": "original\n"})
    pid_file = repo / "slow40.pid"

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
        if last_user == "Steer now":
            return ModelResponse(parts=[TextPart(content="Steered ok")])

        returns = [
            p
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        ]
        if len(returns) == 0:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "a.txt", "content": "edited_before_steer\n"},
                        tool_call_id="call_w1",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={
                        "command": f"echo $$ > {pid_file.name}; exec sleep 60",
                        "timeout_seconds": 30,
                    },
                    tool_call_id="call_sleep1",
                )
            ]
        )

    app = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_stub_builder(monkeypatch, FunctionModel(_model_fn)),
        allow_api_auto_approve=True,
        default_workspace_root=repo,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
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
                        "permission_mode": "full_access",
                        "auto_approve": True,
                    },
                )
            ).json()["session_id"]

            async def _consume() -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                async for ev in _stream_sse_asgi(
                    app, f"/api/sessions/{sid}/turns", {"prompt": "Edit then sleep"}
                ):
                    out.append(ev)
                return out

            stream_task = asyncio.create_task(_consume())

            deadline = time.monotonic() + 20.0
            while (
                not pid_file.exists()
                or not pid_file.read_text(encoding="utf-8").strip()
            ):
                assert time.monotonic() < deadline, "slow bash never started"
                await asyncio.sleep(0.02)

            steer_resp = await client.post(
                f"/api/sessions/{sid}/interrupt", json={"prompt": "Steer now"}
            )
            assert steer_resp.status_code == 200
            await asyncio.wait_for(stream_task, timeout=20.0)

            assert (repo / "a.txt").read_text(
                encoding="utf-8"
            ) == "edited_before_steer\n"

            cps = (await client.get(f"/api/sessions/{sid}/checkpoints")).json()
            turns = [c["turn"] for c in cps]
            # Turn 0 (initial), Turn 1 (stopped turn that wrote a.txt), Turn 2 (steered reply)
            assert turns == [0, 1, 2]

            rev = await client.post(
                f"/api/sessions/{sid}/revert/0", json={"force": False}
            )
            assert rev.status_code == 200
            assert (repo / "a.txt").read_text(encoding="utf-8") == "original\n"
    finally:
        app.state.session_store.close()
