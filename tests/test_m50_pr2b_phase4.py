"""M50 PR 2B Phase 4 tests: chats without a folder and one-time folder attachment."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import (
    SCHEMA_VERSION,
    NewerSchemaError,
    SessionStore,
)
from maverick_harness.tools.registry import get_tools

FORBIDDEN_FOLDERLESS_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "glob_files",
        "grep_search",
        "run_bash",
        "lsp",
        "load_skill",
    }
)

AUTH_HEADERS = {"Authorization": "Bearer test-tok"}


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init"], cwd=repo_dir, check=True, capture_output=True, text=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    (repo_dir / "hello.txt").write_text("hello world\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "hello.txt"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )


def _iter_sse(resp: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            out.append(json.loads(line[len("data: ") :]))
    return out


def _make_server(
    tmp_path: Path,
    model_fn: Any,
    *,
    server_ws: Path | None = None,
    db_path: Path | None = None,
    mcp_enabled: bool = True,
) -> Any:
    ws = server_ws or (tmp_path / "server_ws")
    ws.mkdir(parents=True, exist_ok=True)
    store_db = db_path or (tmp_path / "sessions.db")
    traces = tmp_path / "traces"

    def _builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return build_agent_from_spec(
            agent_name,
            **kwargs,
        )

    import maverick_harness.agent.loop as loop_mod

    orig_create = loop_mod.create_model

    def _fake_create_model(model_spec: str, **kwargs: Any) -> Any:
        del model_spec, kwargs
        return FunctionModel(model_fn)

    loop_mod.create_model = _fake_create_model  # type: ignore[assignment]
    try:
        app = create_app(
            default_model="openai:gpt-4o",
            api_token="test-tok",
            default_workspace_root=ws,
            sessions_db_path=store_db,
            traces_dir=traces,
            trace_sessions=False,
            mcp_enabled=mcp_enabled,
            agent_builder=_builder,
        )
    finally:
        # Leave restoration to caller helper via monkeypatch where needed;
        # attach cleanup attribute for convenience.
        app.state._orig_create_model = orig_create
    return app


def test_folderless_registry_and_agent_and_helpers_have_zero_project_tools(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Folderless chats never register file, command, code, or project tools — also not for helpers."""
    # Put tempting project files in cwd / server_ws to verify zero fallback
    server_ws = tmp_path / "server_ws"
    server_ws.mkdir()
    (server_ws / "AGENTS.md").write_text("SECRET_SERVER_INSTRUCTION", encoding="utf-8")
    (server_ws / "secret.txt").write_text("top-secret", encoding="utf-8")
    monkeypatch.chdir(server_ws)

    # 1. Direct get_tools(no_workspace=True)
    tools_rw = get_tools(read_only=False, workspace_root=server_ws, no_workspace=True)
    tools_ro = get_tools(read_only=True, workspace_root=server_ws, no_workspace=True)
    names_rw = {fn.__name__ for fn in tools_rw}
    names_ro = {fn.__name__ for fn in tools_ro}
    assert not (names_rw & FORBIDDEN_FOLDERLESS_TOOLS)
    assert not (names_ro & FORBIDDEN_FOLDERLESS_TOOLS)
    assert "web_fetch" in names_rw
    assert "web_fetch" in names_ro

    # 2. CodingAgent & build_agent_from_spec(no_workspace=True) + delegated helper
    helper_seen_tools: list[list[str]] = []
    helper_seen_prompts: list[str] = []
    parent_turn = 0

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal parent_turn
        tool_names = sorted(t.name for t in info.function_tools)
        # Detect if we're inside the helper (explore) vs parent (build)
        if "delegate_task" not in tool_names:
            helper_seen_tools.append(tool_names)
            for m in messages:
                if isinstance(m, ModelRequest):
                    for part in m.parts:
                        if getattr(part, "part_kind", "") == "system-prompt":
                            helper_seen_prompts.append(str(part.content))
            return ModelResponse(parts=[TextPart(content="helper done without files")])

        parent_turn += 1
        if parent_turn == 1:
            assert not (set(tool_names) & FORBIDDEN_FOLDERLESS_TOOLS)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "explore", "task": "Check for local files"},
                        tool_call_id="call_del_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="No folder is attached yet.")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda spec, **kw: FunctionModel(_model_fn),
    )

    agent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        workspace_root=server_ws,
        no_workspace=True,
        approver=lambda _tool, _args: True,
        model_override_explicit=True,
    )
    try:
        assert agent.no_workspace is True
        assert agent.workspace_root is None
        assert not (set(agent.frozen_tool_names) & FORBIDDEN_FOLDERLESS_TOOLS)
        assert "SECRET_SERVER_INSTRUCTION" not in agent._instructions
        assert str(server_ws) not in agent._instructions
        assert "no project folder" in agent._instructions.lower()

        out = agent.run_turn("Read secret.txt using explore")
        assert "No folder" in out
        assert helper_seen_tools, "Expected helper to be invoked"
        for h_tools in helper_seen_tools:
            assert not (set(h_tools) & FORBIDDEN_FOLDERLESS_TOOLS)
        for h_prompt in helper_seen_prompts:
            assert "SECRET_SERVER_INSTRUCTION" not in h_prompt
            assert str(server_ws) not in h_prompt
    finally:
        agent.close()


def test_folderless_server_chat_plan_mode_web_and_attach_workspace(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """End-to-end server test: folderless chat -> plan mode -> web -> attach folder -> edit with approvals."""
    server_ws = tmp_path / "server_ws"
    server_ws.mkdir()
    (server_ws / "AGENTS.md").write_text("SERVER_WS_NEVER_LOAD", encoding="utf-8")
    (server_ws / "server_only.txt").write_text("do not read", encoding="utf-8")

    project_dir = tmp_path / "my_project"
    _init_git_repo(project_dir)
    (project_dir / "AGENTS.md").write_text(
        "PROJECT_INSTRUCTION_MARKER_42", encoding="utf-8"
    )
    maverick_dir = project_dir / ".maverick"
    maverick_dir.mkdir()
    (maverick_dir / "verify.toml").write_text(
        'command = "echo verify-marker"\n', encoding="utf-8"
    )
    (maverick_dir / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "proj_srv": {"command": "echo", "args": ["hi"]},
                }
            }
        ),
        encoding="utf-8",
    )

    seen_tools_per_turn: list[set[str]] = []
    seen_history_texts: list[str] = []
    call_count = 0

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        tool_names = {t.name for t in info.function_tools}
        seen_tools_per_turn.append(tool_names)
        flat = " ".join(
            str(getattr(p, "content", ""))
            for m in messages
            for p in getattr(m, "parts", [])
        )
        seen_history_texts.append(flat)
        if call_count == 1:
            # Folderless turn 1
            return ModelResponse(
                parts=[
                    TextPart(
                        content="I remember keyword BANANA_99. Please choose a folder to edit files."
                    )
                ]
            )
        if call_count == 2:
            # Folderless turn 2 (in plan mode)
            return ModelResponse(parts=[TextPart(content="Plan ready without folder.")])
        if call_count == 3:
            # First turn after attaching folder: try to edit hello.txt
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "hello.txt",
                            "old_text": "hello world",
                            "new_text": "hello mel",
                        },
                        tool_call_id="edit_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Edited hello.txt cleanly.")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda spec, **kw: FunctionModel(_model_fn),
    )

    app = create_app(
        default_model="openai:gpt-4o",
        api_token="test-tok",
        default_workspace_root=server_ws,
        sessions_db_path=tmp_path / "sessions.db",
        traces_dir=tmp_path / "traces",
        trace_sessions=False,
        mcp_enabled=True,
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Refuses use_worktree with no_workspace
        bad_wt = client.post(
            "/api/sessions",
            json={"no_workspace": True, "use_worktree": True},
            headers=AUTH_HEADERS,
        )
        assert bad_wt.status_code == 400

        # Create folderless session
        r = client.post(
            "/api/sessions",
            json={"no_workspace": True, "title": "Brainstorm"},
            headers=AUTH_HEADERS,
        )
        assert r.status_code == 200, r.text
        sess = r.json()
        sid = sess["session_id"]
        assert sess["has_workspace"] is False
        assert sess["workspace_root"] == ""
        assert sess["project_root"] == ""
        assert sess["workspace_missing"] is False
        assert sess["verify_enabled"] is False
        assert sess["project_mcp_approval"] is None
        assert sess["project_lsp_approval"] is None

        # Files, diff, workspace context, /verify, git/status, revert behave safely
        assert client.get(
            f"/api/sessions/{sid}/files", headers=AUTH_HEADERS
        ).json() == {
            "files": [],
            "truncated": False,
        }
        diff_data = client.get(f"/api/sessions/{sid}/diff", headers=AUTH_HEADERS).json()
        assert diff_data["is_git_repo"] is False
        assert diff_data["files"] == []
        ws_ctx = client.get(
            f"/api/workspace?session_id={sid}", headers=AUTH_HEADERS
        ).json()
        assert ws_ctx["has_workspace"] is False
        assert ws_ctx["workspace"] == ""
        assert (
            client.get(
                f"/api/sessions/{sid}/git/status", headers=AUTH_HEADERS
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/revert/0", headers=AUTH_HEADERS
            ).status_code
            == 400
        )

        # Turn 1 (folderless)
        with client.stream(
            "POST",
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Remember BANANA_99"},
            headers=AUTH_HEADERS,
        ) as resp:
            assert resp.status_code == 200
            evs1 = _iter_sse(resp)
        assert any(e.get("event_type") == "AssistantReply" for e in evs1)
        assert not (seen_tools_per_turn[0] & FORBIDDEN_FOLDERLESS_TOOLS)
        assert "web_fetch" in seen_tools_per_turn[0]

        # /verify in folderless chat returns clear message without running anything
        with client.stream(
            "POST",
            f"/api/sessions/{sid}/turns",
            json={"prompt": "/verify now"},
            headers=AUTH_HEADERS,
        ) as resp:
            assert resp.status_code == 200
            evs_v = _iter_sse(resp)
        assert any(
            e.get("event_type") == "AssistantReply"
            and "No project folder" in str(e.get("text", ""))
            for e in evs_v
        )

        # Turn 2 in plan mode: still zero file/command/code/project tools
        r_plan = client.patch(
            f"/api/sessions/{sid}",
            json={"plan_mode": True},
            headers=AUTH_HEADERS,
        )
        assert r_plan.status_code == 200
        with client.stream(
            "POST",
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Draft a plan"},
            headers=AUTH_HEADERS,
        ) as resp:
            assert resp.status_code == 200
            _iter_sse(resp)
        assert not (seen_tools_per_turn[1] & FORBIDDEN_FOLDERLESS_TOOLS)

        # Exit plan mode before editing
        client.patch(
            f"/api/sessions/{sid}",
            json={"plan_mode": False},
            headers=AUTH_HEADERS,
        )

        # Reject invalid folders (/, home, file)
        for bad_path in ("/", str(Path.home()), str(project_dir / "hello.txt")):
            bad_r = client.post(
                f"/api/sessions/{sid}/workspace",
                json={"workspace_root": bad_path},
                headers=AUTH_HEADERS,
            )
            assert bad_r.status_code == 400, f"Expected 400 for {bad_path}"

        # Attach project_dir
        attach_r = client.post(
            f"/api/sessions/{sid}/workspace",
            json={"workspace_root": str(project_dir)},
            headers=AUTH_HEADERS,
        )
        assert attach_r.status_code == 200, attach_r.text
        attached = attach_r.json()
        assert attached["has_workspace"] is True
        assert Path(attached["workspace_root"]).resolve() == project_dir.resolve()
        assert attached["verify_enabled"] is True
        # Choosing a folder grants NO permission by itself: project MCP still awaits approval
        assert attached["project_mcp_approval"] is not None

        # Second folder attachment is refused
        second_r = client.post(
            f"/api/sessions/{sid}/workspace",
            json={"workspace_root": str(server_ws)},
            headers=AUTH_HEADERS,
        )
        assert second_r.status_code == 409

        # WorkspaceAttached event was recorded in chat
        events_after_attach = client.get(
            f"/api/sessions/{sid}/events", headers=AUTH_HEADERS
        ).json()
        assert any(
            e.get("event_type") == "WorkspaceAttached"
            and "undo points start from here" in str(e.get("note", "")).lower()
            for e in events_after_attach
        )

        # Next turn: sees conversation history (BANANA_99), project tools & instructions,
        # and edit_file STILL asks for approval (supervised mode)!
        approval_seen: list[str] = []

        def _approve_when_asked() -> None:
            for _ in range(80):
                evs = client.get(
                    f"/api/sessions/{sid}/events", headers=AUTH_HEADERS
                ).json()
                req_ev = next(
                    (
                        e
                        for e in evs
                        if e.get("event_type") == "ApprovalRequired"
                        and e.get("tool_name") == "edit_file"
                    ),
                    None,
                )
                if req_ev is not None:
                    cid = str(req_ev["call_id"])
                    approval_seen.append(cid)
                    client.post(
                        f"/api/sessions/{sid}/approvals/{cid}",
                        json={"decision": "allow"},
                        headers=AUTH_HEADERS,
                    )
                    return
                time.sleep(0.05)

        t = threading.Thread(target=_approve_when_asked, daemon=True)
        t.start()
        with client.stream(
            "POST",
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Now edit hello.txt"},
            headers=AUTH_HEADERS,
        ) as resp:
            assert resp.status_code == 200
            _iter_sse(resp)
        t.join(timeout=5)

        assert approval_seen, (
            "edit_file must still ask for approval after attaching folder"
        )
        assert "edit_file" in seen_tools_per_turn[2]
        assert "run_bash" in seen_tools_per_turn[2]
        assert "BANANA_99" in seen_history_texts[2], (
            "Conversation history must survive attach"
        )
        assert "hello mel" in (project_dir / "hello.txt").read_text(encoding="utf-8")


def test_folderless_attach_refused_while_running_and_supports_worktree_and_restarts(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Attach refused while busy; own-copy worktree works; survives restart before and after attach."""
    server_ws = tmp_path / "server_ws"
    server_ws.mkdir()
    git_dir = tmp_path / "git_proj"
    _init_git_repo(git_dir)
    non_git_dir = tmp_path / "plain_dir"
    non_git_dir.mkdir()
    db_path = tmp_path / "sessions.db"

    turn_started = threading.Event()
    release_turn = threading.Event()

    def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        last_txt = " ".join(
            str(getattr(p, "content", "")) for p in getattr(messages[-1], "parts", [])
        )
        if "HOLD_TURN" in last_txt:
            turn_started.set()
            release_turn.wait(timeout=5)
        return ModelResponse(parts=[TextPart(content="ok")])

    import maverick_harness.agent.loop as loop_mod

    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda spec, **kw: FunctionModel(_model_fn),
    )

    # First server instance: create folderless chat, test busy-refusal, restart BEFORE attach
    store1 = SessionStore(db_path)
    app1 = create_app(
        default_model="openai:gpt-4o",
        api_token="test-tok",
        default_workspace_root=server_ws,
        session_store=store1,
        traces_dir=tmp_path / "traces",
        trace_sessions=False,
        mcp_enabled=False,
    )
    with TestClient(app1, base_url="http://127.0.0.1:8000") as c1:
        sid = c1.post(
            "/api/sessions", json={"no_workspace": True}, headers=AUTH_HEADERS
        ).json()["session_id"]

        # Switching agent while folderless stays folderless
        sw = c1.patch(
            f"/api/sessions/{sid}",
            json={"agent_name": "explore"},
            headers=AUTH_HEADERS,
        )
        assert sw.status_code == 200
        assert sw.json()["has_workspace"] is False
        c1.patch(
            f"/api/sessions/{sid}",
            json={"agent_name": "build"},
            headers=AUTH_HEADERS,
        )

        # Start slow turn and attempt attach while busy -> 409
        def _run_slow() -> None:
            with c1.stream(
                "POST",
                f"/api/sessions/{sid}/turns",
                json={"prompt": "HOLD_TURN"},
                headers=AUTH_HEADERS,
            ) as resp:
                _iter_sse(resp)

        t = threading.Thread(target=_run_slow, daemon=True)
        t.start()
        assert turn_started.wait(timeout=5)
        busy_r = c1.post(
            f"/api/sessions/{sid}/workspace",
            json={"workspace_root": str(git_dir)},
            headers=AUTH_HEADERS,
        )
        assert busy_r.status_code == 409
        release_turn.set()
        t.join(timeout=5)
    store1.close()

    # Second server instance (restart BEFORE attach): still folderless and works
    store2 = SessionStore(db_path)
    app2 = create_app(
        default_model="openai:gpt-4o",
        api_token="test-tok",
        default_workspace_root=server_ws,
        session_store=store2,
        traces_dir=tmp_path / "traces",
        trace_sessions=False,
        mcp_enabled=False,
    )
    with TestClient(app2, base_url="http://127.0.0.1:8000") as c2:
        listed = c2.get("/api/sessions", headers=AUTH_HEADERS).json()
        row = next(s for s in listed if s["session_id"] == sid)
        assert row["has_workspace"] is False
        assert row["workspace_missing"] is False

        # Own copy on non-Git folder is refused
        bad_wt = c2.post(
            f"/api/sessions/{sid}/workspace",
            json={"workspace_root": str(non_git_dir), "use_worktree": True},
            headers=AUTH_HEADERS,
        )
        assert bad_wt.status_code == 400

        # Own copy on Git folder works
        ok_wt = c2.post(
            f"/api/sessions/{sid}/workspace",
            json={"workspace_root": str(git_dir), "use_worktree": True},
            headers=AUTH_HEADERS,
        )
        assert ok_wt.status_code == 200, ok_wt.text
        wt_info = ok_wt.json()
        assert wt_info["has_workspace"] is True
        assert wt_info["use_worktree"] is True
        assert wt_info["worktree_branch"].startswith("mel/")
        assert Path(wt_info["project_root"]).resolve() == git_dir.resolve()
        wt_path = Path(wt_info["workspace_root"])
        assert wt_path.is_dir()
        assert wt_path.resolve() != git_dir.resolve()

        # Also create a second folderless chat, attach a disposable folder, then delete it
        disposable = tmp_path / "disposable_dir"
        disposable.mkdir()
        sid2 = c2.post(
            "/api/sessions", json={"no_workspace": True}, headers=AUTH_HEADERS
        ).json()["session_id"]
        assert (
            c2.post(
                f"/api/sessions/{sid2}/workspace",
                json={"workspace_root": str(disposable)},
                headers=AUTH_HEADERS,
            ).status_code
            == 200
        )
    store2.close()
    disposable.rmdir()

    # Third server instance (restart AFTER attach): keeps attached worktree; deleted folder reports missing
    store3 = SessionStore(db_path)
    app3 = create_app(
        default_model="openai:gpt-4o",
        api_token="test-tok",
        default_workspace_root=server_ws,
        session_store=store3,
        traces_dir=tmp_path / "traces",
        trace_sessions=False,
        mcp_enabled=False,
    )
    with TestClient(app3, base_url="http://127.0.0.1:8000") as c3:
        got = c3.get(f"/api/sessions/{sid}", headers=AUTH_HEADERS).json()
        assert got["has_workspace"] is True
        assert got["use_worktree"] is True
        assert Path(got["workspace_root"]).resolve() == wt_path.resolve()

        listed3 = c3.get("/api/sessions", headers=AUTH_HEADERS).json()
        row2 = next(s for s in listed3 if s["session_id"] == sid2)
        assert row2["has_workspace"] is True
        assert row2["workspace_missing"] is True
        turn_missing = c3.post(
            f"/api/sessions/{sid2}/turns",
            json={"prompt": "hi"},
            headers=AUTH_HEADERS,
        )
        assert turn_missing.status_code == 400

        # Clean up worktree via session delete
        del_r = c3.delete(f"/api/sessions/{sid}", headers=AUTH_HEADERS)
        assert del_r.status_code == 200
    store3.close()


def test_schema_v8_migrates_to_v9_and_older_mel_refuses_v10(tmp_path: Path) -> None:
    """Existing v8 sessions migrate with has_workspace=1; newer schema triggers F145."""
    db_path = tmp_path / "migrate.db"
    # Build a real v9 store, then downgrade schema_version to 8 and drop has_workspace
    store0 = SessionStore(db_path)
    assert store0.schema_version() == SCHEMA_VERSION == 9
    store0.close()

    # Create a fresh v8-shaped DB
    v8_db = tmp_path / "v8.db"
    conn = sqlite3.connect(str(v8_db))
    conn.executescript(
        """
        CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_version VALUES
            (1,'2026-01-01'),(2,'2026-01-01'),(3,'2026-01-01'),(4,'2026-01-01'),
            (5,'2026-01-01'),(6,'2026-01-01'),(7,'2026-01-01'),(8,'2026-01-01');
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            title_user_set INTEGER NOT NULL DEFAULT 0,
            agent_name TEXT NOT NULL,
            model_spec TEXT NOT NULL,
            sandbox_type TEXT NOT NULL DEFAULT 'local',
            workspace_root TEXT NOT NULL,
            worktree_path TEXT NOT NULL DEFAULT '',
            worktree_repo_root TEXT NOT NULL DEFAULT '',
            worktree_branch TEXT NOT NULL DEFAULT '',
            permission_mode TEXT NOT NULL DEFAULT 'supervised',
            auto_approve INTEGER NOT NULL DEFAULT 0,
            plan_mode INTEGER NOT NULL DEFAULT 0,
            pre_plan_mode TEXT NOT NULL DEFAULT '',
            approved_plan TEXT NOT NULL DEFAULT '',
            max_steps INTEGER,
            context_window INTEGER,
            max_context_tokens INTEGER,
            compaction_target_tokens INTEGER,
            trace_summaries INTEGER NOT NULL DEFAULT 0,
            trace_path TEXT NOT NULL DEFAULT '',
            system_prompt TEXT NOT NULL DEFAULT '',
            cache_ttl TEXT NOT NULL DEFAULT '',
            last_request_at TEXT NOT NULL DEFAULT '',
            turns INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            context_tokens INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'idle',
            conversation_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO sessions (
            session_id, title, agent_name, model_spec, workspace_root, created_at, updated_at
        ) VALUES ('old-v8', 'Old chat', 'build', 'openai:gpt-4o', '/tmp', '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    store_migrated = SessionStore(v8_db)
    try:
        assert store_migrated.schema_version() == 9
        old = store_migrated.get_session("old-v8")
        assert old is not None
        assert old.has_workspace is True
    finally:
        store_migrated.close()

    # Future schema version triggers NewerSchemaError (F145)
    conn = sqlite3.connect(str(v8_db))
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (99, '2027-01-01')"
    )
    conn.commit()
    conn.close()
    try:
        SessionStore(v8_db)
        raise AssertionError("Expected NewerSchemaError for schema 99")
    except NewerSchemaError as exc:
        assert "Update Mel" in str(exc)


def test_attach_workspace_locks_session_during_slow_mcp_connect(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Check 2: locking during attach_session_workspace rejects concurrent attach, turns, verify, and settings edits with 409."""
    import asyncio
    import concurrent.futures

    import maverick_harness.agent.loop as loop_mod
    from maverick_harness.mcp.session import McpSession

    server_ws = tmp_path / "server_ws"
    server_ws.mkdir()
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda spec, **kw: FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    connect_entered = threading.Event()
    orig_connect = McpSession.connect

    async def _slow_connect(self: Any) -> None:
        connect_entered.set()
        await asyncio.sleep(2.0)
        await orig_connect(self)

    monkeypatch.setattr(McpSession, "connect", _slow_connect)

    app = create_app(
        default_model="openai:gpt-4o",
        api_token="test-tok",
        default_workspace_root=server_ws,
        sessions_db_path=tmp_path / "sessions.db",
        traces_dir=tmp_path / "traces",
        trace_sessions=False,
        mcp_enabled=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        sid = client.post(
            "/api/sessions",
            json={"no_workspace": True},
            headers=AUTH_HEADERS,
        ).json()["session_id"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            first_fut = ex.submit(
                client.post,
                f"/api/sessions/{sid}/workspace",
                json={"workspace_root": str(proj_a)},
                headers=AUTH_HEADERS,
            )
            assert connect_entered.wait(timeout=5), "Expected slow MCP connect to start"

            # Concurrent second folder choice -> 409
            r_second = client.post(
                f"/api/sessions/{sid}/workspace",
                json={"workspace_root": str(proj_b)},
                headers=AUTH_HEADERS,
            )
            assert r_second.status_code == 409

            # Message, verify, and agent/model/permission edits during attach -> 409
            r_turn = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "hi during attach"},
                headers=AUTH_HEADERS,
            )
            assert r_turn.status_code == 409

            r_verify = client.post(
                f"/api/sessions/{sid}/verify",
                headers=AUTH_HEADERS,
            )
            assert r_verify.status_code == 409

            for patch_body in (
                {"agent_name": "explore"},
                {"model_spec": "openai:gpt-4o"},
                {"permission_mode": "auto_edits"},
            ):
                r_patch = client.patch(
                    f"/api/sessions/{sid}",
                    json=patch_body,
                    headers=AUTH_HEADERS,
                )
                assert r_patch.status_code == 409, f"Expected 409 for {patch_body}"

            first_resp = first_fut.result(timeout=10)
            assert first_resp.status_code == 200, first_resp.text
            assert (
                Path(first_resp.json()["workspace_root"]).resolve() == proj_a.resolve()
            )


def test_create_session_plan_mode_atomic_and_f264_f265(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Check 2: plan_mode set atomically on create; F264 workspace inspect; F265 folderless prompt."""
    import maverick_harness.agent.loop as loop_mod
    from maverick_harness.agent.prompts import build_system_prompt

    server_ws = tmp_path / "server_ws"
    server_ws.mkdir()
    git_dir = tmp_path / "git_proj"
    _init_git_repo(git_dir)
    plain_dir = tmp_path / "plain_dir"
    plain_dir.mkdir()

    monkeypatch.setattr(
        loop_mod,
        "create_model",
        lambda spec, **kw: FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    app = create_app(
        default_model="openai:gpt-4o",
        api_token="test-tok",
        default_workspace_root=server_ws,
        sessions_db_path=tmp_path / "sessions.db",
        traces_dir=tmp_path / "traces",
        trace_sessions=False,
        mcp_enabled=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Plan mode fails on read-only agent -> creates NO chat
        bad_plan = client.post(
            "/api/sessions",
            json={"agent_name": "explore", "plan_mode": True, "no_workspace": True},
            headers=AUTH_HEADERS,
        )
        assert bad_plan.status_code == 400
        assert client.get("/api/sessions", headers=AUTH_HEADERS).json() == []

        # Plan mode succeeds atomically on build agent
        ok_plan = client.post(
            "/api/sessions",
            json={"agent_name": "build", "plan_mode": True, "no_workspace": True},
            headers=AUTH_HEADERS,
        )
        assert ok_plan.status_code == 200
        assert ok_plan.json()["plan_mode"] is True

        # F264: inspect workspace reports is_git_repo accurately and refuses invalid paths
        r_git = client.post(
            "/api/workspaces/inspect",
            json={"path": str(git_dir)},
            headers=AUTH_HEADERS,
        )
        assert r_git.status_code == 200
        assert r_git.json()["workspace"]["is_git_repo"] is True

        r_plain = client.post(
            "/api/workspaces/inspect",
            json={"path": str(plain_dir)},
            headers=AUTH_HEADERS,
        )
        assert r_plain.status_code == 200
        assert r_plain.json()["workspace"]["is_git_repo"] is False

        r_root = client.post(
            "/api/workspaces/inspect",
            json={"path": "/"},
            headers=AUTH_HEADERS,
        )
        assert r_root.status_code == 400

    # F265: folderless prompt instructs answering general questions first AND points to "Choose folder"
    prompt = build_system_prompt(workspace=None, no_workspace=True)
    assert "answer general questions" in prompt.lower()
    assert "choose folder" in prompt.lower()
