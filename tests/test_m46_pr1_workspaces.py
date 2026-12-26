"""M46 PR 1 tests: per-chat workspace folder picker, recent folders, isolation, and deleted folders."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.server.app import create_app

TOKEN = "m46-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "README.md").write_text("# test\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk in body.split("\n\n"):
        lines = [
            line[5:].strip() for line in chunk.splitlines() if line.startswith("data:")
        ]
        if lines:
            out.append(json.loads("\n".join(lines)))
    return out


def _make_writer_builder(file_name: str, content: str, *, delay_seconds: float = 0.0):
    """Build a CodingAgent whose FunctionModel writes ``file_name`` once per turn."""

    def builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        ws = kwargs["workspace_root"]
        called = {"n": 0}

        async def model_fn(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            called["n"] += 1
            if called["n"] % 2 == 1:
                if delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": file_name, "content": content},
                            tool_call_id=f"w-{ws.name}-{called['n']}",
                        )
                    ]
                )
            return ModelResponse(
                parts=[TextPart(content=f"wrote {file_name} in {ws.name}")]
            )

        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            return CodingAgent(
                model_spec="openai:gpt-6.1-terra",
                policy=kwargs["policy"],
                approver=kwargs["approver"],
                sandbox=kwargs["sandbox"],
                workspace_root=ws,
                cache_ttl=kwargs.get("cache_ttl", "1h"),
                agent_name=agent_name,
            )

    return builder


def test_m46_workspace_routes_require_bearer_token(tmp_path: Path) -> None:
    """Both /api/workspaces/recent and /api/workspaces/pick refuse missing or invalid tokens."""
    ws = tmp_path / "proj_auth"
    ws.mkdir()

    async def fake_picker(_initial: Path | None) -> str | None:
        return str(ws)

    app = create_app(
        api_token=TOKEN,
        default_workspace_root=ws,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        workspace_picker_fn=fake_picker,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    assert client.get("/api/workspaces/recent").status_code == 401
    assert (
        client.get(
            "/api/workspaces/recent", headers={"Authorization": "Bearer wrong"}
        ).status_code
        == 401
    )
    assert client.post("/api/workspaces/pick", json={}).status_code == 401
    assert (
        client.post(
            "/api/workspaces/pick",
            json={},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )

    assert client.get("/api/workspaces/recent", headers=HEADERS).status_code == 200
    assert (
        client.post("/api/workspaces/pick", json={}, headers=HEADERS).status_code == 200
    )


def test_m46_refuses_root_home_and_missing_and_cancel_changes_nothing(
    tmp_path: Path,
) -> None:
    """/, $HOME, and missing folders are refused; Cancel returns cancelled=true and creates nothing."""
    ws = tmp_path / "proj_valid"
    ws.mkdir()
    missing = tmp_path / "does_not_exist"

    pick_value: dict[str, str | None] = {"path": None}

    async def fake_picker(_initial: Path | None) -> str | None:
        return pick_value["path"]

    app = create_app(
        api_token=TOKEN,
        default_workspace_root=ws,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        workspace_picker_fn=fake_picker,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    # 1. Cancel changes nothing
    pick_value["path"] = None
    r_cancel = client.post("/api/workspaces/pick", json={}, headers=HEADERS)
    assert r_cancel.status_code == 200
    assert r_cancel.json() == {"cancelled": True, "path": None, "workspace": None}
    assert client.get("/api/sessions", headers=HEADERS).json() == []

    # 2. /, $HOME, and missing refused via BOTH /api/workspaces/pick and /api/sessions
    for bad_path in ["/", str(Path.home()), str(missing)]:
        pick_value["path"] = bad_path
        r_pick = client.post("/api/workspaces/pick", json={}, headers=HEADERS)
        assert r_pick.status_code == 400, (
            f"Expected 400 for pick({bad_path!r}), got {r_pick.text}"
        )

        r_sess = client.post(
            "/api/sessions",
            json={
                "agent_name": "build",
                "sandbox": "local",
                "workspace_root": bad_path,
                "auto_approve": False,
            },
            headers=HEADERS,
        )
        assert r_sess.status_code == 400, (
            f"Expected 400 for session({bad_path!r}), got {r_sess.text}"
        )

    assert client.get("/api/sessions", headers=HEADERS).json() == []


def test_m46_only_one_folder_picker_window_at_a_time(tmp_path: Path) -> None:
    """A second /api/workspaces/pick call while one is already open fails with 409."""
    ws = tmp_path / "proj_lock"
    ws.mkdir()

    async def _run() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        async def blocking_picker(_initial: Path | None) -> str | None:
            entered.set()
            await release.wait()
            return str(ws)

        app = create_app(
            api_token=TOKEN,
            default_workspace_root=ws,
            sessions_db_path=tmp_path / "sessions.db",
            provenance_db_path=tmp_path / "prov.db",
            trace_sessions=False,
            mcp_enabled=False,
            workspace_picker_fn=blocking_picker,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=HEADERS
        ) as ac:
            first_task = asyncio.create_task(ac.post("/api/workspaces/pick", json={}))
            await asyncio.wait_for(entered.wait(), timeout=5.0)
            second = await ac.post("/api/workspaces/pick", json={})
            assert second.status_code == 409
            assert "already open" in second.json()["detail"].lower()
            release.set()
            first = await first_task
            assert first.status_code == 200
            assert first.json()["path"] == str(ws.resolve())

    asyncio.run(_run())


def test_m46_concurrent_chats_in_a_and_b_write_only_to_their_own_folder(
    tmp_path: Path,
) -> None:
    """A chat in B writes only to B, even with chats in A and B running concurrently."""
    dir_a = (tmp_path / "proj_a").resolve()
    dir_b = (tmp_path / "proj_b").resolve()
    dir_a.mkdir()
    dir_b.mkdir()

    def per_ws_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        ws = kwargs["workspace_root"]
        if ws == dir_a:
            return _make_writer_builder("only_a.txt", "from-A\n", delay_seconds=0.05)(
                agent_name, **kwargs
            )
        return _make_writer_builder("only_b.txt", "from-B\n", delay_seconds=0.05)(
            agent_name, **kwargs
        )

    async def _run() -> None:
        app = create_app(
            api_token=TOKEN,
            allow_api_auto_approve=True,
            default_workspace_root=dir_a,
            sessions_db_path=tmp_path / "sessions.db",
            provenance_db_path=tmp_path / "prov.db",
            trace_sessions=False,
            mcp_enabled=False,
            agent_builder=per_ws_builder,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=HEADERS
        ) as ac:
            ra = await ac.post(
                "/api/sessions",
                json={
                    "agent_name": "build",
                    "sandbox": "local",
                    "workspace_root": str(dir_a),
                    "permission_mode": "full_access",
                    "auto_approve": True,
                },
            )
            rb = await ac.post(
                "/api/sessions",
                json={
                    "agent_name": "build",
                    "sandbox": "local",
                    "workspace_root": str(dir_b),
                    "permission_mode": "full_access",
                    "auto_approve": True,
                },
            )
            assert ra.status_code == 200 and rb.status_code == 200
            sid_a = ra.json()["session_id"]
            sid_b = rb.json()["session_id"]

            turn_a, turn_b = await asyncio.gather(
                ac.post(f"/api/sessions/{sid_a}/turns", json={"prompt": "write in A"}),
                ac.post(f"/api/sessions/{sid_b}/turns", json={"prompt": "write in B"}),
            )
            assert turn_a.status_code == 200
            assert turn_b.status_code == 200

    asyncio.run(_run())

    assert (dir_a / "only_a.txt").read_text(encoding="utf-8") == "from-A\n"
    assert not (dir_a / "only_b.txt").exists()
    assert (dir_b / "only_b.txt").read_text(encoding="utf-8") == "from-B\n"
    assert not (dir_b / "only_a.txt").exists()


def test_m46_chat_keeps_folder_after_restart(tmp_path: Path) -> None:
    """A chat created in folder B keeps folder B after a full server restart."""
    dir_a = (tmp_path / "proj_a").resolve()
    dir_b = (tmp_path / "proj_b").resolve()
    dir_a.mkdir()
    dir_b.mkdir()
    db_path = tmp_path / "sessions.db"
    prov_path = tmp_path / "prov.db"

    # Server instance #1 (started in dir_a, creates chat in dir_b)
    app1 = create_app(
        api_token=TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=dir_a,
        sessions_db_path=db_path,
        provenance_db_path=prov_path,
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_writer_builder("turn1.txt", "before-restart\n"),
    )
    c1 = TestClient(app1, base_url="http://127.0.0.1:8420")
    r_create = c1.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "sandbox": "local",
            "workspace_root": str(dir_b),
            "permission_mode": "full_access",
            "auto_approve": True,
        },
        headers=HEADERS,
    )
    assert r_create.status_code == 200
    sid_b = r_create.json()["session_id"]
    assert r_create.json()["workspace_root"] == str(dir_b)
    assert (
        c1.post(
            f"/api/sessions/{sid_b}/turns", json={"prompt": "first"}, headers=HEADERS
        ).status_code
        == 200
    )
    assert (dir_b / "turn1.txt").is_file()
    app1.state.session_store.close()

    # Server instance #2 (restarted in dir_a)
    app2 = create_app(
        api_token=TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=dir_a,
        sessions_db_path=db_path,
        provenance_db_path=prov_path,
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_writer_builder("turn2.txt", "after-restart\n"),
    )
    c2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    listed = c2.get("/api/sessions", headers=HEADERS).json()
    assert len(listed) == 1
    assert listed[0]["session_id"] == sid_b
    assert listed[0]["workspace_root"] == str(dir_b)
    assert listed[0]["project_root"] == str(dir_b)

    # Recent folders includes dir_b after restart
    recent = c2.get("/api/workspaces/recent", headers=HEADERS).json()
    assert recent["current"]["path"] == str(dir_a)
    assert [w["path"] for w in recent["recent"]] == [str(dir_b)]

    # Turn 2 after restart still writes ONLY to dir_b
    assert (
        c2.post(
            f"/api/sessions/{sid_b}/turns", json={"prompt": "second"}, headers=HEADERS
        ).status_code
        == 200
    )
    assert (dir_b / "turn2.txt").read_text(encoding="utf-8") == "after-restart\n"
    assert not (dir_a / "turn2.txt").exists()
    app2.state.session_store.close()


def test_m46_approvals_in_a_do_not_apply_in_b(tmp_path: Path) -> None:
    """Approving write_file for the session in chat A (folder A) does not auto-approve chat B (folder B)."""
    dir_a = (tmp_path / "proj_a").resolve()
    dir_b = (tmp_path / "proj_b").resolve()
    dir_a.mkdir()
    dir_b.mkdir()

    async def _run() -> None:
        app = create_app(
            api_token=TOKEN,
            allow_api_auto_approve=True,
            default_workspace_root=dir_a,
            sessions_db_path=tmp_path / "sessions.db",
            provenance_db_path=tmp_path / "prov.db",
            trace_sessions=False,
            mcp_enabled=False,
            agent_builder=_make_writer_builder("hello.txt", "hi\n"),
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=HEADERS
        ) as ac:
            sid_a = (
                await ac.post(
                    "/api/sessions",
                    json={
                        "agent_name": "build",
                        "sandbox": "local",
                        "workspace_root": str(dir_a),
                        "permission_mode": "supervised",
                        "auto_approve": False,
                    },
                )
            ).json()["session_id"]
            sid_b = (
                await ac.post(
                    "/api/sessions",
                    json={
                        "agent_name": "build",
                        "sandbox": "local",
                        "workspace_root": str(dir_b),
                        "permission_mode": "supervised",
                        "auto_approve": False,
                    },
                )
            ).json()["session_id"]

            # Run chat A -> wait for ApprovalRequired -> grant allow_session
            async def _approve_when_asked(sid: str, decision: str) -> str:
                deadline = asyncio.get_running_loop().time() + 5.0
                while asyncio.get_running_loop().time() < deadline:
                    evs = (await ac.get(f"/api/sessions/{sid}/events")).json()
                    for ev in reversed(evs):
                        if ev.get("event_type") == "ApprovalRequired":
                            cid = ev["call_id"]
                            r = await ac.post(
                                f"/api/sessions/{sid}/approvals/{cid}",
                                json={"decision": decision},
                            )
                            assert r.status_code == 200
                            return cid
                    await asyncio.sleep(0.03)
                raise AssertionError(f"No ApprovalRequired seen for {sid}")

            turn_a_task = asyncio.create_task(
                ac.post(f"/api/sessions/{sid_a}/turns", json={"prompt": "write in A"})
            )
            call_a = await _approve_when_asked(sid_a, "allow_session")
            res_a = await turn_a_task
            assert res_a.status_code == 200
            assert call_a
            assert (dir_a / "hello.txt").is_file()

            # Now run chat B: must STILL require approval (we deny it so file is not written)
            turn_b_task = asyncio.create_task(
                ac.post(f"/api/sessions/{sid_b}/turns", json={"prompt": "write in B"})
            )
            call_b = await _approve_when_asked(sid_b, "deny")
            res_b = await turn_b_task
            assert res_b.status_code == 200
            assert call_b != call_a
            assert not (dir_b / "hello.txt").exists()

    asyncio.run(_run())


def test_m46_worktree_chat_shows_original_project_in_recent_folders_and_rejects_non_git(
    tmp_path: Path,
) -> None:
    """Worktree chats report their original repo in recent folders; non-Git folders refuse Worktree clearly."""
    main_repo = (tmp_path / "main_repo").resolve()
    proj_repo = (tmp_path / "git_proj").resolve()
    non_git = (tmp_path / "plain_dir").resolve()
    _init_git_repo(main_repo)
    _init_git_repo(proj_repo)
    non_git.mkdir()

    app = create_app(
        api_token=TOKEN,
        default_workspace_root=main_repo,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_writer_builder("noop.txt", ""),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    # Non-Git folder with use_worktree=True gives a clear 400 explanation
    r_bad = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "sandbox": "local",
            "workspace_root": str(non_git),
            "use_worktree": True,
            "auto_approve": False,
        },
        headers=HEADERS,
    )
    assert r_bad.status_code == 400
    assert "git" in r_bad.json()["detail"].lower()

    # Worktree session in proj_repo records original proj_repo as project_root & recent folder
    r_wt = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "sandbox": "local",
            "workspace_root": str(proj_repo),
            "use_worktree": True,
            "auto_approve": False,
        },
        headers=HEADERS,
    )
    assert r_wt.status_code == 200, r_wt.text
    info = r_wt.json()
    assert info["use_worktree"] is True
    assert info["project_root"] == str(proj_repo)
    assert info["workspace_root"] != str(proj_repo)

    recent = client.get("/api/workspaces/recent", headers=HEADERS).json()
    recent_paths = [w["path"] for w in recent["recent"]]
    assert recent_paths == [str(proj_repo)]
    assert recent["recent"][0]["is_git_repo"] is True
    assert all("worktrees" not in p for p in recent_paths)

    # Clean up the created worktree cleanly via session delete
    client.delete(f"/api/sessions/{info['session_id']}", headers=HEADERS)


def test_m46_loaded_context_follows_open_chat_and_handles_deleted_folder(
    tmp_path: Path,
) -> None:
    """/api/workspace?session_id=... follows each chat's folder and reports deleted folders cleanly."""
    dir_a = (tmp_path / "ctx_a").resolve()
    dir_b = (tmp_path / "ctx_b").resolve()
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "CLAUDE.md").write_text("# A rules\n", encoding="utf-8")
    (dir_b / "AGENTS.md").write_text("# B rules\n", encoding="utf-8")
    skill_b = dir_b / ".maverick" / "skills" / "deploy-check"
    skill_b.mkdir(parents=True)
    (skill_b / "SKILL.md").write_text("# deploy-check\n", encoding="utf-8")

    db_path = tmp_path / "sessions.db"
    app = create_app(
        api_token=TOKEN,
        default_workspace_root=dir_a,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_writer_builder("noop.txt", ""),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    sid_a = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "sandbox": "local",
            "workspace_root": str(dir_a),
            "auto_approve": False,
        },
        headers=HEADERS,
    ).json()["session_id"]
    sid_b = client.post(
        "/api/sessions",
        json={
            "agent_name": "build",
            "sandbox": "local",
            "workspace_root": str(dir_b),
            "auto_approve": False,
        },
        headers=HEADERS,
    ).json()["session_id"]

    ctx_a = client.get(f"/api/workspace?session_id={sid_a}", headers=HEADERS).json()
    ctx_b = client.get(f"/api/workspace?session_id={sid_b}", headers=HEADERS).json()
    assert ctx_a["workspace"] == str(dir_a)
    assert ctx_a["exists"] is True
    assert any(
        f["name"] == "CLAUDE.md" and f["detected"] for f in ctx_a["instruction_files"]
    )
    assert ctx_a["skills"] == []

    assert ctx_b["workspace"] == str(dir_b)
    assert ctx_b["exists"] is True
    assert any(
        f["name"] == "AGENTS.md" and f["detected"] for f in ctx_b["instruction_files"]
    )
    assert "deploy-check" in ctx_b["skills"]

    # Delete folder B -> /api/sessions flags workspace_missing, /api/workspace explains it,
    # and /turns returns a clear 400.
    shutil.rmtree(dir_b)

    listed = {
        s["session_id"]: s for s in client.get("/api/sessions", headers=HEADERS).json()
    }
    assert listed[sid_b]["workspace_missing"] is True
    assert listed[sid_a]["workspace_missing"] is False

    ctx_b_dead = client.get(
        f"/api/workspace?session_id={sid_b}", headers=HEADERS
    ).json()
    assert ctx_b_dead["exists"] is False
    assert "no longer exists" in ctx_b_dead["missing_reason"].lower()

    r_turn = client.post(
        f"/api/sessions/{sid_b}/turns", json={"prompt": "hello"}, headers=HEADERS
    )
    assert r_turn.status_code == 400
    assert "no longer exists" in r_turn.json()["detail"].lower()
