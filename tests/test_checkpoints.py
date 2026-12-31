"""Tests for Track 2 Route B — B3: Hidden git checkpoints & safe rollback."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.context.compaction import is_date_note
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store import SCHEMA_VERSION, SessionStore
from maverick_harness.vcs import (
    CHECKPOINT_REF_PREFIX,
    OutsideChangesError,
    create_checkpoint,
    delete_session_checkpoints,
    list_checkpoints,
    revert_to_checkpoint,
)

AUTH_TOKEN = "test-b3-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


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


def _init_temp_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    (repo / ".gitignore").write_text(".env\nnode_modules/\n", encoding="utf-8")
    (repo / "app.txt").write_text("v0\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET_KEEP=1\n", encoding="utf-8")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "pkg.js").write_text(
        "module.exports = 1;\n", encoding="utf-8"
    )
    _git(repo, "add", ".gitignore", "app.txt")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _parse_sse(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data: ") :])
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def test_checkpoints_disabled_gracefully_outside_git_repo(tmp_path: Path) -> None:
    plain_dir = tmp_path / "not_a_repo"
    plain_dir.mkdir()
    assert create_checkpoint(plain_dir, "sess-plain", 0) is None
    assert list_checkpoints(plain_dir, "sess-plain") == []
    assert delete_session_checkpoints(plain_dir, "sess-plain") == 0


def test_vcs_checkpoint_edit_revert_preserves_branch_index_and_ignored_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    initial_head = _init_temp_repo(repo)

    # Also stage an unrelated file in the real .git/index to prove checkpoints never touch it
    (repo / "staged_by_user.txt").write_text("staged\n", encoding="utf-8")
    _git(repo, "add", "staged_by_user.txt")
    cached_before = _git(repo, "diff", "--cached", "--name-only")
    assert cached_before == "staged_by_user.txt"

    # Turn 0 baseline
    cp0 = create_checkpoint(repo, "sess-abc", 0)
    assert cp0 is not None and cp0.ref == f"{CHECKPOINT_REF_PREFIX}/sess-abc/0"

    # Turn 1 edits app.txt and creates t1.txt
    (repo / "app.txt").write_text("v1\n", encoding="utf-8")
    (repo / "t1.txt").write_text("created in turn 1\n", encoding="utf-8")
    cp1 = create_checkpoint(repo, "sess-abc", 1)
    assert cp1 is not None

    # Turn 2 edits app.txt again and creates nested/t2.txt
    (repo / "app.txt").write_text("v2\n", encoding="utf-8")
    (repo / "nested").mkdir()
    (repo / "nested" / "t2.txt").write_text("created in turn 2\n", encoding="utf-8")
    cp2 = create_checkpoint(repo, "sess-abc", 2)
    assert cp2 is not None

    # Revert to turn 1
    res1 = revert_to_checkpoint(repo, "sess-abc", 1)
    assert (repo / "app.txt").read_text(encoding="utf-8") == "v1\n"
    assert (repo / "t1.txt").read_text(encoding="utf-8") == "created in turn 1\n"
    assert not (repo / "nested" / "t2.txt").exists()
    assert not (repo / "nested").exists()
    assert "nested/t2.txt" in res1.deleted_files
    assert "app.txt" in res1.restored_files
    assert res1.removed_refs == 1

    # Ignored files (.env and node_modules) survived untouched
    assert (repo / ".env").read_text(encoding="utf-8") == "SECRET_KEEP=1\n"
    assert (repo / "node_modules" / "pkg.js").exists()

    # Branch HEAD, git log, and user's real .git/index are completely untouched
    assert _git(repo, "rev-parse", "HEAD") == initial_head
    assert len(_git(repo, "log", "--oneline").splitlines()) == 1
    assert _git(repo, "diff", "--cached", "--name-only") == cached_before

    # Outside edit after turn 1 must be refused unless force=True
    (repo / "app.txt").write_text("edited outside mel\n", encoding="utf-8")
    with pytest.raises(OutsideChangesError) as exc_info:
        revert_to_checkpoint(repo, "sess-abc", 0)
    assert "app.txt" in exc_info.value.changed_files
    assert (repo / "app.txt").read_text(encoding="utf-8") == "edited outside mel\n"

    # With force=True, revert to turn 0 undoes turn 1 cleanly
    res0 = revert_to_checkpoint(repo, "sess-abc", 0, force=True)
    assert (repo / "app.txt").read_text(encoding="utf-8") == "v0\n"
    assert not (repo / "t1.txt").exists()
    assert "t1.txt" in res0.deleted_files
    assert (repo / ".env").read_text(encoding="utf-8") == "SECRET_KEEP=1\n"
    assert _git(repo, "rev-parse", "HEAD") == initial_head

    # Ref cleanup removes all refs/mel/checkpoints/sess-abc/* and refs/mel/pre-revert/sess-abc/*
    assert delete_session_checkpoints(repo, "sess-abc") == 3
    assert list_checkpoints(repo, "sess-abc") == []
    assert _git(repo, "for-each-ref", f"{CHECKPOINT_REF_PREFIX}/sess-abc/") == ""


def test_server_end_to_end_checkpoints_revert_truncation_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "ws_repo"
    initial_head = _init_temp_repo(repo)
    db_path = tmp_path / ".maverick" / "sessions.db"

    turn3_seen_prompts: list[str] = []

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        # Collect user prompts seen so far
        user_texts = [
            str(p.content)
            for m in messages
            for p in m.parts
            if isinstance(p, UserPromptPart) and not is_date_note(str(p.content))
        ]
        latest_user = user_texts[-1] if user_texts else ""
        # Check if a tool return already happened for the latest user message
        last_msg = messages[-1]
        has_tool_return = any(
            getattr(p, "part_kind", "") == "tool-return" for p in last_msg.parts
        )

        if "TURN_ONE" in latest_user:
            if not has_tool_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "file_one.txt", "content": "one\n"},
                            tool_call_id="tc_t1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Created file_one.txt")])

        if "TURN_TWO" in latest_user:
            if not has_tool_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "file_two.txt", "content": "two\n"},
                            tool_call_id="tc_t2",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Created file_two.txt")])

        turn3_seen_prompts.extend(user_texts)
        return ModelResponse(parts=[TextPart(content="Turn 3 complete")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model_fn),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "openai:gpt-6.1-terra"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(mode="auto_edits"),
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
    client1 = TestClient(app1, base_url="http://127.0.0.1:8420")

    created = client1.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={"permission_mode": "auto_edits", "workspace_root": str(repo)},
    )
    assert created.status_code == 200
    sid = created.json()["session_id"]
    assert created.json()["checkpoints"] == [0]

    # Turn 1 creates file_one.txt
    r1 = client1.post(
        f"/api/sessions/{sid}/turns",
        headers=AUTH_HEADERS,
        json={"prompt": "TURN_ONE: create file_one.txt"},
    )
    assert r1.status_code == 200
    assert (repo / "file_one.txt").read_text(encoding="utf-8") == "one\n"

    # Turn 2 creates file_two.txt
    r2 = client1.post(
        f"/api/sessions/{sid}/turns",
        headers=AUTH_HEADERS,
        json={"prompt": "TURN_TWO: create file_two.txt"},
    )
    assert r2.status_code == 200
    assert (repo / "file_two.txt").read_text(encoding="utf-8") == "two\n"

    cps = client1.get(f"/api/sessions/{sid}/checkpoints", headers=AUTH_HEADERS)
    assert cps.status_code == 200
    assert [c["turn"] for c in cps.json()] == [0, 1, 2]

    # Outside edit causes 409 Conflict on revert without force
    (repo / "app.txt").write_text("manual edit\n", encoding="utf-8")
    conflict = client1.post(f"/api/sessions/{sid}/revert/1", headers=AUTH_HEADERS)
    assert conflict.status_code == 409
    assert "app.txt" in conflict.json()["detail"]

    # Revert with force=True restores turn 1 (deletes file_two.txt, restores app.txt, keeps file_one.txt & .env)
    reverted = client1.post(
        f"/api/sessions/{sid}/revert/1",
        headers=AUTH_HEADERS,
        json={"force": True},
    )
    assert reverted.status_code == 200
    body = reverted.json()
    assert body["reverted_to_turn"] == 1
    assert body["session"]["turns"] == 1
    assert body["session"]["checkpoints"] == [0, 1]
    assert not (repo / "file_two.txt").exists()
    assert (repo / "file_one.txt").read_text(encoding="utf-8") == "one\n"
    assert (repo / "app.txt").read_text(encoding="utf-8") == "v0\n"
    assert (repo / ".env").read_text(encoding="utf-8") == "SECRET_KEEP=1\n"
    assert _git(repo, "rev-parse", "HEAD") == initial_head

    # Events were truncated back to turn 1 (TURN_TWO is gone)
    ev_after = client1.get(f"/api/sessions/{sid}/events", headers=AUTH_HEADERS).json()
    assert all("TURN_TWO" not in json.dumps(e) for e in ev_after)
    assert any("TURN_ONE" in json.dumps(e) for e in ev_after)

    # Rebuild app (restart!) and send Turn 3: model must see TURN_ONE and TURN_THREE, NOT TURN_TWO
    app1.state.session_store.close()
    app2 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    r3 = client2.post(
        f"/api/sessions/{sid}/turns",
        headers=AUTH_HEADERS,
        json={"prompt": "TURN_THREE: check history"},
    )
    assert r3.status_code == 200
    assert any("TURN_ONE" in t for t in turn3_seen_prompts)
    assert any("TURN_THREE" in t for t in turn3_seen_prompts)
    assert not any("TURN_TWO" in t for t in turn3_seen_prompts)

    # Delete session on a third restarted app (unhydrated) -> git checkpoint refs are cleaned up!
    app2.state.session_store.close()
    app3 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=repo,
        sessions_db_path=db_path,
    )
    client3 = TestClient(app3, base_url="http://127.0.0.1:8420")
    assert (
        client3.delete(f"/api/sessions/{sid}", headers=AUTH_HEADERS).status_code == 200
    )
    assert _git(repo, "for-each-ref", f"{CHECKPOINT_REF_PREFIX}/{sid}/") == ""


def test_store_migrates_v1_database_to_v2_preserving_existing_sessions(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "upgrade.db"
    # Build a synthetic v1 database with one existing session row
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_version (version, applied_at) VALUES (1, '2026-12-12T00:00:00Z');
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                model_spec TEXT NOT NULL,
                sandbox_type TEXT NOT NULL DEFAULT 'local',
                workspace_root TEXT NOT NULL,
                permission_mode TEXT NOT NULL DEFAULT 'supervised',
                auto_approve INTEGER NOT NULL DEFAULT 0,
                max_steps INTEGER,
                context_window INTEGER,
                max_context_tokens INTEGER,
                compaction_target_tokens INTEGER,
                trace_summaries INTEGER NOT NULL DEFAULT 0,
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
            CREATE TABLE session_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                event_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO sessions (
                session_id, title, agent_name, model_spec, workspace_root, created_at, updated_at
            ) VALUES (
                'sess-v1', 'Legacy v1', 'build', 'openai:gpt-6.1-terra', '/tmp', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z'
            );
            """
        )

    store = SessionStore(db_path)
    assert store.schema_version() == SCHEMA_VERSION
    restored = store.get_session("sess-v1")
    assert restored is not None and restored.title == "Legacy v1"
    assert store.list_checkpoints("sess-v1") == []


def test_revert_unlinks_symlink_without_deleting_tracked_target(tmp_path: Path) -> None:
    repo = tmp_path / "repo_sym_tracked"
    _init_temp_repo(repo)
    readme = repo / "README.md"
    readme.write_text("important tracked readme\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "add readme")

    assert create_checkpoint(repo, "sess-sym1", 0) is not None

    # Turn 1 creates a symlink pointing to the tracked README.md
    link = repo / "link"
    link.symlink_to("README.md")
    assert create_checkpoint(repo, "sess-sym1", 1) is not None

    res = revert_to_checkpoint(repo, "sess-sym1", 0)
    assert res.deleted_files == ["link"]
    assert not link.is_symlink() and not link.exists()
    assert readme.exists()
    assert readme.read_text(encoding="utf-8") == "important tracked readme\n"


def test_revert_removes_external_symlink_and_new_file_atomically(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo_sym_ext"
    _init_temp_repo(repo)

    assert create_checkpoint(repo, "sess-sym2", 0) is not None

    # Turn 1 creates a normal file AND a symlink pointing outside the repo (/etc/hosts)
    new_file = repo / "a_new.txt"
    new_file.write_text("temp\n", encoding="utf-8")
    ext_link = repo / "hosts_link"
    ext_link.symlink_to("/etc/hosts")
    assert create_checkpoint(repo, "sess-sym2", 1) is not None

    res = revert_to_checkpoint(repo, "sess-sym2", 0)
    assert sorted(res.deleted_files) == ["a_new.txt", "hosts_link"]
    assert not new_file.exists()
    assert not ext_link.is_symlink() and not ext_link.exists()
    assert Path("/etc/hosts").exists()
    assert [c.turn for c in list_checkpoints(repo, "sess-sym2")] == [0]
