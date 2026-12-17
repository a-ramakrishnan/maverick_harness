"""Tests for Track 2 Route B — B1: SQLite saved sessions (store/ & server/app.py)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store import (
    SCHEMA_VERSION,
    SessionStore,
    StoredSession,
    default_sessions_db_path,
)

AUTH_TOKEN = "test-b1-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


def _parse_sse(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


def test_session_store_permissions_schema_version_and_idempotency(
    tmp_path: Path,
) -> None:
    db_path = default_sessions_db_path()
    # conftest.py redirects Path.home() inside tmp_path so real ~/.maverick is never touched
    assert db_path.resolve().is_relative_to(tmp_path.resolve())

    store = SessionStore()
    assert store.db_path == db_path.resolve()
    assert store.schema_version() == SCHEMA_VERSION

    if os.name == "posix":
        dir_mode = stat.S_IMODE(db_path.parent.stat().st_mode)
        file_mode = stat.S_IMODE(db_path.stat().st_mode)
        assert dir_mode == 0o700
        assert file_mode == 0o600

    # Re-opening the same DB is idempotent and preserves schema_version
    store2 = SessionStore(db_path)
    assert store2.schema_version() == SCHEMA_VERSION
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT version FROM schema_version ORDER BY version ASC"
        ).fetchall()
    assert rows == [(v,) for v in range(1, SCHEMA_VERSION + 1)]


def test_session_store_event_cap_replace_and_cascade_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "maverick_dir" / "sessions.db"
    store = SessionStore(db_path)

    ws = tmp_path / "ws"
    ws.mkdir()
    store.save_session(
        StoredSession(
            session_id="sess-1",
            title="Test",
            agent_name="build",
            model_spec="openai:gpt-6.1-terra",
            sandbox_type="local",
            workspace_root=str(ws),
        )
    )
    for i in range(8):
        store.append_event("sess-1", {"event_type": "Tick", "n": i}, max_events=5)

    events = store.load_events("sess-1")
    assert [e["n"] for e in events] == [3, 4, 5, 6, 7]

    store.replace_events("sess-1", [{"event_type": "OnlyOne", "n": 99}])
    assert store.load_events("sess-1") == [{"event_type": "OnlyOne", "n": 99, "seq": 1}]

    assert store.delete_session("sess-1") is True
    assert store.delete_session("sess-1") is False
    assert store.get_session("sess-1") is None
    assert store.load_events("sess-1") == []

    # Verify cascade deleted all event rows directly in SQLite
    with sqlite3.connect(str(db_path)) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM session_events WHERE session_id = ?", ("sess-1",)
        ).fetchone()[0]
    assert cnt == 0


def test_server_persists_sessions_events_and_thinking_parts_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    db_path = tmp_path / ".maverick" / "sessions.db"

    seen_turn2_messages: list[ModelMessage] = []
    active_turn = {"mode": "turn1"}

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if active_turn["mode"] == "turn1":
            return ModelResponse(
                parts=[
                    ThinkingPart(
                        content="Remember token ORCHID-99 for turn 2",
                        signature="sig-anthropic-001",
                        provider_name="anthropic",
                    ),
                    TextPart(content="Turn 1 complete."),
                ]
            )
        seen_turn2_messages.extend(messages)
        return ModelResponse(parts=[TextPart(content="Turn 2 saw restored context.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model_fn),
    )

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs.get("model_spec", "anthropic:claude-opus-5-5"),
            agent_name=agent_name,
            policy=kwargs.get("policy") or PermissionPolicy(auto_approve=False),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    # 1. Start app #1, create session, run turn 1 (emitting ThinkingPart + TextPart)
    app1 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    client1 = TestClient(app1, base_url="http://127.0.0.1:8420")
    created = client1.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={
            "title": "Persistent thread",
            "agent_name": "build",
            "model_spec": "anthropic:claude-opus-5-5",
            "workspace_root": str(ws),
        },
    )
    assert created.status_code == 200
    sid = created.json()["session_id"]

    turn1 = client1.post(
        f"/api/sessions/{sid}/turns",
        headers=AUTH_HEADERS,
        json={"prompt": "First prompt with secret note"},
    )
    assert turn1.status_code == 200
    turn1_events = _parse_sse(turn1.text)
    assert any(
        e["event_type"] == "AssistantReply" and "Turn 1 complete." in e["text"]
        for e in turn1_events
    )

    if os.name == "posix":
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    # 2. Rebuild a brand-new FastAPI app against the exact same SQLite DB
    app1.state.session_store.close()
    active_turn["mode"] = "turn2"
    app2 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")

    listed = client2.get("/api/sessions", headers=AUTH_HEADERS)
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 1
    assert items[0]["session_id"] == sid
    assert items[0]["title"] == "Persistent thread"
    assert items[0]["model_spec"] == "anthropic:claude-opus-5-5"
    assert items[0]["workspace_root"] == str(ws.resolve())
    assert items[0]["turns"] == 1
    assert items[0]["status"] == "idle"
    assert items[0]["context_tokens"] > 0

    ev_resp = client2.get(f"/api/sessions/{sid}/events", headers=AUTH_HEADERS)
    assert ev_resp.status_code == 200
    restored_events = ev_resp.json()
    assert [e["event_type"] for e in restored_events] == [
        e["event_type"] for e in turn1_events
    ]

    # 3. Run turn 2 on app2 and verify exact restored conversation including ThinkingPart
    turn2 = client2.post(
        f"/api/sessions/{sid}/turns",
        headers=AUTH_HEADERS,
        json={"prompt": "Follow-up prompt"},
    )
    assert turn2.status_code == 200
    turn2_events = _parse_sse(turn2.text)
    assert any(
        e["event_type"] == "AssistantReply"
        and "Turn 2 saw restored context." in e["text"]
        for e in turn2_events
    )

    # Model on turn 2 must see turn 1's UserPromptPart, ThinkingPart (with signature), TextPart, and turn 2's UserPromptPart
    assert len(seen_turn2_messages) >= 3
    first_user_parts = [
        p for p in seen_turn2_messages[0].parts if isinstance(p, UserPromptPart)
    ]
    assert any(
        "First prompt with secret note" in str(p.content) for p in first_user_parts
    )
    thinking_parts = [
        p for p in seen_turn2_messages[1].parts if isinstance(p, ThinkingPart)
    ]
    assert len(thinking_parts) == 1
    assert thinking_parts[0].content == "Remember token ORCHID-99 for turn 2"
    assert thinking_parts[0].signature == "sig-anthropic-001"
    assert thinking_parts[0].provider_name == "anthropic"

    # Updated turn count persisted
    listed2 = client2.get("/api/sessions", headers=AUTH_HEADERS).json()
    assert listed2[0]["turns"] == 2

    # 4. Delete session on a third restarted app (before hydration) and verify DB rows are gone
    app2.state.session_store.close()
    app3 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    client3 = TestClient(app3, base_url="http://127.0.0.1:8420")
    del_resp = client3.delete(f"/api/sessions/{sid}", headers=AUTH_HEADERS)
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": sid}
    assert client3.get("/api/sessions", headers=AUTH_HEADERS).json() == []
    assert (
        client3.get(f"/api/sessions/{sid}/events", headers=AUTH_HEADERS).status_code
        == 404
    )

    with sqlite3.connect(str(db_path)) as conn:
        s_cnt = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        e_cnt = conn.execute("SELECT COUNT(*) FROM session_events").fetchone()[0]
    assert s_cnt == 0
    assert e_cnt == 0


def test_server_reset_patch_and_auto_approve_downgrade_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "proj2"
    ws.mkdir()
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
            policy=kwargs.get("policy") or PermissionPolicy(auto_approve=False),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    app1 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        allow_api_auto_approve=True,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    client1 = TestClient(app1, base_url="http://127.0.0.1:8420")
    sid = client1.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={"title": "Old title", "auto_approve": True, "workspace_root": str(ws)},
    ).json()["session_id"]

    # Patch title & run a turn
    patched = client1.patch(
        f"/api/sessions/{sid}",
        headers=AUTH_HEADERS,
        json={"title": "Renamed title"},
    )
    assert patched.status_code == 200
    assert (
        client1.post(
            f"/api/sessions/{sid}/turns",
            headers=AUTH_HEADERS,
            json={"prompt": "hi"},
        ).status_code
        == 200
    )

    # Simulate unclean crash leaving status='running' in SQLite
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE sessions SET status = 'running' WHERE session_id = ?", (sid,)
        )

    # Restart WITHOUT allow_api_auto_approve: auto_approve must downgrade to False, status -> idle
    app1.state.session_store.close()
    app2 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        allow_api_auto_approve=False,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    info = client2.get("/api/sessions", headers=AUTH_HEADERS).json()[0]
    assert info["title"] == "Renamed title"
    assert info["auto_approve"] is False
    assert info["status"] == "idle"
    assert info["turns"] == 1

    # Reset clears events, counters, and conversation across a third restart
    reset_resp = client2.post(f"/api/sessions/{sid}/reset", headers=AUTH_HEADERS)
    assert reset_resp.status_code == 200
    assert reset_resp.json()["turns"] == 0

    app2.state.session_store.close()
    app3 = create_app(
        api_token=AUTH_TOKEN,
        agent_builder=_builder,
        default_workspace_root=ws,
        sessions_db_path=db_path,
    )
    client3 = TestClient(app3, base_url="http://127.0.0.1:8420")
    info3 = client3.get("/api/sessions", headers=AUTH_HEADERS).json()[0]
    assert info3["turns"] == 0
    assert client3.get(f"/api/sessions/{sid}/events", headers=AUTH_HEADERS).json() == []
    assert app3.state.session_store.load_conversation(sid) == []
    monkeypatch.undo()
