"""Tests for M39 PR 2 Step 3 — Server interaction API, plan mode toggle, and restart expiry."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore, StoredSession


def _make_server(
    tmp_path: Path,
    model_fn: Any,
    *,
    db_path: Path | None = None,
    allow_api_auto_approve: bool = True,
) -> Any:
    def builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            return CodingAgent(
                model_spec="anthropic:claude-sonnet-5-5",
                policy=kwargs["policy"],
                approver=kwargs.get("approver"),
                sandbox=kwargs["sandbox"],
                workspace_root=kwargs["workspace_root"],
                agent_name=agent_name,
            )

    return create_app(
        sessions_db_path=db_path or (tmp_path / "sessions.db"),
        default_workspace_root=tmp_path,
        agent_builder=builder,
        api_token="secret-tok",
        allow_api_auto_approve=allow_api_auto_approve,
        trace_sessions=False,
        mcp_enabled=False,
    )


def _iter_sse_events(resp: Any) -> Any:
    for line in resp.iter_lines():
        if line.startswith("data: "):
            yield json.loads(line[len("data: ") :])


def test_server_health_exposes_interaction_capabilities(tmp_path: Path) -> None:
    app = _make_server(
        tmp_path,
        lambda m, i: ModelResponse(parts=[TextPart(content="ok")]),
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r = client.get("/api/health", headers={"Authorization": "Bearer secret-tok"})
        assert r.status_code == 200
        data = r.json()
        assert data["api_version"] == 1
        assert data["capabilities"] == {
            "interaction": True,
            "plan_mode": True,
            "sleep": True,
            "steer": True,
            "interrupt": True,
            "lsp_approval": True,
            "workspaces": True,
            "workspace_picker": sys.platform == "darwin",
            "detached_turns": True,
            "queue_edit": True,
            "pending_model": True,
            "file_mentions": True,
            "no_workspace": True,
            "settings": True,
        }


def test_server_question_answer_refuses_second_answer_and_wrong_token(
    tmp_path: Path,
) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={
                            "question": "Which runtime?",
                            "options": ["Python 3.12", "Python 3.13"],
                        },
                        tool_call_id="q1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Using your runtime choice.")])

    app = _make_server(tmp_path, fn)
    headers = {"Authorization": "Bearer secret-tok"}
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        sid = client.post(
            "/api/sessions",
            json={"agent_name": "build", "permission_mode": "supervised"},
            headers=headers,
        ).json()["session_id"]

        seen_events: list[dict[str, Any]] = []
        request_id_box: list[str] = []
        question_ready = threading.Event()

        def stream_worker() -> None:
            with client.stream(
                "POST",
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Configure runtime"},
                headers=headers,
            ) as resp:
                assert resp.status_code == 200
                for ev in _iter_sse_events(resp):
                    seen_events.append(ev)
                    if ev.get("event_type") == "QuestionAsked":
                        request_id_box.append(ev["request_id"])
                        question_ready.set()

        t = threading.Thread(target=stream_worker, daemon=True)
        t.start()
        assert question_ready.wait(timeout=5.0)
        rid = request_id_box[0]

        # Wrong token is refused (401)
        r_bad_tok = client.post(
            f"/api/sessions/{sid}/input/{rid}",
            json={"answer": "Python 3.12"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert r_bad_tok.status_code == 401

        # Status reflects waiting for input
        s_info = client.get(f"/api/sessions/{sid}", headers=headers).json()
        assert s_info["status"] == "awaiting_input"

        # First answer succeeds
        r_ok = client.post(
            f"/api/sessions/{sid}/input/{rid}",
            json={"answer": "Python 3.12", "selected_option": "Python 3.12"},
            headers=headers,
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "answered"

        t.join(timeout=5.0)
        assert not t.is_alive()

        # Second answer to the same request_id is refused (409)
        r_dup = client.post(
            f"/api/sessions/{sid}/input/{rid}",
            json={"answer": "Python 3.13"},
            headers=headers,
        )
        assert r_dup.status_code == 409

        event_types = [e.get("event_type") for e in seen_events]
        assert "QuestionAsked" in event_types
        assert "QuestionAnswered" in event_types
        assert "AssistantReply" in event_types


def test_server_plan_mode_toggle_and_approval_flow(tmp_path: Path) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="exit_plan_mode",
                        args={
                            "summary": "Add endpoint",
                            "plan": "1. Add route\n2. Add test",
                        },
                        tool_call_id="xp1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Plan executed")])

    app = _make_server(tmp_path, fn)
    headers = {"Authorization": "Bearer secret-tok"}
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        sid = client.post(
            "/api/sessions",
            json={"agent_name": "build", "permission_mode": "supervised"},
            headers=headers,
        ).json()["session_id"]

        # Toggle plan mode ON between turns via PATCH
        r_on = client.patch(
            f"/api/sessions/{sid}", json={"plan_mode": True}, headers=headers
        )
        assert r_on.status_code == 200
        assert r_on.json()["plan_mode"] is True

        req_box: list[str] = []
        ready = threading.Event()
        events_out: list[dict[str, Any]] = []

        def run_turn() -> None:
            with client.stream(
                "POST",
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Propose plan"},
                headers=headers,
            ) as resp:
                for ev in _iter_sse_events(resp):
                    events_out.append(ev)
                    if ev.get("event_type") == "QuestionAsked":
                        req_box.append(ev["request_id"])
                        ready.set()

        t = threading.Thread(target=run_turn, daemon=True)
        t.start()
        assert ready.wait(timeout=5.0)
        rid = req_box[0]

        # Toggling plan mode while a turn is running is refused (409)
        r_busy = client.patch(
            f"/api/sessions/{sid}", json={"plan_mode": False}, headers=headers
        )
        assert r_busy.status_code == 409

        # Approve with auto-edits
        r_app = client.post(
            f"/api/sessions/{sid}/input/{rid}",
            json={"plan_decision": "approve_auto_edits"},
            headers=headers,
        )
        assert r_app.status_code == 200
        t.join(timeout=5.0)

        after = client.get(f"/api/sessions/{sid}", headers=headers).json()
        assert after["plan_mode"] is False
        assert after["permission_mode"] == "auto_edits"
        assert "1. Add route" in after["approved_plan"]


def test_server_restart_expires_open_question_and_session_stays_usable(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sessions.db"
    store = SessionStore(db_path)
    store.save_session(
        StoredSession(
            session_id="sess-restart-q",
            title="Interrupted question",
            agent_name="build",
            model_spec="anthropic:claude-sonnet-5-5",
            sandbox_type="local",
            workspace_root=str(tmp_path),
            permission_mode="supervised",
            status="awaiting_input",
        )
    )
    store.append_event(
        "sess-restart-q",
        {
            "seq": 1,
            "ts": "2026-12-23T00:00:00Z",
            "event_type": "QuestionAsked",
            "request_id": "req-old-123",
            "kind": "question",
            "question": "Old unanswered question?",
            "options": ["A", "B"],
        },
    )
    store.close()

    app = _make_server(
        tmp_path,
        lambda m, i: ModelResponse(parts=[TextPart(content="Fresh turn works!")]),
        db_path=db_path,
    )
    headers = {"Authorization": "Bearer secret-tok"}
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        info = client.get("/api/sessions/sess-restart-q", headers=headers).json()
        assert info["status"] == "idle"

        evs = client.get("/api/sessions/sess-restart-q/events", headers=headers).json()
        expired = [e for e in evs if e.get("event_type") == "QuestionExpired"]
        assert len(expired) == 1
        assert expired[0]["request_id"] == "req-old-123"

        # Answering the expired question is refused with 409
        r_exp = client.post(
            "/api/sessions/sess-restart-q/input/req-old-123",
            json={"answer": "A"},
            headers=headers,
        )
        assert r_exp.status_code == 409

        # Session is still usable for a brand-new turn
        with client.stream(
            "POST",
            "/api/sessions/sess-restart-q/turns",
            json={"prompt": "Continue"},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            turn_evs = list(_iter_sse_events(resp))
        assert any(
            e.get("event_type") == "AssistantReply"
            and "Fresh turn works!" in e.get("text", "")
            for e in turn_evs
        )


def test_server_stop_while_waiting_for_question_leaves_session_usable(
    tmp_path: Path,
) -> None:
    calls = 0

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="ask_user",
                        args={"question": "Wait until cancelled?"},
                        tool_call_id="q-stop",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Turn 2 ok")])

    app = _make_server(tmp_path, fn)
    headers = {"Authorization": "Bearer secret-tok"}
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        sid = client.post(
            "/api/sessions",
            json={"agent_name": "build", "permission_mode": "supervised"},
            headers=headers,
        ).json()["session_id"]

        ready = threading.Event()

        def run_turn() -> None:
            with client.stream(
                "POST",
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Ask me"},
                headers=headers,
            ) as resp:
                for ev in _iter_sse_events(resp):
                    if ev.get("event_type") == "QuestionAsked":
                        ready.set()

        t = threading.Thread(target=run_turn, daemon=True)
        t.start()
        assert ready.wait(timeout=5.0)

        r_cancel = client.post(f"/api/sessions/{sid}/cancel", headers=headers)
        assert r_cancel.status_code == 200
        t.join(timeout=5.0)
        assert not t.is_alive()

        # Wait briefly for status cleanup, then run turn 2
        time.sleep(0.05)
        with client.stream(
            "POST",
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Next"},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            evs2 = list(_iter_sse_events(resp))
        assert any(
            e.get("event_type") == "AssistantReply" and "Turn 2 ok" in e.get("text", "")
            for e in evs2
        )
