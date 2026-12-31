"""Tests for F146 (server-owned detached turns, reconnect, multi-page SSE, Ctrl-C)
and F152 (plan-mode guidance + implicit plan approval when model ends with a plan).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.prompts import build_system_prompt
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.context.compaction import is_date_note
from maverick_harness.harness.events import (
    AssistantReply,
    PlanModeChanged,
    QuestionAnswered,
    QuestionAsked,
    ToolCallFinished,
)
from maverick_harness.harness.interaction import HumanInputRequest, HumanInputResponse
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore
from maverick_harness.tools.interaction import (
    is_question_only_reply,
    looks_like_written_plan,
    make_plan_mode_tools,
)

TEST_TOKEN = "tok-f146-f152"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


async def _stream_asgi(
    app: FastAPI,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    query_string: bytes = b"",
    token: str = TEST_TOKEN,
) -> AsyncIterator[dict[str, Any]]:
    """Invoke an ASGI SSE endpoint (POST or GET) chunk-by-chunk, supporting clean disconnect."""
    chunks: asyncio.Queue[str | None] = asyncio.Queue()
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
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

    headers = [
        (b"host", b"127.0.0.1:8420"),
        (b"authorization", f"Bearer {token}".encode()),
    ]
    if payload is not None:
        headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string,
        "headers": headers,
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
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


def _assert_no_missing_or_duplicate_seqs(events: list[dict[str, Any]]) -> None:
    seqs = [int(e["seq"]) for e in events if "seq" in e]
    assert seqs, "Expected non-empty event sequence"
    assert len(seqs) == len(set(seqs)), f"Duplicate seqs found: {seqs}"
    assert seqs == sorted(seqs), f"Out-of-order seqs: {seqs}"
    assert seqs == list(range(seqs[0], seqs[-1] + 1)), f"Missing seqs in {seqs}"


# ---------------------------------------------------------------------------
# F146: Server-owned turns, reconnect, multi-page SSE, queues, steer, Ctrl-C
# ---------------------------------------------------------------------------


def test_f146_reload_during_command_and_no_missing_or_repeated_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-cmd")
    gate_ev = asyncio.Event()
    tool_started = asyncio.Event()

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        async def slow_cmd() -> str:
            """Simulate a long-running command."""
            tool_started.set()
            await gate_ev.wait()
            return "command finished ok"

        agent = CodingAgent(
            model_spec=kwargs["model_spec"],
            tools=[slow_cmd],
            policy=PermissionPolicy(
                mode="full_access", workspace_root=kwargs.get("workspace_root")
            ),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
            include_lsp=False,
        )
        step = {"n": 0}

        def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(parts=[ToolCallPart("slow_cmd", {}, "tc_slow_1")])
            return ModelResponse(parts=[TextPart(content="Command done after reload.")])

        agent._agent.model = FunctionModel(_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            # Page 1 starts turn and disconnects as soon as ToolCallStarted arrives
            async for ev in _stream_asgi(
                app, "POST", f"/api/sessions/{sid}/turns", payload={"prompt": "Run cmd"}
            ):
                if ev["event_type"] == "ToolCallStarted":
                    break

            await asyncio.wait_for(tool_started.wait(), timeout=3.0)
            await asyncio.sleep(0.05)

            # Task is STILL running after page disconnect!
            sess_info = (await client.get(f"/api/sessions/{sid}")).json()
            assert sess_info["status"] == "running"

            # Reload: load saved events, then attach /stream?after_seq=last_seq
            loaded = (await client.get(f"/api/sessions/{sid}/events")).json()
            last_seq = max(int(e["seq"]) for e in loaded)
            assert not any(e["event_type"] == "TurnStopped" for e in loaded)

            reconnected: list[dict[str, Any]] = []

            async def _release_soon() -> None:
                await asyncio.sleep(0.05)
                gate_ev.set()

            rel_task = asyncio.create_task(_release_soon())
            async for ev in _stream_asgi(
                app,
                "GET",
                f"/api/sessions/{sid}/stream",
                query_string=f"after_seq={last_seq}".encode(),
            ):
                reconnected.append(ev)
            await rel_task

            combined = [*loaded, *reconnected]
            server_all = (await client.get(f"/api/sessions/{sid}/events")).json()
            return combined, server_all

    try:
        combined, server_all = asyncio.run(_run())
        _assert_no_missing_or_duplicate_seqs(combined)
        assert [e["seq"] for e in combined] == [e["seq"] for e in server_all]
        replies = [e for e in combined if e["event_type"] == "AssistantReply"]
        assert len(replies) == 1
        assert "Command done after reload." in replies[0]["text"]
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_reload_during_approval_stays_open_and_answerable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-appr")
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        step = {"n": 0}

        def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "edit_file",
                            {"path": "f.py", "old_text": "x = 1", "new_text": "x = 2"},
                            "e_appr",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Approved after reload.")])

        agent._agent.model = FunctionModel(_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token=TEST_TOKEN,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "supervised",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            call_id = ""
            async for ev in _stream_asgi(
                app,
                "POST",
                f"/api/sessions/{sid}/turns",
                payload={"prompt": "Edit f.py"},
            ):
                if ev["event_type"] == "ApprovalRequired":
                    call_id = ev["call_id"]
                    break  # Simulate page reload while approval is waiting

            # Approval remains waiting with no timeout
            await asyncio.sleep(0.08)
            info = (await client.get(f"/api/sessions/{sid}")).json()
            assert info["status"] == "awaiting_approval"

            loaded = (await client.get(f"/api/sessions/{sid}/events")).json()
            assert any(
                e["event_type"] == "ApprovalRequired" and e["call_id"] == call_id
                for e in loaded
            )
            assert not any(e["event_type"] == "ApprovalResolved" for e in loaded)
            last_seq = max(int(e["seq"]) for e in loaded)

            # Reconnect stream, then answer the open approval
            followed: list[dict[str, Any]] = []

            async def _approve_soon() -> None:
                await asyncio.sleep(0.04)
                r = await client.post(
                    f"/api/sessions/{sid}/approvals/{call_id}",
                    json={"decision": "allow"},
                )
                assert r.status_code == 200

            appr_task = asyncio.create_task(_approve_soon())
            async for ev in _stream_asgi(
                app,
                "GET",
                f"/api/sessions/{sid}/stream",
                query_string=f"after_seq={last_seq}".encode(),
            ):
                followed.append(ev)
            await appr_task
            return [*loaded, *followed]

    try:
        combined = asyncio.run(_run())
        _assert_no_missing_or_duplicate_seqs(combined)
        assert (tmp_path / "f.py").read_text(encoding="utf-8") == "x = 2\n"
        assert any(
            e["event_type"] == "AssistantReply"
            and "Approved after reload." in e["text"]
            for e in combined
        )
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_reload_during_question_stays_open_and_answerable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-q")

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        step = {"n": 0}

        def _model(messages: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "ask_user",
                            {"question": "Pick a color?", "options": ["Red", "Blue"]},
                            "q1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Got your answer: Blue")])

        agent._agent.model = FunctionModel(_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token=TEST_TOKEN,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "supervised",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            req_id = ""
            async for ev in _stream_asgi(
                app, "POST", f"/api/sessions/{sid}/turns", payload={"prompt": "Ask me"}
            ):
                if ev["event_type"] == "QuestionAsked":
                    req_id = ev["request_id"]
                    break

            await asyncio.sleep(0.08)
            info = (await client.get(f"/api/sessions/{sid}")).json()
            assert info["status"] == "awaiting_input"

            loaded = (await client.get(f"/api/sessions/{sid}/events")).json()
            last_seq = max(int(e["seq"]) for e in loaded)

            followed: list[dict[str, Any]] = []

            async def _answer_soon() -> None:
                await asyncio.sleep(0.04)
                r = await client.post(
                    f"/api/sessions/{sid}/input/{req_id}",
                    json={"answer": "Blue", "selected_option": "Blue"},
                )
                assert r.status_code == 200

            ans_task = asyncio.create_task(_answer_soon())
            async for ev in _stream_asgi(
                app,
                "GET",
                f"/api/sessions/{sid}/stream",
                query_string=f"after_seq={last_seq}".encode(),
            ):
                followed.append(ev)
            await ans_task
            return [*loaded, *followed]

    try:
        combined = asyncio.run(_run())
        _assert_no_missing_or_duplicate_seqs(combined)
        assert any(e["event_type"] == "QuestionAnswered" for e in combined)
        assert any(
            e["event_type"] == "AssistantReply" and "Blue" in e["text"]
            for e in combined
        )
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_reload_while_text_is_streaming_no_gaps_or_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-stream")
    continue_deltas = asyncio.Event()
    orig_init = HarnessRunner.__init__

    def _streaming_init(self: HarnessRunner, *args: Any, **kwargs: Any) -> None:
        kwargs["stream_text"] = True
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(HarnessRunner, "__init__", _streaming_init)

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)

        async def _stream_fn(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield "Alpha "
            yield "Beta "
            await continue_deltas.wait()
            yield "Gamma "
            yield "Delta"

        agent._agent.model = FunctionModel(stream_function=_stream_fn)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token=TEST_TOKEN,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "supervised",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            # Disconnect right after first live text delta
            async for ev in _stream_asgi(
                app,
                "POST",
                f"/api/sessions/{sid}/turns",
                payload={"prompt": "Stream", "include_live": True},
            ):
                if ev["event_type"] == "AssistantTextDelta":
                    break

            await asyncio.sleep(0.05)
            loaded = (await client.get(f"/api/sessions/{sid}/events")).json()
            assert not any(e["event_type"] == "AssistantTextDelta" for e in loaded)
            last_seq = max(int(e["seq"]) for e in loaded)

            # Unblock remaining deltas right as we reconnect with live=true
            async def _unblock() -> None:
                await asyncio.sleep(0.03)
                continue_deltas.set()

            t = asyncio.create_task(_unblock())
            followed: list[dict[str, Any]] = []
            async for ev in _stream_asgi(
                app,
                "GET",
                f"/api/sessions/{sid}/stream",
                query_string=f"after_seq={last_seq}&live=true".encode(),
            ):
                followed.append(ev)
            await t
            return [*loaded, *followed]

    try:
        combined = asyncio.run(_run())
        _assert_no_missing_or_duplicate_seqs([e for e in combined if "seq" in e])
        deltas = "".join(
            e["text"] for e in combined if e["event_type"] == "AssistantTextDelta"
        )
        assert deltas == "Alpha Beta Gamma Delta"
        replies = [e for e in combined if e["event_type"] == "AssistantReply"]
        assert len(replies) == 1
        assert replies[0]["text"] == "Alpha Beta Gamma Delta"
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_close_page_and_return_after_finish_plus_two_pages_and_stop_after_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-multi")
    step_gate = asyncio.Event()

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        async def slow_work(label: str) -> str:
            """Wait for gate."""
            await step_gate.wait()
            return f"done:{label}"

        agent = CodingAgent(
            model_spec=kwargs["model_spec"],
            tools=[slow_work],
            policy=PermissionPolicy(
                mode="full_access", workspace_root=kwargs.get("workspace_root")
            ),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
            include_lsp=False,
        )
        calls = {"n": 0}

        def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            calls["n"] += 1
            if calls["n"] % 2 == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "slow_work", {"label": f"t{calls['n']}"}, f"c{calls['n']}"
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content=f"Finished #{calls['n']}")])

        agent._agent.model = FunctionModel(_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            # --- Part A: Close page immediately, task finishes with no page open ---
            sid_a = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            async for ev in _stream_asgi(
                app, "POST", f"/api/sessions/{sid_a}/turns", payload={"prompt": "Run A"}
            ):
                if ev["event_type"] == "TurnStarted":
                    break  # Close page right away

            step_gate.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if (await client.get(f"/api/sessions/{sid_a}")).json()[
                    "status"
                ] == "idle":
                    break
                await asyncio.sleep(0.02)
            assert (await client.get(f"/api/sessions/{sid_a}")).json()[
                "status"
            ] == "idle"
            saved_a = (await client.get(f"/api/sessions/{sid_a}/events")).json()
            _assert_no_missing_or_duplicate_seqs(saved_a)
            assert any(e["event_type"] == "AssistantReply" for e in saved_a)

            # --- Part B: Two pages on one chat both receive every live event ---
            step_gate.clear()
            sid_b = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            page1_events: list[dict[str, Any]] = []
            page2_events: list[dict[str, Any]] = []
            page1_started = asyncio.Event()

            async def _page1() -> None:
                async for ev in _stream_asgi(
                    app,
                    "POST",
                    f"/api/sessions/{sid_b}/turns",
                    payload={"prompt": "Run B"},
                ):
                    page1_events.append(ev)
                    if ev["event_type"] == "ToolCallStarted":
                        page1_started.set()

            async def _page2() -> None:
                await asyncio.wait_for(page1_started.wait(), timeout=3.0)
                async for ev in _stream_asgi(
                    app,
                    "GET",
                    f"/api/sessions/{sid_b}/stream",
                    query_string=b"after_seq=0",
                ):
                    page2_events.append(ev)

            t1 = asyncio.create_task(_page1())
            t2 = asyncio.create_task(_page2())
            await asyncio.wait_for(page1_started.wait(), timeout=3.0)
            await asyncio.sleep(0.05)
            step_gate.set()
            await asyncio.gather(t1, t2)

            _assert_no_missing_or_duplicate_seqs(page1_events)
            _assert_no_missing_or_duplicate_seqs(page2_events)
            assert [e["seq"] for e in page1_events] == [e["seq"] for e in page2_events]
            assert any(e["event_type"] == "AssistantReply" for e in page1_events)
            assert any(e["event_type"] == "AssistantReply" for e in page2_events)

            # --- Part C: Stop after a reload ---
            step_gate.clear()
            sid_c = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            async for ev in _stream_asgi(
                app, "POST", f"/api/sessions/{sid_c}/turns", payload={"prompt": "Run C"}
            ):
                if ev["event_type"] == "ToolCallStarted":
                    break  # Reload

            loaded_c = (await client.get(f"/api/sessions/{sid_c}/events")).json()
            last_seq_c = max(int(e["seq"]) for e in loaded_c)
            followed_c: list[dict[str, Any]] = []

            async def _stop_after_reconnect() -> None:
                await asyncio.sleep(0.04)
                r = await client.post(f"/api/sessions/{sid_c}/cancel")
                assert r.status_code == 200

            stop_task = asyncio.create_task(_stop_after_reconnect())
            async for ev in _stream_asgi(
                app,
                "GET",
                f"/api/sessions/{sid_c}/stream",
                query_string=f"after_seq={last_seq_c}".encode(),
            ):
                followed_c.append(ev)
            await stop_task

            combined_c = [*loaded_c, *followed_c]
            _assert_no_missing_or_duplicate_seqs(combined_c)
            assert any(
                e["event_type"] == "TurnStopped" and e.get("reason") == "cancelled"
                for e in combined_c
            )
            assert (await client.get(f"/api/sessions/{sid_c}")).json()[
                "status"
            ] == "idle"

    try:
        asyncio.run(_run())
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_queued_messages_run_with_no_page_open_and_steer_works_after_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-queue-steer")
    first_gate = asyncio.Event()
    steer_gate = asyncio.Event()
    seen_steers: list[str] = []

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        async def wait_gate(which: str) -> str:
            """Wait for test gate."""
            if which == "first":
                await first_gate.wait()
            else:
                await steer_gate.wait()
            return f"ok:{which}"

        agent = CodingAgent(
            model_spec=kwargs["model_spec"],
            tools=[wait_gate],
            policy=PermissionPolicy(
                mode="full_access", workspace_root=kwargs.get("workspace_root")
            ),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
            include_lsp=False,
        )

        def _model(messages: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            user_texts = [
                str(p.content)
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart) and not is_date_note(str(p.content))
            ]
            last_user = user_texts[-1] if user_texts else ""
            # Check if we already ran wait_gate in this turn
            has_tool_return = any(
                isinstance(m, ModelRequest)
                and any(getattr(p, "tool_name", None) == "wait_gate" for p in m.parts)
                for m in messages[-2:]
            )
            if "steer_me" in last_user:
                seen_steers.append(last_user)
                return ModelResponse(parts=[TextPart(content=f"Steered: {last_user}")])
            if last_user == "turn1" and not has_tool_return:
                return ModelResponse(
                    parts=[ToolCallPart("wait_gate", {"which": "first"}, "w1")]
                )
            if last_user == "turn_steer" and not has_tool_return:
                return ModelResponse(
                    parts=[ToolCallPart("wait_gate", {"which": "steer"}, "w2")]
                )
            return ModelResponse(parts=[TextPart(content=f"Done:{last_user}")])

        agent._agent.model = FunctionModel(_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            # 1. Queued messages run in order with no page open
            sid_q = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            async for ev in _stream_asgi(
                app, "POST", f"/api/sessions/{sid_q}/turns", payload={"prompt": "turn1"}
            ):
                if ev["event_type"] == "ToolCallStarted":
                    r1 = await client.post(
                        f"/api/sessions/{sid_q}/queue", json={"prompt": "queued_one"}
                    )
                    r2 = await client.post(
                        f"/api/sessions/{sid_q}/queue", json={"prompt": "queued_two"}
                    )
                    assert r1.status_code == 200 and r2.status_code == 200
                    break  # Close page while turn1 + 2 queued messages are pending

            first_gate.set()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if (await client.get(f"/api/sessions/{sid_q}")).json()[
                    "status"
                ] == "idle":
                    break
                await asyncio.sleep(0.03)

            assert (await client.get(f"/api/sessions/{sid_q}")).json()[
                "status"
            ] == "idle"
            events_q = (await client.get(f"/api/sessions/{sid_q}/events")).json()
            _assert_no_missing_or_duplicate_seqs(events_q)
            replies_q = [
                e["text"] for e in events_q if e["event_type"] == "AssistantReply"
            ]
            assert replies_q == ["Done:turn1", "Done:queued_one", "Done:queued_two"]

            # 2. Steering works after reconnecting
            sid_s = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            async for ev in _stream_asgi(
                app,
                "POST",
                f"/api/sessions/{sid_s}/turns",
                payload={"prompt": "turn_steer"},
            ):
                if ev["event_type"] == "ToolCallStarted":
                    break  # Reload

            loaded_s = (await client.get(f"/api/sessions/{sid_s}/events")).json()
            last_seq_s = max(int(e["seq"]) for e in loaded_s)

            async def _steer_and_release() -> None:
                await asyncio.sleep(0.04)
                r_steer = await client.post(
                    f"/api/sessions/{sid_s}/steer",
                    json={"prompt": "steer_me_now"},
                )
                assert r_steer.status_code == 200
                assert r_steer.json()["status"] == "steering"
                steer_gate.set()

            st_task = asyncio.create_task(_steer_and_release())
            followed_s: list[dict[str, Any]] = []
            async for ev in _stream_asgi(
                app,
                "GET",
                f"/api/sessions/{sid_s}/stream",
                query_string=f"after_seq={last_seq_s}".encode(),
            ):
                followed_s.append(ev)
            await st_task

            combined_s = [*loaded_s, *followed_s]
            _assert_no_missing_or_duplicate_seqs(combined_s)
            assert any("steer_me_now" in s for s in seen_steers)
            assert any(
                e["event_type"] == "AssistantReply" and "steer_me_now" in e["text"]
                for e in combined_s
            )

    try:
        asyncio.run(_run())
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_ctrl_c_with_no_page_open_stops_cleanly_saves_checkpoint_and_kills_child(
    tmp_path: Path,
) -> None:
    """F139 + F146: real SIGINT while a detached turn (no SSE page open) runs a long command."""
    ws = tmp_path / "repo"
    ws.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)
    (ws / "README.md").write_text("# demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    db_path = tmp_path / "sessions.db"
    marker = tmp_path / "child_pid.txt"
    runner_script = tmp_path / "run_detached_sigint_server.py"
    runner_script.write_text(
        f"""
from contextlib import suppress
import os
from pathlib import Path
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
import uvicorn
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.server.lifecycle import (
    ReadyNotifyingServer,
    bind_listen_socket,
    emit_ready_json,
    stderr_uvicorn_log_config,
)

ws = Path({str(ws)!r})
db = Path({str(db_path)!r})
marker = Path({str(marker)!r})

def builder(agent_name: str, **kwargs):
    agent = CodingAgent(
        model_spec="openai:gpt-4o",
        policy=PermissionPolicy(mode="full_access", workspace_root=ws),
        sandbox=kwargs.get("sandbox"),
        workspace_root=ws,
        agent_name=agent_name,
        include_lsp=False,
    )
    step = {{"n": 0}}
    def fake_model(_msgs, _info):
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(parts=[
                ToolCallPart("write_file", {{"path": "work.txt", "content": "saved\\n"}}, "w1"),
            ])
        if step["n"] == 2:
            return ModelResponse(parts=[
                ToolCallPart(
                    "run_bash",
                    {{"command": f"echo $$ > {{marker}}.tmp && mv {{marker}}.tmp {{marker}} && exec sleep 30"}},
                    "b1",
                ),
            ])
        return ModelResponse(parts=[TextPart(content="done")])
    agent._agent.model = FunctionModel(fake_model)
    return agent

app = create_app(
    agent_builder=builder,
    api_token="tok-sigint",
    allow_api_auto_approve=True,
    default_workspace_root=ws,
    sessions_db_path=db,
    mcp_enabled=False,
    trace_sessions=False,
)
sock, port = bind_listen_socket("127.0.0.1", 0)
config = uvicorn.Config(
    app,
    host="127.0.0.1",
    port=port,
    log_level="warning",
    log_config=stderr_uvicorn_log_config(),
    timeout_graceful_shutdown=5,
)
server = ReadyNotifyingServer(
    config,
    on_ready=lambda actual_port: emit_ready_json(
        host="127.0.0.1",
        port=actual_port,
        pid=os.getpid(),
        version="0.12.0",
        api_version=1,
    ),
    on_exit=app.state.begin_graceful_shutdown,
)
try:
    with suppress(KeyboardInterrupt):
        server.run(sockets=[sock])
finally:
    app.state.session_store.close()
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "sk-f146-sigint"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.Popen(
        [sys.executable, str(runner_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        ready = json.loads(ready_line)
        base_url = f"http://127.0.0.1:{ready['port']}"
        headers = {"Authorization": "Bearer tok-sigint"}

        with httpx.Client(base_url=base_url, headers=headers, timeout=10.0) as client:
            sid = client.post(
                "/api/sessions",
                json={"permission_mode": "full_access", "workspace_root": str(ws)},
            ).json()["session_id"]

            # Open turn stream, then close HTTP connection as soon as TurnStarted arrives
            with client.stream(
                "POST", f"/api/sessions/{sid}/turns", json={"prompt": "Write and sleep"}
            ) as resp:
                assert resp.status_code == 200
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        break  # Close page!

            # Wait until detached task writes work.txt and atomically publishes child PID
            deadline = time.monotonic() + 10.0
            child_pid: int | None = None
            while time.monotonic() < deadline:
                if marker.exists():
                    raw_pid = marker.read_text(encoding="utf-8").strip()
                    if raw_pid.isdigit():
                        child_pid = int(raw_pid)
                        break
                time.sleep(0.05)
            assert child_pid is not None, (
                "Detached task never reached run_bash with page closed"
            )

        # Send real Ctrl-C (SIGINT) while NO page is connected
        t0 = time.monotonic()
        proc.send_signal(signal.SIGINT)
        _out, err = proc.communicate(timeout=10.0)
        elapsed = time.monotonic() - t0

        assert proc.returncode == 0
        assert elapsed < 8.0
        assert "Traceback" not in err

        # F141: Poll until child sleep process is reaped instead of a fixed 0.1s sleep
        reap_deadline = time.monotonic() + 5.0
        child_alive = True
        while time.monotonic() < reap_deadline:
            try:
                os.kill(child_pid, 0)
            except OSError:
                child_alive = False
                break
            time.sleep(0.05)
        assert not child_alive

        # Checkpoints 0 and 1 saved, and TurnStopped persisted
        store = SessionStore(db_path=db_path, exclusive_lock=False)
        try:
            cps = [c.turn for c in store.list_checkpoints(sid)]
            assert 0 in cps and 1 in cps
            events = store.load_events(sid)
            assert any(e.get("event_type") == "TurnStopped" for e in events)
        finally:
            store.close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# F152: Plan-mode guidance and implicit plan approval
# ---------------------------------------------------------------------------


def test_f152_tool_description_and_system_prompt_restrict_plan_mode(
    tmp_path: Path,
) -> None:
    enter_plan, _exit_plan = make_plan_mode_tools()
    doc = (enter_plan.__doc__ or "").lower()
    assert "only" in doc
    assert "large" in doc and "risky" in doc
    assert "small" in doc and "clear" in doc

    prompt = build_system_prompt(workspace=tmp_path).lower()
    assert "enter_plan_mode" in prompt
    assert "only for large or risky" in prompt
    assert "small, clear" in prompt


def test_f152_question_only_classifier() -> None:
    assert is_question_only_reply("")
    assert is_question_only_reply("   \n  ")
    assert is_question_only_reply("Which database backend should I use?")
    assert is_question_only_reply(
        "I inspected config.py. Should I use SQLite or PostgreSQL?"
    )
    assert is_question_only_reply(
        "Before I draft a plan, could you clarify:\n"
        "- Should we keep Python 3.11 support?\n"
        "- Which port should be default?"
    )
    assert is_question_only_reply(
        "Should I edit foo.py or bar.py? Let me know which you prefer."
    )
    # Real written plans must NOT be classified as question-only
    assert not is_question_only_reply(
        "Here is my plan:\n1. Update auth.py\n2. Add tests in test_auth.py\n\nShall I proceed?"
    )
    assert not is_question_only_reply(
        "## Plan\n- Add cache layer to store.py\n- Run pytest"
    )
    assert not is_question_only_reply(
        "I will update config.py with the new timeout setting and run the test suite."
    )


def test_f152_model_ends_in_plan_mode_with_text_approve_continues_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    step = 0

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart("enter_plan_mode", {"reason": "design"}, "ep1")]
            )
        if step == 2:
            # Model writes plan as plain text and forgets exit_plan_mode!
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Plan:\n1. Update VALUE in app.py to 2.\n2. Confirm the change."
                    )
                ]
            )
        if step == 3:
            # After approval, model executes immediately in the same turn
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "app.py",
                            "old_text": "VALUE = 1",
                            "new_text": "VALUE = 2",
                        },
                        "ed1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Updated app.py as planned.")])

    seen_requests: list[HumanInputRequest] = []

    def approve_handler(req: HumanInputRequest) -> HumanInputResponse:
        seen_requests.append(req)
        return HumanInputResponse(plan_decision="approve", answered_by="user_terminal")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(model_fn)
    )
    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner = HarnessRunner(
        agent, verify_enabled=False, human_input_handler=approve_handler
    )

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Update app.py")]

    try:
        events = asyncio.run(_run())
    finally:
        agent.close()

    assert len(seen_requests) == 1
    assert seen_requests[0].kind == "plan_approval"
    assert "Update VALUE in app.py to 2" in seen_requests[0].plan
    assert agent.policy.plan_mode is False
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert any(
        isinstance(e, PlanModeChanged)
        and e.active is False
        and e.source == "plan_approved"
        for e in events
    )
    assert any(
        isinstance(e, QuestionAsked) and e.kind == "plan_approval" for e in events
    )
    assert any(
        isinstance(e, QuestionAnswered) and e.plan_decision == "approve" for e in events
    )
    assert any(
        isinstance(e, AssistantReply) and "Updated app.py as planned." in e.text
        for e in events
    )


def test_f152_model_ends_in_plan_mode_with_text_reject_keeps_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = 0
    seen_feedback = ""

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step, seen_feedback
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart("enter_plan_mode", {"reason": "design"}, "ep1")]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Plan:\n1. Rewrite module A.\n2. Delete legacy code."
                    )
                ]
            )
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, UserPromptPart) and "Keep legacy code" in str(
                        p.content
                    ):
                        seen_feedback = str(p.content)
        if step == 3:
            # Attempted write while still in plan mode must be refused
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "write_file", {"path": "blocked.txt", "content": "nope"}, "w1"
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Understood, revising plan.")])

    seen_requests: list[HumanInputRequest] = []

    def reject_handler(req: HumanInputRequest) -> HumanInputResponse:
        seen_requests.append(req)
        return HumanInputResponse(
            plan_decision="reject", answer="Keep legacy code", answered_by="user_web"
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(model_fn)
    )
    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="full_access", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner = HarnessRunner(
        agent, verify_enabled=False, human_input_handler=reject_handler
    )

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Refactor A")]

    try:
        events = asyncio.run(_run())
    finally:
        agent.close()

    assert len(seen_requests) == 1
    assert agent.policy.plan_mode is True
    assert "Keep legacy code" in seen_feedback
    assert not (tmp_path / "blocked.txt").exists()
    assert any(
        isinstance(e, ToolCallFinished) and e.tool_name == "write_file" and e.is_error
        for e in events
    )


def test_f152_user_started_plan_mode_question_only_and_no_human_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Plan mode started by the user -> nothing changes (no implicit plan approval)
    handler_calls: list[HumanInputRequest] = []

    def _recording_handler(req: HumanInputRequest) -> HumanInputResponse:
        handler_calls.append(req)
        return HumanInputResponse(plan_decision="approve")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(
                parts=[TextPart(content="Plan:\n1. Step one.\n2. Step two.")]
            )
        ),
    )
    agent_user = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner_user = HarnessRunner(
        agent_user, verify_enabled=False, human_input_handler=_recording_handler
    )
    runner_user.set_plan_mode(True, source="user")
    try:
        events_user = asyncio.run(_collect(runner_user, "Plan this"))
    finally:
        agent_user.close()
    assert handler_calls == []
    assert agent_user.policy.plan_mode is True
    assert any(isinstance(e, AssistantReply) for e in events_user)

    # 2. Model-started plan mode ending with only a question -> no plan approval
    q_step = {"n": 0}

    def _question_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        q_step["n"] += 1
        if q_step["n"] == 1:
            return ModelResponse(
                parts=[ToolCallPart("enter_plan_mode", {"reason": "scope"}, "ep_q")]
            )
        return ModelResponse(
            parts=[
                TextPart(content="Which database should I target: SQLite or Postgres?")
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_question_model),
    )
    agent_q = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner_q = HarnessRunner(
        agent_q, verify_enabled=False, human_input_handler=_recording_handler
    )
    try:
        events_q = asyncio.run(_collect(runner_q, "Set up DB"))
    finally:
        agent_q.close()
    assert handler_calls == []
    assert agent_q.policy.plan_mode is True
    assert any(
        isinstance(e, AssistantReply) and "SQLite or Postgres" in e.text
        for e in events_q
    )

    # 3. No one there to answer (human_input_handler=None) -> stops cleanly as today
    nh_step = {"n": 0}

    def _no_human_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nh_step["n"] += 1
        if nh_step["n"] == 1:
            return ModelResponse(
                parts=[ToolCallPart("enter_plan_mode", {"reason": "plan"}, "ep_nh")]
            )
        return ModelResponse(
            parts=[TextPart(content="Plan:\n1. Inspect code.\n2. Edit app.py.")]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_no_human_model),
    )
    agent_nh = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner_nh = HarnessRunner(agent_nh, verify_enabled=False, human_input_handler=None)
    try:
        events_nh = asyncio.run(_collect(runner_nh, "Do task"))
    finally:
        agent_nh.close()
    assert agent_nh.policy.plan_mode is True
    assert not any(isinstance(e, QuestionAsked) for e in events_nh)
    replies_nh = [e for e in events_nh if isinstance(e, AssistantReply)]
    assert len(replies_nh) == 1
    assert "Inspect code" in replies_nh[0].text


def test_f152_implicit_plan_approval_works_in_server_and_zed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm F152 implicit plan approval works end-to-end in Web UI/VS Code server and Zed ACP."""
    from acp import schema as s

    monkeypatch.setenv("OPENAI_API_KEY", "sk-f152-surfaces")
    (tmp_path / "srv.txt").write_text("old\n", encoding="utf-8")

    # 1. Server (Web UI & VS Code panel)
    def _srv_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        st = {"n": 0}

        def _model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            st["n"] += 1
            if st["n"] == 1:
                return ModelResponse(
                    parts=[ToolCallPart("enter_plan_mode", {}, "ep_srv")]
                )
            if st["n"] == 2:
                return ModelResponse(
                    parts=[TextPart(content="Plan:\n1. Change old to new in srv.txt.")]
                )
            if st["n"] == 3:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "edit_file",
                            {"path": "srv.txt", "old_text": "old", "new_text": "new"},
                            "ed_srv",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Server edit done.")])

        agent._agent.model = FunctionModel(_model)
        return agent

    app = create_app(
        agent_builder=_srv_builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run_srv() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "auto_edits",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]
            evs: list[dict[str, Any]] = []
            async for ev in _stream_asgi(
                app,
                "POST",
                f"/api/sessions/{sid}/turns",
                payload={"prompt": "Edit srv.txt"},
            ):
                evs.append(ev)
                if (
                    ev["event_type"] == "QuestionAsked"
                    and ev.get("kind") == "plan_approval"
                ):
                    r = await client.post(
                        f"/api/sessions/{sid}/input/{ev['request_id']}",
                        json={"plan_decision": "approve"},
                    )
                    assert r.status_code == 200
            return evs

    try:
        srv_events = asyncio.run(_run_srv())
        assert any(
            e["event_type"] == "QuestionAsked" and e.get("kind") == "plan_approval"
            for e in srv_events
        )
        assert (tmp_path / "srv.txt").read_text(encoding="utf-8") == "new\n"
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()

    # 2. Zed ACP
    ws_zed = tmp_path / "zed_ws"
    ws_zed.mkdir()
    (ws_zed / "z.txt").write_text("v1\n", encoding="utf-8")
    zed_perm_calls: list[Any] = []

    class _FakeConn:
        async def session_update(self, **_kwargs: Any) -> None:
            return None

        async def request_permission(
            self, options: Any, session_id: str, tool_call: Any, **_kwargs: Any
        ) -> Any:
            zed_perm_calls.append((session_id, tool_call))
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(option_id="approve", outcome="selected")
            )

    z_step = {"n": 0}

    def _zed_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        z_step["n"] += 1
        if z_step["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("enter_plan_mode", {}, "ep_z")])
        if z_step["n"] == 2:
            return ModelResponse(
                parts=[TextPart(content="Plan:\n1. Update z.txt from v1 to v2.")]
            )
        if z_step["n"] == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {"path": "z.txt", "old_text": "v1", "new_text": "v2"},
                        "ed_z",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Zed edit done.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_zed_model),
    )

    def _zed_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            policy=PermissionPolicy(
                mode="auto_edits", workspace_root=kwargs.get("workspace_root")
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
            include_lsp=False,
        )

    acp_agent = MelAcpAgent(
        agent_builder=_zed_builder, mcp_enabled=False, trace_sessions=False
    )
    acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]

    async def _run_zed() -> None:
        try:
            created = await acp_agent.new_session(cwd=str(ws_zed), mcp_servers=[])
            await acp_agent.prompt(
                prompt=[s.TextContentBlock(type="text", text="Update z.txt")],
                session_id=created.session_id,
            )
        finally:
            await acp_agent.close_all()

    asyncio.run(_run_zed())
    assert len(zed_perm_calls) == 1
    assert (ws_zed / "z.txt").read_text(encoding="utf-8") == "v2\n"

    # 3. Terminal (TUI input handler)
    from io import StringIO

    from rich.console import Console

    from maverick_harness.tui.app import make_terminal_input_handler

    ws_term = tmp_path / "term_ws"
    ws_term.mkdir()
    (ws_term / "t.txt").write_text("before\n", encoding="utf-8")
    t_step = {"n": 0}

    def _term_model(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        t_step["n"] += 1
        if t_step["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("enter_plan_mode", {}, "ep_t")])
        if t_step["n"] == 2:
            return ModelResponse(
                parts=[TextPart(content="Plan:\n1. Change before to after in t.txt.")]
            )
        if t_step["n"] == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {"path": "t.txt", "old_text": "before", "new_text": "after"},
                        "ed_t",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Terminal edit done.")])

    term_buf = StringIO()
    term_console = Console(file=term_buf, force_terminal=False, width=120)
    term_prompts: list[str] = []
    term_handler = make_terminal_input_handler(
        term_console,
        input_fn=lambda prompt_txt: (term_prompts.append(prompt_txt), "1")[1],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_term_model),
    )
    term_agent = CodingAgent(
        workspace_root=ws_term,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=ws_term),
        include_lsp=False,
    )
    term_runner = HarnessRunner(
        term_agent, verify_enabled=False, human_input_handler=term_handler
    )
    try:
        term_events = asyncio.run(_collect(term_runner, "Update t.txt"))
        assert len(term_prompts) == 1
        assert "Plan Approval" in term_buf.getvalue()
        assert (ws_term / "t.txt").read_text(encoding="utf-8") == "after\n"
        assert any(
            isinstance(e, AssistantReply) and "Terminal edit done." in e.text
            for e in term_events
        )
    finally:
        term_agent.close()


def test_f146_dropped_connection_with_three_pending_approvals_keeps_all_three_answerable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F146 addition: cutting the SSE connection while 3 approvals wait must never deny any of them."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-3appr")
    step = {"n": 0}

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "run_bash", {"command": "echo cmd1 > f1.txt"}, "tc_c1"
                    ),
                    ToolCallPart(
                        "run_bash", {"command": "echo cmd2 > f2.txt"}, "tc_c2"
                    ),
                    ToolCallPart(
                        "run_bash", {"command": "echo cmd3 > f3.txt"}, "tc_c3"
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="All three commands succeeded.")])

    def builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            policy=PermissionPolicy(
                mode="supervised", workspace_root=kwargs["workspace_root"]
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs["workspace_root"],
            agent_name=agent_name,
            include_lsp=False,
        )
        agent._agent.model = FunctionModel(model_fn)
        return agent

    app = create_app(
        agent_builder=builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "supervised",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            # 1. Start turn and collect all three ApprovalRequired events, then DROP connection.
            seen_approvals: list[str] = []
            stream1 = _stream_asgi(
                app,
                "POST",
                f"/api/sessions/{sid}/turns",
                payload={"prompt": "Run three commands"},
            )
            async for ev in stream1:
                if ev["event_type"] == "ApprovalRequired":
                    seen_approvals.append(str(ev["call_id"]))
                    if len(seen_approvals) == 3:
                        break
            await stream1.aclose()  # type: ignore[attr-defined]
            assert len(seen_approvals) == 3

            # Wait briefly after disconnect to ensure nothing denies or cancels them
            await asyncio.sleep(0.1)

            info_after_drop = (await client.get(f"/api/sessions/{sid}")).json()
            assert info_after_drop["status"] == "awaiting_approval"

            saved_after_drop = (await client.get(f"/api/sessions/{sid}/events")).json()
            resolved_after_drop = [
                e for e in saved_after_drop if e["event_type"] == "ApprovalResolved"
            ]
            assert resolved_after_drop == []
            assert not any(e["event_type"] == "TurnStopped" for e in saved_after_drop)
            assert not any(e["event_type"] == "RunError" for e in saved_after_drop)

            saved_approval_ids = [
                e["call_id"]
                for e in saved_after_drop
                if e["event_type"] == "ApprovalRequired"
            ]
            assert saved_approval_ids == seen_approvals
            last_seq = max(int(e.get("seq", 0)) for e in saved_after_drop)

            # 2. Reconnect live stream and answer all three approvals
            live_events: list[dict[str, Any]] = []

            async def _follow() -> None:
                async for ev in _stream_asgi(
                    app,
                    "GET",
                    f"/api/sessions/{sid}/stream",
                    query_string=f"after_seq={last_seq}".encode(),
                ):
                    live_events.append(ev)

            follow_task = asyncio.create_task(_follow())
            await asyncio.sleep(0.05)

            for cid in saved_approval_ids:
                r = await client.post(
                    f"/api/sessions/{sid}/approvals/{cid}",
                    json={"decision": "allow"},
                )
                assert r.status_code == 200
                assert r.json()["approved"] is True

            await asyncio.wait_for(follow_task, timeout=10.0)

            all_events = saved_after_drop + live_events
            seqs = [int(e["seq"]) for e in all_events if "seq" in e]
            assert seqs == sorted(set(seqs))
            assert any(
                e["event_type"] == "AssistantReply"
                and "All three commands succeeded." in e.get("text", "")
                for e in live_events
            )
            assert (tmp_path / "f1.txt").read_text(encoding="utf-8").strip() == "cmd1"
            assert (tmp_path / "f2.txt").read_text(encoding="utf-8").strip() == "cmd2"
            assert (tmp_path / "f3.txt").read_text(encoding="utf-8").strip() == "cmd3"

    try:
        asyncio.run(_run())
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_sse_keepalive_sent_during_long_quiet_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F146 addition: server emits SSE keep-alive comments during a quiet wait without corrupting events."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-keepalive")
    step = {"n": 0}

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("run_bash", {"command": "echo quiet-ok"}, "tc_quiet")
                ]
            )
        return ModelResponse(parts=[TextPart(content="Finished after quiet wait.")])

    def builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            policy=PermissionPolicy(
                mode="supervised", workspace_root=kwargs["workspace_root"]
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs["workspace_root"],
            agent_name=agent_name,
            include_lsp=False,
        )
        agent._agent.model = FunctionModel(model_fn)
        return agent

    app = create_app(
        agent_builder=builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
        sse_keepalive_seconds=0.04,
    )

    async def _collect_raw_chunks(
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        query_string: bytes = b"",
        on_chunk: Any = None,
    ) -> list[str]:
        chunks: list[str] = []
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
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
                    txt = msg["body"].decode("utf-8")
                    chunks.append(txt)
                    if on_chunk is not None:
                        await on_chunk(txt)
                if not msg.get("more_body", False):
                    done_ev.set()

        headers = [
            (b"host", b"127.0.0.1:8420"),
            (b"authorization", f"Bearer {TEST_TOKEN}".encode()),
        ]
        if payload is not None:
            headers.append((b"content-type", b"application/json"))
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": query_string,
            "headers": headers,
            "client": ("127.0.0.1", 55555),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return chunks

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "supervised",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            approval_id_box: list[str] = []
            keepalives_on_turn = 0
            keepalives_on_follow = 0
            both_ready = asyncio.Event()

            async def _on_turn_chunk(txt: str) -> None:
                nonlocal keepalives_on_turn
                if txt.startswith(": keep-alive"):
                    keepalives_on_turn += 1
                    if keepalives_on_turn >= 3 and keepalives_on_follow >= 1:
                        both_ready.set()
                elif txt.startswith("data: "):
                    ev = json.loads(txt[len("data: ") :])
                    if ev.get("event_type") == "ApprovalRequired":
                        approval_id_box.append(str(ev["call_id"]))

            async def _on_follow_chunk(txt: str) -> None:
                nonlocal keepalives_on_follow
                if txt.startswith(": keep-alive"):
                    keepalives_on_follow += 1
                    if keepalives_on_turn >= 3 and keepalives_on_follow >= 1:
                        both_ready.set()

            turn_task = asyncio.create_task(
                _collect_raw_chunks(
                    "POST",
                    f"/api/sessions/{sid}/turns",
                    payload={"prompt": "Wait quietly"},
                    on_chunk=_on_turn_chunk,
                )
            )
            # Wait until approval is open, then attach a second follower stream to test its keep-alives too
            deadline = time.monotonic() + 5.0
            while not approval_id_box and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            assert approval_id_box

            follow_task = asyncio.create_task(
                _collect_raw_chunks(
                    "GET",
                    f"/api/sessions/{sid}/stream",
                    query_string=b"after_seq=0",
                    on_chunk=_on_follow_chunk,
                )
            )
            # F250: keep the turn waiting until both the main stream and the follower
            # stream have observed their keep-alives (with an upper limit).
            await asyncio.wait_for(both_ready.wait(), timeout=5.0)
            await client.post(
                f"/api/sessions/{sid}/approvals/{approval_id_box[0]}",
                json={"decision": "allow"},
            )
            turn_chunks, follow_chunks = await asyncio.wait_for(
                asyncio.gather(turn_task, follow_task), timeout=10.0
            )
            assert keepalives_on_turn >= 3
            assert keepalives_on_follow >= 1
            assert any("Finished after quiet wait." in c for c in turn_chunks)
            assert any("Finished after quiet wait." in c for c in follow_chunks)

    try:
        asyncio.run(_run())
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f146_reconnected_stream_delivers_every_seq_in_order_when_three_approvals_answered_rapidly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #130 fix 1: publish ToolCallFinished before awaiting persist so /stream never drops it."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-order")
    step = {"n": 0}

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("run_bash", {"command": "echo a > a.txt"}, "tc_o1"),
                    ToolCallPart("run_bash", {"command": "echo b > b.txt"}, "tc_o2"),
                    ToolCallPart("run_bash", {"command": "echo c > c.txt"}, "tc_o3"),
                ]
            )
        return ModelResponse(parts=[TextPart(content="All three ordered.")])

    def builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            policy=PermissionPolicy(
                mode="supervised", workspace_root=kwargs["workspace_root"]
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs["workspace_root"],
            agent_name=agent_name,
            include_lsp=False,
        )
        agent._agent.model = FunctionModel(model_fn)
        return agent

    # Artificially slow down asyncio.to_thread(_persist_session, ...) to reproduce the exact
    # race where ApprovalResolved used to overtake ToolCallFinished on /stream.
    orig_to_thread = asyncio.to_thread

    async def _slow_persist_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(func, "__name__", "") == "_persist_session":
            await asyncio.sleep(0.08)
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _slow_persist_to_thread)

    app = create_app(
        agent_builder=builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "supervised",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            seen_approvals: list[str] = []
            s1 = _stream_asgi(
                app,
                "POST",
                f"/api/sessions/{sid}/turns",
                payload={"prompt": "Run 3 rapid commands"},
            )
            async for ev in s1:
                if ev["event_type"] == "ApprovalRequired":
                    seen_approvals.append(str(ev["call_id"]))
                    if len(seen_approvals) == 3:
                        break
            await s1.aclose()  # type: ignore[attr-defined]

            saved = (await client.get(f"/api/sessions/{sid}/events")).json()
            last_seq = max(int(e["seq"]) for e in saved if "seq" in e)

            live: list[dict[str, Any]] = []

            async def _follow() -> None:
                async for ev in _stream_asgi(
                    app,
                    "GET",
                    f"/api/sessions/{sid}/stream",
                    query_string=f"after_seq={last_seq}".encode(),
                ):
                    live.append(ev)

            follow_task = asyncio.create_task(_follow())
            await asyncio.sleep(0.03)

            # Answer all three approvals rapidly back-to-back
            for cid in seen_approvals:
                r = await client.post(
                    f"/api/sessions/{sid}/approvals/{cid}",
                    json={"decision": "allow"},
                )
                assert r.status_code == 200
                await asyncio.sleep(0.01)

            await asyncio.wait_for(follow_task, timeout=10.0)

            combined = saved + live
            _assert_no_missing_or_duplicate_seqs(combined)
            finished_events = [e for e in live if e["event_type"] == "ToolCallFinished"]
            assert len(finished_events) == 3

    try:
        asyncio.run(_run())
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f152_reject_with_feedback_twice_shows_revised_plan_cards_then_approves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #130 fix 2a: each revised plan after 'Reject with feedback' gets a new approval card."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f152-revise")
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    step = {"n": 0}

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[ToolCallPart("enter_plan_mode", {"reason": "Plan edit"}, "ep1")]
            )
        if step["n"] == 2:
            return ModelResponse(
                parts=[TextPart(content="Plan v1:\n1. Change VALUE to 2 in app.py.")]
            )
        if step["n"] == 3:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Revised plan v2:\n1. Add a comment.\n2. Change VALUE to 2 in app.py."
                    )
                ]
            )
        if step["n"] == 4:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Updated plan v3:\n1. Change VALUE to 3 in app.py.\n2. Verify the edit."
                    )
                ]
            )
        if step["n"] == 5:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "app.py",
                            "old_text": "VALUE = 1",
                            "new_text": "VALUE = 3",
                        },
                        "ed3",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Applied plan v3.")])

    seen_plans: list[str] = []
    decisions = iter(
        [
            HumanInputResponse(
                plan_decision="reject",
                answer="Add a comment first",
                answered_by="user_web",
            ),
            HumanInputResponse(
                plan_decision="reject",
                answer="Actually set VALUE to 3",
                answered_by="user_web",
            ),
            HumanInputResponse(plan_decision="approve", answered_by="user_web"),
        ]
    )

    def handler(req: HumanInputRequest) -> HumanInputResponse:
        seen_plans.append(req.plan)
        return next(decisions)

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(model_fn)
    )
    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)
    try:
        events = asyncio.run(_collect(runner, "Update app.py"))
        assert len(seen_plans) == 3
        assert "Plan v1" in seen_plans[0]
        assert "Revised plan v2" in seen_plans[1]
        assert "Updated plan v3" in seen_plans[2]
        assert agent.policy.plan_mode is False
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 3\n"
        assert any(
            isinstance(e, AssistantReply) and "Applied plan v3." in e.text
            for e in events
        )
    finally:
        agent.close()


def test_f152_ordinary_question_while_in_plan_mode_does_not_show_plan_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #130 fix 2b: normal answers (e.g. 'what does todo.py do') in plan mode get no plan card."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f152-ordinary")

    # Unit checks for looks_like_written_plan
    assert not looks_like_written_plan(
        "todo.py implements a small CLI task list stored in JSON. "
        "It defines add_task(), list_tasks(), and complete_task()."
    )
    assert not looks_like_written_plan(
        "todo.py does the following:\n"
        "- Loads tasks from tasks.json\n"
        "- Filters completed items\n"
        "- Prints a formatted table"
    )
    assert not looks_like_written_plan(
        "todo.py handles three things:\n"
        "1. Reads tasks from disk.\n"
        "2. Filters out done items.\n"
        "3. Formats the output table."
    )
    assert not looks_like_written_plan("Which storage format do you want?")
    assert looks_like_written_plan("Plan:\n1. Update todo.py.\n2. Run pytest.")
    assert looks_like_written_plan(
        "1. Add SQLite backend in storage.py.\n2. Update CLI commands in todo.py."
    )
    assert looks_like_written_plan(
        "I will update todo.py to validate empty titles and add unit tests."
    )

    step = {"n": 0}

    def model_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[ToolCallPart("enter_plan_mode", {"reason": "Plan"}, "ep_ord")]
            )
        if step["n"] == 2:
            # First turn writes a real plan, which the user rejects without feedback
            return ModelResponse(
                parts=[TextPart(content="Plan:\n1. Refactor todo.py.\n2. Add tests.")]
            )
        # Second turn: user asks an ordinary question while still in plan mode
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        "`todo.py` is a CLI todo manager backed by JSON:\n"
                        "- `load_tasks()` reads tasks from disk\n"
                        "- `add_task()` appends a new item\n"
                        "- `list_tasks()` prints pending items"
                    )
                )
            ]
        )

    prompted: list[HumanInputRequest] = []

    def handler(req: HumanInputRequest) -> HumanInputResponse:
        prompted.append(req)
        # Reject without feedback -> stops and stays in plan mode
        return HumanInputResponse(
            plan_decision="reject", answer="", answered_by="user_web"
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(model_fn)
    )
    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner = HarnessRunner(agent, verify_enabled=False, human_input_handler=handler)
    try:
        # Turn 1: real plan triggers 1 card, rejected without feedback -> stops in plan mode
        asyncio.run(_collect(runner, "Refactor todo.py"))
        assert len(prompted) == 1
        assert agent.policy.plan_mode is True

        # Turn 2: ordinary question in plan mode -> MUST NOT trigger a plan card
        events2 = asyncio.run(_collect(runner, "what does todo.py do"))
        assert len(prompted) == 1
        assert agent.policy.plan_mode is True
        assert any(
            isinstance(e, AssistantReply) and "CLI todo manager" in e.text
            for e in events2
        )
    finally:
        agent.close()


def test_f146_reload_during_verify_shows_result_and_goes_idle_and_delete_reset_stop_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #130 fix 4: reloading during Verify receives VerifyFinished and goes idle; delete/reset stop Verify."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f146-verify")
    verify_gate = asyncio.Event()
    verify_started = asyncio.Event()
    verify_cancelled_flag = {"cancelled": False}

    def builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            policy=PermissionPolicy(
                mode="full_access", workspace_root=kwargs["workspace_root"]
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs["workspace_root"],
            agent_name=agent_name,
            include_lsp=False,
        )
        agent._agent.model = FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        )
        return agent

    from maverick_harness.harness.events import VerifyFinished, VerifyStarted

    async def _fake_run_verify_now(self: HarnessRunner) -> Any:
        yield VerifyStarted(command="pytest -q", attempt=1)
        verify_started.set()
        try:
            await verify_gate.wait()
        except asyncio.CancelledError:
            verify_cancelled_flag["cancelled"] = True
            raise
        yield VerifyFinished(
            command="pytest -q",
            status="passed",
            exit_code=0,
            duration_ms=50,
            output_preview="10 passed",
            attempt=1,
        )

    monkeypatch.setattr(HarnessRunner, "run_verify_now", _fake_run_verify_now)

    app = create_app(
        agent_builder=builder,
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            # Part A: Reload during Verify -> stream receives VerifyFinished, closes, session goes idle
            sid = (
                await client.post(
                    "/api/sessions",
                    json={
                        "permission_mode": "full_access",
                        "workspace_root": str(tmp_path),
                    },
                )
            ).json()["session_id"]

            verify_http = asyncio.create_task(
                client.post(f"/api/sessions/{sid}/verify")
            )
            await asyncio.wait_for(verify_started.wait(), timeout=5.0)

            info_mid = (await client.get(f"/api/sessions/{sid}")).json()
            assert info_mid["status"] == "running"
            saved_mid = (await client.get(f"/api/sessions/{sid}/events")).json()
            assert any(e["event_type"] == "VerifyStarted" for e in saved_mid)
            last_seq = max(int(e["seq"]) for e in saved_mid if "seq" in e)

            live_evs: list[dict[str, Any]] = []

            async def _follow() -> None:
                async for ev in _stream_asgi(
                    app,
                    "GET",
                    f"/api/sessions/{sid}/stream",
                    query_string=f"after_seq={last_seq}".encode(),
                ):
                    live_evs.append(ev)

            follow_task = asyncio.create_task(_follow())
            await asyncio.sleep(0.05)

            # Release Verify to finish
            verify_gate.set()
            await asyncio.wait_for(follow_task, timeout=5.0)
            resp_verify = await asyncio.wait_for(verify_http, timeout=5.0)
            assert resp_verify.status_code == 200

            assert any(
                e["event_type"] == "VerifyFinished" and e.get("status") == "passed"
                for e in live_evs
            )
            info_after = (await client.get(f"/api/sessions/{sid}")).json()
            assert info_after["status"] == "idle"

            # Part B: Reset during Verify stops it cleanly
            verify_started.clear()
            verify_gate.clear()
            verify_cancelled_flag["cancelled"] = False

            verify_http_2 = asyncio.create_task(
                client.post(f"/api/sessions/{sid}/verify")
            )
            await asyncio.wait_for(verify_started.wait(), timeout=5.0)
            reset_resp = await client.post(f"/api/sessions/{sid}/reset")
            assert reset_resp.status_code == 200
            assert reset_resp.json()["status"] == "idle"
            assert verify_cancelled_flag["cancelled"] is True
            with suppress(Exception):
                await asyncio.wait_for(verify_http_2, timeout=5.0)

            # Part C: Delete during Verify stops it cleanly
            verify_started.clear()
            verify_gate.clear()
            verify_cancelled_flag["cancelled"] = False

            verify_http_3 = asyncio.create_task(
                client.post(f"/api/sessions/{sid}/verify")
            )
            await asyncio.wait_for(verify_started.wait(), timeout=5.0)
            del_resp = await client.delete(f"/api/sessions/{sid}")
            assert del_resp.status_code == 200
            assert verify_cancelled_flag["cancelled"] is True
            with suppress(Exception):
                await asyncio.wait_for(verify_http_3, timeout=5.0)

    try:
        asyncio.run(_run())
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


async def _collect(runner: HarnessRunner, prompt: str) -> list[Any]:
    return [ev async for ev in runner.run_turn(prompt)]
