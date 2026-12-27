import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app

TEST_TOKEN = "test-secret-token"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _parse_sse(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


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
            (b"authorization", f"Bearer {TEST_TOKEN}".encode()),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8420),
    }
    task = asyncio.create_task(app(scope, receive, send))
    try:
        while (chunk := await chunks.get()) is not None:
            for ev in _parse_sse(chunk):
                yield ev
    finally:
        done_ev.set()
        await task


def test_server_security_auth_cors_dns_rebinding_and_auto_approve_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    eval_file = tmp_path / "suite.json"
    eval_file.write_text(
        json.dumps([{"id": "c1", "prompt": "hi", "verify_command": "echo hi"}]),
        encoding="utf-8",
    )

    app = create_app(
        traces_dir=tmp_path / "traces",
        api_token=TEST_TOKEN,
        allowed_origins=["http://localhost:5173"],
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    assert client.get("/api/health").status_code == 401
    assert (
        client.get("/api/health", headers={"Authorization": "Bearer wrong"}).status_code
        == 401
    )
    health = client.get("/api/health", headers=AUTH_HEADERS)
    assert health.status_code == 200
    assert "workspace" not in health.json()

    bad_cors = client.options(
        "/api/sessions",
        headers={
            "Origin": "https://anything-at-all.lovable.app",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in bad_cors.headers

    good_cors = client.options(
        "/api/sessions",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert (
        good_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"
    )

    rebind = client.get(
        "/api/health", headers={**AUTH_HEADERS, "Host": "evil.example.com:8420"}
    )
    assert rebind.status_code == 403

    assert (
        client.post(
            "/api/sessions",
            headers=AUTH_HEADERS,
            json={"agent_name": "build", "auto_approve": True},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/swarm/run",
            headers=AUTH_HEADERS,
            json={
                "tasks": [{"id": "t1", "prompt": "hi"}],
                "auto_approve": True,
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/evals/run",
            headers=AUTH_HEADERS,
            json={"eval_file": "suite.json"},
        ).status_code
        == 403
    )


def test_async_gate_offloads_sync_tools_without_blocking_event_loop() -> None:
    import threading

    policy = PermissionPolicy(auto_approve=False)

    async def always_approve(_name: str, _args: dict[str, Any]) -> bool:
        return True

    both_entered = threading.Barrier(2, timeout=5.0)
    release_tools = threading.Event()

    def slow_tool(label: str) -> str:
        # Both calls must enter concurrently in worker threads to pass the barrier.
        both_entered.wait()
        assert release_tools.wait(timeout=5.0), "Event loop never released sync tools"
        return label

    wrapped = wrap_tool_with_permission(slow_tool, policy, always_approve)

    async def _run() -> tuple[list[str], int]:
        ticks = 0
        stop = False

        async def ticker() -> None:
            nonlocal ticks
            while not stop:
                ticks += 1
                if ticks >= 5:
                    release_tools.set()
                await asyncio.sleep(0.01)

        tick_task = asyncio.create_task(ticker())
        try:
            results = await asyncio.wait_for(
                asyncio.gather(wrapped(label="A"), wrapped(label="B")),
                timeout=5.0,
            )
        finally:
            release_tools.set()
            stop = True
            await tick_task
        return list(results), ticks

    results, ticks = asyncio.run(_run())
    assert results == ["A", "B"]
    assert ticks >= 5, f"Event loop starved during tool execution (ticks={ticks})"


def test_server_sessions_switch_model_switch_agent_and_sse_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    created_agents: list[CodingAgent] = []
    closed_agents: list[str] = []

    def fake_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        agent = CodingAgent(
            model_spec=kwargs["model_spec"],
            max_steps=kwargs.get("max_steps_override") or 25,
            tools=[],
            system_prompt="Be brief.",
            policy=kwargs.get("policy"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            agent_name=agent_name,
        )
        orig_close = agent.close

        def tracked_close() -> None:
            closed_agents.append(agent.agent_name)
            orig_close()

        agent.close = tracked_close  # type: ignore[method-assign]
        created_agents.append(agent)
        return agent

    app = create_app(
        traces_dir=tmp_path / "traces",
        agent_builder=fake_builder,
        api_token=TEST_TOKEN,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    res = client.post(
        "/api/sessions",
        headers=AUTH_HEADERS,
        json={
            "agent_name": "build",
            "model_spec": "openai:gpt-6.2-sol",
            "max_steps": 42,
        },
    )
    assert res.status_code == 200
    sid = res.json()["session_id"]

    assert (
        client.patch(
            f"/api/sessions/{sid}", headers=AUTH_HEADERS, json={"auto_approve": True}
        ).status_code
        == 403
    )

    agent = created_agents[0]
    agent.message_history = [
        ModelResponse(parts=[ThinkingPart(content="t"), TextPart(content="prev")])
    ]
    patch_res = client.patch(
        f"/api/sessions/{sid}",
        headers=AUTH_HEADERS,
        json={"model_spec": "ollama:qwen3-coder"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["model_spec"] == "ollama:qwen3-coder"
    assert patch_res.json()["stripped_parts"] == 1

    sw_res = client.patch(
        f"/api/sessions/{sid}", headers=AUTH_HEADERS, json={"agent_name": "explore"}
    )
    assert sw_res.status_code == 200
    assert sw_res.json()["agent_name"] == "explore"
    assert created_agents[-1].max_steps == 42
    assert "build" in closed_agents

    created_agents[-1]._agent.model = FunctionModel(
        lambda _m, _i: ModelResponse(parts=[TextPart(content="Hello from UI!")])
    )
    sse_res = client.post(
        f"/api/sessions/{sid}/turns", headers=AUTH_HEADERS, json={"prompt": "Say hello"}
    )
    assert sse_res.status_code == 200
    events = _parse_sse(sse_res.text)
    assert events[0]["event_type"] == "TurnStarted"
    assert events[0]["model_spec"] == "ollama:qwen3-coder"
    assert events[-1]["event_type"] == "AssistantReply"
    assert events[-1]["text"] == "Hello from UI!"

    assert (
        client.post(f"/api/sessions/{sid}/compact", headers=AUTH_HEADERS).status_code
        == 200
    )

    # /events requires auth, returns 404 for unknown, records ModelSwitched/Turn/Compact
    assert client.get(f"/api/sessions/{sid}/events").status_code == 401
    assert (
        client.get("/api/sessions/nope/events", headers=AUTH_HEADERS).status_code == 404
    )
    ev_types = [
        e["event_type"]
        for e in client.get(f"/api/sessions/{sid}/events", headers=AUTH_HEADERS).json()
    ]
    assert "ModelSwitched" in ev_types
    assert "TurnStarted" in ev_types
    assert "AssistantReply" in ev_types
    assert "ContextCompacted" in ev_types

    # /reset clears events and zeroes token/request counters
    reset_info = client.post(f"/api/sessions/{sid}/reset", headers=AUTH_HEADERS).json()
    assert reset_info["turns"] == 0
    assert reset_info["input_tokens"] == 0
    assert reset_info["output_tokens"] == 0
    assert reset_info["requests"] == 0
    assert client.get(f"/api/sessions/{sid}/events", headers=AUTH_HEADERS).json() == []

    assert (
        client.delete(f"/api/sessions/{sid}", headers=AUTH_HEADERS).status_code == 200
    )


def test_server_async_approval_conflict_and_trace_analyzer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def fake_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        def write_note(text: str) -> str:
            """Write a note."""
            (tmp_path / "note.txt").write_text(text, encoding="utf-8")
            return f"Saved: {text}"

        agent = CodingAgent(
            model_spec=kwargs["model_spec"],
            tools=[write_note],
            system_prompt="Call write_note.",
            policy=kwargs.get("policy"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            agent_name=agent_name,
        )
        step = 0

        def model_fn(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_note",
                            args={"text": "approved!"},
                            tool_call_id="c1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Note saved.")])

        agent._agent.model = FunctionModel(model_fn)
        return agent

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    (traces_dir / "sample.jsonl").write_text(
        json.dumps({"event_type": "TurnStarted", "prompt": "hi", "agent_name": "build"})
        + "\n"
        + json.dumps({"event_type": "AssistantReply", "text": "done"})
        + "\n",
        encoding="utf-8",
    )

    app = create_app(
        traces_dir=traces_dir, agent_builder=fake_builder, api_token=TEST_TOKEN
    )

    async def _run() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            traces_resp = await client.get("/api/traces")
            assert traces_resp.json()[0]["name"] == "sample.jsonl"
            analyzed = (await client.get("/api/traces/sample.jsonl/analyze")).json()
            assert analyzed["analysis"]["failure_kind"] == "ok"

            create_resp = await client.post(
                "/api/sessions",
                json={"agent_name": "build", "model_spec": "openai:gpt-6.2-sol"},
            )
            sid = create_resp.json()["session_id"]

            events_collected: list[dict[str, Any]] = []
            async for ev in _stream_sse_asgi(
                app, f"/api/sessions/{sid}/turns", {"prompt": "Save a note"}
            ):
                events_collected.append(ev)
                if ev["event_type"] == "ApprovalRequired":
                    dup = await client.post(
                        f"/api/sessions/{sid}/turns", json={"prompt": "overlap"}
                    )
                    assert dup.status_code == 409

                    cid = ev["call_id"]
                    blocked = await client.post(
                        f"/api/sessions/{sid}/approvals/{cid}",
                        json={"decision": "allow_session"},
                    )
                    assert blocked.status_code == 403

                    appr = await client.post(
                        f"/api/sessions/{sid}/approvals/{cid}",
                        json={"decision": "allow"},
                    )
                    assert appr.status_code == 200

            saved = (await client.get(f"/api/sessions/{sid}/events")).json()
            saved_types = [e["event_type"] for e in saved]
            assert "ApprovalRequired" in saved_types
            assert "ApprovalResolved" in saved_types
            return events_collected

    events = asyncio.run(_run())
    assert any(e["event_type"] == "ApprovalRequired" for e in events)
    assert any(e["event_type"] == "AssistantReply" for e in events)
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "approved!"


def test_server_disconnect_during_approval_records_deny_and_turn_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    def fake_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        def write_note(text: str) -> str:
            """Write a note."""
            return f"Saved: {text}"

        agent = CodingAgent(
            model_spec=kwargs["model_spec"],
            tools=[write_note],
            system_prompt="Call write_note.",
            policy=kwargs.get("policy"),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            agent_name=agent_name,
        )
        agent._agent.model = FunctionModel(
            lambda _m, _i: ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_note",
                        args={"text": "cancelled"},
                        tool_call_id="c-cancel",
                    )
                ]
            )
        )
        return agent

    app = create_app(agent_builder=fake_builder, api_token=TEST_TOKEN)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={"agent_name": "build", "model_spec": "openai:gpt-6.2-sol"},
                )
            ).json()["session_id"]

            stale_call_id = ""
            async for ev in _stream_sse_asgi(
                app, f"/api/sessions/{sid}/turns", {"prompt": "Save a note"}
            ):
                if ev["event_type"] == "ApprovalRequired":
                    stale_call_id = ev["call_id"]
                    break  # Simulate client disconnect / page reload

            # F146: disconnecting keeps the pending approval alive until explicitly stopped.
            await asyncio.sleep(0.05)
            sessions_list = (await client.get("/api/sessions")).json()
            assert sessions_list[0]["status"] == "awaiting_approval"

            # Explicit Stop (/cancel) cancels the pending approval and transitions to idle.
            cancel_res = await client.post(f"/api/sessions/{sid}/cancel")
            assert cancel_res.status_code == 200

            deadline = time.monotonic() + 20.0
            sessions_list = (await client.get("/api/sessions")).json()
            while sessions_list[0]["status"] != "idle" and time.monotonic() < deadline:
                await asyncio.sleep(0.025)
                sessions_list = (await client.get("/api/sessions")).json()
            assert sessions_list[0]["status"] == "idle"

            saved = (await client.get(f"/api/sessions/{sid}/events")).json()
            resolved = [e for e in saved if e["event_type"] == "ApprovalResolved"]
            assert len(resolved) == 1
            assert resolved[0]["call_id"] == stale_call_id
            assert resolved[0]["decision"] == "deny"
            assert any(e["event_type"] == "TurnStopped" for e in saved)

            stale_res = await client.post(
                f"/api/sessions/{sid}/approvals/{stale_call_id}",
                json={"decision": "allow"},
            )
            assert stale_res.status_code == 404

    asyncio.run(_run())
