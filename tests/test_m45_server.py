"""Tests for M45 Phase 2: Server /steer (non-cancelling), /interrupt, /cancel, /queue, /health."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.context.compaction import is_date_note
from maverick_harness.server.app import create_app


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "base.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


async def _collect_sse(resp: httpx.Response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for line in resp.aiter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    out: list[str] = []
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if (
                    isinstance(p, UserPromptPart)
                    and isinstance(p.content, str)
                    and not is_date_note(p.content)
                ):
                    out.append(p.content)
    return out


def test_server_health_reports_steer_and_interrupt_capabilities(tmp_path: Path) -> None:
    app = create_app(
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_sessions=False,
        mcp_enabled=False,
    )

    async def _run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8420",
            headers={"Authorization": f"Bearer {app.state.api_token}"},
        ) as client:
            resp = await client.get("/api/health")
            assert resp.status_code == 200
            return resp.json()

    try:
        body = asyncio.run(_run())
        caps = body["capabilities"]
        assert caps["steer"] is True
        assert caps["interrupt"] is True
        assert caps["interaction"] is True
        assert caps["plan_mode"] is True
        assert caps["sleep"] is True
    finally:
        app.state.session_store.close()


def test_server_steer_does_not_cancel_command_and_is_backwards_compatible(
    tmp_path: Path,
) -> None:
    """POST /steer adds the message without killing run_bash and returns 0.11.0-compatible keys."""
    started = tmp_path / "started.txt"
    finished = tmp_path / "finished.txt"
    seen_texts: list[list[str]] = []
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_texts.append(_user_texts(messages))
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={
                            "command": f"echo go > {started} && sleep 0.25 && echo done > {finished}"
                        },
                        tool_call_id="b-slow",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Finished with steer.")])

    app = create_app(
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_sessions=False,
        mcp_enabled=False,
        allow_api_auto_approve=True,
    )

    async def _run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        transport = httpx.ASGITransport(app=app)
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers={"Authorization": f"Bearer {app.state.api_token}"},
            ) as client:
                sid = (
                    await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(tmp_path),
                            "permission_mode": "full_access",
                            "auto_approve": True,
                        },
                    )
                ).json()["session_id"]

                stream_events: list[dict[str, Any]] = []

                async def _stream() -> None:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "Run build"},
                    ) as resp:
                        assert resp.status_code == 200
                        stream_events.extend(await _collect_sse(resp))

                t = asyncio.create_task(_stream())
                deadline = time.monotonic() + 10.0
                while not started.exists():
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.01)

                steer_resp = await client.post(
                    f"/api/sessions/{sid}/steer",
                    json={"prompt": "Keep output brief"},
                )
                assert steer_resp.status_code == 200
                steer_body = steer_resp.json()
                await asyncio.wait_for(t, timeout=15.0)
                return steer_body, stream_events

    try:
        steer_body, stream_events = asyncio.run(_run())
        # Backwards-compatible shape for v0.11.0 extension + new fields
        assert steer_body["status"] == "steering"
        assert steer_body["killed_command"] is False
        assert steer_body["steer_id"]
        assert steer_body["queue_id"] == steer_body["steer_id"]
        assert isinstance(steer_body["queued"], list)
        # Command completed intact (NOT cancelled)
        assert finished.read_text(encoding="utf-8").strip() == "done"
        assert not any(ev.get("event_type") == "TurnStopped" for ev in stream_events)
        assert any(ev.get("event_type") == "SteerQueued" for ev in stream_events)
        assert any(ev.get("event_type") == "SteerDelivered" for ev in stream_events)
        replies = [
            ev["text"]
            for ev in stream_events
            if ev.get("event_type") == "AssistantReply"
        ]
        assert replies == ["Finished with steer."]
        assert "Keep output brief" in seen_texts[1]
    finally:
        app.state.session_store.close()


def test_server_stop_returns_waiting_steers_and_queue_in_order_and_runs_nothing(
    tmp_path: Path,
) -> None:
    """POST /cancel returns waiting steers then queued messages in order and runs nothing."""
    pid_file = tmp_path / "sleep.pid"
    calls = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_bash",
                    args={"command": f"echo $$ > {pid_file}; exec sleep 60"},
                    tool_call_id=f"sleep-{calls}",
                )
            ]
        )

    app = create_app(
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_sessions=False,
        mcp_enabled=False,
        allow_api_auto_approve=True,
    )

    async def _run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        transport = httpx.ASGITransport(app=app)
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers={"Authorization": f"Bearer {app.state.api_token}"},
            ) as client:
                sid = (
                    await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(tmp_path),
                            "permission_mode": "full_access",
                            "auto_approve": True,
                        },
                    )
                ).json()["session_id"]

                stream_events: list[dict[str, Any]] = []

                async def _stream() -> None:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "Start slow"},
                    ) as resp:
                        stream_events.extend(await _collect_sse(resp))

                t = asyncio.create_task(_stream())
                deadline = time.monotonic() + 10.0
                while (
                    not pid_file.exists()
                    or not pid_file.read_text(encoding="utf-8").strip()
                ):
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.02)

                r_s1 = await client.post(
                    f"/api/sessions/{sid}/steer", json={"prompt": "steer one"}
                )
                assert r_s1.status_code == 200
                r_q1 = await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": "queue one"}
                )
                assert r_q1.status_code == 200
                r_q2 = await client.post(
                    f"/api/sessions/{sid}/queue", json={"prompt": "queue two"}
                )
                assert r_q2.status_code == 200

                cancel_resp = await client.post(f"/api/sessions/{sid}/cancel")
                assert cancel_resp.status_code == 200
                cancel_body = cancel_resp.json()
                await asyncio.wait_for(t, timeout=15.0)
                return cancel_body, stream_events

    try:
        cancel_body, stream_events = asyncio.run(_run())
        assert cancel_body["status"] == "cancelled"
        assert cancel_body["returned_messages"] == [
            "steer one",
            "queue one",
            "queue two",
        ]
        assert cancel_body["queued"] == []
        assert cancel_body["pending_steers"] == []
        # Nothing ran after cancel
        assert calls == 1
        assert not any(ev.get("event_type") == "AssistantReply" for ev in stream_events)
        stopped = [ev for ev in stream_events if ev.get("event_type") == "TurnStopped"]
        assert stopped
        assert stopped[-1]["returned_messages"] == [
            "steer one",
            "queue one",
            "queue two",
        ]
        # Process was killed
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        try:
            os.kill(pid, 0)
            raise AssertionError("Expected sleep process to be dead after cancel")
        except ProcessLookupError:
            pass
    finally:
        app.state.session_store.close()


def test_server_queue_runs_separate_turns_with_independent_undo_checkpoints(
    tmp_path: Path,
) -> None:
    """Two queued messages run as separate turns; reverting turn 3 leaves turn 2 intact."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    started = repo / "t1_started.txt"

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        prompts = _user_texts(messages)
        last = prompts[-1] if prompts else ""
        # Check if we already ran the tool for this turn
        last_msg = messages[-1]
        has_tool_ret = isinstance(last_msg, ModelRequest) and any(
            getattr(p, "part_kind", "") == "tool-return" for p in last_msg.parts
        )
        if last == "Turn 1" and not has_tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": f"echo 1 > {started} && sleep 0.25"},
                        tool_call_id="c-t1",
                    )
                ]
            )
        if last == "Queue A" and not has_tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "a.txt", "content": "from-A\n"},
                        tool_call_id="c-qa",
                    )
                ]
            )
        if last == "Queue B" and not has_tool_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "b.txt", "content": "from-B\n"},
                        tool_call_id="c-qb",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=f"Done: {last}")])

    app = create_app(
        default_workspace_root=repo,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_sessions=False,
        mcp_enabled=False,
        allow_api_auto_approve=True,
    )

    async def _run() -> tuple[list[dict[str, Any]], list[int]]:
        transport = httpx.ASGITransport(app=app)
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers={"Authorization": f"Bearer {app.state.api_token}"},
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

                stream_events: list[dict[str, Any]] = []

                async def _stream() -> None:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "Turn 1"},
                    ) as resp:
                        stream_events.extend(await _collect_sse(resp))

                t = asyncio.create_task(_stream())
                deadline = time.monotonic() + 10.0
                while not started.exists():
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.01)

                assert (
                    await client.post(
                        f"/api/sessions/{sid}/queue", json={"prompt": "Queue A"}
                    )
                ).status_code == 200
                assert (
                    await client.post(
                        f"/api/sessions/{sid}/queue", json={"prompt": "Queue B"}
                    )
                ).status_code == 200

                await asyncio.wait_for(t, timeout=20.0)
                cps = (await client.get(f"/api/sessions/{sid}/checkpoints")).json()
                turns = [c["turn"] for c in cps]

                assert (repo / "a.txt").read_text(encoding="utf-8") == "from-A\n"
                assert (repo / "b.txt").read_text(encoding="utf-8") == "from-B\n"

                # Revert Queue B (turn 3 -> checkpoint 2) and verify Queue A remains intact!
                rev = await client.post(
                    f"/api/sessions/{sid}/revert/2", json={"force": False}
                )
                assert rev.status_code == 200
                assert (repo / "a.txt").read_text(encoding="utf-8") == "from-A\n"
                assert not (repo / "b.txt").exists()
                return stream_events, turns

    try:
        stream_events, turns = asyncio.run(_run())
        replies = [
            ev["text"]
            for ev in stream_events
            if ev.get("event_type") == "AssistantReply"
        ]
        assert replies == ["Done: Turn 1", "Done: Queue A", "Done: Queue B"]
        assert turns == [0, 1, 2, 3]
    finally:
        app.state.session_store.close()


def test_server_run_error_returns_waiting_steers_in_returned_messages(
    tmp_path: Path,
) -> None:
    """When a turn ends in a model error, waiting/unconfirmed steers are returned in RunError.returned_messages."""
    marker = tmp_path / "err_cmd_started"
    calls = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={
                            "command": f"echo go > {marker} && sleep 0.35 && echo done"
                        },
                        tool_call_id="err-bash-1",
                    )
                ]
            )
        raise RuntimeError("boom after steer")

    app = create_app(
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        trace_sessions=False,
        mcp_enabled=False,
        api_token="tok",
        allow_api_auto_approve=True,
    )

    async def _run() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers={"Authorization": "Bearer tok"},
            ) as client:
                sid = (
                    await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(tmp_path),
                            "permission_mode": "full_access",
                            "auto_approve": True,
                        },
                    )
                ).json()["session_id"]

                stream_events: list[dict[str, Any]] = []

                async def _stream() -> None:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "Start"},
                    ) as resp:
                        stream_events.extend(await _collect_sse(resp))

                t = asyncio.create_task(_stream())
                deadline = time.monotonic() + 10.0
                while not marker.exists():
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.01)

                steer_resp = await client.post(
                    f"/api/sessions/{sid}/steer",
                    json={"prompt": "keep this steer on error"},
                )
                assert steer_resp.status_code == 200
                assert steer_resp.json()["status"] == "steering"

                await asyncio.wait_for(t, timeout=20.0)
                return stream_events

    try:
        events = asyncio.run(_run())
        err_evs = [ev for ev in events if ev.get("event_type") == "RunError"]
        assert len(err_evs) == 1
        assert err_evs[0].get("returned_messages") == ["keep this steer on error"]
    finally:
        app.state.session_store.close()


def test_server_steer_during_turn_wrapup_queues_instead_of_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the server is still wrapping up a turn after the runner finishes, /steer queues the message
    for the next turn rather than returning 'idle' while the session is still busy."""
    wrapup_entered = threading.Event()
    release_wrapup = threading.Event()
    wrapup_count = 0

    def _slow_index(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal wrapup_count
        wrapup_count += 1
        if wrapup_count == 1:
            wrapup_entered.set()
            release_wrapup.wait(timeout=10.0)
        return []

    monkeypatch.setattr(
        "maverick_harness.server.app.index_and_check_trace_safe",
        _slow_index,
    )

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        prompts = _user_texts(messages)
        return ModelResponse(parts=[TextPart(content=f"Reply:{prompts[-1]}")])

    app = create_app(
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        provenance_db_path=tmp_path / "prov.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        traces_dir=tmp_path / "traces",
        trace_sessions=True,
        mcp_enabled=False,
        api_token="tok",
        allow_api_auto_approve=True,
    )

    async def _run() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        transport = httpx.ASGITransport(app=app)
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers={"Authorization": "Bearer tok"},
            ) as client:
                sid = (
                    await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(tmp_path),
                            "permission_mode": "full_access",
                            "auto_approve": True,
                        },
                    )
                ).json()["session_id"]

                stream_events: list[dict[str, Any]] = []

                async def _stream() -> None:
                    async with client.stream(
                        "POST",
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "First"},
                    ) as resp:
                        stream_events.extend(await _collect_sse(resp))

                t = asyncio.create_task(_stream())
                deadline = time.monotonic() + 10.0
                while not wrapup_entered.is_set():
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.01)

                # Runner has finished, but session is still busy in post-turn wrap-up!
                during_wrapup = (
                    await client.post(
                        f"/api/sessions/{sid}/steer",
                        json={"prompt": "Arrived during wrap-up"},
                    )
                ).json()
                release_wrapup.set()
                await asyncio.wait_for(t, timeout=20.0)

                # Once truly idle, /steer returns "idle"
                when_idle = (
                    await client.post(
                        f"/api/sessions/{sid}/steer",
                        json={"prompt": "Now idle"},
                    )
                ).json()
                return during_wrapup, when_idle, stream_events

    try:
        during_wrapup, when_idle, events = asyncio.run(_run())
        assert during_wrapup["status"] == "queued"
        assert when_idle["status"] == "idle"
        replies = [
            ev["text"] for ev in events if ev.get("event_type") == "AssistantReply"
        ]
        assert replies == ["Reply:First", "Reply:Arrived during wrap-up"]
    finally:
        app.state.session_store.close()
