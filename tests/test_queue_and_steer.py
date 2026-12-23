"""Tests for Track 2 Route B — B7: Queued messages & turn steering."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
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
from maverick_harness.harness.runner import repair_dangling_tool_calls
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app

AUTH_TOKEN = "test-b7-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


def _assert_no_dangling_tool_calls(messages: list[ModelMessage]) -> None:
    """Verify every ToolCallPart in any ModelResponse has a matching ToolReturnPart in the next ModelRequest."""
    for idx, msg in enumerate(messages):
        if not isinstance(msg, ModelResponse):
            continue
        call_ids = [p.tool_call_id for p in msg.parts if isinstance(p, ToolCallPart)]
        if not call_ids:
            continue
        assert idx + 1 < len(messages), f"Dangling tool calls at end: {call_ids}"
        nxt = messages[idx + 1]
        assert isinstance(nxt, ModelRequest), (
            f"Expected ModelRequest after tool calls {call_ids}, got {type(nxt).__name__}"
        )
        returned_ids = {
            p.tool_call_id for p in nxt.parts if isinstance(p, ToolReturnPart)
        }
        missing = [cid for cid in call_ids if cid not in returned_ids]
        assert not missing, f"Missing ToolReturnPart for tool_call_id(s): {missing}"


def test_repair_dangling_tool_calls_fills_missing_results_and_handles_empty_interrupted_request() -> (
    None
):
    # Case 1: trailing ModelResponse with unanswered tool call
    msgs_trailing: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="hi")]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="run_bash", args={}, tool_call_id="c1")]
        ),
    ]
    fixed1 = repair_dangling_tool_calls(msgs_trailing)
    _assert_no_dangling_tool_calls(fixed1)
    assert isinstance(fixed1[-1], ModelRequest)
    ret1 = fixed1[-1].parts[0]
    assert isinstance(ret1, ToolReturnPart)
    assert ret1.tool_call_id == "c1"
    assert ret1.outcome == "interrupted"
    assert "Cancelled" in str(ret1.content)

    # Case 2: pydantic-ai interrupted empty ModelRequest + one completed parallel tool
    done_part = ToolReturnPart(
        tool_name="read_file", content="file contents", tool_call_id="c1"
    )
    msgs_interrupted: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="parallel")]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name="read_file", args={}, tool_call_id="c1"),
                ToolCallPart(tool_name="run_bash", args={}, tool_call_id="c2"),
            ]
        ),
        ModelRequest(parts=[]),
    ]
    fixed2 = repair_dangling_tool_calls(
        msgs_interrupted, completed_returns={"c1": done_part}
    )
    _assert_no_dangling_tool_calls(fixed2)
    assert isinstance(fixed2[-1], ModelRequest)
    by_id = {
        p.tool_call_id: p for p in fixed2[-1].parts if isinstance(p, ToolReturnPart)
    }
    assert by_id["c1"].content == "file contents"
    assert by_id["c2"].outcome == "interrupted"


def test_local_sandbox_cancel_running_kills_process_group(tmp_path: Path) -> None:
    sb = LocalSandbox(workspace_root=tmp_path)
    pid_file = tmp_path / "sleep.pid"
    result_holder: list[Any] = []

    def _run() -> None:
        result_holder.append(
            sb.run(f"echo $$ > {pid_file.name}; exec sleep 60", timeout_seconds=30)
        )

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    deadline = time.monotonic() + 20.0
    while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
        assert time.monotonic() < deadline, "sleep subprocess never wrote its PID"
        time.sleep(0.02)

    pid = int(pid_file.read_text(encoding="utf-8").strip())
    os.kill(pid, 0)  # Alive before cancel

    started = time.monotonic()
    assert sb.cancel_running() is True
    t.join(timeout=10.0)
    assert not t.is_alive(), "sandbox.run did not exit promptly after cancel_running"
    assert time.monotonic() - started < 10.0

    assert len(result_holder) == 1
    assert result_holder[0].exit_code == 137
    assert "cancelled" in result_holder[0].stderr.lower()

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def _collect_sse_events(resp: httpx.Response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async for line in resp.aiter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def test_queued_messages_run_in_fifo_order_and_support_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_queued_messages_impl(tmp_path, monkeypatch))


async def _test_queued_messages_impl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    executed_prompts: list[str] = []

    async def _ordered_model(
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
        executed_prompts.append(last_user)
        if last_user == "First":
            first_started.set()
            await release_first.wait()
        return ModelResponse(parts=[TextPart(content=f"reply:{last_user}")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_ordered_model),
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
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
    ) as client:
        sid = (
            await client.post("/api/sessions", json={"workspace_root": str(tmp_path)})
        ).json()["session_id"]

        stream_events: list[dict[str, Any]] = []

        async def _stream_first() -> None:
            async with client.stream(
                "POST", f"/api/sessions/{sid}/turns", json={"prompt": "First"}
            ) as resp:
                assert resp.status_code == 200
                stream_events.extend(await _collect_sse_events(resp))

        stream_task = asyncio.create_task(_stream_first())
        await asyncio.wait_for(first_started.wait(), timeout=20.0)

        # Queue three prompts while First is running, then delete the middle one
        q1 = (
            await client.post(f"/api/sessions/{sid}/queue", json={"prompt": "Second"})
        ).json()
        q2 = (
            await client.post(f"/api/sessions/{sid}/queue", json={"prompt": "Drop me"})
        ).json()
        q3 = (
            await client.post(f"/api/sessions/{sid}/queue", json={"prompt": "Third"})
        ).json()
        assert q1["status"] == "queued"
        assert [item["prompt"] for item in q3["queued"]] == [
            "Second",
            "Drop me",
            "Third",
        ]

        del_resp = await client.delete(f"/api/sessions/{sid}/queue/{q2['queue_id']}")
        assert del_resp.status_code == 200
        assert [item["prompt"] for item in del_resp.json()["queued"]] == [
            "Second",
            "Third",
        ]

        # Let First finish and drain the queue in FIFO order
        release_first.set()
        await asyncio.wait_for(stream_task, timeout=20.0)

        assert executed_prompts == ["First", "Second", "Third"]
        replies = [
            ev["text"]
            for ev in stream_events
            if ev.get("event_type") == "AssistantReply"
        ]
        assert replies == ["reply:First", "reply:Second", "reply:Third"]

        sessions_list = (await client.get("/api/sessions")).json()
        info = next(s for s in sessions_list if s["session_id"] == sid)
        assert info["status"] == "idle"
        assert info["turns"] == 3
        assert info["queued_prompts"] == []
        assert (await client.get(f"/api/sessions/{sid}/queue")).json() == {"queued": []}


def test_steer_during_run_bash_kills_process_and_repairs_dangling_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_steer_impl(tmp_path, monkeypatch))


async def _test_steer_impl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = tmp_path / "steered_sleep.pid"
    seen_histories_on_steer: list[list[ModelMessage]] = []

    async def _steering_model(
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

        if last_user == "Run slow bash":
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={
                            "command": f"echo $$ > {pid_file.name}; exec sleep 60",
                            "timeout_seconds": 30,
                        },
                        tool_call_id="call_slow_bash_1",
                    )
                ]
            )

        # Steered turn: verify every prior ToolCallPart has a matching ToolReturnPart!
        seen_histories_on_steer.append(list(messages))
        _assert_no_dangling_tool_calls(list(messages))
        return ModelResponse(parts=[TextPart(content="Steered reply OK")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_steering_model),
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
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8420", headers=AUTH_HEADERS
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

        async def _stream_turn() -> None:
            async with client.stream(
                "POST",
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Run slow bash"},
            ) as resp:
                assert resp.status_code == 200
                stream_events.extend(await _collect_sse_events(resp))

        stream_task = asyncio.create_task(_stream_turn())

        # Wait until run_bash has actually spawned `sleep 60`
        deadline = time.monotonic() + 20.0
        while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
            assert time.monotonic() < deadline, "run_bash did not spawn sleep process"
            await asyncio.sleep(0.02)

        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)  # Process is genuinely running

        # Interrupt mid-command!
        t0 = time.monotonic()
        steer_resp = await client.post(
            f"/api/sessions/{sid}/interrupt",
            json={"prompt": "Never mind, give a quick answer"},
        )
        assert steer_resp.status_code == 200
        steer_body = steer_resp.json()
        assert steer_body["status"] == "interrupting"
        assert steer_body["killed_command"] is True

        await asyncio.wait_for(stream_task, timeout=20.0)
        assert time.monotonic() - t0 < 15.0

        # The long-running bash process must be dead
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

        # The steered turn saw the cancelled tool result and had ZERO dangling tool calls
        assert len(seen_histories_on_steer) == 1
        _assert_no_dangling_tool_calls(seen_histories_on_steer[0])
        tool_returns = [
            p
            for m in seen_histories_on_steer[0]
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart) and p.tool_call_id == "call_slow_bash_1"
        ]
        assert len(tool_returns) == 1
        assert "cancelled" in str(tool_returns[0].content).lower()

        # SSE stream recorded TurnStopped(reason="interrupted") followed by the new AssistantReply
        stopped_events = [
            ev for ev in stream_events if ev.get("event_type") == "TurnStopped"
        ]
        assert any(ev.get("reason") == "interrupted" for ev in stopped_events)
        replies = [
            ev["text"]
            for ev in stream_events
            if ev.get("event_type") == "AssistantReply"
        ]
        assert replies == ["Steered reply OK"]
