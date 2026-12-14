"""Tests for turn elapsed duration (`duration_ms`) and TUI duration formatting."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.events import AssistantReply, RunError
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import format_duration

AUTH_TOKEN = "test-timer-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "0.0s"),
        (450, "0.5s"),
        (4200, "4.2s"),
        (60_000, "1m 0s"),
        (72_400, "1m 12s"),
        (119_900, "2m 0s"),
    ],
)
def test_tui_format_duration(ms: int, expected: str) -> None:
    assert format_duration(ms) == expected


def test_runner_records_duration_ms_and_tokens_on_reply_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _slow_ok(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        await asyncio.sleep(0.06)
        return ModelResponse(
            parts=[TextPart(content="hello")],
            usage=RequestUsage(input_tokens=123, output_tokens=45),
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_slow_ok),
    )

    agent = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        policy=PermissionPolicy(mode="supervised"),
        workspace_root=tmp_path,
    )
    runner = HarnessRunner(agent)

    async def _collect(prompt: str) -> list[Any]:
        return [ev async for ev in runner.run_turn(prompt)]

    events = asyncio.run(_collect("hi"))
    reply = next(ev for ev in events if isinstance(ev, AssistantReply))
    assert reply.duration_ms >= 50
    assert reply.input_tokens == 123
    assert reply.output_tokens == 45

    async def _slow_fail(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        await asyncio.sleep(0.06)
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_slow_fail),
    )
    agent2 = CodingAgent(
        model_spec="openai:gpt-6.1-terra",
        policy=PermissionPolicy(mode="supervised"),
        workspace_root=tmp_path,
    )
    runner2 = HarnessRunner(agent2)

    async def _collect2(prompt: str) -> list[Any]:
        return [ev async for ev in runner2.run_turn(prompt)]

    err_events = asyncio.run(_collect2("fail"))
    err = next(ev for ev in err_events if isinstance(ev, RunError))
    assert err.duration_ms >= 50
    assert "boom" in err.message


def test_server_streams_and_persists_duration_ms_on_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    async def _slow_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        await asyncio.sleep(0.06)
        return ModelResponse(
            parts=[TextPart(content="timed reply")],
            usage=RequestUsage(input_tokens=200, output_tokens=50),
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_slow_model),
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
        default_workspace_root=ws,
        sessions_db_path=tmp_path / ".maverick" / "sessions.db",
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            sid = client.post(
                "/api/sessions",
                headers=AUTH_HEADERS,
                json={"workspace_root": str(ws)},
            ).json()["session_id"]

            resp = client.post(
                f"/api/sessions/{sid}/turns",
                headers=AUTH_HEADERS,
                json={"prompt": "ping"},
            )
            assert resp.status_code == 200
            streamed = [
                json.loads(line[6:])
                for line in resp.text.splitlines()
                if line.startswith("data: ")
            ]
            reply_ev = next(
                ev for ev in streamed if ev.get("event_type") == "AssistantReply"
            )
            assert reply_ev["duration_ms"] >= 50
            assert reply_ev["input_tokens"] == 200
            assert reply_ev["output_tokens"] == 50

            persisted = client.get(
                f"/api/sessions/{sid}/events", headers=AUTH_HEADERS
            ).json()
            persisted_reply = next(
                ev for ev in persisted if ev.get("event_type") == "AssistantReply"
            )
            assert persisted_reply["duration_ms"] == reply_ev["duration_ms"]
    finally:
        app.state.session_store.close()
