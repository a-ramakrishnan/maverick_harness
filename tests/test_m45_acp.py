"""M45 Phase 5 tests: Zed ACP mid-turn steer, late steer, busy slash commands, and Stop."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import acp
import pytest
from acp import schema as s
from acp.core import AgentSideConnection, ClientSideConnection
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
from maverick_harness.context.compaction import is_date_note
from maverick_harness.permissions.policy import PermissionPolicy


class _PipeWriteProtocol(asyncio.BaseProtocol):
    def __init__(self) -> None:
        self._paused = False
        self._drain_waiter: asyncio.Future[None] | None = None

    def pause_writing(self) -> None:
        self._paused = True

    def resume_writing(self) -> None:
        self._paused = False
        if self._drain_waiter is not None and not self._drain_waiter.done():
            self._drain_waiter.set_result(None)

    async def _drain_helper(self) -> None:
        if self._paused:
            loop = asyncio.get_running_loop()
            self._drain_waiter = loop.create_future()
            await self._drain_waiter


async def _make_pipe_stream_pair() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    loop = asyncio.get_running_loop()
    r_fd, w_fd = os.pipe()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(r_fd, "rb", 0)
    )
    w_proto = _PipeWriteProtocol()
    w_transport, _ = await loop.connect_write_pipe(
        lambda: w_proto, os.fdopen(w_fd, "wb", 0)
    )
    writer = asyncio.StreamWriter(w_transport, w_proto, None, loop)
    return reader, writer


class _InteractiveClient(acp.Client):
    """Recording ACP client with optional controllable permission gate."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_requests: list[tuple[str, Any]] = []
        self._perm_gate: asyncio.Event | None = None
        self._perm_started: asyncio.Event | None = None
        self._perm_option_id: str = "allow_once"

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        del kwargs
        self.updates.append((session_id, update))

    async def request_permission(
        self,
        options: list[s.PermissionOption],
        session_id: str,
        tool_call: s.ToolCallUpdate,
        **kwargs: Any,
    ) -> s.RequestPermissionResponse:
        del options, kwargs
        self.permission_requests.append((session_id, tool_call))
        if self._perm_started is not None:
            self._perm_started.set()
        if self._perm_gate is not None:
            await self._perm_gate.wait()
        return s.RequestPermissionResponse(
            outcome=s.AllowedOutcome(outcome="selected", option_id=self._perm_option_id)
        )

    def message_texts(self) -> list[str]:
        out: list[str] = []
        for _sid, upd in self.updates:
            if isinstance(upd, s.AgentMessageChunk) and isinstance(
                upd.content, s.TextContentBlock
            ):
                out.append(upd.content.text)
        return out

    def notices(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for _sid, upd in self.updates:
            if isinstance(upd, s.SessionUpdateNotice):
                out.append((upd.title or "", upd.description or ""))
        return out


async def _wire_acp_pair(
    agent: acp.Agent, client: acp.Client
) -> tuple[ClientSideConnection, AgentSideConnection]:
    c2a_reader, c2a_writer = await _make_pipe_stream_pair()
    a2c_reader, a2c_writer = await _make_pipe_stream_pair()
    agent_conn = AgentSideConnection(agent, a2c_writer, c2a_reader, listening=True)
    client_conn = acp.connect_to_agent(client, c2a_writer, a2c_reader)
    return client_conn, agent_conn


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    texts: list[str] = []
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if (
                    isinstance(p, UserPromptPart)
                    and isinstance(p.content, str)
                    and not is_date_note(p.content)
                ):
                    texts.append(p.content)
    return texts


def test_acp_steer_during_running_command_keeps_command_and_finishes_both_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second prompt while a command runs becomes a steer; both requests finish cleanly."""
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_prompts_per_step: list[list[str]] = []
    step = 0

    def stub_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_prompts_per_step.append(_user_texts(messages))
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={
                            "command": "python3 -c 'import time; time.sleep(0.35); print(\"cmd_ok\")'"
                        },
                        tool_call_id="tc_slow_1",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done with both tasks.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(stub_model),
    )

    def build_stub(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            agent_name=agent_name,
            policy=PermissionPolicy(
                auto_approve=True, workspace_root=kwargs.get("workspace_root")
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    async def run() -> None:
        agent = MelAcpAgent(
            default_model="test:stub",
            agent_builder=build_stub,
            acp_db_path=tmp_path / "acp.db",
            trace_sessions=False,
        )
        client = _InteractiveClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            sid = sess_resp.session_id

            p1 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="Run the check")],
                )
            )
            # Wait until the tool call starts running.
            for _ in range(80):
                if any(isinstance(upd, s.ToolCallStart) for _s, upd in client.updates):
                    break
                await asyncio.sleep(0.02)

            p2 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[
                        s.TextContentBlock(type="text", text="Also add a summary line")
                    ],
                )
            )

            r1, r2 = await asyncio.wait_for(asyncio.gather(p1, p2), timeout=15.0)
            assert r1.stop_reason == "end_turn"
            assert r2.stop_reason == "end_turn"

            # Tool finished successfully (command was NOT cancelled).
            tool_done = [
                upd
                for _s, upd in client.updates
                if isinstance(upd, s.ToolCallProgress)
                and upd.tool_call_id == "tc_slow_1"
            ]
            assert tool_done
            assert tool_done[-1].status == "completed"
            assert "cmd_ok" in (tool_done[-1].raw_output or "")

            # Step 2 received the mid-turn steer message.
            assert len(seen_prompts_per_step) >= 2
            assert any(
                "Also add a summary line" in t for t in seen_prompts_per_step[-1]
            )

            # SteerQueued and SteerDelivered notices were emitted.
            notice_titles = [t for t, _d in client.notices()]
            assert "Steer queued" in notice_titles
            assert "Steer delivered" in notice_titles
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(run())


def test_acp_steer_during_open_approval_does_not_answer_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steer arriving while an approval is open must not resolve it; it arrives afterwards."""
    ws = tmp_path / "ws"
    ws.mkdir()

    seen_after_tool: list[str] = []
    step = 0

    def stub_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "out.txt", "content": "hello\n"},
                        tool_call_id="tc_write_1",
                    )
                ]
            )
        seen_after_tool.extend(_user_texts(messages))
        return ModelResponse(parts=[TextPart(content="Written and steered.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(stub_model),
    )

    def build_stub(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            agent_name=agent_name,
            policy=kwargs["policy"],
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    async def run() -> None:
        agent = MelAcpAgent(
            default_model="test:stub",
            agent_builder=build_stub,
            acp_db_path=tmp_path / "acp.db",
            trace_sessions=False,
        )
        client = _InteractiveClient()
        client._perm_started = asyncio.Event()
        client._perm_gate = asyncio.Event()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            sid = sess_resp.session_id

            p1 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="Create out.txt")],
                )
            )
            await asyncio.wait_for(client._perm_started.wait(), timeout=10.0)
            assert len(client.permission_requests) == 1

            # Send a steer while the approval prompt is still open!
            p2 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[
                        s.TextContentBlock(
                            type="text", text="Mention the file path at the end"
                        )
                    ],
                )
            )
            await asyncio.sleep(0.15)
            # Neither request finished and the file was NOT written yet (approval still open).
            assert not p1.done()
            assert not p2.done()
            assert not (ws / "out.txt").exists()

            # Now approve the file write; both turn and steer should complete cleanly.
            client._perm_gate.set()
            r1, r2 = await asyncio.wait_for(asyncio.gather(p1, p2), timeout=15.0)
            assert r1.stop_reason == "end_turn"
            assert r2.stop_reason == "end_turn"
            assert (ws / "out.txt").read_text(encoding="utf-8") == "hello\n"
            assert any("Mention the file path at the end" in t for t in seen_after_tool)
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(run())


def test_acp_busy_slash_commands_allow_only_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While Mel is busy, /status runs immediately; other slash commands return a short hint."""
    ws = tmp_path / "ws"
    ws.mkdir()

    turn_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async def slow_model(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        del messages
        turn_started.set()
        await allow_finish.wait()
        return ModelResponse(parts=[TextPart(content="Finished slow turn.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(slow_model),
    )

    def build_stub(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            agent_name=agent_name,
            policy=kwargs["policy"],
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    async def run() -> None:
        agent = MelAcpAgent(
            default_model="test:stub",
            agent_builder=build_stub,
            acp_db_path=tmp_path / "acp.db",
            trace_sessions=False,
        )
        client = _InteractiveClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            sid = sess_resp.session_id

            p1 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="Start slow task")],
                )
            )
            await asyncio.wait_for(turn_started.wait(), timeout=10.0)

            # /status works immediately while busy.
            r_status = await asyncio.wait_for(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="/status")],
                ),
                timeout=5.0,
            )
            assert r_status.stop_reason == "end_turn"
            assert any("Agent: build" in m for m in client.message_texts())

            # /compact while busy shows a short hint instead of compacting or erroring.
            r_compact = await asyncio.wait_for(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="/compact")],
                ),
                timeout=5.0,
            )
            assert r_compact.stop_reason == "end_turn"
            assert any(
                "Only /status works while Mel is running" in m
                for m in client.message_texts()
            )
            # Active turn is still alive until released.
            assert not p1.done()

            allow_finish.set()
            r1 = await asyncio.wait_for(p1, timeout=10.0)
            assert r1.stop_reason == "end_turn"
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(run())


def test_acp_stop_ends_both_requests_prints_unused_messages_and_allows_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop ends both open requests, prints unused steer in chat, runs nothing, and next turn works."""
    ws = tmp_path / "ws"
    ws.mkdir()

    turn1_started = asyncio.Event()
    calls = 0

    async def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            turn1_started.set()
            await asyncio.sleep(30.0)
            return ModelResponse(parts=[TextPart(content="never reached")])
        prompts = _user_texts(messages)
        return ModelResponse(parts=[TextPart(content=f"Fresh reply to: {prompts[-1]}")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(model_fn),
    )

    def build_stub(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            agent_name=agent_name,
            policy=kwargs["policy"],
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    async def run() -> None:
        agent = MelAcpAgent(
            default_model="test:stub",
            agent_builder=build_stub,
            acp_db_path=tmp_path / "acp.db",
            trace_sessions=False,
        )
        client = _InteractiveClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            sid = sess_resp.session_id

            p1 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="Long work")],
                )
            )
            await asyncio.wait_for(turn1_started.wait(), timeout=10.0)

            # Queue a steer while the model is mid-request.
            p2 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[
                        s.TextContentBlock(type="text", text="Unused steer after stop")
                    ],
                )
            )
            # Give steer request a moment to attach to the active turn.
            for _ in range(50):
                if agent._sessions[sid].runner.pending_steers():
                    break
                await asyncio.sleep(0.02)
            assert agent._sessions[sid].runner.pending_steers()

            # Send ACP session/cancel (Stop).
            await client_conn.cancel(session_id=sid)

            r1, r2 = await asyncio.wait_for(asyncio.gather(p1, p2), timeout=10.0)
            assert r1.stop_reason == "cancelled"
            assert r2.stop_reason == "cancelled"

            # Unused message is printed in chat and nothing extra ran.
            all_text = "\n".join(client.message_texts())
            assert "Unused steer after stop" in all_text
            assert calls == 1

            # Next message works cleanly and does not see the cancelled steer.
            r3 = await asyncio.wait_for(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="New prompt")],
                ),
                timeout=10.0,
            )
            assert r3.stop_reason == "end_turn"
            assert any(
                "Fresh reply to: New prompt" in t for t in client.message_texts()
            )
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(run())


def test_acp_late_steer_while_wrapping_up_runs_as_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When runner.steer() returns None during turn wrap-up, the message runs once as the next turn."""
    ws = tmp_path / "ws"
    ws.mkdir()

    wrap_entered = asyncio.Event()
    allow_wrap_finish = asyncio.Event()
    received_prompts: list[str] = []

    def stub_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        prompts = _user_texts(messages)
        received_prompts.append(prompts[-1])
        return ModelResponse(parts=[TextPart(content=f"Handled: {prompts[-1]}")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(stub_model),
    )

    def build_stub(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            agent_name=agent_name,
            policy=kwargs["policy"],
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
        )

    async def run() -> None:
        agent = MelAcpAgent(
            default_model="test:stub",
            agent_builder=build_stub,
            acp_db_path=tmp_path / "acp.db",
            trace_sessions=False,
        )
        orig_persist = agent._persist_session
        persist_calls = 0

        async def slow_first_persist(sess: Any) -> None:
            nonlocal persist_calls
            persist_calls += 1
            if persist_calls == 1:
                # By the time _persist_session runs, runner.turn_active is already False,
                # simulating the exact "too late to steer" wrap-up window.
                wrap_entered.set()
                await allow_wrap_finish.wait()
            await orig_persist(sess)

        agent._persist_session = slow_first_persist  # type: ignore[method-assign]

        client = _InteractiveClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            sid = sess_resp.session_id

            p1 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="First task")],
                )
            )
            await asyncio.wait_for(wrap_entered.wait(), timeout=10.0)

            # Second message arrives during wrap-up (runner.steer returns None).
            p2 = asyncio.create_task(
                client_conn.prompt(
                    session_id=sid,
                    prompt=[s.TextContentBlock(type="text", text="Late follow-up")],
                )
            )
            await asyncio.sleep(0.05)
            allow_wrap_finish.set()

            r1, r2 = await asyncio.wait_for(asyncio.gather(p1, p2), timeout=10.0)
            assert r1.stop_reason == "end_turn"
            assert r2.stop_reason == "end_turn"
            assert received_prompts == ["First task", "Late follow-up"]
            assert any("Handled: Late follow-up" in t for t in client.message_texts())
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    asyncio.run(run())
