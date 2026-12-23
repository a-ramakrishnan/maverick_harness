import asyncio
import json
import os
import subprocess
import sys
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
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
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


class _RecordingClient(acp.Client):
    """Minimal ACP client that records every session_update notification."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        del kwargs
        self.updates.append((session_id, update))


async def _wire_acp_pair(
    agent: acp.Agent, client: acp.Client
) -> tuple[ClientSideConnection, AgentSideConnection]:
    c2a_reader, c2a_writer = await _make_pipe_stream_pair()
    a2c_reader, a2c_writer = await _make_pipe_stream_pair()

    agent_conn = AgentSideConnection(agent, a2c_writer, c2a_reader, listening=True)
    client_conn = acp.connect_to_agent(client, c2a_writer, a2c_reader)
    return client_conn, agent_conn


def test_acp_prompt_streams_updates_and_edit_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hello world\n", encoding="utf-8")

    step = 0

    def stub_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "hello.txt",
                            "old_text": "hello world",
                            "new_text": "hello mel",
                        },
                        tool_call_id="tc_edit_1",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "created.txt", "content": "brand new\n"},
                        tool_call_id="tc_write_2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="All edits complete.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(stub_model),
    )

    def test_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            policy=PermissionPolicy(auto_approve=True),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
        )

    async def _run() -> tuple[s.InitializeResponse, s.PromptResponse, list[Any]]:
        agent = MelAcpAgent(agent_builder=test_builder)
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            init_resp = await client_conn.initialize(protocol_version=1)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            prompt_resp = await client_conn.prompt(
                session_id=sess_resp.session_id,
                prompt=[s.TextContentBlock(type="text", text="Update hello.txt")],
            )
            return init_resp, prompt_resp, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    init_resp, prompt_resp, updates = asyncio.run(_run())
    assert init_resp.protocol_version == 1
    assert init_resp.agent_info is not None
    assert init_resp.agent_info.name == "mel-harness"
    assert prompt_resp.stop_reason == "end_turn"

    # Files actually edited/written inside ws
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "hello mel\n"
    assert (ws / "created.txt").read_text(encoding="utf-8") == "brand new\n"

    # Streamed updates include tool_call (kind=edit + diff), tool_call_update, and assistant text
    starts = [u for u in updates if isinstance(u, s.ToolCallStart)]
    progress = [u for u in updates if isinstance(u, s.ToolCallProgress)]
    chunks = [u for u in updates if isinstance(u, s.AgentMessageChunk)]

    assert len(starts) == 2
    assert starts[0].kind == "edit"
    assert starts[0].content is not None
    edit_diffs = [
        c for c in starts[0].content if isinstance(c, s.FileEditToolCallContent)
    ]
    assert len(edit_diffs) == 1
    assert edit_diffs[0].old_text == "hello world"
    assert edit_diffs[0].new_text == "hello mel"
    assert edit_diffs[0].path.endswith("hello.txt")

    assert starts[1].kind == "edit"
    assert starts[1].content is not None
    write_diffs = [
        c for c in starts[1].content if isinstance(c, s.FileEditToolCallContent)
    ]
    assert len(write_diffs) == 1
    assert write_diffs[0].old_text is None
    assert write_diffs[0].new_text == "brand new\n"

    assert len(progress) == 2
    assert all(p.status == "completed" for p in progress)
    assert any(
        isinstance(c.content, s.TextContentBlock)
        and "All edits complete." in c.content.text
        for c in chunks
    )


def test_acp_cancel_stops_running_turn_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_cancel"
    ws.mkdir()
    started = asyncio.Event()

    async def slow_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        started.set()
        await asyncio.sleep(60)
        return ModelResponse(parts=[TextPart(content="never reached")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(slow_model),
    )

    async def _run() -> s.PromptResponse:
        agent = MelAcpAgent()
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            prompt_task = asyncio.create_task(
                client_conn.prompt(
                    session_id=sess.session_id,
                    prompt=[s.TextContentBlock(type="text", text="take forever")],
                )
            )
            await asyncio.wait_for(started.wait(), timeout=15.0)
            await client_conn.cancel(session_id=sess.session_id)
            return await asyncio.wait_for(prompt_task, timeout=15.0)
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    resp = asyncio.run(_run())
    assert resp.stop_reason == "cancelled"


def test_acp_maps_rule_pinned_and_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_err"
    ws.mkdir()

    def looping_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        # Exceed max_steps=1 by always calling a read-only tool
        if isinstance(messages[-1], ModelRequest) and any(
            isinstance(p, ToolReturnPart) for p in messages[-1].parts
        ):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="glob_files",
                        args={"pattern": "*.py"},
                        tool_call_id="g2",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="glob_files",
                    args={"pattern": "*.txt"},
                    tool_call_id="g1",
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(looping_model),
    )

    def limited_builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            max_steps=1,
            policy=PermissionPolicy(auto_approve=True),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
        )

    async def _run() -> tuple[s.PromptResponse, list[Any]]:
        agent = MelAcpAgent(agent_builder=limited_builder)
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[
                    s.TextContentBlock(
                        type="text", text="!PIN -> Keep replies short\nDo work"
                    )
                ],
            )
            return resp, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    resp, updates = asyncio.run(_run())
    assert resp.stop_reason == "max_turn_requests"
    notices = [u for u in updates if isinstance(u, s.SessionUpdateNotice)]
    assert any(
        n.title == "Rule pinned" and "Keep replies short" in (n.description or "")
        for n in notices
    )
    assert any(n.severity == "error" for n in notices)


def test_mel_acp_subprocess_stdout_has_only_jsonrpc(tmp_path: Path) -> None:
    """First-run subprocess with fresh fake HOME emits ONLY valid JSON-RPC on stdout
    and sends session/new response before available_commands_update."""
    fresh_home = tmp_path / "fresh_home"
    fresh_home.mkdir()
    ws = tmp_path / "ws_subproc"
    ws.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(fresh_home),
        "PYTHONPATH": str(Path.cwd()),
        "OPENAI_API_KEY": "sk-test-dummy",
    }
    init_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 1},
        }
    )
    new_session_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {"cwd": str(ws), "mcpServers": []},
        }
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "maverick_harness.cli",
            "acp",
            "--model",
            "openai:gpt-6.1-terra",
            "--yes",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert (
        proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    )
    try:
        proc.stdin.write(init_req + "\n")
        proc.stdin.flush()
        line1 = proc.stdout.readline()

        proc.stdin.write(new_session_req + "\n")
        proc.stdin.flush()
        line2 = proc.stdout.readline()
        line3 = proc.stdout.readline()

        proc.stdin.close()
        remaining = proc.stdout.read()
        stderr_out = proc.stderr.read()
        rc = proc.wait(timeout=45)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert rc == 0, f"stderr={stderr_out}"
    raw_stdout = line1 + line2 + line3 + remaining
    lines = [ln for ln in raw_stdout.splitlines() if ln.strip()]
    assert len(lines) == 3, f"Unexpected stdout lines: {raw_stdout!r}"

    msg1 = json.loads(lines[0])
    assert msg1["jsonrpc"] == "2.0"
    assert msg1["id"] == 1
    assert msg1["result"]["protocolVersion"] == 1
    assert msg1["result"]["agentInfo"]["name"] == "mel-harness"

    # Response #2 (session/new) MUST arrive before available_commands_update
    msg2 = json.loads(lines[1])
    assert msg2["jsonrpc"] == "2.0"
    assert msg2.get("id") == 2, (
        f"Expected session/new response before update, got: {msg2}"
    )
    session_id = msg2["result"]["sessionId"]
    assert isinstance(session_id, str) and session_id

    msg3 = json.loads(lines[2])
    assert msg3["jsonrpc"] == "2.0"
    assert msg3.get("method") == "session/update"
    assert msg3["params"]["sessionId"] == session_id
    assert msg3["params"]["update"]["sessionUpdate"] == "available_commands_update"

    assert not (fresh_home / ".maverick" / "safety_notice_seen").exists()
    assert "--yes/--auto-approve are ignored in ACP mode" in stderr_out


def test_acp_denied_tools_report_failed_and_rejects_broad_cwd_and_runtime_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_denied"
    ws.mkdir()

    step = 0

    def denied_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "nope.txt", "content": "blocked"},
                        tool_call_id="tc_deny_write",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "rm -rf /"},
                        tool_call_id="tc_deny_rm",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Both blocked.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(denied_model),
    )

    async def _run_denied() -> tuple[list[Any], bool, bool]:
        agent = MelAcpAgent()
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            rejected_root = False
            rejected_home = False
            try:
                await client_conn.new_session(cwd="/")
            except acp.RequestError:
                rejected_root = True
            try:
                await client_conn.new_session(cwd=str(Path.home()))
            except acp.RequestError:
                rejected_home = True

            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="try blocked ops")],
            )
            assert resp.stop_reason == "end_turn"
            return [u for _sid, u in client.updates], rejected_root, rejected_home
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    updates, rejected_root, rejected_home = asyncio.run(_run_denied())
    assert rejected_root is True
    assert rejected_home is True
    progress = [u for u in updates if isinstance(u, s.ToolCallProgress)]
    assert len(progress) == 2
    assert all(p.status == "failed" for p in progress)

    # Runtime/API error becomes a JSON-RPC internal_error (not stop_reason="refusal")
    def crashing_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        raise RuntimeError("Upstream 503 service unavailable")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(crashing_model),
    )

    async def _run_crash() -> acp.RequestError | None:
        agent = MelAcpAgent()
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            try:
                await client_conn.prompt(
                    session_id=sess.session_id,
                    prompt=[s.TextContentBlock(type="text", text="crash")],
                )
            except acp.RequestError as err:
                return err
            return None
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    rpc_err = asyncio.run(_run_crash())
    assert rpc_err is not None
    assert "503" in json.dumps(rpc_err.to_error_obj())


def test_acp_content_filter_refusal_returns_refusal_without_body_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_refusal"
    ws.mkdir()

    def refusing_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        return ModelResponse(
            parts=[],
            finish_reason="content_filter",
            provider_details={
                "refusal": "Cannot assist with that request",
                "raw_dump_sentinel": "SENSITIVE_BODY_DUMP_12345",
            },
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(refusing_model),
    )

    async def _run() -> tuple[s.PromptResponse, list[Any]]:
        agent = MelAcpAgent()
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="refuse me")],
            )
            return resp, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    resp, updates = asyncio.run(_run())
    assert resp.stop_reason == "refusal"
    serialized = json.dumps([u.model_dump(mode="json") for u in updates])
    assert "SENSITIVE_BODY_DUMP_12345" not in serialized


class _PermissionClient(_RecordingClient):
    """ACP test client that records and answers session/request_permission calls."""

    def __init__(self, outcome: s.AllowedOutcome | s.DeniedOutcome) -> None:
        super().__init__()
        self.outcome = outcome
        self.permission_requests: list[
            tuple[str, s.ToolCallUpdate, list[s.PermissionOption]]
        ] = []

    async def request_permission(
        self,
        options: list[s.PermissionOption],
        session_id: str,
        tool_call: s.ToolCallUpdate,
        **kwargs: Any,
    ) -> s.RequestPermissionResponse:
        del kwargs
        self.permission_requests.append((session_id, tool_call, options))
        return s.RequestPermissionResponse(outcome=self.outcome)


def test_acp_permission_bridge_approve_reject_and_hard_deny(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_perm"
    ws.mkdir()

    # 1. Client approves -> tool runs and writes file
    def _make_write_model(filename: str, content: str, call_id: str) -> FunctionModel:
        seen_results: list[str] = []
        called = False

        def fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal called
            last = messages[-1]
            if isinstance(last, ModelRequest):
                for p in last.parts:
                    if isinstance(p, ToolReturnPart):
                        seen_results.append(str(p.content))
            if not called:
                called = True
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": filename, "content": content},
                            tool_call_id=call_id,
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content=" | ".join(seen_results))])

        return FunctionModel(fn)

    async def _run_case(
        model: FunctionModel, outcome: s.AllowedOutcome | s.DeniedOutcome
    ) -> tuple[s.PromptResponse, _PermissionClient]:
        monkeypatch.setattr(
            "maverick_harness.agent.loop.create_model", lambda _s: model
        )
        agent = MelAcpAgent()
        client = _PermissionClient(outcome=outcome)
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="run tool")],
            )
            return resp, client
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    resp_ok, client_ok = asyncio.run(
        _run_case(
            _make_write_model("allowed.txt", "yes!", "tc_allow_1"),
            s.AllowedOutcome(option_id="allow_once"),
        )
    )
    assert resp_ok.stop_reason == "end_turn"
    assert (ws / "allowed.txt").read_text(encoding="utf-8") == "yes!"
    assert len(client_ok.permission_requests) == 1
    assert client_ok.permission_requests[0][1].tool_call_id == "tc_allow_1"
    progress_ok = [
        u for _sid, u in client_ok.updates if isinstance(u, s.ToolCallProgress)
    ]
    assert len(progress_ok) == 1 and progress_ok[0].status == "completed"

    # 2. Client rejects -> tool skipped, model told it was rejected, ACP status="failed"
    resp_rej, client_rej = asyncio.run(
        _run_case(
            _make_write_model("rejected.txt", "no!", "tc_rej_1"),
            s.AllowedOutcome(option_id="reject_once"),
        )
    )
    assert resp_rej.stop_reason == "end_turn"
    assert not (ws / "rejected.txt").exists()
    assert len(client_rej.permission_requests) == 1
    chunks_rej = [
        u.content.text
        for _sid, u in client_rej.updates
        if isinstance(u, s.AgentMessageChunk)
        and isinstance(u.content, s.TextContentBlock)
    ]
    assert any("user rejected 'write_file'" in t for t in chunks_rej)
    progress_rej = [
        u for _sid, u in client_rej.updates if isinstance(u, s.ToolCallProgress)
    ]
    assert len(progress_rej) == 1 and progress_rej[0].status == "failed"

    # 3. Hard-denied command stays blocked even when client approves everything (never asks client)
    hard_called = False

    def hard_deny_model(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        nonlocal hard_called
        if not hard_called:
            hard_called = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "rm -rf /"},
                        tool_call_id="tc_hard_deny",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Hard deny observed.")])

    resp_hd, client_hd = asyncio.run(
        _run_case(
            FunctionModel(hard_deny_model),
            s.AllowedOutcome(option_id="allow_once"),
        )
    )
    assert resp_hd.stop_reason == "end_turn"
    assert client_hd.permission_requests == []
    progress_hd = [
        u for _sid, u in client_hd.updates if isinstance(u, s.ToolCallProgress)
    ]
    assert len(progress_hd) == 1 and progress_hd[0].status == "failed"


def test_acp_ignores_yes_and_auto_approve_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from maverick_harness.cli import main

    ws = tmp_path / "ws_yes"
    ws.mkdir()

    def make_model() -> FunctionModel:
        done = False

        def fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal done
            if not done:
                done = True
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "via_yes.txt", "content": "checked"},
                            tool_call_id="tc_yes_1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="finished")])

        return FunctionModel(fn)

    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    perm_counts: list[int] = []

    async def _fake_run_acp_stdio(**kwargs: Any) -> None:
        monkeypatch.setattr(
            "maverick_harness.agent.loop.create_model", lambda _s: make_model()
        )
        agent = MelAcpAgent(**kwargs)
        client = _PermissionClient(outcome=s.AllowedOutcome(option_id="allow_once"))
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="write")],
            )
            perm_counts.append(len(client.permission_requests))
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    monkeypatch.setattr(
        "maverick_harness.acp.server.run_acp_stdio", _fake_run_acp_stdio
    )

    runner = CliRunner()
    for cli_args in (
        ["--yes", "--auto-approve", "acp"],
        ["acp", "--yes", "--auto-approve"],
    ):
        res = runner.invoke(main, cli_args)
        assert res.exit_code == 0, res.output

    # Both invocations sent a permission request for write_file despite --yes/--auto-approve
    assert perm_counts == [1, 1]


def test_acp_parallel_writes_match_own_call_id_and_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_parallel"
    ws.mkdir()

    called = False

    def parallel_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        nonlocal called
        if not called:
            called = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "p1.txt", "content": "ONE"},
                        tool_call_id="parallel-1",
                    ),
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "p2.txt", "content": "TWO"},
                        tool_call_id="parallel-2",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Both written.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(parallel_model),
    )

    async def _run() -> _PermissionClient:
        agent = MelAcpAgent()
        client = _PermissionClient(outcome=s.AllowedOutcome(option_id="allow_once"))
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="write two files")],
            )
            assert resp.stop_reason == "end_turn"
            return client
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    client = asyncio.run(_run())
    assert len(client.permission_requests) == 2

    by_id: dict[str, s.FileEditToolCallContent] = {}
    for _sid, tc, _opts in client.permission_requests:
        assert tc.content is not None
        diffs = [c for c in tc.content if isinstance(c, s.FileEditToolCallContent)]
        assert len(diffs) == 1
        by_id[tc.tool_call_id] = diffs[0]

    assert set(by_id) == {"parallel-1", "parallel-2"}
    assert by_id["parallel-1"].path.endswith("p1.txt")
    assert by_id["parallel-1"].new_text == "ONE"
    assert by_id["parallel-2"].path.endswith("p2.txt")
    assert by_id["parallel-2"].new_text == "TWO"
    assert (ws / "p1.txt").read_text(encoding="utf-8") == "ONE"
    assert (ws / "p2.txt").read_text(encoding="utf-8") == "TWO"


def test_acp_reports_available_models_and_commands_and_handles_slash_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from maverick_harness.agent.factory import list_available_models
    from maverick_harness.commands import TUI_COMMANDS

    ws = tmp_path / "ws_a3"
    ws.mkdir()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: ["qwen3.5:4b"],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    expected_models = list_available_models("openai:gpt-6.1-terra")
    tui_desc = {cmd.lstrip("/"): desc for cmd, desc, _ex in TUI_COMMANDS}

    async def _run() -> tuple[
        s.NewSessionResponse,
        s.SetSessionConfigOptionResponse | None,
        list[Any],
    ]:
        agent = MelAcpAgent(default_model="openai:gpt-6.1-terra")
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))

            # Trigger /status slash command (also guarantees available_commands_update flushed)
            r_status = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="/status")],
            )
            assert r_status.stop_reason == "end_turn"

            r_compact = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="/compact")],
            )
            assert r_compact.stop_reason == "end_turn"

            r_clear = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="/clear")],
            )
            assert r_clear.stop_reason == "end_turn"

            r_agent = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="/agent explore")],
            )
            assert r_agent.stop_reason == "end_turn"

            updated_cfg = await client_conn.set_config_option(
                config_id="model",
                session_id=sess.session_id,
                value="ollama:qwen3.5:4b",
            )
            return sess, updated_cfg, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    sess_resp, updated_cfg, updates = asyncio.run(_run())

    # 1. Reported models match list_available_models()
    assert sess_resp.config_options is not None
    model_opt = next(
        opt
        for opt in sess_resp.config_options
        if isinstance(opt, s.SessionConfigOptionSelect) and opt.id == "model"
    )
    reported_values = [
        o.value for o in model_opt.options if isinstance(o, s.SessionConfigSelectOption)
    ]
    assert reported_values == expected_models
    assert model_opt.current_value == "openai:gpt-6.1-terra"

    # 2. set_config_option updated active model
    assert updated_cfg is not None
    updated_model_opt = next(
        opt
        for opt in updated_cfg.config_options
        if isinstance(opt, s.SessionConfigOptionSelect) and opt.id == "model"
    )
    assert updated_model_opt.current_value == "ollama:qwen3.5:4b"

    # 3. AvailableCommandsUpdate matches TUI_COMMANDS descriptions
    cmd_updates = [u for u in updates if isinstance(u, s.AvailableCommandsUpdate)]
    assert len(cmd_updates) == 1
    cmd_names = [c.name for c in cmd_updates[0].available_commands]
    assert cmd_names == [
        "compact",
        "clear",
        "status",
        "mcp",
        "model",
        "agent",
        "plan",
        "verify",
        "todos",
    ]
    for c in cmd_updates[0].available_commands:
        assert c.description == tui_desc[c.name]

    # 4. Slash commands streamed responses and synced config options
    texts = [
        u.content.text
        for u in updates
        if isinstance(u, s.AgentMessageChunk)
        and isinstance(u.content, s.TextContentBlock)
    ]
    assert any("Model: openai:gpt-6.1-terra" in t for t in texts)
    assert any("Compacted context:" in t for t in texts)
    assert any("Conversation history cleared." in t for t in texts)
    assert any("Switched agent to 'explore'" in t for t in texts)
    cfg_updates = [u for u in updates if isinstance(u, s.ConfigOptionUpdate)]
    assert len(cfg_updates) == 1
    agent_opt = next(
        opt
        for opt in cfg_updates[0].config_options
        if isinstance(opt, s.SessionConfigOptionSelect) and opt.id == "agent"
    )
    assert agent_opt.current_value == "explore"


def test_acp_version_matches_pyproject() -> None:
    import tomllib
    from pathlib import Path

    from maverick_harness.acp.server import mel_version

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert mel_version() == expected


def test_acp_server_does_not_import_tui() -> None:
    code = (
        "import sys, maverick_harness.acp.server as _; "
        "print(any(m.startswith('prompt_toolkit') for m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False"


def test_acp_streams_text_deltas_in_order_without_duplicating_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import AsyncIterator

    ws = tmp_path / "ws_stream"
    ws.mkdir()

    def _sync_fallback(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="Hello world")])

    async def _stream_fn(_m: list[ModelMessage], _i: AgentInfo) -> AsyncIterator[str]:
        for piece in ("Hel", "lo ", "world"):
            yield piece

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_sync_fallback, stream_function=_stream_fn),
    )

    async def _run() -> tuple[s.PromptResponse, list[Any]]:
        agent = MelAcpAgent()
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="say hello")],
            )
            return resp, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    resp, updates = asyncio.run(_run())
    assert resp.stop_reason == "end_turn"
    chunks = [
        u.content.text
        for u in updates
        if isinstance(u, s.AgentMessageChunk)
        and isinstance(u.content, s.TextContentBlock)
    ]
    assert chunks == ["Hel", "lo ", "world"]


def test_acp_streams_blank_line_between_separate_model_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import AsyncIterator

    from pydantic_ai.models.function import DeltaToolCall, DeltaToolCalls

    ws = tmp_path / "ws_stream_steps"
    ws.mkdir()
    (ws / "hello.txt").write_text("hello", encoding="utf-8")

    step = 0

    def _sync_fallback(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="fallback")])

    async def _stream_fn(
        _m: list[ModelMessage], _i: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal step
        step += 1
        if step == 1:
            yield "Let me look "
            yield "at the file."
            yield {
                0: DeltaToolCall(
                    name="read_file",
                    json_args='{"path": "hello.txt"}',
                    tool_call_id="tc_stream_read",
                )
            }
        else:
            yield "The file says "
            yield "hello."

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_sync_fallback, stream_function=_stream_fn),
    )

    async def _run() -> tuple[s.PromptResponse, list[Any]]:
        agent = MelAcpAgent()
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            resp = await client_conn.prompt(
                session_id=sess.session_id,
                prompt=[s.TextContentBlock(type="text", text="read hello.txt")],
            )
            return resp, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    resp, updates = asyncio.run(_run())
    assert resp.stop_reason == "end_turn"
    chunks = [
        u.content.text
        for u in updates
        if isinstance(u, s.AgentMessageChunk)
        and isinstance(u.content, s.TextContentBlock)
    ]
    assert "".join(chunks) == "Let me look at the file.\n\nThe file says hello."


def test_acp_allow_always_scopes_bash_by_command_and_blocks_shell_operators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_allow_always"
    ws.mkdir()

    turn_calls: list[list[ToolCallPart]] = [
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "echo first"},
                tool_call_id="tc_echo_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "echo second"},
                tool_call_id="tc_echo_2",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "printf hello"},
                tool_call_id="tc_printf_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "echo a && printf b"},
                tool_call_id="tc_chained_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "sh -c 'x'"},
                tool_call_id="tc_sh_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "env curl x"},
                tool_call_id="tc_env_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "xargs rm"},
                tool_call_id="tc_xargs_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="run_bash",
                args={"command": "/bin/sh -c x"},
                tool_call_id="tc_bin_sh_1",
            )
        ],
        [
            ToolCallPart(
                tool_name="write_file",
                args={"path": "f1.txt", "content": "1"},
                tool_call_id="tc_w1",
            )
        ],
        [
            ToolCallPart(
                tool_name="write_file",
                args={"path": "f2.txt", "content": "2"},
                tool_call_id="tc_w2",
            )
        ],
    ]
    call_idx = 0

    def _model(messages: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        nonlocal call_idx
        if (
            messages
            and isinstance(messages[-1], ModelRequest)
            and any(isinstance(p, UserPromptPart) for p in messages[-1].parts)
        ):
            parts = turn_calls[call_idx]
            call_idx += 1
            return ModelResponse(parts=list(parts))
        return ModelResponse(parts=[TextPart(content="done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_model),
    )

    class _DynamicPermClient(_RecordingClient):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list[tuple[str, list[s.PermissionOption]]] = []

        async def request_permission(
            self,
            options: list[s.PermissionOption],
            session_id: str,
            tool_call: s.ToolCallUpdate,
            **kwargs: Any,
        ) -> s.RequestPermissionResponse:
            del session_id, kwargs
            self.requests.append((tool_call.tool_call_id, list(options)))
            opt_ids = {o.option_id for o in options}
            if tool_call.tool_call_id in {
                "tc_sh_1",
                "tc_env_1",
                "tc_xargs_1",
                "tc_bin_sh_1",
            }:
                return s.RequestPermissionResponse(
                    outcome=s.AllowedOutcome(option_id="reject_once")
                )
            chosen = "allow_always" if "allow_always" in opt_ids else "allow_once"
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(option_id=chosen)
            )

    async def _run() -> _DynamicPermClient:
        agent = MelAcpAgent()
        client = _DynamicPermClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess = await client_conn.new_session(cwd=str(ws))
            for i in range(len(turn_calls)):
                resp = await client_conn.prompt(
                    session_id=sess.session_id,
                    prompt=[s.TextContentBlock(type="text", text=f"step {i}")],
                )
                assert resp.stop_reason == "end_turn"
            return client
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    client = asyncio.run(_run())
    asked_ids = [cid for cid, _opts in client.requests]
    # Direct check on _always_allow_key including sudo (which PermissionPolicy hard-denies first)
    from maverick_harness.acp.server import _always_allow_key

    for blocked_cmd in (
        "sh -c 'x'",
        "env curl x",
        "sudo ls",
        "/bin/sh -c x",
        "xargs rm",
    ):
        assert _always_allow_key("run_bash", {"command": blocked_cmd}, ws) is None

    # tc_echo_2 skipped (allowed by 'run_bash:echo'); tc_w2 skipped (allowed by 'write_file').
    # tc_printf_1, chained commands, and command runners MUST still be asked!
    assert asked_ids == [
        "tc_echo_1",
        "tc_printf_1",
        "tc_chained_1",
        "tc_sh_1",
        "tc_env_1",
        "tc_xargs_1",
        "tc_bin_sh_1",
        "tc_w1",
    ]

    by_id = dict(client.requests)
    echo_always = next(o for o in by_id["tc_echo_1"] if o.option_id == "allow_always")
    assert "'echo' commands" in echo_always.name
    # Chained commands and command runners MUST NOT offer allow_always
    for no_always_id in (
        "tc_chained_1",
        "tc_sh_1",
        "tc_env_1",
        "tc_xargs_1",
        "tc_bin_sh_1",
    ):
        assert "allow_always" not in {o.option_id for o in by_id[no_always_id]}, (
            f"Expected no allow_always for {no_always_id}"
        )
    assert "allow_always" in {o.option_id for o in by_id["tc_w1"]}
    assert (ws / "f1.txt").read_text(encoding="utf-8") == "1"
    assert (ws / "f2.txt").read_text(encoding="utf-8") == "2"


def test_acp_slash_model_missing_key_reports_error_and_keeps_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_missing_key"
    ws.mkdir()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    async def _run() -> tuple[str, list[Any]]:
        agent = MelAcpAgent(default_model="openai:gpt-6.1-terra")
        client = _RecordingClient()
        client_conn, agent_conn = await _wire_acp_pair(agent, client)
        try:
            await client_conn.initialize(protocol_version=1)
            sess_resp = await client_conn.new_session(cwd=str(ws))
            # Restore real create_model so switch_model checks ANTHROPIC_API_KEY
            monkeypatch.undo()
            monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
            resp = await client_conn.prompt(
                session_id=sess_resp.session_id,
                prompt=[
                    s.TextContentBlock(
                        type="text", text="/model anthropic:claude-opus-5-5"
                    )
                ],
            )
            assert resp.stop_reason == "end_turn"
            current_spec = agent._sessions[sess_resp.session_id].runner.agent.model_spec
            return current_spec, [u for _sid, u in client.updates]
        finally:
            await client_conn.close()
            await agent_conn.close()
            await agent.close_all()

    model_spec, updates = asyncio.run(_run())
    texts = [
        u.content.text
        for u in updates
        if isinstance(u, s.AgentMessageChunk)
        and isinstance(u.content, s.TextContentBlock)
    ]
    combined = "\n".join(texts)
    assert "Cannot switch model" in combined
    assert "Missing ANTHROPIC_API_KEY" in combined
    assert model_spec == "openai:gpt-6.1-terra"


def test_acp_real_subprocess_prompt_cancel_kills_bash_and_reuses_session(
    tmp_path: Path,
) -> None:
    import threading
    import time

    ws = tmp_path / "ws_subproc_cancel"
    ws.mkdir()
    fresh_home = tmp_path / "fresh_home_cancel"
    fresh_home.mkdir()

    env = os.environ.copy()
    env["HOME"] = str(fresh_home)
    env["OPENAI_API_KEY"] = "sk-dummy"
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("OPENROUTER_API_KEY", None)

    stub_script = Path(__file__).resolve().parent / "acp_stub_agent.py"
    proc = subprocess.Popen(
        [sys.executable, str(stub_script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert (
        proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    )

    received: list[dict[str, Any]] = []
    raw_lines: list[str] = []
    read_cond = threading.Condition()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if not line.strip():
                continue
            raw_lines.append(line)
            msg = json.loads(line)
            with read_cond:
                received.append(msg)
                read_cond.notify_all()

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    def _send(payload: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def _wait_for(
        predicate: Any, *, timeout: float = 45.0, start_idx: int = 0
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with read_cond:
            while True:
                for msg in received[start_idx:]:
                    if predicate(msg):
                        return msg
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for ACP message; got {received}"
                    )
                read_cond.wait(timeout=remaining)

    try:
        # 1. initialize
        _send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1},
            }
        )
        init_resp = _wait_for(lambda m: m.get("id") == 1)
        assert init_resp["result"]["agentInfo"]["name"] == "mel-harness"

        # 2. session/new
        _send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {"cwd": str(ws), "mcpServers": []},
            }
        )
        sess_resp = _wait_for(lambda m: m.get("id") == 2)
        session_id = sess_resp["result"]["sessionId"]

        # 3. prompt bash to record its own PID and exec sleep 30, then approve once (F80)
        pid_file = ws / "sleep.pid"
        _send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [
                        {
                            "type": "text",
                            "text": f"bash:echo $$ > {pid_file.name}; exec sleep 30",
                        }
                    ],
                },
            }
        )
        perm_req = _wait_for(lambda m: m.get("method") == "session/request_permission")
        _send(
            {
                "jsonrpc": "2.0",
                "id": perm_req["id"],
                "result": {
                    "outcome": {"outcome": "selected", "optionId": "allow_once"}
                },
            }
        )

        # 4. Wait until our specific sleep subprocess writes its PID, then cancel
        pid_deadline = time.monotonic() + 30.0
        while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
            assert time.monotonic() < pid_deadline, "sleep subprocess never wrote PID"
            time.sleep(0.05)
        sleep_pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(sleep_pid, 0)  # Alive before cancel

        cancel_sent = time.monotonic()
        _send(
            {
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": session_id},
            }
        )
        cancel_resp = _wait_for(lambda m: m.get("id") == 3, timeout=20.0)
        assert time.monotonic() - cancel_sent < 15.0
        assert cancel_resp["result"]["stopReason"] == "cancelled"

        # Confirm our specific sleep PID was killed (never scan unrelated processes via pgrep)
        reap_deadline = time.monotonic() + 5.0
        while time.monotonic() < reap_deadline:
            try:
                os.kill(sleep_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        with pytest.raises(ProcessLookupError):
            os.kill(sleep_pid, 0)

        # 5. Reuse session with a normal prompt
        _send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "hi"}],
                },
            }
        )
        hi_resp = _wait_for(lambda m: m.get("id") == 4, timeout=30.0)
        assert hi_resp["result"]["stopReason"] == "end_turn"

        proc.stdin.close()
        reader_thread.join(timeout=15.0)
        stderr_out = proc.stderr.read()
        rc = proc.wait(timeout=15.0)
        assert rc == 0, f"stderr={stderr_out}"
    finally:
        if proc.poll() is None:
            proc.kill()

    assert raw_lines
    for line in raw_lines:
        parsed = json.loads(line)
        assert parsed.get("jsonrpc") == "2.0"
