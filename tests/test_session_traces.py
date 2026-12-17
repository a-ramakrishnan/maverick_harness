"""Tests for F38: automatic session JSONL traces in Web UI (web/) and Zed ACP (zed/)."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from acp import schema as s
from click.testing import CliRunner
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import main
from maverick_harness.evals.replay import load_trace
from maverick_harness.harness.events import TurnStarted
from maverick_harness.harness.trace import resolve_session_tracer
from maverick_harness.server.app import create_app


def _scripted_agent_builder(secret_value: str) -> Any:
    """Build an agent whose first turn calls read_file with a secret-like arg, then replies cleanly."""

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        turn_calls = 0

        def _handler(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal turn_calls
            turn_calls += 1
            # First request of turn 1: invoke a read-only tool with a secret in args
            if turn_calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="grep_search",
                            args={
                                "pattern": f"PGPASSWORD={secret_value}",
                                "path": ".",
                            },
                            tool_call_id="cid_secret_tool_1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content=f"Reply #{turn_calls}")])

        agent._agent.model = FunctionModel(_handler)
        return agent

    return _builder


def _make_web_app(
    tmp_path: Path,
    *,
    traces_dir: Path,
    db_path: Path,
    secret_value: str = "hunter2-web-secret",
    trace_sessions: bool = True,
    api_token: str = "f38-web-tok",
) -> Any:
    ws = tmp_path / "workspace"
    ws.mkdir(exist_ok=True)
    return create_app(
        default_workspace_root=ws,
        traces_dir=traces_dir,
        default_model="openai:gpt-4o",
        sessions_db_path=db_path,
        api_token=api_token,
        mcp_enabled=False,
        agent_builder=_scripted_agent_builder(secret_value),
        trace_sessions=trace_sessions,
    )


# ---------------------------------------------------------------------------
# 1. Web UI: 2 turns -> 1 file, secret redacted, 0600, Traces API, mine --last, resume
# ---------------------------------------------------------------------------


def test_web_ui_session_traces_two_turns_redacted_0600_api_mine_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    traces_dir = tmp_path / "traces_root"
    db_path = tmp_path / "sessions.db"
    secret = "hunter2-web-secret"

    app = _make_web_app(
        tmp_path,
        traces_dir=traces_dir,
        db_path=db_path,
        secret_value=secret,
        trace_sessions=True,
    )

    async def _run_first_app() -> tuple[str, str]:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f38-web-tok"},
                ) as client,
            ):
                created = await client.post(
                    "/api/sessions",
                    json={"agent_name": "explore", "model_spec": "openai:gpt-4o"},
                )
                assert created.status_code == 200, created.text
                session_id = created.json()["session_id"]

                # Turn 1
                r1 = await client.post(
                    f"/api/sessions/{session_id}/turns",
                    json={"prompt": "First web turn"},
                )
                assert r1.status_code == 200

                # Turn 2
                r2 = await client.post(
                    f"/api/sessions/{session_id}/turns",
                    json={"prompt": "Second web turn"},
                )
                assert r2.status_code == 200

                # Verify Traces API lists the new web/ trace and /analyze opens it
                listed = await client.get("/api/traces")
                assert listed.status_code == 200
                names = [item["name"] for item in listed.json()]
                web_names = [n for n in names if n.startswith("web/")]
                assert len(web_names) == 1
                rel_name = web_names[0]
                assert rel_name.endswith(f"-explore-{session_id}.jsonl")

                analyzed = await client.get(f"/api/traces/{rel_name}/analyze")
                assert analyzed.status_code == 200
                payload = analyzed.json()
                assert payload["analysis"]["failure_kind"] == "ok"
                assert payload["analysis"]["tool_calls"] == 1
                return session_id, rel_name
        finally:
            app.state.session_store.close()

    session_id, rel_name = asyncio.run(_run_first_app())

    web_files = list((traces_dir / "web").glob("*.jsonl"))
    assert len(web_files) == 1
    trace_file = web_files[0]
    assert trace_file == traces_dir / rel_name

    # Mode 0600 on POSIX
    if os.name == "posix":
        assert stat.S_IMODE(trace_file.stat().st_mode) == 0o600

    # Both turns recorded in 1 file, secret redacted
    raw_text = trace_file.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "[REDACTED]" in raw_text
    events = load_trace(trace_file)
    turn_prompts = [
        ev["prompt"] for ev in events if ev.get("event_type") == "TurnStarted"
    ]
    assert turn_prompts == ["First web turn", "Second web turn"]

    # mel evals mine --last picks up the new web/ trace with both turns
    monkeypatch.setattr(
        "maverick_harness.harness.trace.default_traces_dir",
        lambda: traces_dir,
    )
    cli_runner = CliRunner()
    mined = cli_runner.invoke(main, ["evals", "mine", "--last", "--dry-run"])
    assert mined.exit_code == 0, mined.output
    assert "First web turn" in mined.output
    assert "Second web turn" in mined.output
    assert '"agent_name": "explore"' in mined.output

    # Resumed Web UI session appends to the SAME file when it still exists
    app2 = _make_web_app(
        tmp_path,
        traces_dir=traces_dir,
        db_path=db_path,
        secret_value=secret,
        trace_sessions=True,
    )

    async def _run_resume_existing() -> None:
        try:
            async with (
                app2.router.lifespan_context(app2),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app2),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f38-web-tok"},
                ) as client,
            ):
                r3 = await client.post(
                    f"/api/sessions/{session_id}/turns",
                    json={"prompt": "Third resumed web turn"},
                )
                assert r3.status_code == 200
        finally:
            app2.state.session_store.close()

    asyncio.run(_run_resume_existing())
    assert list((traces_dir / "web").glob("*.jsonl")) == [trace_file]
    resumed_prompts = [
        ev["prompt"]
        for ev in load_trace(trace_file)
        if ev.get("event_type") == "TurnStarted"
    ]
    assert resumed_prompts == [
        "First web turn",
        "Second web turn",
        "Third resumed web turn",
    ]

    # When the old file was deleted, reopening starts a new trace file
    trace_file.unlink()
    app3 = _make_web_app(
        tmp_path,
        traces_dir=traces_dir,
        db_path=db_path,
        secret_value=secret,
        trace_sessions=True,
    )

    async def _run_resume_deleted() -> None:
        try:
            async with (
                app3.router.lifespan_context(app3),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app3),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f38-web-tok"},
                ) as client,
            ):
                r4 = await client.post(
                    f"/api/sessions/{session_id}/turns",
                    json={"prompt": "Fourth fresh web turn"},
                )
                assert r4.status_code == 200
        finally:
            app3.state.session_store.close()

    asyncio.run(_run_resume_deleted())
    new_web_files = list((traces_dir / "web").glob("*.jsonl"))
    assert len(new_web_files) == 1
    fresh_prompts = [
        ev["prompt"]
        for ev in load_trace(new_web_files[0])
        if ev.get("event_type") == "TurnStarted"
    ]
    assert fresh_prompts == ["Fourth fresh web turn"]


def test_web_ui_no_trace_writes_no_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    traces_dir = tmp_path / "traces_off"
    app = _make_web_app(
        tmp_path,
        traces_dir=traces_dir,
        db_path=tmp_path / "off.db",
        trace_sessions=False,
    )

    async def _run() -> None:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f38-web-tok"},
                ) as client,
            ):
                created = await client.post(
                    "/api/sessions",
                    json={"agent_name": "explore", "model_spec": "openai:gpt-4o"},
                )
                sid = created.json()["session_id"]
                resp = await client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "Do not trace me"},
                )
                assert resp.status_code == 200
        finally:
            app.state.session_store.close()

    asyncio.run(_run())
    assert not traces_dir.exists()


# ---------------------------------------------------------------------------
# 2. Zed ACP: 2 turns -> 1 file under zed/, redacted, 0600, off switch, resume, API, mine
# ---------------------------------------------------------------------------


def test_zed_acp_session_traces_two_turns_redacted_0600_off_switch_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "zed_ws"
    ws.mkdir()
    traces_dir = tmp_path / "zed_traces"
    acp_db = tmp_path / "acp_sessions.db"
    secret = "hunter2-zed-secret"

    async def _run_zed() -> str:
        agent = MelAcpAgent(
            default_model="openai:gpt-4o",
            agent_name="explore",
            acp_db_path=acp_db,
            mcp_enabled=False,
            agent_builder=_scripted_agent_builder(secret),
            traces_dir=traces_dir,
            trace_sessions=True,
        )
        try:
            opened = await agent.new_session(cwd=str(ws))
            sid = opened.session_id
            await agent.prompt(
                prompt=[s.TextContentBlock(type="text", text="First zed turn")],
                session_id=sid,
            )
            await agent.prompt(
                prompt=[s.TextContentBlock(type="text", text="Second zed turn")],
                session_id=sid,
            )
            return sid
        finally:
            await agent.close_all()

    session_id = asyncio.run(_run_zed())

    zed_files = list((traces_dir / "zed").glob("*.jsonl"))
    assert len(zed_files) == 1
    trace_file = zed_files[0]
    assert trace_file.name.endswith(f"-explore-{session_id}.jsonl")

    if os.name == "posix":
        assert stat.S_IMODE(trace_file.stat().st_mode) == 0o600

    raw_text = trace_file.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "[REDACTED]" in raw_text
    events = load_trace(trace_file)
    assert all(ev.get("event_type") != "AssistantTextDelta" for ev in events)
    turn_prompts = [
        ev["prompt"] for ev in events if ev.get("event_type") == "TurnStarted"
    ]
    assert turn_prompts == ["First zed turn", "Second zed turn"]

    # Resumed Zed thread appends to old file when it still exists
    async def _resume_zed(prompt_text: str) -> None:
        agent = MelAcpAgent(
            default_model="openai:gpt-4o",
            agent_name="explore",
            acp_db_path=acp_db,
            mcp_enabled=False,
            agent_builder=_scripted_agent_builder(secret),
            traces_dir=traces_dir,
            trace_sessions=True,
        )
        try:
            await agent.load_session(cwd=str(ws), session_id=session_id)
            await agent.prompt(
                prompt=[s.TextContentBlock(type="text", text=prompt_text)],
                session_id=session_id,
            )
        finally:
            await agent.close_all()

    asyncio.run(_resume_zed("Third resumed zed turn"))
    assert list((traces_dir / "zed").glob("*.jsonl")) == [trace_file]
    assert [
        ev["prompt"]
        for ev in load_trace(trace_file)
        if ev.get("event_type") == "TurnStarted"
    ] == ["First zed turn", "Second zed turn", "Third resumed zed turn"]

    # Deleting old file causes next load_session to start a fresh trace file
    trace_file.unlink()
    asyncio.run(_resume_zed("Fourth fresh zed turn"))
    new_zed_files = list((traces_dir / "zed").glob("*.jsonl"))
    assert len(new_zed_files) == 1
    assert [
        ev["prompt"]
        for ev in load_trace(new_zed_files[0])
        if ev.get("event_type") == "TurnStarted"
    ] == ["Fourth fresh zed turn"]

    # Traces API lists the zed/ trace and /analyze opens it
    app = _make_web_app(
        tmp_path,
        traces_dir=traces_dir,
        db_path=tmp_path / "web_inspect.db",
        trace_sessions=False,
    )

    async def _check_api() -> None:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers={"Authorization": "Bearer f38-web-tok"},
                ) as client,
            ):
                listed = await client.get("/api/traces")
                assert listed.status_code == 200
                rel_name = f"zed/{new_zed_files[0].name}"
                assert rel_name in [item["name"] for item in listed.json()]
                analyzed = await client.get(f"/api/traces/{rel_name}/analyze")
                assert analyzed.status_code == 200
                assert analyzed.json()["analysis"]["failure_kind"] == "ok"
        finally:
            app.state.session_store.close()

    asyncio.run(_check_api())

    # Off switch: trace_sessions=False creates no trace files
    off_traces = tmp_path / "zed_traces_off"

    async def _run_zed_off() -> None:
        agent = MelAcpAgent(
            default_model="openai:gpt-4o",
            agent_name="explore",
            acp_db_path=tmp_path / "acp_off.db",
            mcp_enabled=False,
            agent_builder=_scripted_agent_builder(secret),
            traces_dir=off_traces,
            trace_sessions=False,
        )
        try:
            opened = await agent.new_session(cwd=str(ws))
            await agent.prompt(
                prompt=[s.TextContentBlock(type="text", text="Untraced zed turn")],
                session_id=opened.session_id,
            )
        finally:
            await agent.close_all()

    asyncio.run(_run_zed_off())
    assert not off_traces.exists()


# ---------------------------------------------------------------------------
# 3. CLI flag wiring: --serve --no-trace and mel acp --no-trace
# ---------------------------------------------------------------------------


def test_cli_serve_and_acp_pass_trace_sessions_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_serve: list[bool] = []

    def _fake_create_app(**kwargs: Any) -> Any:
        captured_serve.append(bool(kwargs.get("trace_sessions", True)))
        raise RuntimeError("stop-before-uvicorn")

    monkeypatch.setattr("maverick_harness.server.app.create_app", _fake_create_app)
    monkeypatch.setattr(
        "maverick_harness.cli._check_port_available", lambda _h, _p: None
    )
    monkeypatch.setattr(
        "maverick_harness.cli._resolve_startup_model",
        lambda _m, **_kw: "openai:gpt-4o",
    )

    runner = CliRunner()
    # Default (--serve): trace_sessions=True
    res_on = runner.invoke(main, ["--serve", "--no-browser"])
    assert res_on.exception is not None
    # --serve --no-trace: trace_sessions=False
    res_off = runner.invoke(main, ["--serve", "--no-browser", "--no-trace"])
    assert res_off.exception is not None
    assert captured_serve == [True, False]

    # mel acp --help advertises --no-trace
    acp_help = runner.invoke(main, ["acp", "--help"])
    assert acp_help.exit_code == 0
    assert "--no-trace" in acp_help.output

    # Verify mel acp --no-trace forwards trace_sessions=False to run_acp_stdio
    captured_acp: list[bool] = []

    async def _fake_run_acp_stdio(**kwargs: Any) -> None:
        captured_acp.append(bool(kwargs.get("trace_sessions", True)))

    real_fstat = os.fstat
    monkeypatch.setattr(
        "maverick_harness.acp.server.run_acp_stdio", _fake_run_acp_stdio
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr(
        "os.fstat",
        lambda fd: (
            type("_Stat", (), {"st_mode": stat.S_IFIFO})()
            if fd == 0
            else real_fstat(fd)
        ),
    )

    r_acp_on = runner.invoke(main, ["acp"])
    assert r_acp_on.exit_code == 0, r_acp_on.output
    r_acp_off = runner.invoke(main, ["acp", "--no-trace"])
    assert r_acp_off.exit_code == 0, r_acp_off.output
    assert captured_acp == [True, False]


def test_sessions_sharing_first_8_chars_get_distinct_trace_files(
    tmp_path: Path,
) -> None:
    traces_root = tmp_path / "traces"

    # Web UI ids sharing the first 8 chars ("sess-abc")
    t1 = resolve_session_tracer(
        "web",
        agent_name="build",
        session_id="sess-abc12345",
        traces_root=traces_root,
    )
    assert t1 is not None
    t1.log_event(TurnStarted(prompt="Session 1", agent_name="build"))

    t2 = resolve_session_tracer(
        "web",
        agent_name="build",
        session_id="sess-abc99999",
        traces_root=traces_root,
    )
    assert t2 is not None
    t2.log_event(TurnStarted(prompt="Session 2", agent_name="build"))

    assert t1.path != t2.path
    assert t1.path.name.endswith("-build-sess-abc12345.jsonl")
    assert t2.path.name.endswith("-build-sess-abc99999.jsonl")
    assert [ev["prompt"] for ev in load_trace(t1.path)] == ["Session 1"]
    assert [ev["prompt"] for ev in load_trace(t2.path)] == ["Session 2"]

    # Zed ACP ids sharing the first 8 chars ("acp-abcd")
    z1 = resolve_session_tracer(
        "zed",
        agent_name="build",
        session_id="acp-abcd111111",
        traces_root=traces_root,
    )
    assert z1 is not None
    z1.log_event(TurnStarted(prompt="Zed 1", agent_name="build"))

    z2 = resolve_session_tracer(
        "zed",
        agent_name="build",
        session_id="acp-abcd222222",
        traces_root=traces_root,
    )
    assert z2 is not None
    z2.log_event(TurnStarted(prompt="Zed 2", agent_name="build"))

    assert z1.path != z2.path
    assert z1.path.name.endswith("-build-acp-abcd111111.jsonl")
    assert z2.path.name.endswith("-build-acp-abcd222222.jsonl")
    assert [ev["prompt"] for ev in load_trace(z1.path)] == ["Zed 1"]
    assert [ev["prompt"] for ev in load_trace(z2.path)] == ["Zed 2"]
