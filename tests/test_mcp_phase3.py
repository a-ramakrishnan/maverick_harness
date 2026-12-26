"""Phase 3 tests for MCP client: CLI flags, Zed ACP integration, evals/swarm, status & doctor."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from acp import schema as s
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import (
    MelAcpAgent,
    build_acp_available_commands,
)
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.cli import _run_doctor, main
from maverick_harness.commands import TUI_COMMANDS
from maverick_harness.evals.runner import EvalCase, EvalRunner
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.mcp.config import (
    clean_acp_server_name,
    convert_acp_mcp_servers,
    default_user_mcp_config_path,
    merge_mcp_config_with_acp,
    resolve_mcp_config,
)
from maverick_harness.mcp.session import (
    McpServerStatus,
    McpSession,
    format_mcp_status,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.tui.app import run_tui
from tests.fixtures.mcp_fixture import make_fixture_mcp_server

STDIO_FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_stdio_server.py"


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _run_tool_once_model(tool_name: str, args: dict[str, Any]) -> FunctionModel:
    step = 0

    def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=tool_name,
                        args=args,
                        tool_call_id=f"tc_{tool_name}_{step}",
                    )
                ]
            )
        last_req = messages[-1]
        assert isinstance(last_req, ModelRequest)
        returns = [p for p in last_req.parts if isinstance(p, ToolReturnPart)]
        content = str(returns[-1].content) if returns else ""
        return ModelResponse(parts=[TextPart(content=f"RESULT:{content}")])

    return FunctionModel(_fn)


@dataclass
class _FakeAcpClient:
    """In-memory ACP client capturing updates and answering permission requests."""

    updates: list[tuple[str, Any]] = field(default_factory=list)
    permission_requests: list[tuple[str, Any, list[Any]]] = field(default_factory=list)
    permission_policy: Any = None  # callable(tool_name) -> option_id

    async def session_update(self, *, session_id: str, update: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self,
        *,
        session_id: str,
        tool_call: Any,
        options: list[Any],
    ) -> s.RequestPermissionResponse:
        self.permission_requests.append((session_id, tool_call, options))
        option_id = "allow_once"
        if callable(self.permission_policy):
            option_id = self.permission_policy(tool_call.name)
        return s.RequestPermissionResponse(
            outcome=s.AllowedOutcome(outcome="selected", option_id=option_id)
        )

    def reply_texts(self, session_id: str) -> list[str]:
        out: list[str] = []
        for sid, upd in self.updates:
            if sid == session_id and isinstance(upd, s.AgentMessageChunk):
                text = getattr(upd.content, "text", "")
                if text:
                    out.append(text)
        return out


# ---------------------------------------------------------------------------
# 1. CLI flags (--mcp-config, --no-mcp) & config warnings
# ---------------------------------------------------------------------------


def test_flags_no_mcp_and_explicit_config_in_headless_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    monkeypatch.chdir(tmp_path)

    # User config has "user_srv"; explicit config has only "alt_srv".
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "user_srv": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                }
            }
        },
    )
    alt_cfg = tmp_path / "alt_mcp.json"
    _write_json(
        alt_cfg,
        {
            "mcpServers": {
                "alt_srv": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                }
            }
        },
    )

    seen_tools: list[set[str]] = []

    def _capture_model(_spec: str) -> FunctionModel:
        def _fn(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen_tools.append({t.name for t in info.function_tools})
            return ModelResponse(parts=[TextPart(content="ok")])

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _capture_model)
    runner = CliRunner()

    # --no-mcp connects nothing, even with user config present.
    res_no = runner.invoke(
        main,
        ["--prompt", "hi", "--no-mcp", "--no-trace", "--model", "openai:gpt-6.1-terra"],
    )
    assert res_no.exit_code == 0, res_no.output
    assert seen_tools
    assert not any(t.startswith(("user_srv_", "alt_srv_")) for t in seen_tools[-1])

    # --mcp-config X connects ONLY X (not user_srv).
    res_alt = runner.invoke(
        main,
        [
            "--prompt",
            "hi",
            "--mcp-config",
            str(alt_cfg),
            "--no-trace",
            "--model",
            "openai:gpt-6.1-terra",
        ],
    )
    assert res_alt.exit_code == 0, res_alt.output
    assert "alt_srv_ping" in seen_tools[-1]
    assert "user_srv_ping" not in seen_tools[-1]


def test_flags_mutually_exclusive_usage_error(tmp_path: Path) -> None:
    cfg = tmp_path / "m.json"
    _write_json(cfg, {"mcpServers": {}})
    runner = CliRunner()

    for argv in (
        ["--prompt", "hi", "--mcp-config", str(cfg), "--no-mcp"],
        ["acp", "--mcp-config", str(cfg), "--no-mcp"],
        ["doctor", "--mcp-config", str(cfg), "--no-mcp"],
    ):
        res = runner.invoke(main, argv)
        assert res.exit_code != 0
        assert "Cannot combine --mcp-config with --no-mcp" in res.output


def test_flags_serve_and_acp_forward_mcp_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cfg = tmp_path / "custom.json"
    _write_json(cfg, {"mcpServers": {}})
    runner = CliRunner()

    # 1. --serve forwards mcp_config_path & mcp_enabled to create_app.
    serve_calls: list[dict[str, Any]] = []

    class _DummyState:
        api_token = "tok"

        class _Store:
            def close(self) -> None:
                pass

        session_store = _Store()

    class _DummyApp:
        state = _DummyState()

    def _fake_create_app(**kwargs: Any) -> Any:
        serve_calls.append(kwargs)
        return _DummyApp()

    monkeypatch.setattr(
        "maverick_harness.cli._check_port_available", lambda _h, _p: None
    )
    monkeypatch.setattr("maverick_harness.server.app.create_app", _fake_create_app)
    monkeypatch.setattr("maverick_harness.server.app.get_static_ui_dir", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.server.lifecycle.ReadyNotifyingServer.run",
        lambda *_a, **_kw: None,
    )

    r1 = runner.invoke(
        main,
        ["--serve", "--no-browser", "--mcp-config", str(cfg)],
    )
    assert r1.exit_code == 0, r1.output
    assert serve_calls[-1]["mcp_config_path"] == cfg
    assert serve_calls[-1]["mcp_enabled"] is True

    r2 = runner.invoke(main, ["--serve", "--no-browser", "--no-mcp"])
    assert r2.exit_code == 0, r2.output
    assert serve_calls[-1]["mcp_config_path"] is None
    assert serve_calls[-1]["mcp_enabled"] is False

    # 2. `mel acp` forwards mcp_config_path & mcp_enabled to run_acp_stdio.
    acp_calls: list[dict[str, Any]] = []

    async def _fake_run_acp_stdio(**kwargs: Any) -> None:
        acp_calls.append(kwargs)

    monkeypatch.setattr(
        "maverick_harness.acp.server.run_acp_stdio", _fake_run_acp_stdio
    )

    r3 = runner.invoke(main, ["acp", "--mcp-config", str(cfg)])
    assert r3.exit_code == 0, r3.output
    assert acp_calls[-1]["mcp_config_path"] == cfg
    assert acp_calls[-1]["mcp_enabled"] is True

    r4 = runner.invoke(main, ["acp", "--no-mcp"])
    assert r4.exit_code == 0, r4.output
    assert acp_calls[-1]["mcp_config_path"] is None
    assert acp_calls[-1]["mcp_enabled"] is False


def test_config_error_warns_once_and_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from maverick_harness.server.app import create_app

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text("{not valid json", encoding="utf-8")

    workspace = tmp_path / "repo"
    workspace.mkdir()
    app = create_app(
        api_token="warn-tok",
        sessions_db_path=tmp_path / "s.db",
        default_workspace_root=workspace,
    )
    app.state.session_store.close()
    err = capsys.readouterr().err
    assert str(user_cfg) in err
    assert "warning" in err.lower()


# ---------------------------------------------------------------------------
# 2. Zed ACP server conversion & merge
# ---------------------------------------------------------------------------


def test_zed_acp_server_conversion_and_name_cleaning(tmp_path: Path) -> None:
    seen: set[str] = set()
    assert clean_acp_server_name("My Server!", seen) == "My_Server_"
    assert clean_acp_server_name("My Server!", seen) == "My_Server__2"
    long_name = "a" * 40
    cleaned_long = clean_acp_server_name(long_name, seen)
    assert len(cleaned_long) == 32
    cleaned_long_2 = clean_acp_server_name(long_name, seen)
    assert len(cleaned_long_2) == 32
    assert cleaned_long_2.endswith("_2")

    acp_servers = [
        s.McpServerStdio(
            name="My Server!",
            command=sys.executable,
            args=[str(STDIO_FIXTURE_SCRIPT)],
            env=[s.EnvVariable(name="FOO", value="bar")],
        ),
        s.McpServerStdio(
            name="My Server!",
            command=sys.executable,
            args=[str(STDIO_FIXTURE_SCRIPT)],
            env=[],
        ),
        s.HttpMcpServer(
            name="docs",
            url="https://docs.example.com/mcp",
            headers=[s.HttpHeader(name="Authorization", value="Bearer tok123")],
        ),
        s.SseMcpServer(
            name="events",
            url="https://events.example.com/sse",
            headers=[s.HttpHeader(name="X-Api", value="abc")],
        ),
        s.AcpMcpServer(
            name="editor_bridge",
            server_id="zed-internal-1",
        ),
    ]

    entries = convert_acp_mcp_servers(acp_servers, workspace_root=tmp_path)
    by_name = {e.name: e for e in entries}

    assert set(by_name) == {
        "My_Server_",
        "My_Server__2",
        "docs",
        "events",
        "editor_bridge",
    }
    assert by_name["My_Server_"].status == "ready"
    assert by_name["My_Server_"].source == "acp"
    assert by_name["My_Server_"].transport == "stdio"
    assert by_name["My_Server_"].env == {"FOO": "bar"}
    assert by_name["My_Server__2"].status == "ready"

    assert by_name["docs"].status == "ready"
    assert by_name["docs"].transport == "http"
    assert by_name["docs"].headers == {"Authorization": "Bearer tok123"}

    assert by_name["events"].status == "ready"
    assert by_name["events"].transport == "sse"
    assert by_name["events"].headers == {"X-Api": "abc"}

    assert by_name["editor_bridge"].status == "skipped"
    assert by_name["editor_bridge"].source == "acp"
    assert "runs through the editor; not supported" in by_name["editor_bridge"].reason


def test_zed_server_replaces_user_server_with_same_name(tmp_path: Path) -> None:
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "shared": {"url": "https://user.example.com/mcp"},
                "user_only": {"url": "https://only-user.example.com/mcp"},
            }
        },
    )
    base = resolve_mcp_config(workspace_root=tmp_path)
    acp_entries = convert_acp_mcp_servers(
        [
            s.HttpMcpServer(
                name="shared",
                url="https://zed.example.com/mcp",
                headers=[],
            )
        ],
        workspace_root=tmp_path,
    )
    merged = merge_mcp_config_with_acp(base, acp_entries)
    by_name = {e.name: e for e in merged.servers}
    assert by_name["shared"].source == "acp"
    assert by_name["shared"].url == "https://zed.example.com/mcp"
    assert by_name["user_only"].source == "user"


# ---------------------------------------------------------------------------
# 3. Zed ACP sessions: capabilities, permissions, load_session, /agent, close_all
# ---------------------------------------------------------------------------


def test_acp_initialize_advertises_http_and_sse_mcp_capabilities(
    tmp_path: Path,
) -> None:
    async def _run() -> s.InitializeResponse:
        agent = MelAcpAgent(acp_db_path=tmp_path / "acp.db")
        try:
            return await agent.initialize(protocol_version=1)
        finally:
            await agent.close_all()

    resp = asyncio.run(_run())
    assert resp.agent_capabilities is not None
    assert resp.agent_capabilities.mcp_capabilities is not None
    assert resp.agent_capabilities.mcp_capabilities.http is True
    assert resp.agent_capabilities.mcp_capabilities.sse is True


def test_acp_zed_session_permissions_allow_always_load_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "proj"
    ws.mkdir()
    db_path = tmp_path / "acp.db"

    step = 0

    def _model(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        tool_names = {t.name for t in info.function_tools}
        if step == 1:
            assert "zed_std_ping" in tool_names
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="zed_std_ping",
                        args={"text": "one"},
                        tool_call_id="c1",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="zed_std_ping",
                        args={"text": "two"},
                        tool_call_id="c2",
                    )
                ]
            )
        if step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="zed_std_get_pid",
                        args={},
                        tool_call_id="c3",
                    )
                ]
            )
        last_req = _msgs[-1]
        assert isinstance(last_req, ModelRequest)
        ret = next(p for p in last_req.parts if isinstance(p, ToolReturnPart))
        return ModelResponse(parts=[TextPart(content=f"PID:{ret.content}")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(_model)
    )

    zed_stdio = [
        s.McpServerStdio(
            name="zed_std",
            command=sys.executable,
            args=[str(STDIO_FIXTURE_SCRIPT)],
            env=[],
        )
    ]

    async def _run() -> tuple[list[str], int, int]:
        client = _FakeAcpClient(
            permission_policy=lambda name: (
                "allow_always" if name == "zed_std_ping" else "allow_once"
            )
        )
        agent = MelAcpAgent(acp_db_path=db_path)
        agent.on_connect(client)  # type: ignore[arg-type]
        try:
            created = await agent.new_session(cwd=str(ws), mcp_servers=zed_stdio)
            sid = created.session_id

            resp = await agent.prompt(
                session_id=sid,
                prompt=[s.TextContentBlock(type="text", text="run zed mcp tools")],
            )
            assert resp.stop_reason == "end_turn"
            asked_names = [tc.name for _, tc, _ in client.permission_requests]
            joined = "".join(client.reply_texts(sid))
            assert "PID:" in joined
            pid1 = int(joined.split("PID:", 1)[1].strip())
            assert _pid_exists(pid1)

            # load_session closes the old MCP process and connects a fresh one.
            step_before_reload = step
            step_box = [0]

            def _reload_model(
                _msgs: list[ModelMessage], _info: AgentInfo
            ) -> ModelResponse:
                step_box[0] += 1
                if step_box[0] == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="zed_std_get_pid",
                                args={},
                                tool_call_id="c_reload",
                            )
                        ]
                    )
                last_req = _msgs[-1]
                assert isinstance(last_req, ModelRequest)
                ret = next(p for p in last_req.parts if isinstance(p, ToolReturnPart))
                return ModelResponse(
                    parts=[TextPart(content=f"RELOAD_PID:{ret.content}")]
                )

            monkeypatch.setattr(
                "maverick_harness.agent.loop.create_model",
                lambda _s: FunctionModel(_reload_model),
            )
            assert step_before_reload >= 3
            await agent.load_session(cwd=str(ws), session_id=sid, mcp_servers=zed_stdio)
            # Old process should exit quickly
            deadline = time.monotonic() + 15.0
            while _pid_exists(pid1) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert not _pid_exists(pid1)

            await agent.prompt(
                session_id=sid,
                prompt=[s.TextContentBlock(type="text", text="pid after reload")],
            )
            reloaded_text = "".join(client.reply_texts(sid))
            pid2 = int(reloaded_text.split("RELOAD_PID:", 1)[1].strip())
            assert _pid_exists(pid2)
            assert pid2 != pid1
            return asked_names, pid1, pid2
        finally:
            await agent.close_all()

    asked_names, _pid1, pid2 = asyncio.run(_run())
    # zed_std_ping asked once -> allow_always skipped second zed_std_ping ->
    # zed_std_get_pid STILL asked!
    assert asked_names == ["zed_std_ping", "zed_std_get_pid"]

    # After close_all(), the second stdio MCP process must be gone too.
    deadline = time.monotonic() + 15.0
    while _pid_exists(pid2) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_exists(pid2)


def test_acp_agent_switch_reuses_mcp_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "proj"
    ws.mkdir()

    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "demo": {
                    "url": "http://demo.local/mcp",
                    "read_only": True,
                }
            }
        },
    )
    _, transport = make_fixture_mcp_server("demo")

    async def _run() -> int:
        client = _FakeAcpClient()
        agent = MelAcpAgent(
            acp_db_path=tmp_path / "acp.db",
            mcp_client_overrides={"demo": transport},
        )
        agent.on_connect(client)  # type: ignore[arg-type]
        try:
            created = await agent.new_session(cwd=str(ws))
            sid = created.session_id
            assert transport.init_count == 1
            await agent.set_config_option("agent", sid, "plan")
            await agent.set_config_option("agent", sid, "build")
            return transport.init_count
        finally:
            await agent.close_all()

    assert asyncio.run(_run()) == 1


# ---------------------------------------------------------------------------
# 4. Evals and swarm: per-task MCP sessions, separate policies, close on fail
# ---------------------------------------------------------------------------


def test_eval_runner_calls_mcp_fixture_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cfg = tmp_path / "eval_mcp.json"
    _write_json(
        cfg,
        {
            "mcpServers": {
                "demo": {
                    "url": "http://demo.local/mcp",
                    "read_only": True,
                }
            }
        },
    )
    _, transport = make_fixture_mcp_server("demo")
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: _run_tool_once_model("demo_ping", {"text": "eval-ok"}),
    )

    runner = EvalRunner(
        suite_name="mcp-eval",
        default_model="openai:gpt-6.1-terra",
        auto_approve=True,
        workspace=tmp_path,
        mcp_config_path=cfg,
        mcp_client_overrides={"demo": transport},
    )
    case = EvalCase(
        id="mcp-ping-eval",
        prompt="Call demo_ping",
        agent_name="explore",
        must_call_tools=["demo_ping"],
        must_contain=["pong:eval-ok"],
    )
    report = asyncio.run(runner.run([case]))
    assert report.passed_count == 1
    assert report.results[0].passed


def test_swarm_tasks_get_separate_policies_and_close_mcp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cfg = tmp_path / "swarm_mcp.json"
    _write_json(
        cfg,
        {
            "mcpServers": {
                "std": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                    "read_only": True,
                }
            }
        },
    )

    # 1. Two tasks with different policies: full_access succeeds, supervised is denied.
    def _model_factory(_spec: str) -> FunctionModel:
        return _run_tool_once_model("std_get_pid", {})

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _model_factory)

    swarm = SwarmRunner(
        default_model="openai:gpt-6.1-terra",
        max_concurrency=2,
        workspace_root=tmp_path,
        mcp_config_path=cfg,
    )
    tasks = [
        SwarmTask(
            id="task-allowed",
            prompt="get pid",
            agent_name="explore",
            permission_mode="full_access",
        ),
        SwarmTask(
            id="task-denied",
            prompt="get pid",
            agent_name="explore",
            permission_mode="supervised",
        ),
    ]
    report = asyncio.run(swarm.run_all(tasks))
    by_id = {r.task_id: r for r in report.results}
    assert by_id["task-allowed"].status == "ok"
    pid_allowed = int(by_id["task-allowed"].output.split("RESULT:", 1)[1].strip())
    assert by_id["task-denied"].status == "ok"
    assert "Permission denied" in by_id["task-denied"].output

    # Both tasks' stdio MCP processes must be closed after the run.
    deadline = time.monotonic() + 15.0
    while _pid_exists(pid_allowed) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_exists(pid_allowed)

    # 2. Failure case: task raises mid-run, yet its stdio MCP session is still closed.
    captured_pid: list[int] = []

    def _failing_model(_spec: str) -> FunctionModel:
        step = 0

        def _fn(msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="std_get_pid",
                            args={},
                            tool_call_id="tc_fail_pid",
                        )
                    ]
                )
            last_req = msgs[-1]
            assert isinstance(last_req, ModelRequest)
            ret = next(p for p in last_req.parts if isinstance(p, ToolReturnPart))
            captured_pid.append(int(str(ret.content).strip()))
            raise RuntimeError("boom after mcp call")

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _failing_model)
    fail_report = asyncio.run(
        swarm.run_all(
            [
                SwarmTask(
                    id="task-boom",
                    prompt="fail after pid",
                    agent_name="explore",
                    permission_mode="full_access",
                )
            ]
        )
    )
    assert fail_report.results[0].status == "error"
    assert len(captured_pid) == 1
    deadline = time.monotonic() + 15.0
    while _pid_exists(captured_pid[0]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_exists(captured_pid[0])


# ---------------------------------------------------------------------------
# 5. Status formatter, TUI /status & /mcp, ACP /status & /mcp, Web API, doctor
# ---------------------------------------------------------------------------


def test_format_mcp_status_covers_all_states_dropped_and_docker() -> None:
    statuses = [
        McpServerStatus(
            name="gh",
            state="connected",
            source="user",
            transport="stdio",
            runs_on_host=True,
            tool_count=2,
            tools=["gh_list", "gh_create"],
            dropped_tools=["gh_read_file collided with built-in"],
        ),
        McpServerStatus(
            name="docs",
            state="skipped",
            reason="Missing environment variable(s): DOCS_TOKEN.",
            source="user",
            transport="http",
            runs_on_host=False,
        ),
        McpServerStatus(
            name="broken",
            state="failed",
            reason="Failed to connect: timeout",
            source="user",
            transport="stdio",
            runs_on_host=True,
        ),
    ]

    local_text = "\n".join(format_mcp_status(statuses, "local", include_tools=True))
    assert "gh: connected (2 tools)" in local_text
    assert "gh_list, gh_create" in local_text
    assert "gh_read_file collided with built-in" in local_text
    assert "docs: skipped — Missing environment variable(s): DOCS_TOKEN." in local_text
    assert "broken: failed — Failed to connect: timeout" in local_text
    assert "runs on this machine" not in local_text

    docker_text = "\n".join(format_mcp_status(statuses, "docker"))
    assert "gh: connected (2 tools) (runs on this machine)" in docker_text
    assert "docs: skipped — Missing environment variable(s): DOCS_TOKEN." in docker_text
    assert (
        "docs: skipped" in docker_text
        and "runs on this machine" not in docker_text.splitlines()[2]
    )


def test_tui_and_acp_status_and_mcp_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "proj"
    ws.mkdir()

    # /mcp is listed in TUI_COMMANDS (/help) and ACP available commands.
    assert any(cmd == "/mcp" for cmd, _, _ in TUI_COMMANDS)
    assert any(c.name == "mcp" for c in build_acp_available_commands())

    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "demo": {"url": "http://demo.local/mcp", "read_only": True},
                "missing": {"command": "nonexistent-mcp-bin-xyz"},
            }
        },
    )
    _, transport = make_fixture_mcp_server("demo")

    # 1. ACP /status and /mcp
    async def _run_acp() -> tuple[str, str]:
        client = _FakeAcpClient()
        agent = MelAcpAgent(
            acp_db_path=tmp_path / "acp.db",
            mcp_client_overrides={"demo": transport},
        )
        agent.on_connect(client)  # type: ignore[arg-type]
        try:
            sid = (await agent.new_session(cwd=str(ws))).session_id
            await agent.prompt(
                session_id=sid,
                prompt=[s.TextContentBlock(type="text", text="/status")],
            )
            status_reply = client.reply_texts(sid)[-1]
            await agent.prompt(
                session_id=sid,
                prompt=[s.TextContentBlock(type="text", text="/mcp")],
            )
            mcp_reply = client.reply_texts(sid)[-1]
            return status_reply, mcp_reply
        finally:
            await agent.close_all()

    acp_status, acp_mcp = asyncio.run(_run_acp())
    assert "demo: connected" in acp_status
    assert "missing: skipped" in acp_status
    assert "demo_ping" in acp_mcp

    # 2. TUI /status and /mcp
    inputs = iter(["/status", "/mcp", "/exit"])

    class _StubPromptSession:
        async def prompt_async(self, *_a: Any, **_kw: Any) -> str:
            return next(inputs)

    monkeypatch.setattr("maverick_harness.tui.app.PromptSession", _StubPromptSession)
    buf_console = Console(record=True, width=120)

    async def _run_tui() -> None:
        cfg = resolve_mcp_config(workspace_root=ws)
        policy = PermissionPolicy(mode="full_access")
        async with McpSession.from_config(
            cfg, policy=policy, client_overrides={"demo": transport}
        ) as mcp_sess:
            ag = build_agent_from_spec("build", policy=policy, mcp_session=mcp_sess)
            runner = HarnessRunner(ag)
            try:
                await run_tui(runner, mcp_session=mcp_sess, console=buf_console)
            finally:
                ag.close()

    asyncio.run(_run_tui())
    tui_out = buf_console.export_text()
    assert "demo: connected" in tui_out
    assert "missing: skipped" in tui_out
    assert "demo_ping" in tui_out


def test_web_api_get_session_by_id_returns_mcp_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from maverick_harness.server.app import create_app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    workspace = tmp_path / "repo"
    workspace.mkdir()
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "std": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                },
                "missing": {"command": "no-such-mcp-binary-xyz"},
            }
        },
    )

    token = "mcp-get-session-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_app(
        api_token=token,
        sessions_db_path=tmp_path / "s.db",
        default_workspace_root=workspace,
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            sid = client.post(
                "/api/sessions",
                headers=headers,
                json={"workspace_root": str(workspace)},
            ).json()["session_id"]

            resp = client.get(f"/api/sessions/{sid}", headers=headers)
            assert resp.status_code == 200
            data = resp.json()
            by_name = {m["name"]: m for m in data["mcp_servers"]}
            assert by_name["std"]["state"] == "connected"
            assert by_name["std"]["tool_count"] == 3
            assert by_name["missing"]["state"] == "skipped"

            client.delete(f"/api/sessions/{sid}", headers=headers)
    finally:
        app.state.session_store.close()


def test_mel_doctor_probes_mcp_servers_and_never_prints_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_secret = "super-secret-env-token-991122"
    hdr_secret = "super-secret-header-token-883344"
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    monkeypatch.setenv("DOC_ENV_SECRET", env_secret)
    monkeypatch.setenv("DOC_HDR_SECRET", hdr_secret)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)

    cfg = tmp_path / "doctor_mcp.json"
    _write_json(
        cfg,
        {
            "mcpServers": {
                "working": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                    "env": {"SECRET_TOKEN": "${DOC_ENV_SECRET}"},
                },
                "missing_cmd": {
                    "command": "nonexistent-doctor-bin-xyz",
                    "env": {"SECRET_TOKEN": "${DOC_ENV_SECRET}"},
                },
                "bad_http": {
                    "url": "ftp://example.com/${DOC_HDR_SECRET}",
                    "headers": {"Authorization": "Bearer ${DOC_HDR_SECRET}"},
                },
            }
        },
    )

    console = Console(record=True, width=140)
    code = _run_doctor(console, mcp_config_path=cfg, mcp_enabled=True)
    out = console.export_text()

    assert code == 0
    assert "working: connected (3 tools)" in out
    assert "missing_cmd: skipped" in out
    assert "bad_http: skipped" in out
    assert env_secret not in out
    assert hdr_secret not in out


def test_f3_api_swarm_run_rejects_task_level_full_access_without_flag(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient

    from maverick_harness.server.app import create_app

    workspace = tmp_path / "repo"
    workspace.mkdir()
    token = "test-f3-token"
    headers = {"Authorization": f"Bearer {token}"}

    app = create_app(
        api_token=token,
        allow_api_auto_approve=False,
        sessions_db_path=tmp_path / "s.db",
        default_workspace_root=workspace,
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            r1 = client.post(
                "/api/swarm/run",
                headers=headers,
                json={
                    "workspace_root": str(workspace),
                    "tasks": [
                        {
                            "id": "t1",
                            "prompt": "hi",
                            "permission_mode": "full_access",
                        }
                    ],
                },
            )
            assert r1.status_code == 403

            r2 = client.post(
                "/api/swarm/run",
                headers=headers,
                json={
                    "workspace_root": str(workspace),
                    "tasks": [
                        {
                            "id": "t2",
                            "prompt": "hi",
                            "auto_approve": True,
                        }
                    ],
                },
            )
            assert r2.status_code == 403
    finally:
        app.state.session_store.close()
