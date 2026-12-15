"""Comprehensive tests for M2 Phase 5: risk class & prompt-reason transparency across all surfaces."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent, _tool_kind
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.mcp.config import McpServerEntry, default_user_mcp_config_path
from maverick_harness.mcp.session import McpSession, format_mcp_status
from maverick_harness.permissions.evaluators import Decision
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.risk import RiskClass
from maverick_harness.permissions.summary import (
    describe_policy,
    format_permissions_block,
    format_policy_why,
    risk_kind_for_acp,
)
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import make_terminal_approver, run_tui
from tests.fixtures.mcp_fixture import make_fixture_mcp_server

STDIO_FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_stdio_server.py"
TEST_TOKEN = "phase5-test-token"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _run_tool_once_model(tool_name: str, args: dict[str, Any]) -> FunctionModel:
    step = 0

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=args, tool_call_id="c1")]
            )
        last = ""
        for msg in reversed(messages):
            for part in getattr(msg, "parts", []):
                if isinstance(part, ToolReturnPart):
                    last = str(part.content)
                    break
            if last:
                break
        return ModelResponse(parts=[TextPart(content=f"DONE:{last}")])

    return FunctionModel(_fn)


async def _stream_sse_asgi(
    app: Any, path: str, payload: dict[str, Any]
) -> AsyncIterator[dict[str, Any]]:
    """Drive FastAPI's ASGI SSE stream directly so events arrive incrementally."""
    body = json.dumps(payload).encode("utf-8")
    sent_body = False
    chunks: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body":
            data = message.get("body", b"")
            if data:
                await chunks.put(data)
            if not message.get("more_body", False):
                await chunks.put(None)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:8420"),
            (b"authorization", f"Bearer {TEST_TOKEN}".encode()),
            (b"content-type", b"application/json"),
            (b"accept", b"text/event-stream"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8420),
    }

    task = asyncio.create_task(app(scope, receive, send))
    buf = ""
    try:
        while True:
            chunk = await chunks.get()
            if chunk is None:
                break
            buf += chunk.decode("utf-8")
            while "\n\n" in buf:
                frame, buf = buf.split("\n\n", 1)
                for line in frame.splitlines():
                    if line.startswith("data: "):
                        yield json.loads(line[6:])
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


# ---------------------------------------------------------------------------
# 1. Shared describe_policy() & risk_kind_for_acp()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["supervised", "auto_edits", "full_access"])
def test_describe_policy_class_actions_match_evaluate(mode: str) -> None:
    policy = PermissionPolicy(mode=mode)  # type: ignore[arg-type]
    policy.risk_registry.register("docs_fetch", RiskClass.EGRESS)
    policy.risk_registry.register("gh_create_issue", RiskClass.EXTERNAL)

    summary = describe_policy(policy)
    assert summary.mode == mode

    representative_tools: dict[str, tuple[str, dict[str, Any]]] = {
        "read": ("read_file", {"path": "README.md"}),
        "write_local": ("write_file", {"path": "notes.txt", "content": "hi"}),
        "exec": ("run_bash", {"command": "echo ok"}),
        "egress": ("docs_fetch", {"url": "https://example.com"}),
        "external": ("gh_create_issue", {"title": "bug"}),
    }
    for cls_name, (tool_name, args) in representative_tools.items():
        actual = policy.evaluate(tool_name, args)[0]
        expected = (
            Decision.ALLOW
            if summary.class_actions[cls_name] == "allow"
            else Decision.ASK
        )
        assert actual is expected, f"mode={mode}, class={cls_name}"


def test_describe_policy_lists_mcp_classes_always_ask_and_rules(
    tmp_path: Path,
) -> None:
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        '[[rules]]\nname = "no-prod-db"\ntools = ["run_bash"]\n'
        'command_regex = "psql .*prod"\ndecision = "ask"\n'
        'reason = "Check prod queries"\n',
        encoding="utf-8",
    )
    policy = build_policy(
        mode="auto_edits",
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )
    policy.allowed_tools.add("github_create_issue")
    policy.risk_registry.register("github_search_issues", RiskClass.READ)
    policy.risk_registry.register(
        "github_merge_pr", RiskClass.EXTERNAL, always_ask=True
    )

    summary = describe_policy(policy)
    assert summary.allowed_tools == ["github_create_issue"]
    assert summary.always_ask == ["github_merge_pr"]

    by_name = {t.name: t for t in summary.tools}
    assert by_name["github_search_issues"].risk_class == "read"
    assert by_name["github_search_issues"].builtin is False
    assert by_name["github_merge_pr"].risk_class == "external"
    assert by_name["github_merge_pr"].always_ask is True
    assert by_name["run_bash"].risk_class == "exec"
    assert by_name["run_bash"].builtin is True

    assert len(summary.evaluators) == 1
    assert summary.evaluators[0].name == "project_policy"
    assert "no-prod-db" in summary.evaluators[0].detail

    assert format_policy_why("mode", "supervised") == "mode (supervised)"
    assert format_policy_why("hard_floor") == "hard floor"
    assert format_policy_why("evaluator:project_policy:no-prod-db") == "rule no-prod-db"


def test_risk_kind_for_acp_mapping() -> None:
    assert risk_kind_for_acp(RiskClass.READ) == "read"
    assert risk_kind_for_acp(RiskClass.WRITE_LOCAL) == "edit"
    assert risk_kind_for_acp(RiskClass.EXEC) == "execute"
    assert risk_kind_for_acp(RiskClass.EGRESS) == "fetch"
    assert risk_kind_for_acp(RiskClass.EXTERNAL) == "other"


def test_describe_policy_honors_custom_read_only_and_edit_tools() -> None:
    """F20: describe_policy must use policy.classify() so embedded custom sets match."""
    policy = PermissionPolicy(
        mode="auto_edits",
        read_only_tools={"read_file", "custom_reader"},
        edit_tools={"write_file", "custom_editor"},
    )
    summary = describe_policy(
        policy, tool_names=["custom_reader", "custom_editor", "unknown_tool"]
    )
    by_name = {t.name: t.risk_class for t in summary.tools}
    assert by_name == {
        "custom_reader": "read",
        "custom_editor": "write_local",
        "unknown_tool": "external",
    }
    assert _tool_kind("custom_reader", policy) == "read"
    assert _tool_kind("custom_editor", policy) == "edit"


# ---------------------------------------------------------------------------
# 2. Server ApprovalRequired events, approval resolution mode, and /policy endpoint
# ---------------------------------------------------------------------------


def test_server_approval_required_carries_risk_class_source_and_once_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        '[[rules]]\nname = "no-prod-db"\ntools = ["run_bash"]\n'
        'command_regex = "psql .*prod"\ndecision = "ask"\n'
        'reason = "Check prod queries"\n',
        encoding="utf-8",
    )

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fixture": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "risk": {"default": "egress", "tools": {"ping": "read"}},
                        "always_ask": ["get_pid"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    scenarios: list[tuple[str, str, dict[str, Any], str, str, bool]] = [
        # (mode, tool, args, expected_risk, expected_source, expected_once_only)
        ("supervised", "run_bash", {"command": "echo hi"}, "exec", "mode", False),
        (
            "full_access",
            "write_file",
            {"path": ".maverick/mcp.json", "content": "{}"},
            "write_local",
            "hard_floor",
            True,
        ),
        (
            "full_access",
            "run_bash",
            {"command": "psql prod-db"},
            "exec",
            "evaluator:project_policy:no-prod-db",
            True,
        ),
        (
            "full_access",
            "fixture_get_pid",
            {},
            "egress",
            "hard_floor",
            True,
        ),
    ]

    async def _run_all() -> None:
        for idx, (mode, tool_name, tool_args, exp_risk, exp_src, exp_once) in enumerate(
            scenarios
        ):

            def _make_builder(tn: str, ta: dict[str, Any]) -> Any:
                def _builder(agent_name: str, **kwargs: Any) -> Any:
                    agent = build_agent_from_spec(agent_name, **kwargs)
                    agent._agent.model = _run_tool_once_model(tn, ta)
                    return agent

                return _builder

            app = create_app(
                default_model="openai:gpt-4o-mini",
                agent_builder=_make_builder(tool_name, tool_args),
                sessions_db_path=tmp_path / f"s_{idx}.db",
                api_token=TEST_TOKEN,
                allow_api_auto_approve=True,
                default_workspace_root=tmp_path,
            )
            try:
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://127.0.0.1:8420",
                        headers=AUTH_HEADERS,
                    ) as client,
                ):
                    created = await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(tmp_path),
                            "permission_mode": mode,
                        },
                    )
                    assert created.status_code == 200, created.text
                    sid = created.json()["session_id"]

                    captured: dict[str, Any] | None = None
                    async for ev in _stream_sse_asgi(
                        app, f"/api/sessions/{sid}/turns", {"prompt": "go"}
                    ):
                        if ev["event_type"] == "ApprovalRequired":
                            captured = ev
                            res = await client.post(
                                f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                                json={"decision": "deny"},
                            )
                            assert res.status_code == 200
                            assert res.json()["permission_mode"] == mode
                            break
                    assert captured is not None, f"No ApprovalRequired for {tool_name}"
                    assert captured["risk_class"] == exp_risk
                    assert captured["policy_source"] == exp_src
                    assert captured["once_only"] is exp_once
            finally:
                app.state.session_store.close()

    asyncio.run(_run_all())


def test_server_policy_endpoint_and_approval_mode_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        '[[rules]]\nname = "ask-egress"\nrisk = ["egress"]\ndecision = "ask"\n'
        'reason = "Check egress"\n',
        encoding="utf-8",
    )
    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fixture": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "risk": {"default": "external", "tools": {"ping": "read"}},
                        "always_ask": ["get_pid"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def _builder(agent_name: str, **kwargs: Any) -> Any:
        agent = build_agent_from_spec(agent_name, **kwargs)
        agent._agent.model = _run_tool_once_model(
            "fixture_echo_env", {"var_name": "PATH"}
        )
        return agent

    app = create_app(
        default_model="openai:gpt-4o-mini",
        agent_builder=_builder,
        sessions_db_path=tmp_path / "policy_ep.db",
        api_token=TEST_TOKEN,
        allow_api_auto_approve=True,
        default_workspace_root=tmp_path,
    )

    async def _run() -> None:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers=AUTH_HEADERS,
                ) as client,
            ):
                # Unknown session -> 404
                missing = await client.get("/api/sessions/does-not-exist/policy")
                assert missing.status_code == 404

                created = await client.post(
                    "/api/sessions",
                    json={
                        "workspace_root": str(tmp_path),
                        "permission_mode": "supervised",
                    },
                )
                assert created.status_code == 200
                sid = created.json()["session_id"]

                pol_res = await client.get(f"/api/sessions/{sid}/policy")
                assert pol_res.status_code == 200
                pol = pol_res.json()
                assert pol["mode"] == "supervised"
                assert pol["class_actions"] == {
                    "read": "allow",
                    "write_local": "ask",
                    "exec": "ask",
                    "egress": "ask",
                    "external": "ask",
                }
                tools_by_name = {t["name"]: t for t in pol["tools"]}
                assert tools_by_name["read_file"]["risk_class"] == "read"
                assert tools_by_name["run_bash"]["risk_class"] == "exec"
                assert tools_by_name["fixture_ping"]["risk_class"] == "read"
                assert tools_by_name["fixture_echo_env"]["risk_class"] == "external"
                assert "fixture_get_pid" in pol["always_ask"]
                assert any(e["name"] == "project_policy" for e in pol["evaluators"])

                # Clicking allow_session on an MCP tool must NOT switch mode to full_access
                async for ev in _stream_sse_asgi(
                    app, f"/api/sessions/{sid}/turns", {"prompt": "call mcp"}
                ):
                    if ev["event_type"] == "ApprovalRequired":
                        assert ev["tool_name"] == "fixture_echo_env"
                        assert ev["risk_class"] == "external"
                        dec = await client.post(
                            f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                            json={"decision": "allow_session"},
                        )
                        assert dec.status_code == 200
                        dec_body = dec.json()
                        assert dec_body["permission_mode"] == "supervised"
                        assert dec_body["auto_approve"] is False
                        assert "fixture_echo_env" in dec_body["allowed_tools"]
                        break

                # Policy endpoint now lists fixture_echo_env in allowed_tools and mode stays supervised
                pol_after = (await client.get(f"/api/sessions/{sid}/policy")).json()
                assert pol_after["mode"] == "supervised"
                assert "fixture_echo_env" in pol_after["allowed_tools"]
        finally:
            app.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Terminal UI: approval panel, /status, and /mcp
# ---------------------------------------------------------------------------


def test_terminal_approver_shows_risk_class_and_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        '[[rules]]\nname = "no-prod-db"\ntools = ["run_bash"]\n'
        'command_regex = "psql .*prod"\ndecision = "ask"\n'
        'reason = "Check prod queries"\n',
        encoding="utf-8",
    )
    policy = build_policy(
        mode="supervised",
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )

    # Mode ask
    console1 = Console(record=True)
    monkeypatch.setattr(console1, "input", lambda _: "n")
    make_terminal_approver(console1, policy)("run_bash", {"command": "echo hi"})
    out1 = console1.export_text()
    assert "Risk: exec" in out1
    assert "why: mode (supervised)" in out1

    # Hard floor
    console2 = Console(record=True)
    monkeypatch.setattr(console2, "input", lambda _: "n")
    make_terminal_approver(console2, policy)(
        "write_file", {"path": ".maverick/mcp.json", "content": "{}"}
    )
    out2 = console2.export_text()
    assert "Risk: write_local" in out2
    assert "why: hard floor" in out2

    # Rule ask
    console3 = Console(record=True)
    monkeypatch.setattr(console3, "input", lambda _: "n")
    make_terminal_approver(console3, policy)("run_bash", {"command": "psql prod-db"})
    out3 = console3.export_text()
    assert "Risk: exec" in out3
    assert "why: rule no-prod-db" in out3


def test_tui_status_shows_permissions_block_and_mcp_shows_tool_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = McpServerEntry(
        name="demo",
        status="ready",
        source="user",
        transport="http",
        url="http://in-process.local/mcp",
        risk_default=RiskClass.EXTERNAL,
        risk_tools={"ping": RiskClass.READ},
        always_ask=["mutate"],
    )
    policy = PermissionPolicy(mode="auto_edits")
    policy.allowed_tools.add("demo_json_dict")

    class _StubPromptSession:
        def __init__(self, cmds: list[str]) -> None:
            self._cmds = iter(cmds)

        async def prompt_async(self, *_a: Any, **_kw: Any) -> str:
            return next(self._cmds)

    monkeypatch.setattr(
        "maverick_harness.tui.app.PromptSession",
        lambda: _StubPromptSession(["/status", "/mcp", "/exit"]),
    )

    console = Console(record=True, width=140)

    async def _run() -> None:
        async with McpSession(
            [entry],
            policy=policy,
            client_overrides={"demo": transport},
        ) as mcp_sess:
            agent = build_agent_from_spec(
                "build", policy=policy, workspace_root=tmp_path, mcp_session=mcp_sess
            )
            try:
                await run_tui(
                    HarnessRunner(agent),
                    mcp_session=mcp_sess,
                    console=console,
                )
            finally:
                agent.close()

    asyncio.run(_run())
    out = console.export_text()
    assert "Permissions:" in out
    assert "Mode: auto_edits" in out
    assert "read: allow" in out
    assert "write_local: allow" in out
    assert "exec: ask" in out
    assert "Allow always: demo_json_dict" in out
    assert "Always ask: demo_mutate" in out
    assert "demo_ping (read)" in out
    assert "demo_mutate (external, always_ask)" in out


# ---------------------------------------------------------------------------
# 4. Zed ACP: prompt title, risk-based ToolKind, /status, and /mcp
# ---------------------------------------------------------------------------


def test_zed_acp_prompt_title_tool_kind_and_status_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("docs")
    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "docs": {
                        "url": "http://in-process.local/mcp",
                        "risk": {"default": "egress", "tools": {"ping": "read"}},
                        "always_ask": ["mutate"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    perm_requests: list[Any] = []
    sent_chunks: list[str] = []

    class _FakeConn:
        async def session_update(self, session_id: str, update: Any) -> None:
            del session_id
            content = getattr(update, "content", None)
            text = getattr(content, "text", None)
            if isinstance(text, str):
                sent_chunks.append(text)

        async def request_permission(
            self, options: Any, session_id: str, tool_call: Any
        ) -> Any:
            del session_id
            perm_requests.append({"options": options, "tool_call": tool_call})

            class _Resp:
                class outcome:
                    outcome = "selected"
                    option_id = "reject_once"

            return _Resp()

    async def _run() -> None:
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            acp_db_path=tmp_path / "acp.db",
            mcp_client_overrides={"docs": transport},
        )
        acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]
        try:
            resp = await acp_agent.new_session(cwd=str(tmp_path), mcp_servers=[])
            sess = acp_agent._sessions[resp.session_id]
            policy = sess.runner.agent.policy

            # Verify _tool_kind maps directly from risk class
            assert _tool_kind("run_bash", policy) == "execute"
            assert _tool_kind("write_file", policy) == "edit"
            assert _tool_kind("read_file", policy) == "read"
            assert _tool_kind("docs_mutate", policy) == "fetch"
            assert _tool_kind("docs_ping", policy) == "read"

            # Verify ACP approver prompt title includes class & kind matches class
            approver = acp_agent._make_acp_approver([sess])
            await approver("run_bash", {"command": "echo test"})
            await approver("write_file", {"path": "a.txt", "content": "x"})
            await approver("docs_mutate", {"value": "y"})

            # Verify /status includes Permissions block and /mcp includes tool classes
            await acp_agent._maybe_handle_slash_command(sess, "/status")
            await acp_agent._maybe_handle_slash_command(sess, "/mcp")
        finally:
            await acp_agent.close_all()

    asyncio.run(_run())

    assert len(perm_requests) == 3
    tc_bash, tc_write, tc_mcp = (r["tool_call"] for r in perm_requests)
    assert "[exec]" in tc_bash.title
    assert tc_bash.kind == "execute"
    assert "[write_local]" in tc_write.title
    assert tc_write.kind == "edit"
    assert "[egress]" in tc_mcp.title
    assert tc_mcp.kind == "fetch"

    joined = "\n".join(sent_chunks)
    assert "Permissions:" in joined
    assert "Mode: supervised" in joined
    assert "Always ask: docs_mutate" in joined
    assert "docs_ping (read)" in joined
    assert "docs_mutate (egress, always_ask)" in joined


def test_format_mcp_status_and_permissions_block_helpers() -> None:
    policy = PermissionPolicy(mode="supervised")
    policy.risk_registry.register("gh_merge", RiskClass.EXTERNAL, always_ask=True)
    lines = format_permissions_block(policy)
    text = "\n".join(lines)
    assert "Mode: supervised" in text
    assert "read: allow" in text
    assert "external: ask" in text
    assert "Always ask: gh_merge" in text

    _, transport = make_fixture_mcp_server("gh")
    entry = McpServerEntry(
        name="gh",
        status="ready",
        source="user",
        transport="http",
        url="http://in-process.local/mcp",
        risk_default=RiskClass.EXTERNAL,
        risk_tools={"ping": RiskClass.READ},
        always_ask=["mutate"],
    )

    async def _statuses() -> list[Any]:
        async with McpSession(
            [entry], policy=policy, client_overrides={"gh": transport}
        ) as sess:
            return sess.status()

    mcp_out = "\n".join(format_mcp_status(asyncio.run(_statuses()), include_tools=True))
    assert "gh_ping (read)" in mcp_out
    assert "gh_mutate (external, always_ask)" in mcp_out
