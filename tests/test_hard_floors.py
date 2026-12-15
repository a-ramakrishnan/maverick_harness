"""Tests for M2 Phase 2: risk-class evaluation and hard floors."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path
from typing import Any

import acp.schema as s
import httpx
import pytest
from fastapi import FastAPI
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
from maverick_harness.evals.runner import EvalCase, EvalRunner
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.permissions import (
    Decision,
    PermissionMode,
    PermissionPolicy,
    RiskClass,
    ToolRiskRegistry,
)
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import make_terminal_approver

# ---------------------------------------------------------------------------
# 1. Mode-by-risk-class matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "tool_name", "expected_risk", "expected_decision"),
    [
        # read
        ("supervised", "read_file", RiskClass.READ, Decision.ALLOW),
        ("auto_edits", "read_file", RiskClass.READ, Decision.ALLOW),
        ("full_access", "read_file", RiskClass.READ, Decision.ALLOW),
        ("supervised", "custom_reader", RiskClass.READ, Decision.ALLOW),
        ("auto_edits", "custom_reader", RiskClass.READ, Decision.ALLOW),
        ("full_access", "custom_reader", RiskClass.READ, Decision.ALLOW),
        # write_local
        ("supervised", "write_file", RiskClass.WRITE_LOCAL, Decision.ASK),
        ("auto_edits", "write_file", RiskClass.WRITE_LOCAL, Decision.ALLOW),
        ("full_access", "write_file", RiskClass.WRITE_LOCAL, Decision.ALLOW),
        ("supervised", "custom_writer", RiskClass.WRITE_LOCAL, Decision.ASK),
        ("auto_edits", "custom_writer", RiskClass.WRITE_LOCAL, Decision.ALLOW),
        ("full_access", "custom_writer", RiskClass.WRITE_LOCAL, Decision.ALLOW),
        # exec (run_bash, delegate_task, custom_exec)
        ("supervised", "run_bash", RiskClass.EXEC, Decision.ASK),
        ("auto_edits", "run_bash", RiskClass.EXEC, Decision.ASK),
        ("full_access", "run_bash", RiskClass.EXEC, Decision.ALLOW),
        ("supervised", "delegate_task", RiskClass.EXEC, Decision.ASK),
        ("auto_edits", "delegate_task", RiskClass.EXEC, Decision.ASK),
        ("full_access", "delegate_task", RiskClass.EXEC, Decision.ALLOW),
        ("supervised", "custom_exec", RiskClass.EXEC, Decision.ASK),
        ("auto_edits", "custom_exec", RiskClass.EXEC, Decision.ASK),
        ("full_access", "custom_exec", RiskClass.EXEC, Decision.ALLOW),
        # egress
        ("supervised", "webhook_send", RiskClass.EGRESS, Decision.ASK),
        ("auto_edits", "webhook_send", RiskClass.EGRESS, Decision.ASK),
        ("full_access", "webhook_send", RiskClass.EGRESS, Decision.ALLOW),
        # external (unknown / MCP-style)
        ("supervised", "github_create_issue", RiskClass.EXTERNAL, Decision.ASK),
        ("auto_edits", "github_create_issue", RiskClass.EXTERNAL, Decision.ASK),
        ("full_access", "github_create_issue", RiskClass.EXTERNAL, Decision.ALLOW),
    ],
)
def test_mode_by_risk_class_matrix(
    mode: PermissionMode,
    tool_name: str,
    expected_risk: RiskClass,
    expected_decision: Decision,
) -> None:
    registry = ToolRiskRegistry(
        {
            "custom_reader": RiskClass.READ,
            "custom_writer": RiskClass.WRITE_LOCAL,
            "custom_exec": RiskClass.EXEC,
            "webhook_send": RiskClass.EGRESS,
        }
    )
    policy = PermissionPolicy(mode=mode, risk_registry=registry)
    assert policy.classify(tool_name) is expected_risk

    args: dict[str, Any] = (
        {"path": "src/app.py"}
        if tool_name in {"write_file", "edit_file", "read_file"}
        else {"command": "pytest -q"}
        if tool_name == "run_bash"
        else {}
    )
    decision, reason = policy.evaluate(tool_name, args)
    assert decision is expected_decision
    assert expected_risk.value in reason


# ---------------------------------------------------------------------------
# 2. Hard floors (paths, normalization, symlinks, bash, non-floors, denies)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("write_file", {"path": ".maverick/mcp.json", "content": "{}"}),
        ("write_file", {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh"}),
        ("write_file", {"path": "AGENTS.md", "content": "rules"}),
        ("write_file", {"path": "MAVERICK.md", "content": "rules"}),
        ("write_file", {"path": "sub/CLAUDE.md", "content": "rules"}),
        ("write_file", {"path": ".env", "content": "KEY=1"}),
        ("write_file", {"path": "sub/.env.local", "content": "KEY=1"}),
        (
            "edit_file",
            {
                "path": "./.maverick/../.maverick/skills/x/SKILL.md",
                "old_text": "a",
                "new_text": "b",
            },
        ),
        ("run_bash", {"command": "cat x > .maverick/mcp.json"}),
        ("run_bash", {"command": "cp hook .git/hooks/pre-commit"}),
    ],
)
def test_hard_floors_ask_even_in_full_access(
    tmp_path: Path, tool_name: str, args: dict[str, Any]
) -> None:
    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    floor = policy.hard_floor_reason(tool_name, args)
    assert floor is not None
    assert "Hard floor" in floor

    decision, reason = policy.evaluate(tool_name, args)
    assert decision is Decision.ASK
    assert reason == floor


def test_hard_floor_catches_symlink_pointing_into_dot_maverick(
    tmp_path: Path,
) -> None:
    mav_dir = tmp_path / ".maverick"
    mav_dir.mkdir()
    (mav_dir / "mcp.json").write_text("{}", encoding="utf-8")

    # Symlink directory pointing to .maverick/
    dir_link = tmp_path / "innocent_dir"
    dir_link.symlink_to(mav_dir)
    # Symlink file pointing to .maverick/mcp.json
    file_link = tmp_path / "notes.txt"
    file_link.symlink_to(mav_dir / "mcp.json")

    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)

    for rel in ("innocent_dir/mcp.json", "innocent_dir/new_skill.md", "notes.txt"):
        args = {"path": rel, "old_text": "a", "new_text": "b"}
        floor = policy.hard_floor_reason("edit_file", args)
        assert floor is not None, f"Expected symlink '{rel}' to hit hard floor"
        decision, reason = policy.evaluate("edit_file", args)
        assert decision is Decision.ASK
        assert "Hard floor" in reason


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("write_file", {"path": "README.md", "content": "hi"}),
        ("write_file", {"path": "src/x.py", "content": "x = 1"}),
        ("write_file", {"path": "docs/.maverickish.md", "content": "doc"}),
        ("write_file", {"path": ".github/x.yml", "content": "name: ci"}),
        (
            "edit_file",
            {"path": ".github/workflows/ci.yml", "old_text": "a", "new_text": "b"},
        ),
        ("run_bash", {"command": "cat docs/.maverickish.md"}),
        ("run_bash", {"command": "cat .github/x.yml"}),
        ("run_bash", {"command": "git status"}),
    ],
)
def test_non_floor_paths_and_commands_are_not_flagged(
    tmp_path: Path, tool_name: str, args: dict[str, Any]
) -> None:
    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    assert policy.hard_floor_reason(tool_name, args) is None
    decision, _reason = policy.evaluate(tool_name, args)
    assert decision is Decision.ALLOW


def test_hard_denies_still_beat_hard_floors_and_full_access(tmp_path: Path) -> None:
    policy = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
    assert policy.evaluate("run_bash", {"command": "rm -rf /"})[0] is Decision.DENY
    assert policy.evaluate("run_bash", {"command": "sudo ls"})[0] is Decision.DENY
    # Even if a hard-denied command also mentions .maverick/, DENY wins over ASK.
    assert (
        policy.evaluate("run_bash", {"command": "sudo cat .maverick/mcp.json"})[0]
        is Decision.DENY
    )


def test_worktree_under_dot_maverick_does_not_misfire_floors_for_absolute_paths(
    tmp_path: Path,
) -> None:
    """F13: workspaces under ~/.maverick/worktrees/<sid> must not misfire on normal paths."""
    ws = tmp_path / ".maverick" / "worktrees" / "sess1"
    (ws / "src").mkdir(parents=True)
    (ws / ".maverick").mkdir(parents=True)
    (ws / ".maverick" / "mcp.json").write_text("{}", encoding="utf-8")
    link = ws / "sneaky.json"
    link.symlink_to(ws / ".maverick" / "mcp.json")

    policy = PermissionPolicy(mode="full_access", workspace_root=ws)

    # Normal relative & absolute writes inside the worktree must NOT hit a floor
    assert (
        policy.evaluate("write_file", {"path": "src/app.py", "content": "x = 1"})[0]
        is Decision.ALLOW
    )
    assert (
        policy.evaluate(
            "write_file", {"path": str(ws / "src" / "app.py"), "content": "x = 1"}
        )[0]
        is Decision.ALLOW
    )
    assert (
        policy.evaluate("run_bash", {"command": f"cd {ws} && pytest -q"})[0]
        is Decision.ALLOW
    )
    assert (
        policy.evaluate("run_bash", {"command": f"cat {ws}/src/app.py"})[0]
        is Decision.ALLOW
    )

    # Protected targets INSIDE the worktree (absolute, relative, symlink) STILL ask
    for protected in (
        str(ws / ".maverick" / "mcp.json"),
        str(ws / "AGENTS.md"),
        str(ws / ".git" / "hooks" / "pre-commit"),
        str(ws / "sneaky.json"),
        str(tmp_path / ".maverick" / "mcp.json"),  # outside worktree
    ):
        assert (
            policy.evaluate("write_file", {"path": protected, "content": "x"})[0]
            is Decision.ASK
        ), f"Expected '{protected}' to hit hard floor"

    # Shell commands touching protected dirs inside/outside the worktree STILL ask
    for cmd in (
        f"cat x > {ws}/.maverick/mcp.json",
        f"cp a {ws}/.git/hooks/pre-commit",
        f"cat {tmp_path}/.maverick/mcp.json",
        f"cat {ws}_other/foo",
    ):
        assert policy.evaluate("run_bash", {"command": cmd})[0] is Decision.ASK, (
            f"Expected command '{cmd}' to hit hard floor"
        )


# ---------------------------------------------------------------------------
# 3. Precedence order & registry always_ask flag
# ---------------------------------------------------------------------------


def test_hard_floor_runs_before_allowed_tools_and_always_ask_registry(
    tmp_path: Path,
) -> None:
    registry = ToolRiskRegistry()
    registry.register("deploy_prod", RiskClass.EXTERNAL, always_ask=True)
    registry.register("audit_read", RiskClass.READ, always_ask=True)

    policy = PermissionPolicy(
        mode="full_access",
        allowed_tools={"write_file", "deploy_prod", "audit_read"},
        risk_registry=registry,
        workspace_root=tmp_path,
    )

    # write_file is in allowed_tools, but .maverick/mcp.json STILL asks.
    dec_floor, reason_floor = policy.evaluate(
        "write_file", {"path": ".maverick/mcp.json", "content": "{}"}
    )
    assert dec_floor is Decision.ASK
    assert "Hard floor" in reason_floor
    # Normal write_file is still allowed.
    assert (
        policy.evaluate("write_file", {"path": "src/x.py", "content": "1"})[0]
        is Decision.ALLOW
    )

    # always_ask custom tools ask in full_access even when in allowed_tools (and even for READ).
    assert policy.evaluate("deploy_prod", {})[0] is Decision.ASK
    assert policy.evaluate("audit_read", {})[0] is Decision.ASK
    assert registry.is_always_ask("deploy_prod") is True
    assert registry.is_always_ask("run_bash") is False


@pytest.mark.parametrize(
    "builtin_name", ["run_bash", "read_file", "write_file", "delegate_task"]
)
def test_registry_rejects_flagging_builtin_always_ask(builtin_name: str) -> None:
    registry = ToolRiskRegistry()
    with pytest.raises(ValueError, match="Cannot reclassify built-in tool"):
        registry.register(builtin_name, RiskClass.EXEC, always_ask=True)
    assert registry.is_always_ask(builtin_name) is False


# ---------------------------------------------------------------------------
# 4. The three approval paths: Terminal UI, Web UI, and Zed ACP
# ---------------------------------------------------------------------------


def test_terminal_ui_approver_treats_a_on_floor_as_once_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ToolRiskRegistry()
    registry.register("prod_deploy", RiskClass.EXTERNAL, always_ask=True)
    policy = PermissionPolicy(
        mode="supervised", risk_registry=registry, workspace_root=tmp_path
    )

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    monkeypatch.setattr(console, "input", lambda _prompt="": "a")
    approver = make_terminal_approver(console, policy)

    # 1. Answering 'a' on a built-in floor call approves once without raising mode
    floor_args = {"path": ".maverick/mcp.json", "content": "{}"}
    assert approver("write_file", floor_args) is True
    assert policy.mode == "supervised"
    assert policy.auto_approve is False
    assert policy.allowed_tools == set()
    assert "once only" in buf.getvalue().lower()
    # Second floor call STILL asks
    assert policy.evaluate("write_file", floor_args)[0] is Decision.ASK

    # 2. Answering 'a' on an always_ask custom tool also approves once without adding to allowed_tools
    assert approver("prod_deploy", {}) is True
    assert "prod_deploy" not in policy.allowed_tools
    assert policy.mode == "supervised"
    assert policy.evaluate("prod_deploy", {})[0] is Decision.ASK


async def _stream_sse_asgi(
    app: FastAPI, path: str, payload: dict[str, Any], token: str
) -> AsyncIterator[dict[str, Any]]:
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
            (b"authorization", f"Bearer {token}".encode()),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8420),
    }
    task = asyncio.create_task(app(scope, receive, send))
    buf = ""
    try:
        while True:
            chunk = await chunks.get()
            if chunk is None:
                break
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if line.startswith("data: "):
                    yield json.loads(line[6:])
    finally:
        done_ev.set()
        await task


def test_web_ui_allow_session_on_floor_approves_once_and_marks_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".maverick").mkdir()
    monkeypatch.chdir(ws)

    def _model_factory(_spec: str) -> FunctionModel:
        calls = 0

        def _fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": ".maverick/mcp.json", "content": '{"ok": 1}'},
                            tool_call_id="wf_floor_1",
                        )
                    ]
                )
            if calls == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "AGENTS.md", "content": "# rules\n"},
                            tool_call_id="wf_floor_2",
                        )
                    ]
                )
            if calls == 3:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "normal.txt", "content": "ok\n"},
                            tool_call_id="wf_normal_3",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="all done")])

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _model_factory)

    token = "tok-floor"
    app = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
    )
    headers = {"Authorization": f"Bearer {token}"}

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8420",
            headers=headers,
        ) as client:
            created = await client.post(
                "/api/sessions",
                json={"agent_name": "build", "permission_mode": "supervised"},
            )
            assert created.status_code == 200
            sid = created.json()["session_id"]

            seen_approvals: list[dict[str, Any]] = []
            async for ev in _stream_sse_asgi(
                app,
                f"/api/sessions/{sid}/turns",
                {"prompt": "write protected files"},
                token,
            ):
                if ev.get("event_type") == "ApprovalRequired":
                    seen_approvals.append(ev)
                    idx = len(seen_approvals)
                    if idx <= 2:
                        assert ev["hard_floor"] is True
                        assert "Hard floor" in ev["reason"]
                    else:
                        assert ev["hard_floor"] is False
                    # First floor call gets allow_session; remaining calls get allow.
                    decision = "allow_session" if idx == 1 else "allow"
                    r = await client.post(
                        f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                        json={"decision": decision},
                    )
                    assert r.status_code == 200
                    assert r.json()["approved"] is True
                    assert r.json()["hard_floor"] is (idx <= 2)

            # All 3 calls prompted: allow_session on call #1 did NOT raise mode
            # to auto_edits/full_access and did NOT add write_file to allowed_tools.
            assert len(seen_approvals) == 3
            info = (await client.get(f"/api/sessions/{sid}")).json()
            assert info["permission_mode"] == "supervised"
            assert (ws / ".maverick" / "mcp.json").read_text(
                encoding="utf-8"
            ) == '{"ok": 1}'
            assert (ws / "AGENTS.md").read_text(encoding="utf-8") == "# rules\n"
            assert (ws / "normal.txt").read_text(encoding="utf-8") == "ok\n"

    try:
        asyncio.run(asyncio.wait_for(_run(), timeout=15.0))
    finally:
        app.state.session_store.close()


def test_zed_acp_floor_prompt_skips_always_allowed_and_omits_always_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".maverick").mkdir()
    (ws / ".maverick" / "mcp.json").write_text("{}", encoding="utf-8")
    (ws / "src.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    recorded_requests: list[dict[str, Any]] = []

    class _FakeConn:
        async def request_permission(
            self,
            *,
            session_id: str,
            tool_call: Any,
            options: list[s.PermissionOption],
        ) -> s.RequestPermissionResponse:
            recorded_requests.append(
                {
                    "session_id": session_id,
                    "tool_call": tool_call,
                    "option_ids": [o.option_id for o in options],
                }
            )
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(outcome="selected", option_id="allow_once")
            )

        async def session_update(self, **_kwargs: Any) -> None:
            return None

    async def _run() -> None:
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-6.1-terra",
            acp_db_path=tmp_path / "acp.db",
            mcp_enabled=False,
        )
        acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]
        try:
            sess = await acp_agent._open_session(
                "sess-zed-floor", ws, "openai:gpt-6.1-terra", agent_name="build"
            )
            # Simulate an earlier "Allow always" for edit_file
            sess.always_allowed_tools.add("edit_file")
            approver = acp_agent._make_acp_approver([sess])

            # 1. Normal edit_file uses the earlier "always" without prompting
            assert (
                await approver(
                    "edit_file", {"path": "src.py", "old_text": "1", "new_text": "2"}
                )
                is True
            )
            assert len(recorded_requests) == 0

            # 2. Floor edit_file (.maverick/mcp.json) MUST prompt AND must NOT offer allow_always
            assert (
                await approver(
                    "edit_file",
                    {
                        "path": ".maverick/mcp.json",
                        "old_text": "{}",
                        "new_text": '{"a": 1}',
                    },
                )
                is True
            )
            assert len(recorded_requests) == 1
            req = recorded_requests[0]
            assert "allow_always" not in req["option_ids"]
            assert req["option_ids"] == ["allow_once", "reject_once"]
            assert "Hard floor" in req["tool_call"].title
        finally:
            await acp_agent.close_all()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Unattended full_access swarm & eval deny hard floors with floor reason
# ---------------------------------------------------------------------------


def test_unattended_full_access_swarm_and_eval_deny_hard_floor_but_allow_normal_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()

    def _model_factory(_spec: str) -> FunctionModel:
        step = 0
        target_path = ""

        def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step, target_path
            step += 1
            joined = "\n".join(
                str(getattr(p, "content", "")) for m in messages for p in m.parts
            )
            if not target_path:
                target_path = "AGENTS.md" if "WRITE_AGENTS" in joined else "notes.txt"
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": target_path, "content": "hello\n"},
                            tool_call_id=f"wf_{target_path}",
                        )
                    ]
                )
            last_req = messages[-1]
            assert isinstance(last_req, ModelRequest)
            ret = last_req.parts[0]
            assert isinstance(ret, ToolReturnPart)
            return ModelResponse(parts=[TextPart(content=str(ret.content))])

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _model_factory)

    # 1. SwarmRunner in full_access (auto_approve=True)
    swarm = SwarmRunner(
        default_model="openai:gpt-6.1-terra",
        auto_approve=True,
        workspace_root=ws,
        mcp_enabled=False,
    )
    swarm_report = asyncio.run(
        swarm.run_all(
            [
                SwarmTask(id="floor-task", prompt="WRITE_AGENTS", agent_name="build"),
                SwarmTask(id="normal-task", prompt="WRITE_NOTES", agent_name="build"),
            ]
        )
    )
    by_id = {r.task_id: r for r in swarm_report.results}
    assert "Permission denied" in by_id["floor-task"].output
    assert "Hard floor" in by_id["floor-task"].output
    assert "AGENTS.md" in by_id["floor-task"].output
    assert not (ws / "AGENTS.md").exists()

    assert "Permission denied" not in by_id["normal-task"].output
    assert (ws / "notes.txt").read_text(encoding="utf-8") == "hello\n"

    # 2. EvalRunner in full_access (copy isolation)
    eval_runner = EvalRunner(
        suite_name="unattended-floor",
        default_model="openai:gpt-6.1-terra",
        auto_approve=True,
        workspace=ws,
        mcp_enabled=False,
        isolation="copy",
    )
    eval_report = asyncio.run(
        eval_runner.run(
            [
                EvalCase(
                    id="eval-floor",
                    agent_name="build",
                    prompt="WRITE_AGENTS",
                    must_contain=["Permission denied", "Hard floor"],
                ),
                EvalCase(
                    id="eval-normal",
                    agent_name="build",
                    prompt="WRITE_NOTES",
                    expected_files=["notes.txt"],
                ),
            ]
        )
    )
    assert eval_report.passed_count == 2
