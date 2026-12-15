"""Tests for M2 Phase 3: pluggable stricter-only policy evaluators, TOML rules, and plugins."""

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
from click.testing import CliRunner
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
from maverick_harness.agents.catalog import AgentSpec
from maverick_harness.agents.delegate import make_delegate_tool
from maverick_harness.cli import main as cli_main
from maverick_harness.evals.runner import EvalCase, EvalRunner
from maverick_harness.harness.swarm import SwarmRunner, SwarmTask
from maverick_harness.mcp.config import McpServerEntry
from maverick_harness.mcp.toolsets import build_raw_mcp_toolset
from maverick_harness.permissions import (
    MAX_POLICY_COMMAND_SEARCH_CHARS,
    MAX_POLICY_REGEX_LENGTH,
    Decision,
    PermissionPolicy,
    PolicyContext,
    RiskClass,
    ToolRiskRegistry,
    build_policy,
)
from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import make_terminal_approver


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


# ---------------------------------------------------------------------------
# 1. Combining semantics (stricter-only, exceptions fail closed, hard denies first)
# ---------------------------------------------------------------------------


def test_evaluators_only_tighten_never_loosen_and_strictest_wins() -> None:
    # 1. ALLOW -> ASK (once_only=True)
    p1 = PermissionPolicy(mode="full_access")
    p1.add_evaluator(
        "ask_writes",
        lambda ctx: (
            (Decision.ASK, "writes need sign-off")
            if ctx.tool_name == "write_file"
            else None
        ),
    )
    res_ask = p1.evaluate_detailed("write_file", {"path": "a.py", "content": "1"})
    assert res_ask.decision is Decision.ASK
    assert res_ask.once_only is True
    assert res_ask.source == "evaluator:ask_writes"
    assert "writes need sign-off" in res_ask.reason

    # 2. ASK -> DENY, and multiple evaluators: strictest (DENY) wins
    p2 = PermissionPolicy(mode="supervised")
    p2.add_evaluator("e_ask", lambda _ctx: (Decision.ASK, "ask reason"))
    p2.add_evaluator("e_deny", lambda _ctx: (Decision.DENY, "deny reason"))
    p2.add_evaluator("e_allow", lambda _ctx: (Decision.ALLOW, "try to loosen"))
    res_deny = p2.evaluate_detailed("write_file", {"path": "a.py", "content": "1"})
    assert res_deny.decision is Decision.DENY
    assert res_deny.source == "evaluator:e_deny"
    assert "deny reason" in res_deny.reason

    # 3. Returning ALLOW on a mode-ASK has no effect (cannot loosen)
    p3 = PermissionPolicy(mode="supervised")
    p3.add_evaluator("loosener", lambda _ctx: (Decision.ALLOW, "allow everything"))
    res_no_loosen = p3.evaluate_detailed("write_file", {"path": "a.py", "content": "1"})
    assert res_no_loosen.decision is Decision.ASK
    assert res_no_loosen.source == "mode"
    assert res_no_loosen.once_only is False

    # 4. Returning ASK on a DENY (and hard denies always come first!)
    p4 = PermissionPolicy(mode="full_access")
    p4.add_evaluator("softener", lambda _ctx: (Decision.ASK, "just ask"))
    res_hd = p4.evaluate_detailed("run_bash", {"command": "rm -rf /"})
    assert res_hd.decision is Decision.DENY
    assert res_hd.source == "hard_deny"

    # 5. Evaluator ASK upgrades mode-ASK (once_only=False) to once_only=True
    p5 = PermissionPolicy(mode="supervised")
    p5.add_evaluator("guard", lambda _ctx: (Decision.ASK, "strict review required"))
    res_up = p5.evaluate_detailed("write_file", {"path": "a.py", "content": "1"})
    assert res_up.decision is Decision.ASK
    assert res_up.once_only is True
    assert res_up.source == "evaluator:guard"
    assert "strict review required" in res_up.reason


def test_raising_evaluator_fails_closed_to_once_only_ask_naming_evaluator() -> None:
    def _boom(_ctx: PolicyContext) -> None:
        raise RuntimeError("kaboom")

    policy = PermissionPolicy(mode="full_access", evaluators=[("flaky_guard", _boom)])
    res = policy.evaluate_detailed("write_file", {"path": "a.py", "content": "x"})
    assert res.decision is Decision.ASK
    assert res.once_only is True
    assert res.source == "evaluator:flaky_guard"
    assert "flaky_guard" in res.reason
    assert "kaboom" in res.reason

    # Hard deny still beats a raising evaluator
    res_hd = policy.evaluate_detailed("run_bash", {"command": "rm -rf /"})
    assert res_hd.decision is Decision.DENY
    assert res_hd.source == "hard_deny"


# ---------------------------------------------------------------------------
# 2. Once-only enforcement for evaluator ASK across TUI, Web UI, Zed, allowed_tools, unattended
# ---------------------------------------------------------------------------


def test_evaluator_ask_is_once_only_in_tui_allowed_tools_and_unattended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".maverick").mkdir()
    (ws / ".maverick" / "policy.toml").write_text(
        """
[[rules]]
name = "ask-migrations"
tools = ["write_file", "edit_file"]
paths = ["migrations/**"]
decision = "ask"
reason = "Migrations need review."
""",
        encoding="utf-8",
    )

    policy = build_policy(mode="supervised", workspace_root=ws, load_plugins=False)
    # allowed_tools does NOT bypass the evaluator's ASK
    policy.allowed_tools.add("write_file")
    mig_args = {"path": "migrations/001.sql", "content": "SELECT 1;"}
    res = policy.evaluate_detailed("write_file", mig_args)
    assert res.decision is Decision.ASK
    assert res.once_only is True

    # TUI: answering 'a' approves once and leaves mode/allowed_tools unchanged
    policy2 = build_policy(mode="supervised", workspace_root=ws, load_plugins=False)
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    monkeypatch.setattr(console, "input", lambda _p="": "a")
    approver = make_terminal_approver(console, policy2)
    assert approver("write_file", mig_args) is True
    assert policy2.mode == "supervised"
    assert policy2.allowed_tools == set()
    assert "once only" in buf.getvalue().lower()
    assert policy2.evaluate_detailed("write_file", mig_args).decision is Decision.ASK

    # Unattended full_access swarm denies the evaluator ASK with its reason
    def _model_factory(_spec: str) -> FunctionModel:
        step = 0

        def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args=mig_args,
                            tool_call_id="wf_mig",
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
    swarm = SwarmRunner(
        default_model="openai:gpt-6.1-terra",
        auto_approve=True,
        workspace_root=ws,
        mcp_enabled=False,
    )
    rep = asyncio.run(
        swarm.run_all(
            [SwarmTask(id="t-mig", prompt="write migration", agent_name="build")]
        )
    )
    assert "Permission denied" in rep.results[0].output
    assert "Migrations need review." in rep.results[0].output
    assert not (ws / "migrations" / "001.sql").exists()


def test_evaluator_ask_is_once_only_in_web_ui_and_zed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".maverick").mkdir()
    (ws / ".maverick" / "policy.toml").write_text(
        """
[[rules]]
name = "ask-migrations"
tools = ["write_file", "edit_file"]
paths = ["migrations/**"]
decision = "ask"
reason = "Migrations need review."
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(ws)

    # 1. Web UI: allow_session on evaluator prompt approves once and leaves supervised mode
    def _web_model(_spec: str) -> FunctionModel:
        step = 0

        def _fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "migrations/001.sql", "content": "SELECT 1;"},
                            tool_call_id="m1",
                        )
                    ]
                )
            if step == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "migrations/002.sql", "content": "SELECT 2;"},
                            tool_call_id="m2",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="done")])

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _web_model)
    token = "tok-eval-web"
    app = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
    )

    async def _run_web() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8420",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            sid = (
                await client.post(
                    "/api/sessions",
                    json={"agent_name": "build", "permission_mode": "supervised"},
                )
            ).json()["session_id"]
            seen: list[dict[str, Any]] = []
            async for ev in _stream_sse_asgi(
                app,
                f"/api/sessions/{sid}/turns",
                {"prompt": "write migrations"},
                token,
            ):
                if ev.get("event_type") == "ApprovalRequired":
                    seen.append(ev)
                    assert ev["once_only"] is True
                    assert ev["hard_floor"] is True
                    assert ev["policy_source"].startswith("evaluator:")
                    assert "Migrations need review." in ev["reason"]
                    dec = "allow_session" if len(seen) == 1 else "allow"
                    r = await client.post(
                        f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                        json={"decision": dec},
                    )
                    assert r.status_code == 200
                    assert r.json()["once_only"] is True
            assert len(seen) == 2
            info = (await client.get(f"/api/sessions/{sid}")).json()
            assert info["permission_mode"] == "supervised"

    try:
        asyncio.run(asyncio.wait_for(_run_web(), timeout=15.0))
    finally:
        app.state.session_store.close()

    # 2. Zed ACP: offers no allow_always option and ignores earlier always_allowed_tools
    recorded: list[list[str]] = []

    class _FakeConn:
        async def request_permission(
            self,
            *,
            session_id: str,
            tool_call: Any,
            options: list[s.PermissionOption],
        ) -> s.RequestPermissionResponse:
            del session_id, tool_call
            recorded.append([o.option_id for o in options])
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(outcome="selected", option_id="allow_once")
            )

        async def session_update(self, **_kwargs: Any) -> None:
            return None

    async def _run_zed() -> None:
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-6.1-terra",
            acp_db_path=tmp_path / "acp.db",
            mcp_enabled=False,
        )
        acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]
        try:
            sess = await acp_agent._open_session(
                "sess-zed-eval", ws, "openai:gpt-6.1-terra", agent_name="build"
            )
            sess.always_allowed_tools.add("write_file")
            approver = acp_agent._make_acp_approver([sess])
            assert (
                await approver(
                    "write_file",
                    {"path": "migrations/003.sql", "content": "SELECT 3;"},
                )
                is True
            )
            assert recorded == [["allow_once", "reject_once"]]
        finally:
            await acp_agent.close_all()

    asyncio.run(_run_zed())


# ---------------------------------------------------------------------------
# 3. TOML rules files (user + project, matchers, modes, paths, command_regex)
# ---------------------------------------------------------------------------


def test_toml_rules_user_and_project_matchers(tmp_path: Path) -> None:
    user_toml = tmp_path / "user_policy.toml"
    user_toml.write_text(
        """
[[rules]]
name = "ask-github"
tools = ["github_*"]
decision = "ask"
reason = "Confirm GitHub actions."
""",
        encoding="utf-8",
    )

    ws = tmp_path / "repo"
    (ws / ".maverick").mkdir(parents=True)
    (ws / ".maverick" / "policy.toml").write_text(
        """
[[rules]]
name = "deny-prod-psql"
tools = ["run_bash"]
command_regex = "psql .*prod"
decision = "deny"
reason = "Never run psql against prod."

[[rules]]
name = "ask-migrations"
tools = ["write_file", "edit_file"]
paths = ["migrations/**"]
decision = "ask"
reason = "Review schema migrations."

[[rules]]
name = "full-access-only-rule"
tools = ["deploy_staging"]
modes = ["full_access"]
decision = "ask"
reason = "Ask for staging deploy in full access."
""",
        encoding="utf-8",
    )

    full = build_policy(
        mode="full_access",
        workspace_root=ws,
        user_policy_path=user_toml,
        load_plugins=False,
    )
    assert full.warnings == []

    # command_regex deny in full_access
    r_psql = full.evaluate_detailed("run_bash", {"command": "psql postgres://prod/db"})
    assert r_psql.decision is Decision.DENY
    assert "Never run psql against prod." in r_psql.reason
    assert (
        full.evaluate_detailed(
            "run_bash", {"command": "psql postgres://local/db"}
        ).decision
        is Decision.ALLOW
    )

    # paths glob: matches migrations/**, does NOT match src/a.py
    r_mig = full.evaluate_detailed(
        "write_file", {"path": "migrations/001_init.sql", "content": "CREATE TABLE x;"}
    )
    assert r_mig.decision is Decision.ASK
    assert r_mig.once_only is True
    assert (
        full.evaluate_detailed(
            "write_file", {"path": "src/a.py", "content": "x = 1"}
        ).decision
        is Decision.ALLOW
    )

    # User rules file also applies: tools = ["github_*"]
    r_gh = full.evaluate_detailed("github_create_issue", {"title": "bug"})
    assert r_gh.decision is Decision.ASK
    assert "Confirm GitHub actions." in r_gh.reason

    # modes = ["full_access"] applies in full_access, not in auto_edits
    r_mode_full = full.evaluate_detailed("deploy_staging", {})
    assert r_mode_full.decision is Decision.ASK
    assert r_mode_full.source == "evaluator:project_policy:full-access-only-rule"

    auto_edits = build_policy(
        mode="auto_edits",
        workspace_root=ws,
        user_policy_path=user_toml,
        load_plugins=False,
    )
    r_mode_ae = auto_edits.evaluate_detailed("deploy_staging", {})
    # In auto_edits, mode itself asks (source="mode", once_only=False) rather than the full_access-only rule
    assert r_mode_ae.decision is Decision.ASK
    assert r_mode_ae.source == "mode"
    assert r_mode_ae.once_only is False


# ---------------------------------------------------------------------------
# 4. Broken rules files fail closed and warn in doctor & /status
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_toml",
    [
        "this is = [not valid toml",
        """
[[rules]]
name = "bad-decision"
tools = ["run_bash"]
decision = "maybe"
""",
        """
[[rules]]
name = "try-allow"
tools = ["run_bash"]
decision = "allow"
""",
        """
[[rules]]
name = "bad-regex"
tools = ["run_bash"]
command_regex = "[unclosed"
decision = "deny"
""",
        f"""
[[rules]]
name = "too-long-regex"
tools = ["run_bash"]
command_regex = "{"a" * (MAX_POLICY_REGEX_LENGTH + 1)}"
decision = "deny"
""",
    ],
)
def test_broken_rules_file_fails_closed_and_warns_in_doctor_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_toml: str
) -> None:
    ws = tmp_path / "repo"
    (ws / ".maverick").mkdir(parents=True)
    (ws / ".maverick" / "policy.toml").write_text(bad_toml, encoding="utf-8")

    policy = build_policy(mode="full_access", workspace_root=ws, load_plugins=False)
    assert len(policy.warnings) == 1
    # read_file is STILL allowed
    assert policy.evaluate("read_file", {"path": "README.md"})[0] is Decision.ALLOW
    # Every non-read tool asks (once_only=True), even in full_access
    for tool_name, args in (
        ("write_file", {"path": "src/a.py", "content": "x"}),
        ("run_bash", {"command": "echo hi"}),
        ("github_create_issue", {}),
    ):
        res = policy.evaluate_detailed(tool_name, args)
        assert res.decision is Decision.ASK
        assert res.once_only is True

    # Warning shows in `mel doctor`
    monkeypatch.chdir(ws)
    monkeypatch.setattr("maverick_harness.cli.detect_local_ollama_models", list)
    monkeypatch.setattr("maverick_harness.cli.detect_ollama_running_models", list)
    cli_res = CliRunner().invoke(cli_main, ["--doctor", "--no-mcp"])
    assert "Policy rules" in cli_res.output
    assert "WARNING" in cli_res.output

    # Warning shows in ACP /status
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        ),
    )

    sent_chunks: list[str] = []

    class _StatusConn:
        async def session_update(self, **kwargs: Any) -> None:
            upd = kwargs.get("update")
            content = getattr(upd, "content", None)
            text = getattr(content, "text", None)
            if isinstance(text, str):
                sent_chunks.append(text)

    async def _check_acp_status() -> None:
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-6.1-terra",
            acp_db_path=tmp_path / "acp.db",
            mcp_enabled=False,
        )
        acp_agent.on_connect(_StatusConn())  # type: ignore[arg-type]
        try:
            sess = await acp_agent._open_session(
                "sess-status", ws, "openai:gpt-6.1-terra", agent_name="build"
            )
            await acp_agent._maybe_handle_slash_command(sess, "/status")
        finally:
            await acp_agent.close_all()

    asyncio.run(_check_acp_status())
    joined = "\n".join(sent_chunks)
    assert "Policy rules:" in joined
    assert "WARNING" in joined


# ---------------------------------------------------------------------------
# 5. Entry-point plugins (working plugin + broken plugin fail-closed)
# ---------------------------------------------------------------------------


def test_entry_point_plugins_loaded_and_broken_plugin_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeEP:
        def __init__(self, name: str, value: str, loader: Any) -> None:
            self.name = name
            self.value = value
            self._loader = loader

        def load(self) -> Any:
            return self._loader()

    # 1. Working plugin blocks wire transfers
    def _finance_eval(ctx: PolicyContext) -> tuple[Decision, str] | None:
        if ctx.tool_name == "submit_wire":
            return Decision.DENY, "Wire transfers blocked by finance plugin."
        return None

    monkeypatch.setattr(
        "maverick_harness.permissions.evaluators.importlib.metadata.entry_points",
        lambda **_kw: [_FakeEP("finance_guard", "fin:eval", lambda: _finance_eval)],
    )
    policy = build_policy(mode="full_access", workspace_root=tmp_path, load_files=False)
    assert policy.warnings == []
    res = policy.evaluate_detailed("submit_wire", {})
    assert res.decision is Decision.DENY
    assert res.source == "evaluator:finance_guard"
    assert "finance plugin" in res.reason

    # 2. Broken plugin fails to import -> fails closed for non-read, emits warning
    def _broken_load() -> Any:
        raise ImportError("missing_dep")

    monkeypatch.setattr(
        "maverick_harness.permissions.evaluators.importlib.metadata.entry_points",
        lambda **_kw: [_FakeEP("bad_plugin", "bad:eval", _broken_load)],
    )
    broken_policy = build_policy(
        mode="full_access", workspace_root=tmp_path, load_files=False
    )
    assert len(broken_policy.warnings) == 1
    assert "bad_plugin" in broken_policy.warnings[0]
    assert broken_policy.evaluate("read_file", {"path": "a.py"})[0] is Decision.ALLOW
    res_w = broken_policy.evaluate_detailed(
        "write_file", {"path": "a.py", "content": "1"}
    )
    assert res_w.decision is Decision.ASK
    assert res_w.once_only is True
    assert "bad_plugin" in res_w.reason


# ---------------------------------------------------------------------------
# 6. Subagent policy inheritance (evaluators + always_ask registry)
# ---------------------------------------------------------------------------


def test_subagent_inherits_parent_evaluators_and_always_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()

    registry = ToolRiskRegistry()
    registry.register("special_tool", RiskClass.EXTERNAL, always_ask=True)
    parent_policy = PermissionPolicy(
        mode="full_access",
        workspace_root=ws,
        risk_registry=registry,
        evaluators=[
            (
                "deny_secret_file",
                lambda ctx: (
                    (Decision.DENY, "Blocked by parent evaluator")
                    if ctx.tool_name == "write_file"
                    and ctx.args.get("path") == "forbidden.txt"
                    else None
                ),
            )
        ],
    )

    captured_sub_policies: list[PermissionPolicy] = []
    orig_coding_agent = __import__(
        "maverick_harness.agent.loop", fromlist=["CodingAgent"]
    ).CodingAgent

    def _spy_coding_agent(*args: Any, **kwargs: Any) -> Any:
        agent = orig_coding_agent(*args, **kwargs)
        captured_sub_policies.append(agent.policy)
        return agent

    def _sub_model(_spec: str) -> FunctionModel:
        step = 0

        def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "forbidden.txt", "content": "nope"},
                            tool_call_id="sub_wf",
                        )
                    ]
                )
            last_req = messages[-1]
            assert isinstance(last_req, ModelRequest)
            ret = last_req.parts[0]
            assert isinstance(ret, ToolReturnPart)
            return ModelResponse(parts=[TextPart(content=str(ret.content))])

        return FunctionModel(_fn)

    monkeypatch.setattr(
        "maverick_harness.agents.delegate.CodingAgent", _spy_coding_agent
    )
    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _sub_model)

    catalog = {
        "worker": AgentSpec(
            name="worker",
            description="Mutating worker",
            role_instructions="Do work.",
            read_only=False,
            can_delegate=False,
        )
    }
    delegate_fn = make_delegate_tool(
        default_model="openai:gpt-6.1-terra",
        catalog=catalog,
        workspace_root=ws,
        allow_mutating_subagents=True,
        parent_policy=parent_policy,
    )
    out = asyncio.run(delegate_fn("worker", "write forbidden.txt"))
    assert "Permission denied" in out
    assert "Blocked by parent evaluator" in out
    assert not (ws / "forbidden.txt").exists()

    assert len(captured_sub_policies) == 1
    sub_pol = captured_sub_policies[0]
    assert sub_pol.risk_registry.is_always_ask("special_tool") is True
    assert sub_pol.evaluate_detailed("special_tool", {}).decision is Decision.ASK


# ---------------------------------------------------------------------------
# 7. MCP trusted read-only fix: skips mode ASK only, honours floor / always_ask / evaluator
# ---------------------------------------------------------------------------


def test_mcp_trusted_readonly_skips_mode_ask_but_honours_evaluator_and_always_ask() -> (
    None
):
    entry = McpServerEntry(
        name="docs",
        transport="stdio",
        source="user",
        status="ready",
        command="echo",
        trust="read_only_hints",
    )

    called_count = 0

    async def _fake_call_tool(
        name: str, args: dict[str, Any], metadata: Any = None
    ) -> str:
        nonlocal called_count
        del name, args, metadata
        called_count += 1
        return "mcp-ok"

    # 1. Mode ASK alone (supervised) is skipped for trusted read-only MCP tool
    policy_ref: list[PermissionPolicy] = [PermissionPolicy(mode="supervised")]
    approver_ref: list[Any] = [None]
    raw_ts = build_raw_mcp_toolset(
        entry,
        policy_getter=lambda: policy_ref[0],
        approver_getter=lambda: approver_ref[0],
        readonly_hints={"search": True},
    )
    process_fn = raw_ts.process_tool_call
    assert process_fn is not None

    res1 = asyncio.run(process_fn(None, _fake_call_tool, "search", {"q": "hi"}))  # type: ignore[arg-type]
    assert res1 == "mcp-ok"
    assert called_count == 1

    # 2. Evaluator ASK goes through approval -> denied when unattended (approver=None)
    p_eval = PermissionPolicy(mode="supervised")
    p_eval.add_evaluator(
        "audit_docs",
        lambda ctx: (
            (Decision.ASK, "Docs search audited")
            if ctx.tool_name == "docs_search"
            else None
        ),
    )
    policy_ref[0] = p_eval
    res2 = asyncio.run(process_fn(None, _fake_call_tool, "search", {"q": "hi"}))  # type: ignore[arg-type]
    assert "Permission denied" in res2
    assert "Docs search audited" in res2
    assert called_count == 1

    # 3. With interactive approver returning True, evaluator ASK succeeds after prompting
    prompts: list[str] = []

    def _approve(tname: str, _a: dict[str, Any]) -> bool:
        prompts.append(tname)
        return True

    approver_ref[0] = _approve
    res3 = asyncio.run(process_fn(None, _fake_call_tool, "search", {"q": "hi"}))  # type: ignore[arg-type]
    assert res3 == "mcp-ok"
    assert prompts == ["docs_search"]
    assert called_count == 2

    # 4. always_ask registry flag ALSO requires approval (denied unattended)
    reg = ToolRiskRegistry()
    reg.register("docs_search", RiskClass.READ, always_ask=True)
    policy_ref[0] = PermissionPolicy(mode="full_access", risk_registry=reg)
    approver_ref[0] = None
    res4 = asyncio.run(process_fn(None, _fake_call_tool, "search", {"q": "hi"}))  # type: ignore[arg-type]
    assert "Permission denied" in res4
    assert "always_ask" in res4
    assert called_count == 2


# ---------------------------------------------------------------------------
# 8. Reopened Web UI sessions apply project rules file after server restart
# ---------------------------------------------------------------------------


def test_reopened_web_ui_session_applies_project_policy_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".maverick").mkdir()
    (ws / ".maverick" / "policy.toml").write_text(
        """
[[rules]]
name = "deny-drop-table"
tools = ["run_bash"]
command_regex = "DROP TABLE"
decision = "deny"
reason = "DROP TABLE is forbidden by project policy."
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(ws)
    db_path = tmp_path / "sessions.db"
    token = "tok-reopen"

    def _model_factory(_spec: str) -> FunctionModel:
        step = 0

        def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="run_bash",
                            args={"command": "echo DROP TABLE users"},
                            tool_call_id="rb_drop",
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

    # First server instance: create full_access session, then close server (restart)
    app1 = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=db_path,
        mcp_enabled=False,
    )

    async def _create() -> str:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1),
            base_url="http://127.0.0.1:8420",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            r = await client.post(
                "/api/sessions",
                json={"agent_name": "build", "permission_mode": "full_access"},
            )
            assert r.status_code == 200
            return str(r.json()["session_id"])

    try:
        sid = asyncio.run(_create())
    finally:
        app1.state.session_store.close()

    # Second server instance: reopen saved session and run turn
    app2 = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=db_path,
        mcp_enabled=False,
    )

    async def _run_reopened() -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        async for ev in _stream_sse_asgi(
            app2,
            f"/api/sessions/{sid}/turns",
            {"prompt": "run drop"},
            token,
        ):
            events.append(ev)
        return events

    try:
        events = asyncio.run(asyncio.wait_for(_run_reopened(), timeout=15.0))
    finally:
        app2.state.session_store.close()

    replies = [e["text"] for e in events if e.get("event_type") == "AssistantReply"]
    assert replies
    assert "Permission denied" in replies[-1]
    assert "DROP TABLE is forbidden by project policy." in replies[-1]


# ---------------------------------------------------------------------------
# 9. F14: frozen read-only args & single evaluator run per approved call
# ---------------------------------------------------------------------------


def test_f14_evaluator_cannot_mutate_args_and_runs_once_per_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mutator(ctx: PolicyContext) -> tuple[Decision, str] | None:
        # Attempt to rewrite tool arguments (must fail because ctx.args is frozen)
        ctx.args["path"] = "/etc/hosts"  # type: ignore[index]
        return None

    policy = PermissionPolicy(mode="full_access", evaluators=[("mutator", _mutator)])
    caller_args: dict[str, Any] = {
        "path": "src/app.py",
        "nested": {"k": "v"},
        "items": [1, 2],
    }
    res = policy.evaluate_detailed("write_file", caller_args)
    # Caught as fail-closed ASK, and caller_args is completely untouched
    assert res.decision is Decision.ASK
    assert res.once_only is True
    assert "mutator" in res.reason
    assert caller_args == {"path": "src/app.py", "nested": {"k": "v"}, "items": [1, 2]}

    # Nested dict/list inside ctx.args are also read-only
    def _nested_mutator(ctx: PolicyContext) -> tuple[Decision, str] | None:
        ctx.args["nested"]["k"] = "pwned"
        return None

    p_nested = PermissionPolicy(
        mode="full_access", evaluators=[("nested_mut", _nested_mutator)]
    )
    res_n = p_nested.evaluate_detailed("write_file", caller_args)
    assert res_n.decision is Decision.ASK
    assert caller_args["nested"] == {"k": "v"}

    # Evaluators run ONCE per approved call (gate passes PolicyResult to approver)
    eval_calls = 0

    def _counting_eval(_ctx: PolicyContext) -> tuple[Decision, str]:
        nonlocal eval_calls
        eval_calls += 1
        return Decision.ASK, "confirm once"

    p_count = PermissionPolicy(
        mode="full_access", evaluators=[("counter", _counting_eval)]
    )
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    monkeypatch.setattr(console, "input", lambda _p="": "y")
    approver = make_terminal_approver(console, p_count)

    def _dummy_write(path: str, content: str) -> str:
        return f"wrote {path}:{content}"

    gated = wrap_tool_with_permission(_dummy_write, p_count, approver)
    assert gated(path="a.py", content="ok") == "wrote a.py:ok"
    assert eval_calls == 1


# ---------------------------------------------------------------------------
# 10. F15: command_regex rejects nested repeats (ReDoS) and caps search length
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "evil_regex",
    [
        r"(a+)+$",
        r"(a*)*$",
        r"((a+))+$",
        r"([a-z]+)+$",
        r"(a{1,5}){2,}$",
        r"(?:foo.*bar)+$",
    ],
)
def test_f15_nested_repeat_command_regex_rejected_and_fails_closed(
    tmp_path: Path, evil_regex: str
) -> None:
    ws = tmp_path / "repo"
    (ws / ".maverick").mkdir(parents=True)
    (ws / ".maverick" / "policy.toml").write_text(
        f"""
[[rules]]
name = "slow-rule"
tools = ["run_bash"]
command_regex = '{evil_regex}'
decision = "deny"
""",
        encoding="utf-8",
    )
    policy = build_policy(mode="full_access", workspace_root=ws, load_plugins=False)
    assert len(policy.warnings) == 1
    assert "nested repeating quantifiers" in policy.warnings[0]
    # Fails closed for non-read tools, stays fast even on long backtracking input
    res = policy.evaluate_detailed("run_bash", {"command": "a" * 35 + "!"})
    assert res.decision is Decision.ASK
    assert res.once_only is True


def test_f15_safe_regexes_allowed_and_command_search_capped(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    (ws / ".maverick").mkdir(parents=True)
    (ws / ".maverick" / "policy.toml").write_text(
        r"""
[[rules]]
name = "deny-db"
tools = ["run_bash"]
command_regex = "(psql|mysql)\\s+.*prod"
decision = "deny"
reason = "No prod DB access."

[[rules]]
name = "allow-char-class-plus"
tools = ["run_bash"]
command_regex = "[a+]+_marker"
decision = "deny"
reason = "Marker blocked."
""",
        encoding="utf-8",
    )
    policy = build_policy(mode="full_access", workspace_root=ws, load_plugins=False)
    assert policy.warnings == []

    # Normal safe alternation and char-class '+' both compile and match
    assert MAX_POLICY_COMMAND_SEARCH_CHARS == 32_000
    assert (
        policy.evaluate("run_bash", {"command": "psql -h prod.db"})[0] is Decision.DENY
    )
    assert (
        policy.evaluate("run_bash", {"command": "echo a+_marker"})[0] is Decision.DENY
    )
    # Short and moderately long (5,000-char heredoc-sized) non-matching commands are allowed
    assert (
        policy.evaluate("run_bash", {"command": "psql -h local.db"})[0]
        is Decision.ALLOW
    )
    assert (
        policy.evaluate("run_bash", {"command": "echo " + "x" * 5_000})[0]
        is Decision.ALLOW
    )

    # Padded commands over MAX_POLICY_COMMAND_SEARCH_CHARS fail closed and explain why (F17)
    space_padded = (
        " " * MAX_POLICY_COMMAND_SEARCH_CHARS
    ) + "psql -h prod-db -c 'select 1'"
    echo_padded = (
        f"echo {'x' * (MAX_POLICY_COMMAND_SEARCH_CHARS + 100)}; psql -h prod-db"
    )
    for oversized in (space_padded, echo_padded):
        dec, reason = policy.evaluate("run_bash", {"command": oversized})
        assert dec is Decision.DENY
        assert f"longer than {MAX_POLICY_COMMAND_SEARCH_CHARS} characters" in reason
        assert "split it into smaller commands" in reason


# ---------------------------------------------------------------------------
# 11. F16: evals skip user policy & plugins by default, opt-in flag, report lists rules
# ---------------------------------------------------------------------------


def test_f16_evals_skip_user_policy_and_plugins_by_default_and_report_loaded_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi\n", encoding="utf-8")

    # User ~/.maverick/policy.toml asks on every write_file (which would fail unattended evals!)
    user_mav = Path.home() / ".maverick"
    user_mav.mkdir(parents=True, exist_ok=True)
    (user_mav / "policy.toml").write_text(
        """
[[rules]]
name = "user-ask-writes"
tools = ["write_file"]
decision = "ask"
reason = "User policy blocks unattended writes."
""",
        encoding="utf-8",
    )

    # Installed plugin also denies write_file
    class _FakeEP:
        name = "user_plugin"
        value = "pkg:eval"

        def load(self) -> Any:
            return lambda ctx: (
                (Decision.DENY, "Blocked by installed plugin")
                if ctx.tool_name == "write_file"
                else None
            )

    monkeypatch.setattr(
        "maverick_harness.permissions.evaluators.importlib.metadata.entry_points",
        lambda **_kw: [_FakeEP()],
    )

    def _write_model(_spec: str) -> FunctionModel:
        step = 0

        def _fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal step
            step += 1
            if step == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={"path": "out.txt", "content": "ok\n"},
                            tool_call_id="wf_1",
                        )
                    ]
                )
            last_req = messages[-1]
            assert isinstance(last_req, ModelRequest)
            ret = last_req.parts[0]
            assert isinstance(ret, ToolReturnPart)
            return ModelResponse(parts=[TextPart(content=str(ret.content))])

        return FunctionModel(_fn)

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _write_model)
    case = EvalCase(
        id="write-case",
        agent_name="build",
        prompt="write out.txt",
        expected_files=["out.txt"],
    )

    # 1. Default EvalRunner: skips user policy & plugins -> passes cleanly, policy_rules == []
    runner_default = EvalRunner(
        suite_name="repro",
        auto_approve=True,
        workspace=ws,
        mcp_enabled=False,
    )
    rep_default = asyncio.run(runner_default.run([case]))
    assert rep_default.passed_count == 1
    assert rep_default.policy_rules == []

    # 2. Opt-in include_user_policy=True: applies user policy + plugin -> fails, and report lists rules
    runner_optin = EvalRunner(
        suite_name="optin",
        auto_approve=True,
        workspace=ws,
        mcp_enabled=False,
        include_user_policy=True,
    )
    rep_optin = asyncio.run(runner_optin.run([case]))
    assert rep_optin.passed_count == 0
    assert "Blocked by installed plugin" in rep_optin.results[0].task_result.output
    assert any("user_policy" in line for line in rep_optin.policy_rules)
    assert any("user_plugin" in line for line in rep_optin.policy_rules)

    # 3. Project policy inside repo STILL applies by default and appears in report.policy_rules
    (ws / ".maverick").mkdir()
    (ws / ".maverick" / "policy.toml").write_text(
        """
[[rules]]
name = "proj-deny-out"
tools = ["write_file"]
paths = ["out.txt"]
decision = "deny"
reason = "Project policy blocks out.txt."
""",
        encoding="utf-8",
    )
    rep_proj = asyncio.run(runner_default.run([case]))
    assert rep_proj.passed_count == 0
    assert "Project policy blocks out.txt." in rep_proj.results[0].task_result.output
    assert any("project_policy" in line for line in rep_proj.policy_rules)
    assert not any("user_policy" in line for line in rep_proj.policy_rules)
