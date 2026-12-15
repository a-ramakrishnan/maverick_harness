"""Comprehensive tests for M2 Phase 4: per-server MCP risk classification & always_ask."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agents.delegate import build_agent_from_spec, make_delegate_tool
from maverick_harness.cli import main as cli_main
from maverick_harness.harness.events import AssistantReply
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.mcp.approval import (
    approval_state,
    build_project_approval_summary,
    record_project_approval,
)
from maverick_harness.mcp.config import (
    McpServerEntry,
    default_user_mcp_config_path,
    load_mcp_config,
    parse_mcp_server_entry,
)
from maverick_harness.mcp.session import McpSession, format_mcp_status
from maverick_harness.mcp.toolsets import resolve_mcp_tool_risk
from maverick_harness.permissions.policy import (
    Decision,
    PermissionPolicy,
    PolicyResult,
    RiskClass,
    build_policy,
)
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import make_terminal_approver
from tests.fixtures.mcp_fixture import make_fixture_mcp_server

STDIO_FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_stdio_server.py"


def _ready_entry(
    name: str = "demo",
    *,
    tools: list[str] | None = None,
    read_only: bool = False,
    trust: str = "default",
    risk_default: RiskClass | None = None,
    risk_tools: dict[str, RiskClass] | None = None,
    always_ask: list[str] | None = None,
    source: str = "user",
) -> McpServerEntry:
    return McpServerEntry(
        name=name,
        status="ready",
        source=source,  # type: ignore[arg-type]
        transport="http",
        url="http://in-process.local/mcp",
        tools=tools,
        read_only=read_only,
        trust=trust,  # type: ignore[arg-type]
        risk_default=risk_default,
        risk_tools=dict(risk_tools or {}),
        always_ask=list(always_ask or []),
    )


def _run_tool_once_model(
    tool_name: str,
    args: dict[str, Any],
    *,
    seen_tools: list[list[str]] | None = None,
) -> FunctionModel:
    """FunctionModel that calls one tool on step 1 and echoes its ToolReturnPart on step 2."""
    step = 0

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if seen_tools is not None:
            seen_tools.append([t.name for t in info.function_tools])
        if step == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=args, tool_call_id="c1")]
            )
        last_return = ""
        for msg in reversed(messages):
            for part in getattr(msg, "parts", []):
                if isinstance(part, ToolReturnPart):
                    last_return = str(part.content)
                    break
            if last_return:
                break
        return ModelResponse(parts=[TextPart(content=f"RESULT:{last_return}")])

    return FunctionModel(_fn)


# ---------------------------------------------------------------------------
# 1. Config parsing, validation, and unknown-tool warnings
# ---------------------------------------------------------------------------


def test_config_parses_string_risk_and_object_risk_with_always_ask(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "docs": {
                        "url": "https://docs.example.com/mcp",
                        "risk": "egress",
                    },
                    "github": {
                        "url": "https://gh.example.com/mcp",
                        "risk": {
                            "default": "external",
                            "tools": {
                                "search_issues": "read",
                                "get_file": "read",
                            },
                        },
                        "always_ask": ["merge_pull_request", "delete_repo"],
                    },
                    "local_helper": {
                        "url": "https://local.example.com/mcp",
                        "risk": {"tools": {"edit_note": "write_local"}},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    result = load_mcp_config(explicit_config_path=cfg_path)
    by_name = {s.name: s for s in result.servers}

    docs = by_name["docs"]
    assert docs.status == "ready"
    assert docs.risk_default is RiskClass.EGRESS
    assert docs.risk_tools == {}
    assert docs.always_ask == []

    gh = by_name["github"]
    assert gh.status == "ready"
    assert gh.risk_default is RiskClass.EXTERNAL
    assert gh.risk_tools == {
        "search_issues": RiskClass.READ,
        "get_file": RiskClass.READ,
    }
    assert gh.always_ask == ["merge_pull_request", "delete_repo"]

    helper = by_name["local_helper"]
    assert helper.status == "ready"
    assert helper.risk_default is None
    assert helper.risk_tools == {"edit_note": RiskClass.WRITE_LOCAL}

    summary = gh.safe_summary()
    assert summary["risk_default"] == "external"
    assert summary["risk_tools"] == {"search_issues": "read", "get_file": "read"}
    assert summary["always_ask"] == ["merge_pull_request", "delete_repo"]


@pytest.mark.parametrize(
    ("bad_fields", "expected_fragment"),
    [
        ({"risk": "admin"}, "Invalid 'risk'"),
        ({"risk": 123}, "'risk' must be a risk class string or an object"),
        ({"risk": {"default": "super"}}, "Invalid 'risk.default'"),
        ({"risk": {"tools": ["ping"]}}, "'risk.tools' must be an object"),
        ({"risk": {"tools": {"ping": "bogus"}}}, "Invalid 'risk.tools'"),
        ({"risk": {"extra": "read"}}, "Unknown key"),
        ({"always_ask": "ping"}, "'always_ask' must be a list"),
        ({"always_ask": ["ping", ""]}, "list of non-empty tool names"),
    ],
)
def test_config_invalid_risk_or_always_ask_skips_server_with_reason(
    bad_fields: dict[str, Any],
    expected_fragment: str,
    tmp_path: Path,
) -> None:
    raw = {"url": "https://example.com/mcp", **bad_fields}
    entry = parse_mcp_server_entry(
        "bad",
        raw,
        source="user",
        source_path=tmp_path / "mcp.json",
        env={},
    )
    assert entry.status == "skipped"
    assert expected_fragment.lower() in entry.reason.lower()


def test_unknown_tool_names_in_risk_and_always_ask_warn_without_skipping(
    tmp_path: Path,
) -> None:
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry(
        "demo",
        risk_default=RiskClass.EGRESS,
        risk_tools={"ping": RiskClass.READ, "ghost_tool": RiskClass.READ},
        always_ask=["mutate", "nonexistent_tool"],
    )
    policy = PermissionPolicy(mode="supervised")

    async def _run() -> list[Any]:
        async with McpSession(
            [entry],
            policy=policy,
            client_overrides={"demo": transport},
        ) as sess:
            return sess.status()

    statuses = asyncio.run(_run())
    assert len(statuses) == 1
    st = statuses[0]
    assert st.state == "connected"
    assert "demo_ping" in st.tools
    assert any("ghost_tool" in w for w in st.warnings)
    assert any("nonexistent_tool" in w for w in st.warnings)

    formatted = "\n".join(format_mcp_status(statuses))
    assert "warning:" in formatted
    assert "ghost_tool" in formatted
    assert "nonexistent_tool" in formatted


def test_doctor_surfaces_unknown_tool_warnings_for_real_stdio_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fixture": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "risk": {"tools": {"missing_tool": "read"}},
                        "always_ask": ["also_missing"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli_main, ["doctor", "--mcp-config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "missing_tool" in res.output
    assert "also_missing" in res.output
    assert "warning:" in res.output


# ---------------------------------------------------------------------------
# 2. Precedence rules
# ---------------------------------------------------------------------------


def test_resolve_mcp_tool_risk_precedence() -> None:
    # 1. risk.tools beats read_only_hints
    entry = _ready_entry(
        "s",
        trust="read_only_hints",
        risk_default=RiskClass.EGRESS,
        risk_tools={"ping": RiskClass.EXEC},
    )
    assert (
        resolve_mcp_tool_risk(entry, "ping", has_readonly_hint=True) is RiskClass.EXEC
    )

    # 2. read_only_hints yields READ only when trust == "read_only_hints" and hinted
    assert (
        resolve_mcp_tool_risk(entry, "other_ro", has_readonly_hint=True)
        is RiskClass.READ
    )
    assert (
        resolve_mcp_tool_risk(entry, "other_rw", has_readonly_hint=False)
        is RiskClass.EGRESS
    )

    # Untrusted server ignores read_only_hint and falls through to risk.default
    untrusted = _ready_entry(
        "s",
        trust="default",
        risk_default=RiskClass.WRITE_LOCAL,
    )
    assert (
        resolve_mcp_tool_risk(untrusted, "ping", has_readonly_hint=True)
        is RiskClass.WRITE_LOCAL
    )

    # 4. No risk configured and untrusted -> EXTERNAL
    bare = _ready_entry("s")
    assert (
        resolve_mcp_tool_risk(bare, "ping", has_readonly_hint=True)
        is RiskClass.EXTERNAL
    )


# ---------------------------------------------------------------------------
# 3. Mode table & always_ask with MCP tools
# ---------------------------------------------------------------------------


def test_mode_table_with_mcp_risk_classes_and_always_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry(
        "demo",
        risk_default=RiskClass.EXTERNAL,
        risk_tools={
            "ping": RiskClass.READ,
            "json_dict": RiskClass.WRITE_LOCAL,
            "json_list": RiskClass.EGRESS,
        },
        always_ask=["mutate"],
    )

    async def _call(
        mode: str,
        tool_name: str,
        args: dict[str, Any],
        *,
        approver: Any = None,
        pre_allow: bool = False,
    ) -> str:
        policy = PermissionPolicy(mode=mode)  # type: ignore[arg-type]
        if pre_allow:
            policy.allowed_tools.add(tool_name)
        async with McpSession(
            [entry],
            policy=policy,
            approver=approver,
            client_overrides={"demo": transport},
        ) as mcp_sess:
            agent = build_agent_from_spec(
                "build", policy=policy, approver=approver, mcp_session=mcp_sess
            )
            agent._agent.model = _run_tool_once_model(tool_name, args)
            replies = [
                ev.text
                async for ev in HarnessRunner(agent).run_turn("go")
                if isinstance(ev, AssistantReply)
            ]
            agent.close()
            return replies[0]

    # read runs without asking in supervised mode
    out = asyncio.run(_call("supervised", "demo_ping", {"text": "sup"}))
    assert "pong:sup" in out

    # write_local asks (denied unattended) in supervised, runs in auto_edits
    out_sup = asyncio.run(_call("supervised", "demo_json_dict", {"key": "k"}))
    assert "Permission denied" in out_sup
    out_ae = asyncio.run(_call("auto_edits", "demo_json_dict", {"key": "k"}))
    assert '"ok": true' in out_ae

    # egress asks in auto_edits, runs in full_access
    out_egress_ae = asyncio.run(_call("auto_edits", "demo_json_list", {"count": 2}))
    assert "Permission denied" in out_egress_ae
    out_egress_fa = asyncio.run(_call("full_access", "demo_json_list", {"count": 2}))
    assert "[0, 1]" in out_egress_fa

    # always_ask is denied unattended even in full_access & even if pre-allowed
    out_aa_denied = asyncio.run(
        _call("full_access", "demo_mutate", {"value": "x"}, pre_allow=True)
    )
    assert "Permission denied" in out_aa_denied
    assert "always_ask" in out_aa_denied

    # always_ask prompts once-only in full_access with an approver
    prompts: list[tuple[str, PolicyResult | None]] = []

    async def _approve(
        tool_name: str,
        args: dict[str, Any],
        *,
        policy_result: PolicyResult | None = None,
    ) -> bool:
        del args
        prompts.append((tool_name, policy_result))
        return True

    out_aa_ok = asyncio.run(
        _call(
            "full_access",
            "demo_mutate",
            {"value": "approved"},
            approver=_approve,
            pre_allow=True,
        )
    )
    assert "mutated:approved" in out_aa_ok
    assert len(prompts) == 1
    assert prompts[0][0] == "demo_mutate"
    assert prompts[0][1] is not None
    assert prompts[0][1].once_only is True
    assert prompts[0][1].source == "hard_floor"


def test_terminal_approver_always_choice_does_not_bypass_mcp_always_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = PermissionPolicy(mode="full_access")
    policy.risk_registry.register("demo_mutate", RiskClass.EXTERNAL, always_ask=True)
    res = policy.evaluate_detailed("demo_mutate", {"value": "x"})
    assert res.decision is Decision.ASK
    assert res.once_only is True

    console = Console(record=True)
    monkeypatch.setattr(console, "input", lambda _: "a")
    approver = make_terminal_approver(console, policy)
    assert approver("demo_mutate", {"value": "x"}, policy_result=res) is True
    assert "demo_mutate" not in policy.allowed_tools
    assert (
        policy.evaluate_detailed("demo_mutate", {"value": "x"}).decision is Decision.ASK
    )


# ---------------------------------------------------------------------------
# 4. Policy TOML rules & removal of read_only_hints special bypass
# ---------------------------------------------------------------------------


def test_policy_toml_risk_rule_applies_to_mcp_egress_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        '[[rules]]\nname = "ask-egress"\nrisk = ["egress"]\ndecision = "ask"\n'
        'reason = "Egress requires explicit check"\n',
        encoding="utf-8",
    )

    _, transport = make_fixture_mcp_server("docs")
    entry = _ready_entry("docs", risk_default=RiskClass.EGRESS)
    policy = build_policy(
        mode="full_access",
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )

    prompts: list[PolicyResult | None] = []

    async def _approver(
        tool_name: str,
        args: dict[str, Any],
        *,
        policy_result: PolicyResult | None = None,
    ) -> bool:
        del tool_name, args
        prompts.append(policy_result)
        return True

    async def _run() -> tuple[str, str]:
        # Interactive: prompts once-only with evaluator reason
        async with McpSession(
            [entry],
            policy=policy,
            approver=_approver,
            client_overrides={"docs": transport},
        ) as sess:
            agent = build_agent_from_spec(
                "build",
                policy=policy,
                approver=_approver,
                workspace_root=tmp_path,
                mcp_session=sess,
            )
            agent._agent.model = _run_tool_once_model("docs_ping", {"text": "eg"})
            r1_list = [
                ev.text
                async for ev in HarnessRunner(agent).run_turn("go")
                if isinstance(ev, AssistantReply)
            ]
            r1 = r1_list[0]
            agent.close()

        # Unattended: denied with evaluator reason
        async with McpSession(
            [entry],
            policy=policy,
            approver=None,
            client_overrides={"docs": transport},
        ) as sess:
            agent = build_agent_from_spec(
                "build",
                policy=policy,
                approver=None,
                workspace_root=tmp_path,
                mcp_session=sess,
            )
            agent._agent.model = _run_tool_once_model("docs_ping", {"text": "eg"})
            r2_list = [
                ev.text
                async for ev in HarnessRunner(agent).run_turn("go")
                if isinstance(ev, AssistantReply)
            ]
            r2 = r2_list[0]
            agent.close()
        return r1, r2

    r_interactive, r_unattended = asyncio.run(_run())
    assert "pong:eg" in r_interactive
    assert len(prompts) == 1
    assert prompts[0] is not None
    assert prompts[0].once_only is True
    assert "Egress requires explicit check" in prompts[0].reason
    assert "Permission denied" in r_unattended
    assert "Egress requires explicit check" in r_unattended


def test_read_only_hints_uses_unified_path_and_still_honors_rules_and_always_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")

    # Without rules, hinted ping runs without asking in supervised mode
    entry_plain = _ready_entry("demo", trust="read_only_hints")
    policy_plain = PermissionPolicy(mode="supervised")

    async def _run_plain() -> str:
        async with McpSession(
            [entry_plain],
            policy=policy_plain,
            client_overrides={"demo": transport},
        ) as sess:
            agent = build_agent_from_spec(
                "build", policy=policy_plain, mcp_session=sess
            )
            agent._agent.model = _run_tool_once_model("demo_ping", {"text": "ok"})
            replies = [
                ev.text
                async for ev in HarnessRunner(agent).run_turn("go")
                if isinstance(ev, AssistantReply)
            ]
            agent.close()
            return replies[0]

    assert "pong:ok" in asyncio.run(_run_plain())

    # With a policy.toml ask rule on demo_ping, hinted ping MUST prompt / deny unattended
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        '[[rules]]\nname = "ask-ping"\ntools = ["demo_ping"]\ndecision = "ask"\n'
        'reason = "Ping requires review"\n',
        encoding="utf-8",
    )
    policy_ruled = build_policy(
        mode="supervised",
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )

    async def _run_ruled() -> str:
        async with McpSession(
            [entry_plain],
            policy=policy_ruled,
            client_overrides={"demo": transport},
        ) as sess:
            agent = build_agent_from_spec(
                "build",
                policy=policy_ruled,
                workspace_root=tmp_path,
                mcp_session=sess,
            )
            agent._agent.model = _run_tool_once_model("demo_ping", {"text": "no"})
            replies = [
                ev.text
                async for ev in HarnessRunner(agent).run_turn("go")
                if isinstance(ev, AssistantReply)
            ]
            agent.close()
            return replies[0]

    out_ruled = asyncio.run(_run_ruled())
    assert "Permission denied" in out_ruled
    assert "Ping requires review" in out_ruled


# ---------------------------------------------------------------------------
# 5. Replaced policies: Zed switch, Web UI reopen, delegated subagent
# ---------------------------------------------------------------------------


def test_replaced_policies_retain_mcp_risk_and_always_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fixture": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "risk": {
                            "default": "egress",
                            "tools": {"ping": "read"},
                        },
                        "always_ask": ["get_pid"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    # (a) Zed ACP agent switch replaces policy; risk & always_ask stay intact
    async def _check_acp() -> None:
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-4o-mini",
            acp_db_path=tmp_path / "acp.db",
        )
        try:
            resp = await acp_agent.new_session(cwd=str(tmp_path), mcp_servers=[])
            sess = acp_agent._sessions[resp.session_id]
            assert (
                sess.runner.agent.policy.risk_registry.classify("fixture_ping")
                is RiskClass.READ
            )
            assert (
                sess.runner.agent.policy.risk_registry.classify("fixture_echo_env")
                is RiskClass.EGRESS
            )
            assert sess.runner.agent.policy.risk_registry.is_always_ask(
                "fixture_get_pid"
            )

            # Switch agent -> builds a brand-new PermissionPolicy
            await acp_agent.set_config_option(
                config_id="agent", session_id=resp.session_id, value="plan"
            )
            new_policy = sess.runner.agent.policy
            assert new_policy.risk_registry.classify("fixture_ping") is RiskClass.READ
            assert (
                new_policy.risk_registry.classify("fixture_echo_env")
                is RiskClass.EGRESS
            )
            assert new_policy.risk_registry.is_always_ask("fixture_get_pid")
            eval_res = new_policy.evaluate_detailed("fixture_get_pid", {})
            assert eval_res.decision is Decision.ASK
            assert eval_res.once_only is True
        finally:
            await acp_agent.close_all()

    asyncio.run(_check_acp())

    # (b) Reopened Web UI session hydrates a new policy and preserves risk & always_ask
    db_path = tmp_path / "sessions.db"

    async def _check_web_reopen() -> None:
        app1 = create_app(
            default_model="openai:gpt-4o-mini",
            sessions_db_path=db_path,
            api_token="tok",
        )
        from httpx import ASGITransport, AsyncClient

        async with (
            app1.router.lifespan_context(app1),
            AsyncClient(
                transport=ASGITransport(app=app1),
                base_url="http://127.0.0.1:8000",
                headers={"Authorization": "Bearer tok"},
            ) as client,
        ):
            r = await client.post(
                "/api/sessions",
                json={
                    "workspace_root": str(tmp_path),
                    "permission_mode": "supervised",
                },
            )
            assert r.status_code == 200, r.text
            sid = r.json()["session_id"]
        app1.state.session_store.close()

        # New server instance hydrates the saved session from SQLite
        app2 = create_app(
            default_model="openai:gpt-4o-mini",
            sessions_db_path=db_path,
            api_token="tok",
        )
        try:
            async with (
                app2.router.lifespan_context(app2),
                AsyncClient(
                    transport=ASGITransport(app=app2),
                    base_url="http://127.0.0.1:8000",
                    headers={"Authorization": "Bearer tok"},
                ) as client,
            ):
                r = await client.get(f"/api/sessions/{sid}")
                assert r.status_code == 200, r.text
                body = r.json()
                srvs = {s["name"]: s for s in body["mcp_servers"]}
                assert srvs["fixture"]["state"] == "connected"
                assert srvs["fixture"]["tool_risks"]["fixture_ping"] == "read"
                assert srvs["fixture"]["tool_risks"]["fixture_echo_env"] == "egress"
                assert "fixture_get_pid" in srvs["fixture"]["always_ask_tools"]
        finally:
            app2.state.session_store.close()

    asyncio.run(_check_web_reopen())

    # (c) Delegated subagent inherits MCP risks and always_ask via cloned risk_registry
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry(
        "demo",
        read_only=True,
        risk_default=RiskClass.EGRESS,
        risk_tools={"ping": RiskClass.READ},
        always_ask=["mutate"],
    )
    parent_policy = PermissionPolicy(mode="full_access")
    captured_sub_policies: list[PermissionPolicy] = []

    from maverick_harness.agent.loop import CodingAgent as RealCodingAgent

    def _spy_coding_agent(*args: Any, **kwargs: Any) -> Any:
        captured_sub_policies.append(kwargs["policy"])
        inst = RealCodingAgent(*args, **kwargs)
        inst._agent.model = _run_tool_once_model("demo_ping", {"text": "sub"})
        return inst

    async def _check_subagent() -> str:
        async with McpSession(
            [entry],
            policy=parent_policy,
            client_overrides={"demo": transport},
        ) as mcp_sess:
            monkeypatch.setattr(
                "maverick_harness.agents.delegate.CodingAgent", _spy_coding_agent
            )
            delegate_fn = make_delegate_tool(
                default_model="openai:gpt-4o-mini",
                workspace_root=tmp_path,
                parent_policy=parent_policy,
                mcp_session=mcp_sess,
            )
            return await delegate_fn("explore", "ping demo")

    sub_out = asyncio.run(_check_subagent())
    assert "pong:sub" in sub_out
    assert len(captured_sub_policies) == 1
    sp = captured_sub_policies[0]
    assert sp.risk_registry.classify("demo_ping") is RiskClass.READ
    assert sp.risk_registry.classify("demo_mutate") is RiskClass.EGRESS
    assert sp.risk_registry.is_always_ask("demo_mutate") is True


# ---------------------------------------------------------------------------
# 6. Read-only agents see only read tools + warning for mixed read_only servers
# ---------------------------------------------------------------------------


def test_readonly_agent_sees_only_read_tools_and_warns_on_non_read_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("mixed")
    entry = _ready_entry(
        "mixed",
        read_only=True,
        risk_default=RiskClass.EXTERNAL,
        risk_tools={"ping": RiskClass.READ},
    )
    policy = PermissionPolicy(mode="supervised")

    async def _run() -> tuple[list[str], list[str], list[str]]:
        async with McpSession(
            [entry],
            policy=policy,
            client_overrides={"mixed": transport},
        ) as mcp_sess:
            explore_seen: list[list[str]] = []
            explore = build_agent_from_spec(
                "explore", policy=policy, mcp_session=mcp_sess
            )
            explore._agent.model = _run_tool_once_model(
                "mixed_ping", {"text": "ro"}, seen_tools=explore_seen
            )
            _ = [ev async for ev in HarnessRunner(explore).run_turn("go")]
            explore.close()

            build_seen: list[list[str]] = []
            builder = build_agent_from_spec(
                "build", policy=policy, mcp_session=mcp_sess
            )
            builder._agent.model = _run_tool_once_model(
                "mixed_ping", {"text": "rw"}, seen_tools=build_seen
            )
            _ = [ev async for ev in HarnessRunner(builder).run_turn("go")]
            builder.close()

            warnings = mcp_sess.status()[0].warnings
            return explore_seen[0], build_seen[0], warnings

    explore_tools, build_tools, warnings = asyncio.run(_run())
    assert "mixed_ping" in explore_tools
    assert "mixed_mutate" not in explore_tools
    assert "mixed_json_dict" not in explore_tools
    # Build agent still sees all tools
    assert "mixed_ping" in build_tools
    assert "mixed_mutate" in build_tools
    # Warning logged on server status
    assert any("read_only server" in w and "mutate" in w for w in warnings)


def test_readonly_agent_filters_by_read_only_hints_when_trusted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("hinted")
    entry = _ready_entry(
        "hinted",
        read_only=True,
        trust="read_only_hints",
    )
    policy = PermissionPolicy(mode="supervised")

    async def _run() -> tuple[list[str], list[str]]:
        async with McpSession(
            [entry],
            policy=policy,
            client_overrides={"hinted": transport},
        ) as mcp_sess:
            seen: list[list[str]] = []
            explore = build_agent_from_spec(
                "explore", policy=policy, mcp_session=mcp_sess
            )
            explore._agent.model = _run_tool_once_model(
                "hinted_ping", {"text": "h"}, seen_tools=seen
            )
            _ = [ev async for ev in HarnessRunner(explore).run_turn("go")]
            explore.close()
            return seen[0], mcp_sess.status()[0].warnings

    explore_tools, warnings = asyncio.run(_run())
    assert "hinted_ping" in explore_tools
    assert "hinted_mutate" not in explore_tools
    assert any("mutate" in w for w in warnings)


def test_legacy_readonly_server_without_risk_or_trust_emits_no_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F18: existing read_only: true configs with no risk/trust stay warning-free."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("legacy_ro")
    entry = _ready_entry("legacy_ro", read_only=True)
    policy = PermissionPolicy(mode="supervised")

    async def _run() -> list[str]:
        async with McpSession(
            [entry],
            policy=policy,
            client_overrides={"legacy_ro": transport},
        ) as mcp_sess:
            return mcp_sess.status()[0].warnings

    assert asyncio.run(_run()) == []

    # mel doctor stays OK (not WARN) for a legacy read_only: true server
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fixture": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "read_only": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(cli_main, ["doctor", "--mcp-config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "warning:" not in res.output
    mcp_line = next(line for line in res.output.splitlines() if "MCP servers" in line)
    assert "OK" in mcp_line and "WARN" not in mcp_line


# ---------------------------------------------------------------------------
# 7. Project approval summary & fingerprint invalidation
# ---------------------------------------------------------------------------


def test_project_approval_shows_risk_always_ask_and_read_override_and_reprompts_on_change(
    tmp_path: Path,
) -> None:
    proj_cfg = tmp_path / ".maverick" / "mcp.json"
    proj_cfg.parent.mkdir(parents=True, exist_ok=True)
    store = tmp_path / "approvals.json"

    proj_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "gh": {
                        "url": "https://gh.example.com/mcp",
                        "risk": {
                            "default": "external",
                            "tools": {"search_issues": "read", "get_file": "read"},
                        },
                        "always_ask": ["merge_pull_request"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    summary = build_project_approval_summary(proj_cfg, tmp_path, store_path=store)
    assert summary.state == "unknown"
    assert len(summary.servers) == 1
    srv = summary.servers[0]
    assert "default=external" in srv.risk_summary
    assert "search_issues=read" in srv.risk_summary
    assert srv.always_ask == ["merge_pull_request"]
    assert srv.read_override_tools == ["search_issues", "get_file"]
    assert "read" in srv.risk_read_warning

    text = summary.format_text()
    assert "risk: default=external" in text
    assert "always_ask: merge_pull_request" in text
    assert "warning:" in text and "search_issues" in text

    record_project_approval(
        proj_cfg,
        tmp_path,
        "approved",
        expected_fingerprint=summary.fingerprint,
        store_path=store,
    )
    assert approval_state(proj_cfg, tmp_path, store_path=store) == "approved"

    # Changing risk in mcp.json invalidates approval
    proj_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "gh": {
                        "url": "https://gh.example.com/mcp",
                        "risk": "read",
                        "always_ask": ["merge_pull_request"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert approval_state(proj_cfg, tmp_path, store_path=store) == "changed"
    updated = build_project_approval_summary(proj_cfg, tmp_path, store_path=store)
    assert updated.servers[0].risk_summary == "read"
    assert updated.servers[0].read_override_tools == ["*"]
    assert "all tools" in updated.servers[0].risk_read_warning


# ---------------------------------------------------------------------------
# 8. Real stdio fixture server end-to-end check
# ---------------------------------------------------------------------------


def test_real_stdio_fixture_server_risk_read_and_always_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fixture": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "risk": {
                            "default": "external",
                            "tools": {"ping": "read"},
                        },
                        "always_ask": ["get_pid"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_mcp_config(explicit_config_path=cfg_path)

    async def _run() -> tuple[str, str, str, int]:
        # 1. Supervised unattended: ping (risk=read) runs without asking
        sup_policy = PermissionPolicy(mode="supervised")
        async with McpSession.from_config(loaded, policy=sup_policy) as sess:
            a1 = build_agent_from_spec("build", policy=sup_policy, mcp_session=sess)
            a1._agent.model = _run_tool_once_model("fixture_ping", {"text": "risk-ok"})
            ping_replies = [
                ev.text
                async for ev in HarnessRunner(a1).run_turn("ping")
                if isinstance(ev, AssistantReply)
            ]
            ping_out = ping_replies[0]
            a1.close()

        # 2. Full access unattended: get_pid (always_ask) is denied
        fa_policy = PermissionPolicy(mode="full_access")
        async with McpSession.from_config(loaded, policy=fa_policy) as sess:
            a2 = build_agent_from_spec("build", policy=fa_policy, mcp_session=sess)
            a2._agent.model = _run_tool_once_model("fixture_get_pid", {})
            pid_denied_replies = [
                ev.text
                async for ev in HarnessRunner(a2).run_turn("pid")
                if isinstance(ev, AssistantReply)
            ]
            pid_denied = pid_denied_replies[0]
            a2.close()

            # 3. Full access interactive: get_pid prompts once-only and succeeds
            prompt_count = 0

            async def _approve(
                tool_name: str,
                args: dict[str, Any],
                *,
                policy_result: PolicyResult | None = None,
            ) -> bool:
                nonlocal prompt_count
                del tool_name, args
                prompt_count += 1
                assert policy_result is not None and policy_result.once_only is True
                return True

            sess.set_approver(_approve)
            a3 = build_agent_from_spec(
                "build", policy=fa_policy, approver=_approve, mcp_session=sess
            )
            a3._agent.model = _run_tool_once_model("fixture_get_pid", {})
            pid_ok_replies = [
                ev.text
                async for ev in HarnessRunner(a3).run_turn("pid")
                if isinstance(ev, AssistantReply)
            ]
            pid_ok = pid_ok_replies[0]
            a3.close()
        return ping_out, pid_denied, pid_ok, prompt_count

    ping_out, pid_denied, pid_ok, prompt_count = asyncio.run(_run())
    assert "stdio-pong:risk-ok" in ping_out
    assert "Permission denied" in pid_denied
    assert "always_ask" in pid_denied
    assert "RESULT:" in pid_ok and pid_ok.removeprefix("RESULT:").strip().isdigit()
    assert prompt_count == 1
