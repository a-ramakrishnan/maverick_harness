"""Comprehensive tests for #65 Phase 2: connecting MCP servers to the agent."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.events import (
    AssistantReply,
    ContextCompacted,
    RunError,
    ToolCallFinished,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.mcp.config import (
    McpServerEntry,
    default_user_mcp_config_path,
    load_mcp_config,
    project_mcp_config_path,
)
from maverick_harness.mcp.session import McpSession
from maverick_harness.mcp.toolsets import (
    format_mcp_tool_result,
    resolve_tool_collisions,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.tui.app import make_terminal_approver
from tests.fixtures.mcp_fixture import (
    make_collision_mcp_server,
    make_fixture_mcp_server,
)

STDIO_FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_stdio_server.py"


def _ready_entry(
    name: str = "demo",
    *,
    tools: list[str] | None = None,
    read_only: bool = False,
    trust: str = "default",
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
                parts=[
                    ToolCallPart(
                        tool_name=tool_name,
                        args=args,
                        tool_call_id="mcp_call_1",
                    )
                ]
            )
        last_req = messages[-1]
        assert isinstance(last_req, ModelRequest)
        ret = next(p for p in last_req.parts if isinstance(p, ToolReturnPart))
        return ModelResponse(parts=[TextPart(content=f"RESULT:{ret.content}")])

    return FunctionModel(_fn)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------------------
# 1. Toolset builder: prefixing, allow list, collisions, >128 warning, formatting
# ---------------------------------------------------------------------------


def test_toolset_prefix_and_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry("demo", tools=["ping", "json_dict"])
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> tuple[list[list[str]], str]:
        seen: list[list[str]] = []
        async with McpSession(
            [entry],
            policy=policy,
            client_overrides={"demo": transport},
        ) as mcp_sess:
            statuses = mcp_sess.status()
            assert len(statuses) == 1
            assert statuses[0].state == "connected"
            assert statuses[0].tools == ["demo_json_dict", "demo_ping"]
            assert statuses[0].tool_count == 2

            agent = build_agent_from_spec("build", policy=policy, mcp_session=mcp_sess)
            agent._agent.model = _run_tool_once_model(
                "demo_ping", {"text": "hello"}, seen_tools=seen
            )
            runner = HarnessRunner(agent)
            replies = [
                ev
                async for ev in runner.run_turn("ping")
                if isinstance(ev, AssistantReply)
            ]
            agent.close()
            return seen, replies[0].text

    seen, reply = asyncio.run(_run())
    assert "demo_ping" in seen[0]
    assert "demo_json_dict" in seen[0]
    assert "demo_mutate" not in seen[0]
    assert reply == "RESULT:pong:hello"


def test_tool_collisions_with_builtin_and_other_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    # Server "read" with tool "file" collides with built-in "read_file".
    # Server "a_b" with tool "c" collides with earlier server "a" with tool "b_c".
    _, t_read = make_collision_mcp_server("read", ["file", "ok"])
    _, t_a = make_collision_mcp_server("a", ["b_c"])
    _, t_ab = make_collision_mcp_server("a_b", ["c", "unique"])

    entries = [
        _ready_entry("read"),
        _ready_entry("a"),
        _ready_entry("a_b"),
    ]
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> list[Any]:
        async with McpSession(
            entries,
            policy=policy,
            client_overrides={"read": t_read, "a": t_a, "a_b": t_ab},
        ) as mcp_sess:
            return mcp_sess.status()

    statuses = {s.name: s for s in asyncio.run(_run())}
    assert statuses["read"].tools == ["read_ok"]
    assert any(
        "read_file" in msg and "built-in" in msg
        for msg in statuses["read"].dropped_tools
    )

    assert statuses["a"].tools == ["a_b_c"]
    assert statuses["a_b"].tools == ["a_b_unique"]
    assert any("a_b_c" in msg and "'a'" in msg for msg in statuses["a_b"].dropped_tools)


def test_more_than_128_tools_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    tool_names = [f"t_{i}" for i in range(130)]
    with caplog.at_level(logging.WARNING, logger="maverick_harness.mcp.toolsets"):
        kept, collisions, final = resolve_tool_collisions([("big", tool_names)])
    assert collisions == []
    assert len(final) == 130
    assert len(kept["big"]) == 130
    assert any(
        "128" in rec.message and "tools" in rec.message for rec in caplog.records
    )


def test_result_formatting_text_dict_list_and_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Direct formatter checks
    assert format_mcp_tool_result("plain text") == "plain text"
    assert json.loads(format_mcp_tool_result({"a": 1, "b": "two"})) == {
        "a": 1,
        "b": "two",
    }
    assert json.loads(format_mcp_tool_result([1, 2, 3])) == [1, 2, 3]
    binary = BinaryContent(data=b"\x89PNG" + b"\x00" * 12_284, media_type="image/png")
    assert format_mcp_tool_result(binary) == "[image/png, 12 KB omitted]"
    mixed = format_mcp_tool_result(["caption", binary])
    assert mixed == "caption\n[image/png, 12 KB omitted]"

    # End-to-end through in-process MCP server
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry("demo")
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> dict[str, str]:
        outputs: dict[str, str] = {}
        async with McpSession(
            [entry], policy=policy, client_overrides={"demo": transport}
        ) as mcp_sess:
            agent = build_agent_from_spec("build", policy=policy, mcp_session=mcp_sess)
            for tname, targs in (
                ("demo_ping", {"text": "ok"}),
                ("demo_json_dict", {"key": "k"}),
                ("demo_json_list", {"count": 4}),
                ("demo_binary_image", {"size_bytes": 12_288}),
            ):
                agent.reset()
                agent._agent.model = _run_tool_once_model(tname, targs)
                runner = HarnessRunner(agent)
                replies = [
                    ev
                    async for ev in runner.run_turn(f"call {tname}")
                    if isinstance(ev, AssistantReply)
                ]
                outputs[tname] = replies[0].text.removeprefix("RESULT:")
            agent.close()
        return outputs

    out = asyncio.run(_run())
    assert out["demo_ping"] == "pong:ok"
    assert json.loads(out["demo_json_dict"]) == {"key": "k", "ok": True, "count": 3}
    assert json.loads(out["demo_json_list"]) == [0, 1, 2, 3]
    assert out["demo_binary_image"] == "[image/png, 12 KB omitted]"


# ---------------------------------------------------------------------------
# 2. Permissions: supervised, approver deny/allow, full_access, allow-always,
#    readOnlyHint trust, and error-to-text recovery
# ---------------------------------------------------------------------------


def test_permissions_supervised_deny_allow_full_access_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    async def _call_with(
        mode: str,
        approver: Any,
        tool_name: str,
        args: dict[str, Any],
        *,
        trust: str = "default",
    ) -> tuple[str, list[RunError]]:
        _, transport = make_fixture_mcp_server("demo")
        entry = _ready_entry("demo", trust=trust)
        policy = PermissionPolicy(mode=mode)  # type: ignore[arg-type]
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
            runner = HarnessRunner(agent)
            events = [ev async for ev in runner.run_turn("go")]
            agent.close()
            replies = [e for e in events if isinstance(e, AssistantReply)]
            errors = [e for e in events if isinstance(e, RunError)]
            assert len(replies) == 1
            return replies[0].text.removeprefix("RESULT:"), errors

    # 1. Supervised with no approver -> "Permission denied ... approval required"
    res, errs = asyncio.run(
        _call_with("supervised", None, "demo_mutate", {"value": "x"})
    )
    assert errs == []
    assert "Permission denied" in res and "approval required" in res

    # 2. Supervised with rejecting approver -> "user rejected" and approver got prefixed name + args
    seen_approvals: list[tuple[str, dict[str, Any]]] = []

    def _reject(name: str, args: dict[str, Any]) -> bool:
        seen_approvals.append((name, dict(args)))
        return False

    res, errs = asyncio.run(
        _call_with("supervised", _reject, "demo_mutate", {"value": "y"})
    )
    assert errs == []
    assert "user rejected" in res
    assert seen_approvals == [("demo_mutate", {"value": "y"})]

    # 3. Supervised with approving async approver -> runs tool
    seen_approvals.clear()

    async def _approve(name: str, args: dict[str, Any]) -> bool:
        seen_approvals.append((name, dict(args)))
        return True

    res, errs = asyncio.run(
        _call_with("supervised", _approve, "demo_mutate", {"value": "z"})
    )
    assert errs == []
    assert res == "mutated:z"
    assert seen_approvals == [("demo_mutate", {"value": "z"})]

    # 4. Full access -> runs without calling approver
    seen_approvals.clear()
    res, errs = asyncio.run(
        _call_with("full_access", _reject, "demo_mutate", {"value": "fa"})
    )
    assert errs == []
    assert res == "mutated:fa"
    assert seen_approvals == []

    # 5. Raised MCP tool error -> comes back as text and turn continues without RunError
    res, errs = asyncio.run(
        _call_with("full_access", None, "demo_boom", {"message": "kaboom"})
    )
    assert errs == []
    assert "kaboom" in res and "Error" in res


def test_readonly_hint_ignored_unless_trusted_and_allow_always_is_per_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")

    async def _run() -> None:
        # Part A: untrusted server ignores readOnlyHint=True on demo_ping
        _, t1 = make_fixture_mcp_server("demo")
        asked: list[str] = []

        def _approver(name: str, _args: dict[str, Any]) -> bool:
            asked.append(name)
            return True

        policy = PermissionPolicy(mode="supervised")
        async with McpSession(
            [_ready_entry("demo", trust="default")],
            policy=policy,
            approver=_approver,
            client_overrides={"demo": t1},
        ) as mcp_sess:
            agent = build_agent_from_spec(
                "build", policy=policy, approver=_approver, mcp_session=mcp_sess
            )
            agent._agent.model = _run_tool_once_model("demo_ping", {"text": "1"})
            runner = HarnessRunner(agent)
            _ = [ev async for ev in runner.run_turn("ping")]
            assert asked == ["demo_ping"]

            # Allow always via terminal approver on demo_ping -> adds ONLY demo_ping
            from rich.console import Console

            console = Console(record=True)
            monkeypatch.setattr(console, "input", lambda _prompt="": "a")
            term_approver = make_terminal_approver(console, policy)
            assert term_approver("demo_ping", {"text": "1"}) is True
            assert policy.auto_approve is False
            assert "demo_ping" in policy.allowed_tools

            # Second demo_ping call does not ask; demo_mutate still asks
            asked.clear()
            agent.reset()
            agent._agent.model = _run_tool_once_model("demo_ping", {"text": "2"})
            _ = [ev async for ev in runner.run_turn("ping2")]
            assert asked == []

            agent.reset()
            agent._agent.model = _run_tool_once_model("demo_mutate", {"value": "m"})
            _ = [ev async for ev in runner.run_turn("mutate")]
            assert asked == ["demo_mutate"]
            agent.close()

        # Part B: trust="read_only_hints" auto-allows demo_ping (readOnlyHint=True)
        # while still asking for demo_mutate (readOnlyHint=False)
        _, t2 = make_fixture_mcp_server("demo")
        asked.clear()
        policy2 = PermissionPolicy(mode="supervised")
        async with McpSession(
            [_ready_entry("demo", trust="read_only_hints")],
            policy=policy2,
            approver=_approver,
            client_overrides={"demo": t2},
        ) as mcp_sess:
            agent = build_agent_from_spec(
                "build", policy=policy2, approver=_approver, mcp_session=mcp_sess
            )
            agent._agent.model = _run_tool_once_model("demo_ping", {"text": "ro"})
            runner = HarnessRunner(agent)
            replies = [
                ev
                async for ev in runner.run_turn("ping ro")
                if isinstance(ev, AssistantReply)
            ]
            assert replies[0].text == "RESULT:pong:ro"
            assert asked == []

            agent.reset()
            agent._agent.model = _run_tool_once_model("demo_mutate", {"value": "rw"})
            _ = [ev async for ev in runner.run_turn("mutate rw")]
            assert asked == ["demo_mutate"]
            agent.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Session manager: connects once across turns, survives /agent & switch_model,
#    failing server doesn't break working server, stdio aclose() kills process
# ---------------------------------------------------------------------------


def test_session_connects_once_and_survives_agent_and_model_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry("demo", read_only=True)
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> int:
        async with McpSession(
            [entry], policy=policy, client_overrides={"demo": transport}
        ) as mcp_sess:
            agent = build_agent_from_spec("build", policy=policy, mcp_session=mcp_sess)
            runner = HarnessRunner(agent)

            # 3 turns on build agent
            for i in range(3):
                agent._agent.model = _run_tool_once_model(
                    "demo_ping", {"text": f"t{i}"}
                )
                replies = [
                    ev
                    async for ev in runner.run_turn(f"turn {i}")
                    if isinstance(ev, AssistantReply)
                ]
                assert replies[0].text == f"RESULT:pong:t{i}"

            # switch_model keeps connection open
            agent.switch_model("openrouter:anthropic/claude-sonnet-4.5")
            agent._agent.model = _run_tool_once_model(
                "demo_ping", {"text": "after-model"}
            )
            replies = [
                ev
                async for ev in runner.run_turn("after model switch")
                if isinstance(ev, AssistantReply)
            ]
            assert replies[0].text == "RESULT:pong:after-model"

            # /agent switch rebuilds agent and closes old agent; MCP session stays connected
            old_agent = agent
            new_agent = build_agent_from_spec(
                "plan",
                model_spec=old_agent.model_spec,
                policy=policy,
                mcp_session=mcp_sess,
            )
            old_agent.close()
            new_agent._agent.model = _run_tool_once_model(
                "demo_ping", {"text": "after-agent"}
            )
            runner.agent = new_agent
            replies = [
                ev
                async for ev in runner.run_turn("after agent switch")
                if isinstance(ev, AssistantReply)
            ]
            assert replies[0].text == "RESULT:pong:after-agent"
            new_agent.close()
            return transport.init_count

    assert asyncio.run(_run()) == 1


def test_failing_server_does_not_break_working_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, good_transport = make_fixture_mcp_server("good")

    bad_entry = McpServerEntry(
        name="broken",
        status="ready",
        source="user",
        transport="stdio",
        command=sys.executable,
        args=["-c", "import sys; sys.exit(2)"],
        timeout=5.0,
    )
    good_entry = _ready_entry("good")
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> tuple[dict[str, Any], str]:
        async with McpSession(
            [bad_entry, good_entry],
            policy=policy,
            client_overrides={"good": good_transport},
        ) as mcp_sess:
            statuses = {s.name: s for s in mcp_sess.status()}
            agent = build_agent_from_spec("build", policy=policy, mcp_session=mcp_sess)
            agent._agent.model = _run_tool_once_model("good_ping", {"text": "alive"})
            runner = HarnessRunner(agent)
            replies = [
                ev
                async for ev in runner.run_turn("test")
                if isinstance(ev, AssistantReply)
            ]
            agent.close()
            return statuses, replies[0].text

    statuses, reply = asyncio.run(_run())
    assert statuses["broken"].state == "failed"
    assert statuses["broken"].reason != ""
    assert statuses["good"].state == "connected"
    assert reply == "RESULT:pong:alive"


def test_stdio_aclose_terminates_process_and_env_hides_provider_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-host-provider-key-do-not-leak")
    entry = McpServerEntry(
        name="std",
        status="ready",
        source="user",
        transport="stdio",
        command=sys.executable,
        args=[str(STDIO_FIXTURE_SCRIPT)],
        env={"CUSTOM_MCP_VAR": "configured-value-77"},
        timeout=30.0,
    )
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> tuple[int, str, str]:
        mcp_sess = McpSession([entry], policy=policy)
        await mcp_sess.connect()
        try:
            agent = build_agent_from_spec("build", policy=policy, mcp_session=mcp_sess)
            runner = HarnessRunner(agent)

            agent._agent.model = _run_tool_once_model("std_get_pid", {})
            pid_replies = [
                ev
                async for ev in runner.run_turn("pid")
                if isinstance(ev, AssistantReply)
            ]
            pid = int(pid_replies[0].text.removeprefix("RESULT:").strip())
            assert _pid_exists(pid)

            agent.reset()
            agent._agent.model = _run_tool_once_model(
                "std_echo_env", {"var_name": "OPENAI_API_KEY"}
            )
            openai_replies = [
                ev
                async for ev in runner.run_turn("check openai key")
                if isinstance(ev, AssistantReply)
            ]
            openai_val = openai_replies[0].text.removeprefix("RESULT:")

            agent.reset()
            agent._agent.model = _run_tool_once_model(
                "std_echo_env", {"var_name": "CUSTOM_MCP_VAR"}
            )
            custom_replies = [
                ev
                async for ev in runner.run_turn("check custom env")
                if isinstance(ev, AssistantReply)
            ]
            custom_val = custom_replies[0].text.removeprefix("RESULT:")

            agent.close()
        finally:
            await mcp_sess.aclose()
            # Second aclose() must be a safe no-op
            await mcp_sess.aclose()

        return pid, openai_val, custom_val

    pid, openai_val, custom_val = asyncio.run(_run())
    assert openai_val == "<unset>"
    assert custom_val == "configured-value-77"

    # Wait briefly for OS process reaping after stdio shutdown
    deadline = time.monotonic() + 15.0
    while _pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_exists(pid), f"Stdio MCP process {pid} still alive after aclose()"


# ---------------------------------------------------------------------------
# 4. Read-only agents and delegated subagents
# ---------------------------------------------------------------------------


def test_readonly_agent_and_delegated_subagent_reuse_open_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, ro_transport = make_fixture_mcp_server("ro")
    _, rw_transport = make_fixture_mcp_server("rw")

    ro_entry = _ready_entry("ro", read_only=True)
    rw_entry = _ready_entry("rw", read_only=False)
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> tuple[list[str], str, int]:
        async with McpSession(
            [ro_entry, rw_entry],
            policy=policy,
            client_overrides={"ro": ro_transport, "rw": rw_transport},
        ) as mcp_sess:
            # Read-only plan agent sees only ro_* tools, not rw_* tools
            plan_seen: list[list[str]] = []
            plan_agent = build_agent_from_spec(
                "plan", policy=policy, mcp_session=mcp_sess
            )
            plan_agent._agent.model = _run_tool_once_model(
                "ro_ping", {"text": "plan"}, seen_tools=plan_seen
            )
            _ = [ev async for ev in HarnessRunner(plan_agent).run_turn("plan")]
            plan_agent.close()

            # Delegated explore subagent calls ro_ping without opening a new connection
            sub_seen: list[list[str]] = []
            real_create = __import__(
                "maverick_harness.agent.loop", fromlist=["create_model"]
            ).create_model

            def _patched_create(spec: str) -> Any:
                del spec
                return _run_tool_once_model(
                    "ro_ping", {"text": "from-explore"}, seen_tools=sub_seen
                )

            monkeypatch.setattr(
                "maverick_harness.agent.loop.create_model", _patched_create
            )
            try:
                build_agent = build_agent_from_spec(
                    "build", policy=policy, mcp_session=mcp_sess
                )
                build_agent._agent.model = _run_tool_once_model(
                    "delegate_task",
                    {"agent_name": "explore", "task": "ping ro server"},
                )
                replies = [
                    ev
                    async for ev in HarnessRunner(build_agent).run_turn("delegate")
                    if isinstance(ev, AssistantReply)
                ]
                build_agent.close()
            finally:
                monkeypatch.setattr(
                    "maverick_harness.agent.loop.create_model", real_create
                )

            assert sub_seen
            assert "ro_ping" in sub_seen[0]
            assert "rw_ping" not in sub_seen[0]
            return plan_seen[0], replies[0].text, ro_transport.init_count

    plan_tools, delegate_reply, ro_init_count = asyncio.run(_run())
    assert "ro_ping" in plan_tools
    assert "rw_ping" not in plan_tools
    assert "pong:from-explore" in delegate_reply
    assert ro_init_count == 1


# ---------------------------------------------------------------------------
# 5. Overhead measurement includes MCP schemas
# ---------------------------------------------------------------------------


def test_measured_overhead_includes_mcp_tool_schemas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry("demo")
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> tuple[int, int]:
        base_agent = CodingAgent(model_spec="openai:gpt-6.1-terra", policy=policy)
        base_overhead = base_agent.measured_overhead_tokens()
        base_agent.close()

        async with McpSession(
            [entry], policy=policy, client_overrides={"demo": transport}
        ) as mcp_sess:
            mcp_agent = CodingAgent(
                model_spec="openai:gpt-6.1-terra",
                policy=policy,
                toolsets=mcp_sess.toolsets_for(read_only=False),
            )
            mcp_overhead = mcp_agent.measured_overhead_tokens()
            # Mutating _toolsets resets cache and returns back to base overhead
            mcp_agent._toolsets = []
            reset_overhead = mcp_agent.measured_overhead_tokens()
            assert reset_overhead == base_overhead
            mcp_agent.close()
            return base_overhead, mcp_overhead

    base_ov, mcp_ov = asyncio.run(_run())
    assert mcp_ov > base_ov + 100


# ---------------------------------------------------------------------------
# 6. Large MCP result (50 KB) is shortened and recoverable via recall_output
# ---------------------------------------------------------------------------


def test_large_mcp_result_is_shortened_and_recalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    _, transport = make_fixture_mcp_server("demo")
    entry = _ready_entry("demo")
    policy = PermissionPolicy(mode="full_access")

    step = 0

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="demo_big_output",
                        args={"num_lines": 750},
                        tool_call_id="big_mcp_1",
                    )
                ]
            )
        if step == 2:
            joined = "\n".join(
                str(getattr(p, "content", "")) for m in messages for p in m.parts
            )
            m = re.search(r"recall_output\('([^']+)'", joined)
            assert m is not None, (
                "Expected shortened MCP output with recall_output hint"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="recall_output",
                        args={
                            "call_id": m.group(1),
                            "start_line": 370,
                            "end_line": 380,
                        },
                        tool_call_id="recall_mcp_1",
                    )
                ]
            )
        last_req = messages[-1]
        assert isinstance(last_req, ModelRequest)
        ret = next(p for p in last_req.parts if isinstance(p, ToolReturnPart))
        return ModelResponse(parts=[TextPart(content=f"RECALLED:{ret.content}")])

    async def _run() -> list[Any]:
        async with McpSession(
            [entry], policy=policy, client_overrides={"demo": transport}
        ) as mcp_sess:
            agent = build_agent_from_spec(
                "build",
                policy=policy,
                max_context_tokens=4_000,
                mcp_session=mcp_sess,
            )
            agent._agent.model = FunctionModel(_model_fn)
            runner = HarnessRunner(agent, max_context_tokens=4_000)
            events = [ev async for ev in runner.run_turn("fetch big output")]
            agent.close()
            return events

    events = asyncio.run(_run())
    assert any(isinstance(e, ContextCompacted) for e in events)
    assert any(
        isinstance(e, ToolCallFinished) and e.tool_name == "recall_output"
        for e in events
    )
    replies = [e for e in events if isinstance(e, AssistantReply)]
    assert len(replies) == 1
    assert "MCP-NEEDLE-4242" in replies[0].text


# ---------------------------------------------------------------------------
# 7. Project config stays off in Phase 2 even when marked ready
# ---------------------------------------------------------------------------


def test_project_config_servers_stay_off_in_phase_2(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps({"mcpServers": {"user_srv": {"url": "http://user.local/mcp"}}}),
        encoding="utf-8",
    )

    proj_cfg = project_mcp_config_path(workspace)
    proj_cfg.parent.mkdir(parents=True, exist_ok=True)
    proj_cfg.write_text(
        json.dumps({"mcpServers": {"proj_srv": {"url": "http://proj.local/mcp"}}}),
        encoding="utf-8",
    )

    cfg = load_mcp_config(workspace_root=workspace)
    assert [s.name for s in cfg.ready_servers] == ["user_srv", "proj_srv"]

    _, t_user = make_fixture_mcp_server("user_srv")
    _, t_proj = make_fixture_mcp_server("proj_srv")
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> list[Any]:
        async with McpSession.from_config(
            cfg,
            policy=policy,
            client_overrides={"user_srv": t_user, "proj_srv": t_proj},
        ) as mcp_sess:
            return mcp_sess.status()

    statuses = {s.name: s for s in asyncio.run(_run())}
    assert statuses["user_srv"].state == "connected"
    assert statuses["proj_srv"].state == "skipped"
    assert "project" in statuses["proj_srv"].reason.lower()
    assert t_user.init_count == 1
    assert t_proj.init_count == 0


def test_server_session_connects_user_mcp_and_closes_on_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from maverick_harness.server.app import create_app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    workspace = tmp_path / "repo"
    workspace.mkdir()

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "std": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                        "read_only": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    real_create = __import__(
        "maverick_harness.agent.loop", fromlist=["create_model"]
    ).create_model

    def _patched_create(_spec: str) -> Any:
        return _run_tool_once_model("std_get_pid", {})

    monkeypatch.setattr("maverick_harness.agent.loop.create_model", _patched_create)
    try:
        token = "mcp-server-test-token"
        headers = {"Authorization": f"Bearer {token}"}
        app = create_app(
            api_token=token,
            allow_api_auto_approve=True,
            sessions_db_path=tmp_path / "sessions.db",
            default_workspace_root=workspace,
        )
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            created = client.post(
                "/api/sessions",
                headers=headers,
                json={
                    "agent_name": "build",
                    "permission_mode": "full_access",
                    "workspace_root": str(workspace),
                },
            )
            assert created.status_code == 200
            sid = created.json()["session_id"]

            turn = client.post(
                f"/api/sessions/{sid}/turns",
                headers=headers,
                json={"prompt": "get pid"},
            )
            assert turn.status_code == 200
            m = re.search(r"RESULT:(\d+)", turn.text)
            assert m is not None, f"Expected PID in SSE stream, got: {turn.text}"
            pid = int(m.group(1))
            assert _pid_exists(pid)

            deleted = client.delete(f"/api/sessions/{sid}", headers=headers)
            assert deleted.status_code == 200
    finally:
        monkeypatch.setattr("maverick_harness.agent.loop.create_model", real_create)

    deadline = time.monotonic() + 15.0
    while _pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_exists(pid), (
        f"Server stdio MCP process {pid} still alive after delete"
    )


# ---------------------------------------------------------------------------
# 8. Review fixes: #87 (Web UI allow_session), #88 (hydrate MCP), #89 (parallel connect)
# ---------------------------------------------------------------------------


async def _stream_sse_asgi(
    app: Any, path: str, payload: dict[str, Any], token: str
) -> Any:
    """Invoke an ASGI SSE POST endpoint with true chunk-by-chunk streaming."""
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
            (b"content-length", str(len(body_bytes)).encode("utf-8")),
        ],
        "client": ("127.0.0.1", 0),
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
            while "\n\n" in buf:
                block, buf = buf.split("\n\n", 1)
                for line in block.splitlines():
                    if line.startswith("data: "):
                        yield json.loads(line[6:])
    finally:
        done_ev.set()
        await task


def test_87_web_ui_allow_session_for_mcp_tool_does_not_enable_full_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from maverick_harness.server.app import create_app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    workspace = tmp_path / "repo"
    workspace.mkdir()

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "std": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    step = 0

    def _model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="std_ping",
                        args={"text": "first"},
                        tool_call_id="tc_mcp_1",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="std_ping",
                        args={"text": "second"},
                        tool_call_id="tc_mcp_2",
                    )
                ]
            )
        if step == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="std_get_pid",
                        args={},
                        tool_call_id="tc_mcp_other",
                    )
                ]
            )
        if step == 4:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo still-asks"},
                        tool_call_id="tc_bash",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="done-87")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model", lambda _s: FunctionModel(_model)
    )

    token = "test-87-token"
    headers = {"Authorization": f"Bearer {token}"}

    async def _run() -> tuple[list[str], str]:
        app = create_app(
            api_token=token,
            allow_api_auto_approve=True,
            sessions_db_path=tmp_path / "sessions.db",
            default_workspace_root=workspace,
        )
        sid = ""
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8420",
                headers=headers,
            ) as client:
                created = await client.post(
                    "/api/sessions",
                    json={
                        "agent_name": "build",
                        "permission_mode": "supervised",
                        "workspace_root": str(workspace),
                    },
                )
                assert created.status_code == 200
                sid = created.json()["session_id"]

                approval_tools: list[str] = []

                async def _turn() -> None:
                    async for ev in _stream_sse_asgi(
                        app,
                        f"/api/sessions/{sid}/turns",
                        {"prompt": "call mcp tools then bash"},
                        token,
                    ):
                        if ev.get("event_type") == "ApprovalRequired":
                            tool = ev["tool_name"]
                            approval_tools.append(tool)
                            decision = (
                                "allow_session" if tool == "std_ping" else "allow"
                            )
                            resp = await client.post(
                                f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                                json={"decision": decision},
                            )
                            assert resp.status_code == 200

                await asyncio.wait_for(_turn(), timeout=15.0)
                info = (await client.get("/api/sessions")).json()[0]
                mode = info["permission_mode"]
                await client.delete(f"/api/sessions/{sid}")
                return approval_tools, mode
        finally:
            app.state.session_store.close()

    asked, final_mode = asyncio.run(_run())
    # First std_ping asked -> allow_session added only std_ping ->
    # second std_ping ran WITHOUT asking -> std_get_pid AND run_bash STILL asked!
    assert asked == ["std_ping", "std_get_pid", "run_bash"]
    assert final_mode == "supervised"


def test_88_reopened_web_ui_session_reconnects_mcp_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from maverick_harness.server.app import create_app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-called")
    workspace = tmp_path / "repo"
    workspace.mkdir()
    db_path = tmp_path / "sessions.db"

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "std": {
                        "command": sys.executable,
                        "args": [str(STDIO_FIXTURE_SCRIPT)],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: _run_tool_once_model("std_ping", {"text": "after-restart"}),
    )

    token = "test-88-token"
    headers = {"Authorization": f"Bearer {token}"}

    # Server instance 1: create session, then shut down.
    app1 = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=db_path,
        default_workspace_root=workspace,
    )
    with TestClient(app1, base_url="http://127.0.0.1:8420") as client1:
        created = client1.post(
            "/api/sessions",
            headers=headers,
            json={
                "agent_name": "build",
                "permission_mode": "full_access",
                "workspace_root": str(workspace),
            },
        )
        assert created.status_code == 200
        sid = created.json()["session_id"]
    app1.state.session_store.close()

    # Server instance 2: reopen the persisted session (triggers _hydrate_session).
    app2 = create_app(
        api_token=token,
        allow_api_auto_approve=True,
        sessions_db_path=db_path,
        default_workspace_root=workspace,
    )
    try:
        with TestClient(app2, base_url="http://127.0.0.1:8420") as client2:
            turn = client2.post(
                f"/api/sessions/{sid}/turns",
                headers=headers,
                json={"prompt": "ping mcp after restart"},
            )
            assert turn.status_code == 200
            assert "RESULT:stdio-pong:after-restart" in turn.text
    finally:
        app2.state.session_store.close()


def test_89_connect_runs_servers_in_parallel_and_preserves_collision_order() -> None:
    from contextlib import asynccontextmanager

    from tests.fixtures.mcp_fixture import CountingFastMCPTransport

    in_flight = 0
    max_in_flight = 0
    all_three_in_flight = asyncio.Event()
    fast_connected = asyncio.Event()
    connect_order: list[str] = []

    class OverlapFastMCPTransport(CountingFastMCPTransport):
        def __init__(
            self,
            server: Any,
            *,
            name: str,
            join_barrier: bool = False,
            wait_for_fast: bool = False,
            signal_fast: bool = False,
        ) -> None:
            super().__init__(server)
            self._name = name
            self._join_barrier = join_barrier
            self._wait_for_fast = wait_for_fast
            self._signal_fast = signal_fast

        @asynccontextmanager
        async def connect_session(self, **session_kwargs: Any) -> Any:
            nonlocal in_flight, max_in_flight
            if self._join_barrier:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                if in_flight >= 3:
                    all_three_in_flight.set()
                try:
                    await asyncio.wait_for(all_three_in_flight.wait(), timeout=5.0)
                    if self._wait_for_fast:
                        await asyncio.wait_for(fast_connected.wait(), timeout=5.0)
                finally:
                    in_flight -= 1
            async with super().connect_session(**session_kwargs) as sess:
                connect_order.append(self._name)
                if self._signal_fast:
                    fast_connected.set()
                yield sess

    srv_first, _ = make_collision_mcp_server("srv_a", ["shared", "only_a"])
    srv_second, _ = make_collision_mcp_server("srv_b", ["shared", "only_b"])
    # srv_a, srv_b, and s_a must all overlap inside connect_session simultaneously.
    t_first = OverlapFastMCPTransport(srv_first, name="srv_a", join_barrier=True)
    t_second = OverlapFastMCPTransport(srv_second, name="srv_b", join_barrier=True)
    # Also test colliding names where server 1 ("s_a" + "b_x" -> "s_a_b_x")
    # finishes connecting strictly AFTER server 2 ("s" + "a_b_x" -> "s_a_b_x").
    srv_col1, _ = make_collision_mcp_server("s_a", ["b_x"])
    srv_col2, _ = make_collision_mcp_server("s", ["a_b_x"])
    t_col1 = OverlapFastMCPTransport(
        srv_col1, name="s_a", join_barrier=True, wait_for_fast=True
    )
    t_col2 = OverlapFastMCPTransport(srv_col2, name="s", signal_fast=True)

    entries = [
        _ready_entry("srv_a"),
        _ready_entry("srv_b"),
        _ready_entry("s_a"),
        _ready_entry("s"),
    ]
    policy = PermissionPolicy(mode="full_access")

    async def _run() -> list[Any]:
        async with McpSession(
            entries,
            policy=policy,
            client_overrides={
                "srv_a": t_first,
                "srv_b": t_second,
                "s_a": t_col1,
                "s": t_col2,
            },
        ) as mcp_sess:
            return mcp_sess.status()

    statuses = asyncio.run(_run())
    # All three barriered servers must have overlapped concurrently (F78: no wall-clock flake).
    assert max_in_flight == 3, (
        f"Expected 3 overlapping MCP connects, saw {max_in_flight}"
    )
    assert connect_order.index("s") < connect_order.index("s_a")
    assert [s.name for s in statuses] == ["srv_a", "srv_b", "s_a", "s"]
    by_name = {s.name: s for s in statuses}
    # Config order must determine collision winner even though "s" connected before "s_a".
    assert by_name["s_a"].tools == ["s_a_b_x"]
    assert by_name["s"].tools == []
    assert by_name["s"].dropped_tools and "s_a_b_x" in by_name["s"].dropped_tools[0]


def test_f2_unknown_session_ids_do_not_leak_hydrating_locks(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from maverick_harness.server.app import create_app

    workspace = tmp_path / "repo"
    workspace.mkdir()
    token = "test-f2-token"
    headers = {"Authorization": f"Bearer {token}"}

    app = create_app(
        api_token=token,
        sessions_db_path=tmp_path / "sessions.db",
        default_workspace_root=workspace,
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1:8420") as client:
            for i in range(10):
                resp = client.get(
                    f"/api/sessions/does-not-exist-{i}/queue",
                    headers=headers,
                )
                assert resp.status_code == 404
        assert app.state.hydrating_locks == {}
    finally:
        app.state.session_store.close()
