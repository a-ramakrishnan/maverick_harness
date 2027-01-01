"""M50 PR 2A (Phase 1): F232 web access session choice, edit diff_lines, and delete-command warning."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent, _AcpSession
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.evaluators import (
    Decision,
    NamedPolicyEvaluator,
    PolicyContext,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.permissions.project_commands import command_can_delete_files
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.tools.files import (
    _build_preview_diff_lines,
    build_file_edit_preview,
)
from maverick_harness.tui.app import make_terminal_approver


def _make_staging_host_evaluator() -> NamedPolicyEvaluator:
    def _eval(ctx: PolicyContext) -> tuple[Decision, str] | None:
        if (
            ctx.tool_name == "web_fetch"
            and urlparse(str(ctx.args.get("url", ""))).hostname == "staging.example.com"
        ):
            return (Decision.ASK, "Confirm staging fetches every time.")
        return None

    return NamedPolicyEvaluator(name="project_policy", fn=_eval, origin="file")


async def _wait_for_pending_approvals(
    client: httpx.AsyncClient,
    sid: str,
    headers: dict[str, str],
    *,
    count: int,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    last_events: list[dict[str, Any]] = []
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        resp = await client.get(f"/api/sessions/{sid}/events", headers=headers)
        assert resp.status_code == 200
        events = resp.json()
        last_events = events
        resolved = {
            e["call_id"] for e in events if e.get("event_type") == "ApprovalResolved"
        }
        pending = [
            e
            for e in events
            if e.get("event_type") == "ApprovalRequired"
            and e["call_id"] not in resolved
        ]
        if len(pending) >= count:
            return pending
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"Timed out waiting for {count} pending approval(s); events={last_events}"
    )


def _make_async_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_fn: Any,
    *,
    allow_api_auto_approve: bool = False,
) -> tuple[Any, dict[str, str]]:
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(model_fn),
    )
    app = create_app(
        default_workspace_root=tmp_path,
        api_token="test-tok",
        default_model="openai:gpt-4o",
        allow_api_auto_approve=allow_api_auto_approve,
        sessions_db_path=tmp_path / "sessions.db",
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        provenance_db_path=tmp_path / "provenance.db",
        mcp_enabled=False,
    )
    headers = {"Authorization": "Bearer test-tok"}
    return app, headers


# ---------------------------------------------------------------------------
# 1. F232: "Allow web access for this session" (server, terminal, Zed)
# ---------------------------------------------------------------------------


def _stub_offline_web(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_download(url: str, **_kw: Any) -> httpx.Response:
        return httpx.Response(
            200,
            text="Fetched page content",
            headers={"content-type": "text/plain"},
            request=httpx.Request("GET", url),
        )

    async def _fake_ddg(query: str, max_results: int) -> list[dict[str, str]]:
        return [
            {
                "title": f"Result for {query}",
                "url": "https://docs.python.org/3/",
                "snippet": "Mock snippet",
            }
        ][:max_results]

    async def _fake_tavily(
        query: str, max_results: int, **_kw: Any
    ) -> list[dict[str, str]]:
        return await _fake_ddg(query, max_results)

    monkeypatch.setattr("maverick_harness.tools.web.safe_download", _fake_download)
    monkeypatch.setattr("maverick_harness.tools.web._search_duckduckgo", _fake_ddg)
    monkeypatch.setattr("maverick_harness.tools.web._search_tavily", _fake_tavily)


def test_f232_server_web_search_and_web_fetch_cover_each_other_and_stay_scoped_to_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allowing web access on web_search auto-allows web_fetch (and reverse); bash and new chats still ask."""
    _stub_offline_web(monkeypatch)

    # Scripted model:
    # - Turn 1 ("search then fetch"): calls web_search, then web_fetch, then run_bash ("pytest -q").
    # - Turn 2 ("fetch then search"): calls web_fetch, then web_search.
    step_counts: dict[str, int] = {}

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        # Identify prompt text across user-prompt parts (Mel may append system reminders).
        prompt_parts: list[str] = []
        for m in messages:
            for p in getattr(m, "parts", []):
                if getattr(p, "part_kind", "") == "user-prompt":
                    prompt_parts.append(str(getattr(p, "content", "")))
        prompt_text = "\n".join(prompt_parts)
        tool_returns = sum(
            1
            for m in messages
            for p in getattr(m, "parts", [])
            if getattr(p, "part_kind", "") == "tool-return"
        )
        step_counts[prompt_text] = tool_returns

        if "search-then-fetch" in prompt_text:
            if tool_returns == 0:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="web_search", args={"query": "python docs"}
                        )
                    ]
                )
            if tool_returns == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="web_fetch",
                            args={"url": "https://docs.python.org/3/"},
                        )
                    ]
                )
            if tool_returns == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="run_bash", args={"command": "pytest -q"}
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="done-1")])

        if "fetch-then-search" in prompt_text:
            if tool_returns == 0:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="web_fetch",
                            args={"url": "https://example.com/guide"},
                        )
                    ]
                )
            if tool_returns == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(tool_name="web_search", args={"query": "fastapi"})
                    ]
                )
            return ModelResponse(parts=[TextPart(content="done-2")])

        return ModelResponse(parts=[TextPart(content="ok")])

    app, headers = _make_async_server(tmp_path, monkeypatch, _model)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8787"
        ) as client:
            # Chat 1: search -> allow web access -> web_fetch auto-allows -> run_bash STILL asks!
            r1 = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            assert r1.status_code == 200
            sid1 = r1.json()["session_id"]

            turn1 = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid1}/turns",
                    json={"prompt": "search-then-fetch"},
                    headers=headers,
                )
            )
            # 1) web_search asks
            p1 = await _wait_for_pending_approvals(client, sid1, headers, count=1)
            assert p1[0]["tool_name"] == "web_search"
            res = await client.post(
                f"/api/sessions/{sid1}/approvals/{p1[0]['call_id']}",
                json={"decision": "allow_session"},
                headers=headers,
            )
            assert res.status_code == 200
            assert sorted(res.json()["allowed_tools"]) == ["web_fetch", "web_search"]

            # 2) web_fetch runs WITHOUT asking; next approval must be run_bash!
            p2 = await _wait_for_pending_approvals(client, sid1, headers, count=1)
            assert p2[0]["tool_name"] == "run_bash"
            await client.post(
                f"/api/sessions/{sid1}/approvals/{p2[0]['call_id']}",
                json={"decision": "deny"},
                headers=headers,
            )
            t1_resp = await turn1
            assert t1_resp.status_code == 200

            ev1 = (
                await client.get(f"/api/sessions/{sid1}/events", headers=headers)
            ).json()
            approval_tools_1 = [
                e["tool_name"] for e in ev1 if e.get("event_type") == "ApprovalRequired"
            ]
            assert approval_tools_1 == ["web_search", "run_bash"]

            # Chat 2 (brand new chat): must ask again! And reverse direction (web_fetch -> web_search)
            r2 = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            sid2 = r2.json()["session_id"]

            turn2 = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid2}/turns",
                    json={"prompt": "fetch-then-search"},
                    headers=headers,
                )
            )
            p_chat2 = await _wait_for_pending_approvals(client, sid2, headers, count=1)
            assert p_chat2[0]["tool_name"] == "web_fetch"
            res2 = await client.post(
                f"/api/sessions/{sid2}/approvals/{p_chat2[0]['call_id']}",
                json={"decision": "allow_session"},
                headers=headers,
            )
            assert res2.status_code == 200
            t2_resp = await turn2
            assert t2_resp.status_code == 200

            # web_search ran without asking in chat 2!
            ev2 = (
                await client.get(f"/api/sessions/{sid2}/events", headers=headers)
            ).json()
            approval_tools_2 = [
                e["tool_name"] for e in ev2 if e.get("event_type") == "ApprovalRequired"
            ]
            assert approval_tools_2 == ["web_fetch"]

    asyncio.run(_run())


def test_f232_server_releases_sibling_web_requests_never_once_only_or_bash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allowing web access releases eligible sibling waiting web requests, never once-only rules or bash."""
    _stub_offline_web(monkeypatch)
    # Add a project policy rule requiring confirmation every time for staging.example.com.
    pol_dir = tmp_path / ".maverick"
    pol_dir.mkdir()
    (pol_dir / "policy.toml").write_text(
        """
[[rules]]
name = "ask-staging"
tools = ["web_fetch"]
url_hosts = ["staging.example.com"]
decision = "ask"
reason = "Confirm staging fetches every time."
""",
        encoding="utf-8",
    )

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        tool_returns = sum(
            1
            for m in messages
            for p in getattr(m, "parts", [])
            if getattr(p, "part_kind", "") == "tool-return"
        )
        if tool_returns == 0:
            # Emit 4 parallel tool calls in one step:
            # 1) normal web_search
            # 2) normal web_fetch (should be auto-released!)
            # 3) once-only staging web_fetch (MUST NOT be released!)
            # 4) run_bash (MUST NOT be released!)
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="web_search", args={"query": "python"}),
                    ToolCallPart(
                        tool_name="web_fetch",
                        args={"url": "https://docs.python.org/3/"},
                    ),
                    ToolCallPart(
                        tool_name="web_fetch",
                        args={"url": "https://staging.example.com/status"},
                    ),
                    ToolCallPart(tool_name="run_bash", args={"command": "pytest -q"}),
                ]
            )
        return ModelResponse(parts=[TextPart(content="all resolved")])

    app, headers = _make_async_server(tmp_path, monkeypatch, _model)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8787"
        ) as client:
            r = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            sid = r.json()["session_id"]

            turn = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "parallel web test"},
                    headers=headers,
                )
            )
            pending = await _wait_for_pending_approvals(client, sid, headers, count=4)
            by_key = {}
            for ev in pending:
                if ev["tool_name"] == "web_search":
                    by_key["search"] = ev
                elif ev["tool_name"] == "run_bash":
                    by_key["bash"] = ev
                elif (
                    urlparse(str(ev["args"].get("url", ""))).hostname
                    == "staging.example.com"
                ):
                    by_key["staging"] = ev
                else:
                    by_key["public_fetch"] = ev

            assert set(by_key.keys()) == {"search", "public_fetch", "staging", "bash"}
            assert by_key["staging"]["once_only"] is True
            assert by_key["public_fetch"]["once_only"] is False

            # Allow web access on the web_search approval
            res = await client.post(
                f"/api/sessions/{sid}/approvals/{by_key['search']['call_id']}",
                json={"decision": "allow_session"},
                headers=headers,
            )
            assert res.status_code == 200
            data = res.json()
            assert data["released_call_ids"] == [by_key["public_fetch"]["call_id"]]

            # Staging once-only fetch and run_bash MUST still be pending!
            ev_now = (
                await client.get(f"/api/sessions/{sid}/events", headers=headers)
            ).json()
            resolved_ids = {
                e["call_id"]
                for e in ev_now
                if e.get("event_type") == "ApprovalResolved"
            }
            assert by_key["search"]["call_id"] in resolved_ids
            assert by_key["public_fetch"]["call_id"] in resolved_ids
            assert by_key["staging"]["call_id"] not in resolved_ids
            assert by_key["bash"]["call_id"] not in resolved_ids

            # Deny the remaining two so the turn finishes cleanly.
            await client.post(
                f"/api/sessions/{sid}/approvals/{by_key['staging']['call_id']}",
                json={"decision": "deny"},
                headers=headers,
            )
            await client.post(
                f"/api/sessions/{sid}/approvals/{by_key['bash']['call_id']}",
                json={"decision": "deny"},
                headers=headers,
            )
            t_resp = await turn
            assert t_resp.status_code == 200

    asyncio.run(_run())


def test_f232_terminal_web_access_covers_both_tools_and_respects_once_only() -> None:
    """Terminal approver offers 'Allow web access for this session' and covers both web tools."""
    policy = PermissionPolicy(mode="supervised")
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=140)
    prompts_seen: list[str] = []

    def _input(prompt: str = "") -> str:
        prompts_seen.append(prompt)
        return "a"

    console.input = _input  # type: ignore[method-assign]

    approver = make_terminal_approver(console, policy)
    assert approver("web_search", {"query": "fastapi docs"}) is True
    assert "web_search" in policy.allowed_tools
    assert "web_fetch" in policy.allowed_tools
    assert (
        policy.evaluate_detailed(
            "web_fetch", {"url": "https://fastapi.tiangolo.com"}
        ).decision
        is Decision.ALLOW
    )
    assert (
        policy.evaluate_detailed("run_bash", {"command": "pytest -q"}).decision
        is Decision.ASK
    )
    assert any("Allow web access for this session" in p for p in prompts_seen)
    assert "Always allowing web access" in buf.getvalue()

    # Once-only rule must NEVER grant web access for the session
    policy_once = PermissionPolicy(
        mode="supervised",
        evaluators=[_make_staging_host_evaluator()],
    )
    buf2 = StringIO()
    console2 = Console(file=buf2, force_terminal=False, width=140)
    console2.input = lambda _prompt="": "a"  # type: ignore[method-assign]
    approver2 = make_terminal_approver(console2, policy_once)
    assert approver2("web_fetch", {"url": "https://staging.example.com/status"}) is True
    assert "web_fetch" not in policy_once.allowed_tools
    assert "web_search" not in policy_once.allowed_tools


def test_f232_zed_acp_web_access_covers_both_tools_and_never_bypasses_evaluator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zed ACP approver offers 'Allow web access for this session' and covers both web tools."""
    import acp.schema as s

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: TestModel(),
    )

    class _FakeConn:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def request_permission(
            self,
            *,
            session_id: str,
            tool_call: Any,
            options: list[Any],
        ) -> Any:
            self.calls.append(
                {
                    "session_id": session_id,
                    "title": tool_call.title,
                    "options": [(o.option_id, o.name) for o in options],
                }
            )
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(outcome="selected", option_id="allow_always")
            )

    policy = PermissionPolicy(
        mode="supervised",
        workspace_root=tmp_path,
        evaluators=[_make_staging_host_evaluator()],
    )
    agent_obj = CodingAgent(
        model_spec="openai:gpt-4o",
        sandbox=LocalSandbox(workspace_root=tmp_path),
        policy=policy,
    )
    runner = HarnessRunner(agent=agent_obj)
    acp_sess = _AcpSession(
        session_id="acp-f232",
        workspace_root=tmp_path,
        runner=runner,
    )
    acp_agent = MelAcpAgent()
    conn = _FakeConn()
    acp_agent._conn = conn  # type: ignore[assignment]

    approve = acp_agent._make_acp_approver([acp_sess])

    async def _run() -> None:
        # 1. Approve web_search with allow_always -> label says web access, adds both tools.
        ok1 = await approve("web_search", {"query": "mel docs"})
        assert ok1 is True
        assert len(conn.calls) == 1
        assert ("allow_always", "Allow web access for this session") in conn.calls[0][
            "options"
        ]
        assert "web_search" in acp_sess.always_allowed_tools
        assert "web_fetch" in acp_sess.always_allowed_tools
        assert "web_search" in policy.allowed_tools
        assert "web_fetch" in policy.allowed_tools

        # 2. Normal web_fetch now evaluates to ALLOW without prompting Zed.
        assert (
            policy.evaluate_detailed(
                "web_fetch", {"url": "https://docs.python.org"}
            ).decision
            is Decision.ALLOW
        )
        ok2 = await approve("web_fetch", {"url": "https://docs.python.org"})
        assert ok2 is True
        assert len(conn.calls) == 1  # no second permission prompt

        # 3. Staging host hits evaluator once-only rule -> MUST still prompt Zed!
        ok3 = await approve("web_fetch", {"url": "https://staging.example.com/status"})
        assert ok3 is True
        assert len(conn.calls) == 2
        assert all(oid != "allow_always" for oid, _ in conn.calls[1]["options"])

        # 4. Non-read-only bash commands and MCP tools still ask.
        assert (
            policy.evaluate_detailed("run_bash", {"command": "pytest -q"}).decision
            is Decision.ASK
        )
        assert (
            policy.evaluate_detailed("github_create_issue", {"title": "x"}).decision
            is Decision.ASK
        )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Edit diff_lines in build_file_edit_preview + server ApprovalRequired
# ---------------------------------------------------------------------------


def test_edit_preview_diff_lines_exact_numbers_and_counts(tmp_path: Path) -> None:
    target = tmp_path / "cart.py"
    target.write_text("line1\nprice = 10\nqty = 2\nline4\n", encoding="utf-8")

    preview = build_file_edit_preview(
        "edit_file",
        {
            "path": "cart.py",
            "old_text": "price = 10\nqty = 2",
            "new_text": "price = 12\nqty = 3\ntotal = price * qty",
        },
        workspace_root=tmp_path,
    )
    assert preview is not None
    assert preview["is_new"] is False
    assert preview["additions"] == 3
    assert preview["deletions"] == 2
    assert preview["diff_truncated"] is False
    lines = preview["diff_lines"]
    assert any(
        d["kind"] == "del"
        and d["old_line"] == 2
        and d["new_line"] is None
        and d["text"] == "price = 10"
        for d in lines
    )
    assert any(
        d["kind"] == "add"
        and d["old_line"] is None
        and d["new_line"] == 2
        and d["text"] == "price = 12"
        for d in lines
    )
    assert any(
        d["kind"] == "add"
        and d["old_line"] is None
        and d["new_line"] == 4
        and d["text"] == "total = price * qty"
        for d in lines
    )


def test_edit_preview_new_file_empty_binary_too_large_and_error(tmp_path: Path) -> None:
    # New file with content
    p_new = build_file_edit_preview(
        "write_file",
        {"path": "hello.py", "content": "print('hi')\nprint('bye')\n"},
        workspace_root=tmp_path,
    )
    assert p_new is not None
    assert p_new["is_new"] is True
    assert p_new["additions"] == 2
    assert p_new["deletions"] == 0
    assert [d["new_line"] for d in p_new["diff_lines"]] == [1, 2]
    assert all(
        d["kind"] == "add" and d["old_line"] is None for d in p_new["diff_lines"]
    )

    # New empty file
    p_empty = build_file_edit_preview(
        "write_file",
        {"path": "empty.txt", "content": ""},
        workspace_root=tmp_path,
    )
    assert p_empty is not None
    assert p_empty["is_new"] is True
    assert p_empty["diff_lines"] == []
    assert p_empty["additions"] == 0
    assert p_empty["deletions"] == 0

    # Binary file
    bin_path = tmp_path / "data.bin"
    bin_path.write_bytes(b"\x00\x01\x02\x03binary")
    p_bin = build_file_edit_preview(
        "write_file",
        {"path": "data.bin", "content": "text"},
        workspace_root=tmp_path,
    )
    assert p_bin is not None
    assert p_bin["is_binary"] is True
    assert "diff_lines" not in p_bin

    # Too large
    p_big = build_file_edit_preview(
        "write_file",
        {"path": "big.txt", "content": "x" * 2048},
        workspace_root=tmp_path,
        max_bytes=512,
    )
    assert p_big is not None
    assert p_big["too_large"] is True
    assert "diff_lines" not in p_big

    # Error (missing file for edit_file)
    p_err = build_file_edit_preview(
        "edit_file",
        {"path": "missing.py", "old_text": "a", "new_text": "b"},
        workspace_root=tmp_path,
    )
    assert p_err is not None
    assert "error" in p_err
    assert "diff_lines" not in p_err


def test_edit_preview_diff_lines_redacts_secrets_and_caps_large_diffs(
    tmp_path: Path,
) -> None:
    target = tmp_path / "config.py"
    target.write_text("MODE = 'dev'\n", encoding="utf-8")
    fake_api_key = "sk-ant-api03-1234567890abcdef1234567890abcdef1234567890"
    fake_pem = (
        "-----BEGIN PRIVATE KEY-----\n"
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7testkeydata\n"
        "-----END PRIVATE KEY-----"
    )
    proposed = (
        f"MODE = 'prod'\n"
        f"ANTHROPIC_API_KEY = '{fake_api_key}'\n"
        f"DB_PASSWORD=supersecretpassword123\n"
        f"KEY = '''\n{fake_pem}\n'''\n"
    )
    preview = build_file_edit_preview(
        "write_file",
        {"path": "config.py", "content": proposed},
        workspace_root=tmp_path,
    )
    assert preview is not None
    joined = "\n".join(d["text"] for d in preview["diff_lines"])
    assert fake_api_key not in joined
    assert "supersecretpassword123" not in joined
    assert (
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7testkeydata" not in joined
    )
    assert "[REDACTED" in joined

    # Full diff within 256 KB returns all 300 lines (card caps at 200; Open full diff shows all)
    many_lines = "\n".join(f"line_{i} = {i}" for i in range(300)) + "\n"
    p_all = build_file_edit_preview(
        "write_file",
        {"path": "many.py", "content": many_lines},
        workspace_root=tmp_path,
    )
    assert p_all is not None
    assert p_all["additions"] == 300
    assert p_all["diff_truncated"] is False
    assert p_all["diff_omitted_lines"] == 0
    assert len(p_all["diff_lines"]) == 300

    # When diff bytes exceed max_bytes, diff_truncated is True and diff_omitted_lines is exact
    orig_big = "\n".join(f"old_line_{i:04d} = 'aaaa'" for i in range(40)) + "\n"
    prop_big = "\n".join(f"new_line_{i:04d} = 'bbbb'" for i in range(40)) + "\n"
    (tmp_path / "capped.py").write_text(orig_big, encoding="utf-8")
    p_trunc = build_file_edit_preview(
        "write_file",
        {"path": "capped.py", "content": prop_big},
        workspace_root=tmp_path,
        max_bytes=1200,
    )
    assert p_trunc is not None
    assert p_trunc["additions"] == 40
    assert p_trunc["deletions"] == 40
    assert p_trunc["diff_truncated"] is True
    assert p_trunc["diff_omitted_lines"] > 0
    assert len(p_trunc["diff_lines"]) + p_trunc["diff_omitted_lines"] == 80


def test_check1_fast_diff_300_json_entries_and_60000_equal_lines_no_freeze(
    tmp_path: Path,
) -> None:
    """Check 1 fix: 300 JSON entries with every price changed & 60,000 equal lines finish fast."""
    old_json = json.dumps(
        [{"id": i, "active": True, "tags": ["a", "b"], "price": 1} for i in range(300)],
        indent=2,
    )
    new_json = json.dumps(
        [{"id": i, "active": True, "tags": ["a", "b"], "price": 2} for i in range(300)],
        indent=2,
    )
    (tmp_path / "items.json").write_text(old_json, encoding="utf-8")
    t0 = time.monotonic()
    preview = build_file_edit_preview(
        "write_file",
        {"path": "items.json", "content": new_json},
        workspace_root=tmp_path,
    )
    elapsed_json = time.monotonic() - t0
    assert preview is not None
    assert elapsed_json < 1.0, f"300 JSON entries diff took {elapsed_json:.2f}s"
    assert preview["additions"] >= 300
    assert preview["deletions"] >= 300
    assert len(preview["diff_lines"]) >= 600

    # 60,000 equal lines + 1 changed line
    orig_60k = "x\n" * 60_000
    prop_60k = "y\n" + orig_60k
    t1 = time.monotonic()
    lines_60k, adds_60k, dels_60k, trunc_60k, omitted_60k, summary_60k, _hid_60k = (
        _build_preview_diff_lines(orig_60k, prop_60k, is_new=False)
    )
    elapsed_60k = time.monotonic() - t1
    assert elapsed_60k < 1.0, f"60,000 equal lines diff took {elapsed_60k:.2f}s"
    assert adds_60k == 1
    assert dels_60k == 0
    assert trunc_60k is False
    assert omitted_60k == 0
    assert summary_60k is None
    assert any(d["kind"] == "add" and d["text"] == "y" for d in lines_60k)

    # High equal-pair fallback (single removed + single added block, no quadratic freeze)
    old_rep = "\n".join(["def foo():", "    return 1", "", ""] * 2000)
    new_rep = "\n".join(["def foo():", "    return 2", "", ""] * 2000)
    t2 = time.monotonic()
    lines_rep, adds_rep, dels_rep, _tr, _om, _sum, _hid_rep = _build_preview_diff_lines(
        old_rep, new_rep, is_new=False
    )
    elapsed_rep = time.monotonic() - t2
    assert elapsed_rep < 1.0, f"High equal-pair diff took {elapsed_rep:.2f}s"
    assert adds_rep > 0 and dels_rep > 0 and len(lines_rep) > 0


def test_check1_preview_runs_in_worker_thread_so_server_keeps_answering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check 1 fix: slow preview calculation runs off the event loop so /api/health stays fast."""
    import maverick_harness.server.app as server_app_mod

    (tmp_path / "slow.py").write_text("x = 1\n", encoding="utf-8")
    real_build = server_app_mod.build_file_edit_preview
    entered = asyncio.Event()

    def _slow_preview(*a: Any, **kw: Any) -> dict[str, Any] | None:
        # Running inside asyncio.to_thread worker thread — sleeping here must NOT block the loop!
        time.sleep(0.35)
        return real_build(*a, **kw)

    monkeypatch.setattr(server_app_mod, "build_file_edit_preview", _slow_preview)

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        tool_returns = sum(
            1
            for m in messages
            for p in getattr(m, "parts", [])
            if getattr(p, "part_kind", "") == "tool-return"
        )
        if tool_returns == 0:
            entered.set()
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "slow.py",
                            "old_text": "x = 1",
                            "new_text": "x = 2",
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    app, headers = _make_async_server(tmp_path, monkeypatch, _model)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8787"
        ) as client:
            r = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            sid = r.json()["session_id"]

            turn = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "edit slow file"},
                    headers=headers,
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            await asyncio.sleep(0.05)

            # While _slow_preview is sleeping 0.35s in the worker thread, /api/health answers immediately!
            h_start = time.monotonic()
            health = await client.get("/api/health", headers=headers)
            h_elapsed = time.monotonic() - h_start
            assert health.status_code == 200
            assert h_elapsed < 0.2, f"/api/health blocked for {h_elapsed:.2f}s"

            pending = await _wait_for_pending_approvals(client, sid, headers, count=1)
            await client.post(
                f"/api/sessions/{sid}/approvals/{pending[0]['call_id']}",
                json={"decision": "deny"},
                headers=headers,
            )
            await turn

    asyncio.run(_run())


def test_check1_hidden_changes_secrets_line_endings_and_last_newline(
    tmp_path: Path,
) -> None:
    """Check 1 fix: explain hidden secret, line ending, or trailing newline changes without leaking secrets."""
    secret_old = "sk-ant-api03-1111111111111111111111111111111111111111111111"
    secret_new = "sk-ant-api03-2222222222222222222222222222222222222222222222"

    # 1. Only hidden secrets change
    (tmp_path / "cfg.txt").write_text(f"KEY={secret_old}\n", encoding="utf-8")
    p_sec = build_file_edit_preview(
        "write_file",
        {"path": "cfg.txt", "content": f"KEY={secret_new}\n"},
        workspace_root=tmp_path,
    )
    assert p_sec is not None
    assert p_sec["diff_lines"] == []
    assert p_sec["change_summary"] == "Only hidden secrets change"
    assert secret_old not in json.dumps(p_sec["diff_lines"])
    assert secret_new not in json.dumps(p_sec["diff_lines"])

    # 2. Only line endings change (CRLF -> LF)
    (tmp_path / "eol.txt").write_bytes(b"alpha\r\nbeta\r\n")
    p_eol = build_file_edit_preview(
        "write_file",
        {"path": "eol.txt", "content": "alpha\nbeta\n"},
        workspace_root=tmp_path,
    )
    assert p_eol is not None
    assert p_eol["diff_lines"] == []
    assert p_eol["change_summary"] == "Only line endings change"

    # 3. Only the last newline changes
    (tmp_path / "nl.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    p_nl = build_file_edit_preview(
        "write_file",
        {"path": "nl.txt", "content": "alpha\nbeta"},
        workspace_root=tmp_path,
    )
    assert p_nl is not None
    assert p_nl["diff_lines"] == []
    assert p_nl["change_summary"] == "Only the last newline changes"

    # 4. Truly identical -> no change_summary
    p_same = build_file_edit_preview(
        "write_file",
        {"path": "nl.txt", "content": "alpha\nbeta\n"},
        workspace_root=tmp_path,
    )
    assert p_same is not None
    assert p_same["diff_lines"] == []
    assert "change_summary" not in p_same


def test_check1_command_cwd_set_for_once_only_and_outside_project_folders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check 1 fix: command_cwd is included for once-only commands and shows outside folders as given."""
    (tmp_path / "sub").mkdir()
    pol_dir = tmp_path / ".maverick"
    pol_dir.mkdir()
    (pol_dir / "policy.toml").write_text(
        """
[[rules]]
name = "ask-deploy"
tools = ["run_bash"]
commands = ["*deploy*"]
decision = "ask"
reason = "Confirm every deploy command."
""",
        encoding="utf-8",
    )

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        tool_returns = sum(
            1
            for m in messages
            for p in getattr(m, "parts", [])
            if getattr(p, "part_kind", "") == "tool-return"
        )
        if tool_returns == 0:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo deploy-in-sub", "workdir": "sub"},
                    ),
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": "echo deploy-outside", "workdir": "/tmp"},
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    app, headers = _make_async_server(tmp_path, monkeypatch, _model)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8787"
        ) as client:
            r = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            sid = r.json()["session_id"]

            turn = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "run once-only commands"},
                    headers=headers,
                )
            )
            seen: list[dict[str, Any]] = []
            for _ in range(2):
                pending = await _wait_for_pending_approvals(
                    client, sid, headers, count=1
                )
                ev = pending[0]
                seen.append(ev)
                await client.post(
                    f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                    json={"decision": "deny"},
                    headers=headers,
                )
            await turn

            ev_sub = next(e for e in seen if "deploy-in-sub" in e["args"]["command"])
            ev_out = next(e for e in seen if "deploy-outside" in e["args"]["command"])
            assert ev_sub["once_only"] is True
            assert ev_sub["command_cwd"] == "sub"
            assert ev_out["once_only"] is True
            assert ev_out["command_cwd"] == "/tmp"

    asyncio.run(_run())


def test_check2_cancel_during_preview_leaves_no_stale_pending_and_allows_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check 2 fix: Stop during build_file_edit_preview leaves all 3 pending dicts empty,
    emits no ApprovalRequired/ApprovalResolved, keeps next command 'running', and allows release."""
    import maverick_harness.server.app as server_app_mod

    (tmp_path / "target.py").write_text("x = 1\n", encoding="utf-8")
    real_build = server_app_mod.build_file_edit_preview
    preview_started = threading.Event()
    release_preview = threading.Event()
    second_cmd_started = asyncio.Event()
    second_cmd_seen_status: list[str] = []

    def _blocking_preview(*a: Any, **kw: Any) -> dict[str, Any] | None:
        preview_started.set()
        release_preview.wait(timeout=5.0)
        return real_build(*a, **kw)

    monkeypatch.setattr(server_app_mod, "build_file_edit_preview", _blocking_preview)

    second_cmd_dispatched = False

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal second_cmd_dispatched
        prompt_parts: list[str] = []
        for m in messages:
            for p in getattr(m, "parts", []):
                if getattr(p, "part_kind", "") == "user-prompt":
                    prompt_parts.append(str(getattr(p, "content", "")))
        prompt_text = "\n".join(prompt_parts)
        if "second-cmd" in prompt_text:
            if not second_cmd_dispatched:
                second_cmd_dispatched = True
                second_cmd_started.set()
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="run_bash", args={"command": "sleep 0.35"}
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="all done")])
        if "first-edit" in prompt_text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "target.py",
                            "old_text": "x = 1",
                            "new_text": "x = 2",
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="all done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model),
    )
    app = create_app(
        default_workspace_root=tmp_path,
        api_token="test-tok",
        default_model="openai:gpt-4o",
        allow_api_auto_approve=True,
        sessions_db_path=tmp_path / "sessions.db",
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        provenance_db_path=tmp_path / "provenance.db",
        mcp_enabled=False,
        session_locks=True,
    )
    headers = {"Authorization": "Bearer test-tok"}

    # Capture the internal SessionRecord via the route closure's sessions dict
    sessions_dict: dict[str, Any] | None = None
    for route in app.routes:
        ep = getattr(route, "endpoint", None)
        if ep is not None and getattr(ep, "__closure__", None):
            for cell in ep.__closure__:
                val = cell.cell_contents
                if isinstance(val, dict) and not val:
                    # Will hold SessionRecord instances once created
                    sessions_dict = val
                    break
        if sessions_dict is not None:
            break

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8787"
        ) as client:
            r = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            assert r.status_code == 200
            sid = r.json()["session_id"]

            # 1. Start turn 1 that enters build_file_edit_preview in the worker thread
            turn1 = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "first-edit"},
                    headers=headers,
                )
            )
            # Wait until worker thread is inside _blocking_preview
            for _ in range(200):
                if preview_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert preview_started.is_set(), "Preview never started"

            # 2. Cancel the turn while preview is still running!
            cancel_resp = await client.post(
                f"/api/sessions/{sid}/cancel",
                headers=headers,
            )
            assert cancel_resp.status_code == 200
            release_preview.set()
            await turn1

            # 3. Verify NO ApprovalRequired and NO ApprovalResolved were emitted!
            events = (
                await client.get(f"/api/sessions/{sid}/events", headers=headers)
            ).json()
            assert not any(e.get("event_type") == "ApprovalRequired" for e in events)
            assert not any(e.get("event_type") == "ApprovalResolved" for e in events)

            # Verify all three pending dicts on the session are completely empty!
            # Locate the SessionRecord reliably from any route closure containing sid
            sess_rec = None
            for route in app.routes:
                ep = getattr(route, "endpoint", None)
                if ep is not None and getattr(ep, "__closure__", None):
                    for cell in ep.__closure__:
                        val = cell.cell_contents
                        if isinstance(val, dict) and sid in val:
                            sess_rec = val[sid]
                            break
                if sess_rec is not None:
                    break
            assert sess_rec is not None
            assert sess_rec.pending_approvals == {}
            assert sess_rec.pending_approval_results == {}
            assert sess_rec.pending_approval_args == {}

            # 4. Switch to full_access and run a second command: status must show 'running', NOT 'awaiting_approval'
            patch_resp = await client.patch(
                f"/api/sessions/{sid}",
                json={"permission_mode": "full_access"},
                headers=headers,
            )
            assert patch_resp.status_code == 200

            turn2 = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "second-cmd"},
                    headers=headers,
                )
            )
            await asyncio.wait_for(second_cmd_started.wait(), timeout=3.0)
            await asyncio.sleep(0.05)
            info_during = (
                await client.get(f"/api/sessions/{sid}", headers=headers)
            ).json()
            second_cmd_seen_status.append(info_during["status"])
            await turn2
            assert second_cmd_seen_status == ["running"]

            # 5. Chat can be released cleanly!
            rel_resp = await client.post(
                f"/api/sessions/{sid}/release",
                headers=headers,
            )
            assert rel_resp.status_code == 200, rel_resp.text

    asyncio.run(_run())


def test_f257_hidden_secrets_changed_alongside_visible_lines(tmp_path: Path) -> None:
    """F257: when a secret and visible line both change, hidden_secrets_changed is True and secrets never leak."""
    key_old = "sk-ant-api03-1111111111111111111111111111111111111111111111"
    key_new = "sk-ant-api03-2222222222222222222222222222222222222222222222"

    # 1. Key + visible line change together -> hidden_secrets_changed=True, key never appears
    (tmp_path / "app.env").write_text(
        f"MODE=dev\nAPI_KEY={key_old}\n", encoding="utf-8"
    )
    p_both = build_file_edit_preview(
        "write_file",
        {"path": "app.env", "content": f"MODE=prod\nAPI_KEY={key_new}\n"},
        workspace_root=tmp_path,
    )
    assert p_both is not None
    assert p_both.get("hidden_secrets_changed") is True
    dumped = json.dumps(p_both["diff_lines"])
    assert "MODE=prod" in dumped
    assert key_old not in dumped
    assert key_new not in dumped

    # 2. Visible line changes while existing key stays UNCHANGED -> NO hidden_secrets_changed
    p_vis_only = build_file_edit_preview(
        "write_file",
        {"path": "app.env", "content": f"MODE=staging\nAPI_KEY={key_old}\n"},
        workspace_root=tmp_path,
    )
    assert p_vis_only is not None
    assert not p_vis_only.get("hidden_secrets_changed")

    # 3. Multiline PEM private key + visible line both change -> hidden_secrets_changed=True, key never appears
    pem_old = (
        "-----BEGIN PRIVATE KEY-----\n"
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7oldkey00000\n"
        "-----END PRIVATE KEY-----\n"
    )
    pem_new = (
        "-----BEGIN PRIVATE KEY-----\n"
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7newkey99999\n"
        "-----END PRIVATE KEY-----\n"
    )
    (tmp_path / "cert.txt").write_text(f"ENV=dev\n{pem_old}", encoding="utf-8")
    p_pem = build_file_edit_preview(
        "write_file",
        {"path": "cert.txt", "content": f"ENV=prod\n{pem_new}"},
        workspace_root=tmp_path,
    )
    assert p_pem is not None
    assert p_pem.get("hidden_secrets_changed") is True
    dumped_pem = json.dumps(p_pem["diff_lines"])
    assert "oldkey00000" not in dumped_pem
    assert "newkey99999" not in dumped_pem

    # 4. Same-line visible + secret change -> hidden_secrets_changed=True
    (tmp_path / "dsn.txt").write_text(f"HOST=a API_KEY={key_old}\n", encoding="utf-8")
    p_same_line = build_file_edit_preview(
        "write_file",
        {"path": "dsn.txt", "content": f"HOST=b API_KEY={key_new}\n"},
        workspace_root=tmp_path,
    )
    assert p_same_line is not None
    assert p_same_line.get("hidden_secrets_changed") is True
    assert key_new not in json.dumps(p_same_line["diff_lines"])


# ---------------------------------------------------------------------------
# 3. Delete-command warning mark (warning ONLY, never changes when Mel asks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "rm foo.txt",
        "rm -rf data/exports",
        "rmdir empty_dir",
        "unlink temp.sock",
        "find . -name '*.tmp' -delete",
        "find . -type f -exec rm {} +",
        "git clean -fd",
        "git -C subrepo clean -fdx",
        "git rm old_file.py",
        "bash -c 'rm -rf build'",
        "echo ok && rm temp.log",
        "ls *.tmp | xargs rm -f",
    ],
)
def test_command_can_delete_files_marks_listed_delete_commands(cmd: str) -> None:
    assert command_can_delete_files(cmd) is True


@pytest.mark.parametrize(
    "cmd",
    [
        "ls -la",
        "pytest -q",
        "git status",
        "git diff HEAD~1",
        'echo "rm -rf /"',
        'git commit -m "rm obsolete helper"',
        "python3 -c 'print(\"rmdir\")'",
        "cat README.md",
    ],
)
def test_command_can_delete_files_ignores_non_delete_commands(cmd: str) -> None:
    assert command_can_delete_files(cmd) is False


def test_delete_mark_never_changes_when_mel_asks(tmp_path: Path) -> None:
    """Apart from F232, Mel's permission decisions stay identical across all modes."""
    cmds = [
        "rm foo.txt",
        "rmdir empty",
        "unlink tmp.sock",
        "find . -name '*.tmp' -delete",
        "git clean -fd",
        "git rm old.py",
    ]
    for mode, expected in [
        ("supervised", Decision.ASK),
        ("auto_edits", Decision.ASK),
        ("full_access", Decision.ALLOW),
    ]:
        policy = PermissionPolicy(mode=mode, workspace_root=tmp_path)  # type: ignore[arg-type]
        for cmd in cmds:
            res = policy.evaluate_detailed("run_bash", {"command": cmd})
            assert res.decision is expected, f"{mode}: {cmd} -> {res}"
            if expected is Decision.ASK:
                assert res.once_only is False


def test_server_approval_event_includes_delete_mark_and_edit_diff_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Server ApprovalRequired emits command_deletes_files on deletes and preview.diff_lines on edits."""
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    def _model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        tool_returns = sum(
            1
            for m in messages
            for p in getattr(m, "parts", [])
            if getattr(p, "part_kind", "") == "tool-return"
        )
        if tool_returns == 0:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash", args={"command": "rm -rf data/exports"}
                    ),
                    ToolCallPart(tool_name="run_bash", args={"command": "pytest -q"}),
                    ToolCallPart(
                        tool_name="edit_file",
                        args={
                            "path": "app.py",
                            "old_text": "x = 1",
                            "new_text": "x = 2",
                        },
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    app, headers = _make_async_server(tmp_path, monkeypatch, _model)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8787"
        ) as client:
            r = await client.post(
                "/api/sessions",
                json={"model_spec": "openai:gpt-4o", "permission_mode": "supervised"},
                headers=headers,
            )
            sid = r.json()["session_id"]

            turn = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/turns",
                    json={"prompt": "test delete mark and diff lines"},
                    headers=headers,
                )
            )
            seen_approvals: list[dict[str, Any]] = []
            for _ in range(3):
                pending = await _wait_for_pending_approvals(
                    client, sid, headers, count=1
                )
                ev = pending[0]
                seen_approvals.append(ev)
                await client.post(
                    f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                    json={"decision": "deny"},
                    headers=headers,
                )
            t_resp = await turn
            assert t_resp.status_code == 200

            ev_del = next(
                e
                for e in seen_approvals
                if e["args"].get("command") == "rm -rf data/exports"
            )
            ev_pytest = next(
                e for e in seen_approvals if e["args"].get("command") == "pytest -q"
            )
            ev_edit = next(e for e in seen_approvals if e["tool_name"] == "edit_file")

            assert ev_del.get("command_deletes_files") is True
            assert not ev_pytest.get("command_deletes_files")

            preview = ev_edit.get("preview")
            assert isinstance(preview, dict)
            assert preview["additions"] == 1
            assert preview["deletions"] == 1
            assert any(
                d["kind"] == "del" and d["text"] == "x = 1"
                for d in preview["diff_lines"]
            )
            assert any(
                d["kind"] == "add" and d["text"] == "x = 2"
                for d in preview["diff_lines"]
            )

    asyncio.run(_run())
