"""Comprehensive tests for M3: PermissionDecision audit log and key-based secret redaction."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Any

import acp.schema as s
import httpx
import pytest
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
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.context.compaction import redact_secrets, redact_structure
from maverick_harness.harness.events import (
    PermissionDecision,
    ToolCallStarted,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.trace import TraceLogger
from maverick_harness.mcp.config import McpConfigLoadResult, McpServerEntry
from maverick_harness.mcp.session import McpSession
from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.risk import RiskClass
from maverick_harness.permissions.summary import format_decision_counts
from maverick_harness.server.app import create_app
from maverick_harness.tui.app import make_terminal_approver

STDIO_FIXTURE_SCRIPT = Path(__file__).parent / "fixtures" / "mcp_stdio_server.py"


def _scripted_tool_calls(
    calls: list[tuple[str, dict[str, Any], str]],
) -> FunctionModel:
    """Return a FunctionModel that issues each (tool_name, args, call_id) in sequence."""
    idx = 0

    def handler(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal idx
        if idx < len(calls):
            name, args, cid = calls[idx]
            idx += 1
            return ModelResponse(
                parts=[ToolCallPart(tool_name=name, args=args, tool_call_id=cid)]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    return FunctionModel(handler)


async def _stream_sse_asgi(
    app: Any, path: str, payload: dict[str, Any], *, token: str
) -> AsyncIterator[dict[str, Any]]:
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
            (b"authorization", f"Bearer {token}".encode()),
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
# Phase 3: Key-based & pattern-based redaction
# ---------------------------------------------------------------------------


def test_redact_structure_hides_secret_keys_and_preserves_numbers() -> None:
    sample = {
        "password": "hunter2",
        "headers": {
            "Authorization": "x",
            "Cookie": "sid=abc",
            "Accept": "application/json",
        },
        "nested": [{"client_secret": "short-val", "private_key": "pem-data"}],
        "json_args": json.dumps(
            {
                "api_key": "tiny-key",
                "token": "abc",
                "max_tokens": 4096,
                "input_tokens": 512,
                "safe": "hello",
            }
        ),
        "max_tokens": 4096,
        "input_tokens": 250,
        "note": "use sk-1234567890abcdefghij here",
    }

    redacted = redact_structure(sample)
    assert redacted["password"] == "[REDACTED]"
    assert redacted["headers"]["Authorization"] == "[REDACTED]"
    assert redacted["headers"]["Cookie"] == "[REDACTED]"
    assert redacted["headers"]["Accept"] == "application/json"
    assert redacted["nested"][0]["client_secret"] == "[REDACTED]"
    assert redacted["nested"][0]["private_key"] == "[REDACTED]"
    assert redacted["max_tokens"] == 4096
    assert redacted["input_tokens"] == 250
    assert "sk-1234567890abcdefghij" not in redacted["note"]
    assert "[REDACTED]" in redacted["note"]

    parsed_args = json.loads(redacted["json_args"])
    assert parsed_args["api_key"] == "[REDACTED]"
    assert parsed_args["token"] == "[REDACTED]"
    assert parsed_args["max_tokens"] == 4096
    assert parsed_args["input_tokens"] == 512
    assert parsed_args["safe"] == "hello"


def test_f29_redaction_gaps_keys_lists_shell_urls_and_query_params() -> None:
    sample = {
        "PGPASSWORD": "pg-secret",
        "MYSQL_PWD": "my-sql-secret",
        "APISECRET": "no-sep-secret",
        "AUTHTOKEN": "no-sep-token",
        "OLDPWD": "/tmp/previous-dir",
        "secret": ["a", "b"],
        "credentials": {"primary": "cred-1", "backup": ["cred-2", "cred-3"]},
        "json_list": json.dumps({"secret": ["x", "y"], "PGPASSWORD": "pw1"}),
        "cmd_pg": "PGPASSWORD=hunter2 psql -h prod -U admin",
        "cmd_mysql": "MYSQL_PWD='my pass' mysql -u root",
        "cmd_url": "curl https://user:pass@host.example/api?token=tok99&page=2",
        "cmd_pg_url": "psql postgres://admin:dbpass@db.internal:5432/app",
        "cmd_redis_url": "redis-cli -u redis://:redissecret@127.0.0.1:6379/0",
        "cmd_query": "curl 'https://api.example.com/v1?foo=1&access_token=t1&api_key=k1&max_tokens=100#top'",
        "cmd_basic": "curl -H 'Authorization: Basic dXNlcjpwYXNz' https://example.com:8443/users/alice@example.com",
        "cmd_json": """curl -d '{"secret": ["s1", "s2"], "password": "pw2"}' https://example.com""",
    }

    redacted = redact_structure(sample)

    # Keys without separators + MYSQL_PWD; OLDPWD stays intact
    assert redacted["PGPASSWORD"] == "[REDACTED]"
    assert redacted["MYSQL_PWD"] == "[REDACTED]"
    assert redacted["APISECRET"] == "[REDACTED]"
    assert redacted["AUTHTOKEN"] == "[REDACTED]"
    assert redacted["OLDPWD"] == "/tmp/previous-dir"

    # Lists & nested structures under secret keys
    assert redacted["secret"] == ["[REDACTED]", "[REDACTED]"]
    assert redacted["credentials"] == {
        "primary": "[REDACTED]",
        "backup": ["[REDACTED]", "[REDACTED]"],
    }
    assert json.loads(redacted["json_list"]) == {
        "secret": ["[REDACTED]", "[REDACTED]"],
        "PGPASSWORD": "[REDACTED]",
    }

    # Plain-string shell env assignments
    assert redacted["cmd_pg"] == "PGPASSWORD=[REDACTED] psql -h prod -U admin"
    assert redacted["cmd_mysql"] == "MYSQL_PWD='[REDACTED]' mysql -u root"

    # URLs with passwords and query params
    assert (
        redacted["cmd_url"]
        == "curl https://user:[REDACTED]@host.example/api?token=[REDACTED]&page=2"
    )
    assert (
        redacted["cmd_pg_url"]
        == "psql postgres://admin:[REDACTED]@db.internal:5432/app"
    )
    assert (
        redacted["cmd_redis_url"] == "redis-cli -u redis://:[REDACTED]@127.0.0.1:6379/0"
    )
    assert (
        redacted["cmd_query"]
        == "curl 'https://api.example.com/v1?foo=1&access_token=[REDACTED]&api_key=[REDACTED]&max_tokens=100#top'"
    )

    # Basic auth header redacted; port + email-in-path URL untouched
    assert (
        redacted["cmd_basic"]
        == "curl -H 'Authorization: Basic [REDACTED]' https://example.com:8443/users/alice@example.com"
    )

    # Embedded JSON in shell string
    assert "s1" not in redacted["cmd_json"]
    assert "s2" not in redacted["cmd_json"]
    assert "pw2" not in redacted["cmd_json"]
    assert "[REDACTED]" in redacted["cmd_json"]

    # Idempotency check
    assert redact_structure(redacted) == redacted
    for v in redacted.values():
        if isinstance(v, str):
            assert redact_secrets(v) == v


def test_f30_ordinary_code_is_not_rewritten_by_redaction() -> None:
    code = (
        "def login(password: str, token: Optional[str] = None) -> bool:\n"
        "    token = get_token()\n"
        '    api_key = os.environ["API_KEY"]\n'
        "    secret = config.client_secret\n"
        "    return bool(password and token and api_key and secret)\n"
    )
    assert redact_secrets(code) == code
    assert redact_structure({"path": "auth.py", "content": code})["content"] == code

    # Real secrets in the same snippet are still redacted
    mixed = code + '\nPGPASSWORD=hunter2 psql\npassword = "real-secret"\n'
    redacted_mixed = redact_secrets(mixed)
    assert (
        "def login(password: str, token: Optional[str] = None) -> bool:"
        in redacted_mixed
    )
    assert "token = get_token()" in redacted_mixed
    assert 'api_key = os.environ["API_KEY"]' in redacted_mixed
    assert "secret = config.client_secret" in redacted_mixed
    assert "hunter2" not in redacted_mixed
    assert "real-secret" not in redacted_mixed


def test_f31_code_clauses_preserved_and_dotted_secrets_redacted() -> None:
    clauses = (
        "if token: return token\n"
        "elif secret: pass\n"
        "while token: refresh()\n"
        "fn = lambda token: token.strip()\n"
        "if not password: return\n"
    )
    assert redact_secrets(clauses) == clauses

    # Dotted secrets under ALL-CAPS env vars or colon-separated configs are still redacted
    assert redact_secrets("API_KEY=sk.abc.def cmd") == "API_KEY=[REDACTED] cmd"
    assert redact_secrets("secret: foo.bar") == "secret: [REDACTED]"
    # Lowercase dotted attribute access on `=` remains code
    assert (
        redact_secrets("secret = config.client_secret")
        == "secret = config.client_secret"
    )


def test_f32_rare_colon_redaction_cases() -> None:
    # 1. Secret value that is literally a Python keyword on a non-clause line
    assert redact_secrets("secret: return") == "secret: [REDACTED]"
    # 2. Unquoted JS-style object keys after `{` or `,`
    assert redact_secrets("headers: {token: abc}") == "headers: {token: [REDACTED]}"
    assert (
        redact_secrets("headers: {user: bob, token: abc, password: xyz}")
        == "headers: {user: bob, token: [REDACTED], password: [REDACTED]}"
    )
    # 3. Keyword in the middle of a line (not a line-start clause)
    assert redact_secrets("x if token: abc") == "x if token: [REDACTED]"
    # Real Python clauses stay untouched
    assert redact_secrets("if token: return token") == "if token: return token"
    assert (
        redact_secrets("if ready and token: return token")
        == "if ready and token: return token"
    )


def test_f37_long_indent_and_long_condition_clauses_preserved() -> None:
    indented = (" " * 70) + "if token: return token"
    assert redact_secrets(indented) == indented

    long_cond = (
        "if "
        + " and ".join(f"check_condition_{i}" for i in range(8))
        + " and token: return token"
    )
    assert len(long_cond) > 120
    assert redact_secrets(long_cond) == long_cond

    # Beyond the 512-char lookback with no line break, treat as non-code (fail-safe redact)
    over_limit = "if " + ("x" * 520) + " and token: return token"
    assert (
        redact_secrets(over_limit)
        == "if " + ("x" * 520) + " and token: [REDACTED] token"
    )


def test_redact_secrets_fast_on_long_unbroken_text() -> None:
    letters = "abcdefghij" * 20_000
    hex_text = "0123456789abcdef" * 12_500

    t0 = time.perf_counter()
    assert redact_secrets(letters) == letters
    assert redact_secrets(hex_text) == hex_text
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5

    # Many secret-key matches on one 1 MB line stay under 1.0s (bounded 512-char lookback)
    many_matches = "secret: x " * 100_000
    t1 = time.perf_counter()
    redacted_many = redact_secrets(many_matches)
    assert time.perf_counter() - t1 < 1.0
    assert redacted_many == "secret: [REDACTED] " * 100_000

    # Scheme-bounded URL credential regex still handles multi-char schemes
    assert (
        redact_secrets("git+ssh://alice:pw@git.example/org/repo.git")
        == "git+ssh://alice:[REDACTED]@git.example/org/repo.git"
    )
    assert (
        redact_secrets("ftp://bob:pw@ftp.example/pub")
        == "ftp://bob:[REDACTED]@ftp.example/pub"
    )


# ---------------------------------------------------------------------------
# Phase 1 & 2: One record per call, terminal answers, linking, rules & traces
# ---------------------------------------------------------------------------


def test_terminal_decisions_linking_rules_and_trace_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "readme.txt").write_text("hello", encoding="utf-8")
    (tmp_path / ".maverick").mkdir()
    (tmp_path / ".maverick" / "policy.toml").write_text(
        """
[[rules]]
name = "no-prod-db"
tools = ["run_bash"]
command_regex = "psql .*prod"
decision = "deny"
reason = "Never query prod directly."
""",
        encoding="utf-8",
    )

    calls = [
        ("read_file", {"path": "readme.txt"}, "cid_read_1"),
        ("write_file", {"path": "a.txt", "content": "one"}, "cid_write_1"),
        ("web_fetch", {"url": "https://example.com/1"}, "cid_wf_1"),
        ("web_fetch", {"url": "https://example.com/2"}, "cid_wf_2"),
        ("run_bash", {"command": "echo hi"}, "cid_bash_rej"),
        ("run_bash", {"command": "rm -rf /"}, "cid_hard_deny"),
        ("run_bash", {"command": "psql prod-db"}, "cid_rule_deny"),
        ("write_file", {"path": ".maverick/mcp.json", "content": "{}"}, "cid_floor"),
    ]

    # Avoid real network in web_fetch
    import httpx2

    import maverick_harness.tools.web as web_mod

    async def fake_download(url: str, **_kw: Any) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "text/plain"},
            content=b"ok",
            request=httpx2.Request("GET", url),
        )

    monkeypatch.setattr(web_mod, "safe_download", fake_download)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _scripted_tool_calls(calls),
    )

    policy = build_policy(
        mode="supervised",
        workspace_root=tmp_path,
        load_user_file=False,
        load_plugins=False,
    )
    # Answers for: write_file ('y'), web_fetch #1 ('a'), run_bash ('n'), hard floor ('a' -> once!)
    answers = iter(["y", "a", "n", "a"])
    console = Console(file=StringIO(), force_terminal=False, width=120)
    console.input = lambda _prompt="": next(answers)  # type: ignore[method-assign]
    approver = make_terminal_approver(console, policy)

    agent = CodingAgent(
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        policy=policy,
        approver=approver,
    )
    runner = HarnessRunner(agent)
    trace_path = tmp_path / "audit_trace.jsonl"
    tracer = TraceLogger(trace_path)

    async def _run() -> tuple[list[ToolCallStarted], list[PermissionDecision]]:
        starts: list[ToolCallStarted] = []
        decs: list[PermissionDecision] = []
        async for ev in runner.run_turn("run all"):
            tracer.log_event(ev)
            if isinstance(ev, ToolCallStarted):
                starts.append(ev)
            elif isinstance(ev, PermissionDecision):
                decs.append(ev)
        return starts, decs

    starts, decs = asyncio.run(_run())
    assert [s.tool_call_id for s in starts] == [c[2] for c in calls]
    assert [d.tool_call_id for d in decs] == [c[2] for c in calls]

    by_cid = {d.tool_call_id: d for d in decs}

    # 1. read_file -> allowed_auto, source=read
    assert by_cid["cid_read_1"].outcome == "allowed_auto"
    assert by_cid["cid_read_1"].source == "read"
    assert by_cid["cid_read_1"].decided_by == "policy"
    assert by_cid["cid_read_1"].risk_class == "read"

    # 2. write_file ('y') -> approved_once, user_terminal
    assert by_cid["cid_write_1"].outcome == "approved_once"
    assert by_cid["cid_write_1"].decided_by == "user_terminal"
    assert by_cid["cid_write_1"].source == "mode"

    # 3. web_fetch #1 ('a') -> approved_session, user_terminal
    assert by_cid["cid_wf_1"].outcome == "approved_session"
    assert by_cid["cid_wf_1"].decided_by == "user_terminal"
    assert by_cid["cid_wf_1"].risk_class == "egress"

    # 4. web_fetch #2 -> allowed_auto via allowed_tools
    assert by_cid["cid_wf_2"].outcome == "allowed_auto"
    assert by_cid["cid_wf_2"].source == "allowed_tools"
    assert by_cid["cid_wf_2"].decided_by == "policy"

    # 5. run_bash ('n') -> rejected, user_terminal
    assert by_cid["cid_bash_rej"].outcome == "rejected"
    assert by_cid["cid_bash_rej"].decided_by == "user_terminal"

    # 6. hard deny -> denied_rule, hard_deny
    assert by_cid["cid_hard_deny"].outcome == "denied_rule"
    assert by_cid["cid_hard_deny"].source == "hard_deny"
    assert by_cid["cid_hard_deny"].decided_by == "policy"

    # 7. policy.toml rule deny -> denied_rule, evaluator:...no-prod-db
    assert by_cid["cid_rule_deny"].outcome == "denied_rule"
    assert "no-prod-db" in by_cid["cid_rule_deny"].source
    assert "Never query prod" in by_cid["cid_rule_deny"].reason

    # 8. hard floor ('a' downgraded to once) -> approved_once, hard_floor
    assert by_cid["cid_floor"].outcome == "approved_once"
    assert by_cid["cid_floor"].source == "hard_floor"
    assert by_cid["cid_floor"].decided_by == "user_terminal"

    # Runner decision_counts matches
    assert runner.decision_counts["allowed_auto"] == 2
    assert runner.decision_counts["approved_once"] == 2
    assert runner.decision_counts["approved_session"] == 1
    assert runner.decision_counts["rejected"] == 1
    assert runner.decision_counts["denied_rule"] == 2

    # Trace JSONL recorded all 8 PermissionDecision events
    trace_rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trace_decs = [r for r in trace_rows if r["event_type"] == "PermissionDecision"]
    assert len(trace_decs) == 8


def test_unattended_decision_and_legacy_bool_or_string_approvers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Unattended run records denied_unattended
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _scripted_tool_calls(
            [("write_file", {"path": "x.txt", "content": "hi"}, "cid_unatt_1")]
        ),
    )
    agent = CodingAgent(
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=None,
    )
    runner = HarnessRunner(agent)

    async def _run() -> list[PermissionDecision]:
        return [
            ev
            async for ev in runner.run_turn("write")
            if isinstance(ev, PermissionDecision)
        ]

    decs = asyncio.run(_run())
    assert len(decs) == 1
    assert decs[0].outcome == "denied_unattended"
    assert decs[0].decided_by == "unattended"
    assert decs[0].tool_call_id == "cid_unatt_1"

    # 2. Legacy bool and raw string plugin approvers still work
    recorded: list[PermissionDecision] = []

    def secret_tool(password: str, max_tokens: int = 4096) -> str:
        return f"ok:{max_tokens}"

    policy = PermissionPolicy(mode="supervised", workspace_root=tmp_path)
    g_true = wrap_tool_with_permission(
        secret_tool, policy, lambda _t, _a: True, on_decision=recorded.append
    )
    g_false = wrap_tool_with_permission(
        secret_tool, policy, lambda _t, _a: False, on_decision=recorded.append
    )
    g_str = wrap_tool_with_permission(
        secret_tool, policy, lambda _t, _a: "allow_session", on_decision=recorded.append
    )

    assert g_true(password="hunter2", max_tokens=4096) == "ok:4096"
    assert "Permission denied" in g_false(password="hunter2")
    assert g_str(password="hunter2") == "ok:4096"

    assert [d.outcome for d in recorded] == [
        "approved_once",
        "rejected",
        "approved_session",
    ]
    assert all(d.decided_by == "user" for d in recorded)
    assert all(d.args["password"] == "[REDACTED]" for d in recorded)
    assert recorded[0].args["max_tokens"] == 4096


# ---------------------------------------------------------------------------
# Subagents & MCP decision recording
# ---------------------------------------------------------------------------


def test_delegated_subagent_and_mcp_decisions_are_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "info.txt").write_text("subagent file", encoding="utf-8")

    # 1. Delegated subagent decision carries agent_name="explore"
    def sub_model_handler(
        messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        tool_names = {t.name for t in info.function_tools}
        has_ret = any(
            isinstance(p, ToolReturnPart)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        )
        if "delegate_task" in tool_names:
            if not has_ret:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_task",
                            args={"agent_name": "explore", "task": "Read info.txt"},
                            tool_call_id="cid_parent_del",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Parent done")])
        if not has_ret:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file",
                        args={"path": "info.txt"},
                        tool_call_id="cid_sub_read",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Sub done")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(sub_model_handler),
    )

    parent = build_agent_from_spec(
        "build",
        model_spec="openai:gpt-4o",
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="full_access", workspace_root=tmp_path),
    )
    runner = HarnessRunner(parent)

    async def _run_sub() -> list[PermissionDecision]:
        return [
            ev
            async for ev in runner.run_turn("delegate read")
            if isinstance(ev, PermissionDecision)
        ]

    sub_decs = asyncio.run(_run_sub())
    by_cid = {d.tool_call_id: d for d in sub_decs}
    assert "cid_parent_del" in by_cid
    assert by_cid["cid_parent_del"].agent_name == "build"
    assert "cid_sub_read" in by_cid
    assert by_cid["cid_sub_read"].agent_name == "explore"
    assert by_cid["cid_sub_read"].tool_name == "read_file"
    assert by_cid["cid_sub_read"].outcome == "allowed_auto"

    # 2. MCP tool call decision carries its risk_class and tool_call_id
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _scripted_tool_calls(
            [("fixture_ping", {"text": "hello"}, "cid_mcp_1")]
        ),
    )

    async def _run_mcp() -> list[PermissionDecision]:
        entry = McpServerEntry(
            name="fixture",
            source="user",
            transport="stdio",
            command=sys.executable,
            args=[str(STDIO_FIXTURE_SCRIPT)],
            risk_default=RiskClass.EGRESS,
            status="ready",
        )
        cfg = McpConfigLoadResult(servers=[entry])
        pol = PermissionPolicy(mode="full_access", workspace_root=tmp_path)
        mcp_sess = McpSession.from_config(cfg, policy=pol, approver=None)
        async with mcp_sess:
            ag = build_agent_from_spec(
                "build",
                model_spec="openai:gpt-4o",
                workspace_root=tmp_path,
                policy=pol,
                mcp_session=mcp_sess,
            )
            r = HarnessRunner(ag)
            return [
                ev
                async for ev in r.run_turn("ping fixture")
                if isinstance(ev, PermissionDecision)
            ]

    mcp_decs = asyncio.run(_run_mcp())
    assert len(mcp_decs) == 1
    assert mcp_decs[0].tool_name == "fixture_ping"
    assert mcp_decs[0].tool_call_id == "cid_mcp_1"
    assert mcp_decs[0].risk_class == "egress"
    assert mcp_decs[0].outcome == "allowed_auto"
    assert mcp_decs[0].agent_name == "build"


# ---------------------------------------------------------------------------
# Web UI: decision events, user_web answer kinds, and sessions.db redaction
# ---------------------------------------------------------------------------


def test_web_ui_decisions_and_event_store_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _scripted_tool_calls(
            [
                (
                    "write_file",
                    {
                        "path": "cfg.json",
                        "content": '{"password": "hunter2-web-secret", "token": "tok-xyz"}',
                    },
                    "cid_web_1",
                ),
                (
                    "run_bash",
                    {"command": "echo sk-1234567890abcdefghij"},
                    "cid_web_2",
                ),
            ]
        ),
    )

    app = create_app(
        default_workspace_root=tmp_path,
        default_model="openai:gpt-4o",
        sessions_db_path=tmp_path / "sessions.db",
        api_token="web-audit-tok",
        allow_api_auto_approve=True,
        mcp_enabled=False,
    )
    headers = {"Authorization": "Bearer web-audit-tok"}

    async def _run() -> None:
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1:8420",
                    headers=headers,
                ) as client,
            ):
                created = await client.post(
                    "/api/sessions",
                    json={"agent_name": "build", "permission_mode": "supervised"},
                )
                assert created.status_code == 200
                sid = created.json()["session_id"]

                streamed_decs: list[dict[str, Any]] = []
                approval_idx = 0
                async for ev in _stream_sse_asgi(
                    app,
                    f"/api/sessions/{sid}/turns",
                    {"prompt": "do both"},
                    token="web-audit-tok",
                ):
                    if ev.get("event_type") == "ApprovalRequired":
                        approval_idx += 1
                        choice = "allow_session" if approval_idx == 1 else "deny"
                        r = await client.post(
                            f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                            json={"decision": choice},
                        )
                        assert r.status_code == 200
                    elif ev.get("event_type") == "PermissionDecision":
                        streamed_decs.append(ev)
                    elif ev.get("event_type") == "AssistantReply":
                        break

                assert len(streamed_decs) == 2
                assert streamed_decs[0]["tool_call_id"] == "cid_web_1"
                assert streamed_decs[0]["outcome"] == "approved_session"
                assert streamed_decs[0]["decided_by"] == "user_web"
                assert streamed_decs[1]["tool_call_id"] == "cid_web_2"
                assert streamed_decs[1]["outcome"] == "rejected"
                assert streamed_decs[1]["decided_by"] == "user_web"

                # Persisted events in sessions.db must contain NO raw secrets!
                stored_events = app.state.session_store.load_events(sid)
                serialized_store = json.dumps(stored_events)
                assert "hunter2-web-secret" not in serialized_store
                assert "tok-xyz" not in serialized_store
                assert "sk-1234567890abcdefghij" not in serialized_store
                assert "[REDACTED]" in serialized_store
        finally:
            app.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Zed ACP: allow_once, allow_always, cached session_allow_zed, reject, /status
# ---------------------------------------------------------------------------


def test_zed_acp_records_answer_kinds_and_cached_always_allow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = [
        ("write_file", {"path": "one.txt", "content": "1"}, "cid_zed_1"),
        ("write_file", {"path": "two.txt", "content": "2"}, "cid_zed_2"),
        ("run_bash", {"command": "echo no"}, "cid_zed_3"),
    ]
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _scripted_tool_calls(calls),
    )

    # First prompt: allow_always -> second write_file uses Zed's always-allow list without prompting!
    # Third prompt (run_bash): reject_once
    perm_answers = iter(["allow_always", "reject_once"])
    perm_prompts: list[str] = []

    class _FakeConn:
        async def session_update(self, session_id: str, update: Any) -> None:
            del session_id, update

        async def request_permission(
            self, session_id: str, tool_call: Any, options: Any
        ) -> s.RequestPermissionResponse:
            del session_id, options
            perm_prompts.append(tool_call.name)
            ans = next(perm_answers)
            if ans == "reject_once":
                return s.RequestPermissionResponse(
                    outcome=s.DeniedOutcome(outcome="cancelled")
                )
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(outcome="selected", option_id=ans)
            )

    acp_agent = MelAcpAgent(
        default_model="openai:gpt-4o",
        acp_db_path=tmp_path / "acp.db",
        tui_sessions_db_path=tmp_path / "tui.db",
        mcp_enabled=False,
    )
    acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]

    async def _run() -> None:
        try:
            opened = await acp_agent.new_session(cwd=str(tmp_path))
            sid = opened.session_id
            sess = acp_agent._sessions[sid]

            decs: list[PermissionDecision] = []
            async for ev in sess.runner.run_turn("do zed tools"):
                if isinstance(ev, PermissionDecision):
                    decs.append(ev)

            # Only 2 permission prompts occurred (2nd write_file used Zed's cached always-allow list!)
            assert perm_prompts == ["write_file", "run_bash"]
            assert len(decs) == 3

            assert decs[0].tool_call_id == "cid_zed_1"
            assert decs[0].outcome == "approved_session"
            assert decs[0].decided_by == "user_zed"

            assert decs[1].tool_call_id == "cid_zed_2"
            assert decs[1].outcome == "allowed_auto"
            assert decs[1].source == "session_allow_zed"
            assert decs[1].decided_by == "user_zed"

            assert decs[2].tool_call_id == "cid_zed_3"
            assert decs[2].outcome == "rejected"
            assert decs[2].decided_by == "user_zed"

            # Zed /status includes Decisions count
            status_updates: list[str] = []

            class _CaptureConn(_FakeConn):
                async def session_update(self, session_id: str, update: Any) -> None:
                    text = getattr(getattr(update, "content", None), "text", "")
                    if text:
                        status_updates.append(text)

            acp_agent.on_connect(_CaptureConn())  # type: ignore[arg-type]
            handled = await acp_agent._maybe_handle_slash_command(sess, "/status")
            assert handled is not None
            joined = "\n".join(status_updates)
            assert "Decisions: 3 total" in joined
            assert "approved_session: 1" in joined
            assert "allowed_auto: 1" in joined
            assert "rejected: 1" in joined
            assert format_decision_counts(sess.runner.decision_counts).startswith(
                "3 total"
            )
        finally:
            await acp_agent.close_all()

    asyncio.run(_run())
