"""Tests for F148 (edit mismatch diagnostics), F149 (pre-approval edit validation),
and F150 (consecutive failed edit loop detection).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.harness.events import AssistantReply, RepeatedCall, RunError
from maverick_harness.harness.loop_tracker import (
    FAILED_EDIT_NOTE_THRESHOLD,
    FAILED_EDIT_STOP_THRESHOLD,
    RepeatTracker,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.evaluators import Decision, PolicyContext
from maverick_harness.permissions.gate import (
    check_permission_async,
    wrap_tool_with_permission,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.tools.files import (
    PREVIEW_MAX_BYTES,
    _apply_edit_text,
    make_file_tools,
)


async def _stream_sse(
    app: FastAPI, path: str, payload: dict[str, Any], *, token: str
) -> AsyncIterator[dict[str, Any]]:
    """Invoke an ASGI SSE POST endpoint chunk-by-chunk."""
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
    try:
        while (chunk := await chunks.get()) is not None:
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])
    finally:
        done_ev.set()
        await task


# ---------------------------------------------------------------------------
# F148: Closest-block edit mismatch diagnostics
# ---------------------------------------------------------------------------


def test_f148_later_line_wrong_reports_wanted_actual_and_line_numbers(
    tmp_path: Path,
) -> None:
    target = tmp_path / "calc.py"
    original = (
        "def compute(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item * 2\n"
        "    return total\n"
    )
    target.write_text(original, encoding="utf-8")
    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]

    err = edit_file(
        path="calc.py",
        old_text=(
            "def compute(items):\n"
            "    total = 0\n"
            "    for item in items:\n"
            "        total += item * 3\n"
            "    return total"
        ),
        new_text="def compute(items):\n    return sum(items)",
    )
    assert err.startswith("Error: old_text not found in calc.py.")
    assert "Closest match at lines 1..5" in err
    assert "line 4:" in err
    assert "wanted:" in err and "total += item * 3" in err
    assert "actual:" in err and "total += item * 2" in err
    # Never auto-applies a near match
    assert target.read_text(encoding="utf-8") == original


def test_f148_only_indentation_differs_is_called_out(tmp_path: Path) -> None:
    target = tmp_path / "indent.py"
    original = (
        "class Runner:\n"
        "    def run(self):\n"
        "        if self.ready:\n"
        "            return True\n"
        "        return False\n"
    )
    target.write_text(original, encoding="utf-8")
    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]

    err = edit_file(
        path="indent.py",
        old_text=(
            "    def run(self):\n"
            "      if self.ready:\n"
            "        return True\n"
            "      return False"
        ),
        new_text="    def run(self):\n        return True",
    )
    assert err.startswith("Error: old_text not found in indent.py.")
    assert "only indentation differs" in err
    assert "lines 2..5" in err
    assert "line 3:" in err
    assert "6 spaces" in err
    assert "8 spaces" in err
    assert target.read_text(encoding="utf-8") == original


def test_f148_nothing_similar_has_no_bogus_diff(tmp_path: Path) -> None:
    content = "alpha = 1\nbeta = 2\ngamma = 3\n"
    updated, err = _apply_edit_text(
        content,
        "def completely_unrelated_function(x, y):\n    return x ** y + 999",
        "pass",
        "sample.py",
    )
    assert updated is None
    assert err is not None
    assert "old_text not found in sample.py" in err
    assert "No similar block found" in err
    assert "Closest match" not in err


def test_f148_very_large_file_is_fast_bounded_and_suggests_smaller_edit() -> None:
    # Build a 25,000-line file with a distinctive block near line 20,000
    prefix = [f"ITEM_{i} = {i}" for i in range(20_000)]
    target_block = [f"def handler_{k}(value): return value + {k}" for k in range(30)]
    suffix = [f"TAIL_{i} = {i}" for i in range(5_000)]
    big_content = "\n".join(prefix + target_block + suffix) + "\n"

    # Long old_text where 20 of the 30 lines differ
    wanted_block = list(target_block)
    for k in range(5, 25):
        wanted_block[k] = f"def handler_{k}(value): return value * {k + 100}"
    long_old = "\n".join(wanted_block)

    t0 = time.monotonic()
    updated, err = _apply_edit_text(big_content, long_old, "pass", "huge.py")
    elapsed = time.monotonic() - t0

    assert updated is None
    assert err is not None
    assert elapsed < 2.0, f"Mismatch search on 25k-line file took {elapsed:.2f}s"
    assert "Closest match at lines 20001..20030" in err
    assert "more differing line(s) omitted" in err
    assert "smaller" in err.lower()
    # Size limit keeps error compact
    assert len(err) < 2_500


def test_f148_exact_matches_still_work_and_near_match_never_applied(
    tmp_path: Path,
) -> None:
    target = tmp_path / "exact.py"
    target.write_bytes(b"first = 1\r\nsecond = 2\r\nthird = 3\r\n")
    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]

    # Near match (1 char off) must fail and not touch file
    near_err = edit_file(
        path="exact.py",
        old_text="first = 1\nsecond = 22",
        new_text="first = 1\nsecond = 99",
    )
    assert near_err.startswith("Error: old_text not found")
    assert target.read_bytes() == b"first = 1\r\nsecond = 2\r\nthird = 3\r\n"

    # Exact match applies cleanly and preserves CRLF
    ok = edit_file(
        path="exact.py",
        old_text="first = 1\nsecond = 2",
        new_text="first = 1\nsecond = 200",
    )
    assert "Successfully edited" in ok
    assert target.read_bytes() == b"first = 1\r\nsecond = 200\r\nthird = 3\r\n"


# ---------------------------------------------------------------------------
# F149: Pre-approval edit validation across Web UI, VS Code, Terminal, and Zed
# ---------------------------------------------------------------------------


def test_f149_unmatchable_edit_asks_nothing_and_changes_nothing_sync_and_async(
    tmp_path: Path,
) -> None:
    target = tmp_path / "app.py"
    original = "VALUE = 1\nOTHER = 2\n"
    target.write_text(original, encoding="utf-8")
    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]
    policy = PermissionPolicy(mode="supervised", workspace_root=tmp_path)

    # 1. Sync approver (Terminal sync path)
    sync_calls: list[tuple[str, dict[str, Any]]] = []

    def sync_approver(tool_name: str, args: dict[str, Any]) -> bool:
        sync_calls.append((tool_name, args))
        return True

    gated_sync = wrap_tool_with_permission(edit_file, policy, sync_approver)
    res_sync = gated_sync(
        path="app.py",
        old_text="VALUE = 999\nOTHER = 2",
        new_text="VALUE = 42\nOTHER = 2",
    )
    assert res_sync.startswith("Error: old_text not found in app.py.")
    assert "wanted:" in res_sync and "actual:" in res_sync
    assert sync_calls == []
    assert target.read_text(encoding="utf-8") == original

    # Missing file also asks nothing
    res_missing = gated_sync(path="nope.py", old_text="a", new_text="b")
    assert "file not found" in res_missing
    assert sync_calls == []

    # 2. Async approver (Terminal async / Web UI / VS Code / Zed path)
    async_calls: list[tuple[str, dict[str, Any]]] = []

    async def async_approver(tool_name: str, args: dict[str, Any]) -> bool:
        async_calls.append((tool_name, args))
        return True

    gated_async = wrap_tool_with_permission(edit_file, policy, async_approver)
    res_async = asyncio.run(
        gated_async(
            path="app.py",
            old_text="VALUE = 999\nOTHER = 2",
            new_text="VALUE = 42\nOTHER = 2",
        )
    )
    assert res_async.startswith("Error: old_text not found in app.py.")
    assert async_calls == []
    assert target.read_text(encoding="utf-8") == original


def test_f149_valid_edit_still_asks_including_large_file(tmp_path: Path) -> None:
    # Normal file
    small = tmp_path / "small.py"
    small.write_text("x = 1\n", encoding="utf-8")
    # Large file exceeding PREVIEW_MAX_BYTES must still ask for approval
    big = tmp_path / "big.txt"
    big.write_text(
        "header\n" + ("a" * (PREVIEW_MAX_BYTES + 4096)) + "\n", encoding="utf-8"
    )

    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]
    policy = PermissionPolicy(mode="supervised", workspace_root=tmp_path)

    asked: list[str] = []

    async def approver(_tool_name: str, args: dict[str, Any]) -> bool:
        asked.append(str(args.get("path")))
        return True

    gated = wrap_tool_with_permission(edit_file, policy, approver)
    r1 = asyncio.run(gated(path="small.py", old_text="x = 1", new_text="x = 2"))
    r2 = asyncio.run(gated(path="big.txt", old_text="header", new_text="HEADER"))

    assert "Successfully edited small.py" in r1
    assert "Successfully edited big.txt" in r2
    assert asked == ["small.py", "big.txt"]
    assert small.read_text(encoding="utf-8") == "x = 2\n"
    assert big.read_text(encoding="utf-8").startswith("HEADER\n")


def test_f149_blocked_path_keeps_its_own_policy_denial_message(
    tmp_path: Path,
) -> None:
    blocked = tmp_path / "locked.py"
    blocked.write_text("SECRET = 1\n", encoding="utf-8")
    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]

    def deny_locked(ctx: PolicyContext) -> tuple[Decision, str] | None:
        if ctx.tool_name == "edit_file" and str(ctx.args.get("path")) == "locked.py":
            return Decision.DENY, "Blocked by custom policy: locked.py is immutable."
        return None

    # 1. Custom DENY rule must win over non-matching old_text
    asked: list[str] = []
    policy = PermissionPolicy(
        mode="supervised",
        workspace_root=tmp_path,
        evaluators=[("custom_lock", deny_locked)],
    )
    gated = wrap_tool_with_permission(
        edit_file,
        policy,
        lambda _t, a: asked.append(str(a.get("path"))) or True,
    )
    res_rule = gated(path="locked.py", old_text="DOES_NOT_EXIST", new_text="X")
    assert "Permission denied for 'edit_file'" in res_rule
    assert "Blocked by custom policy: locked.py is immutable." in res_rule
    assert "old_text not found" not in res_rule
    assert asked == []

    # 2. Plan mode DENY must also win over non-matching old_text
    plan_policy = PermissionPolicy(
        mode="supervised", workspace_root=tmp_path, plan_mode=True
    )
    res_plan = asyncio.run(
        check_permission_async(
            "edit_file",
            {"path": "locked.py", "old_text": "DOES_NOT_EXIST", "new_text": "X"},
            plan_policy,
            lambda _t, a: asked.append("plan") or True,
        )
    )
    assert not res_plan.allowed
    assert res_plan.denial_message is not None
    assert "Permission denied for 'edit_file'" in res_plan.denial_message
    assert "plan mode" in res_plan.denial_message.lower()
    assert "old_text not found" not in res_plan.denial_message
    assert asked == []


def test_f149_file_changed_while_waiting_for_approval_gives_clear_error(
    tmp_path: Path,
) -> None:
    target = tmp_path / "race.py"
    target.write_text("count = 1\n", encoding="utf-8")
    _, rw = make_file_tools(workspace_root=tmp_path)
    edit_file = rw[1]
    policy = PermissionPolicy(mode="supervised", workspace_root=tmp_path)

    asked = 0

    async def slow_approver(_tool_name: str, _args: dict[str, Any]) -> bool:
        nonlocal asked
        asked += 1
        # Simulate external modification while waiting for the user to approve
        target.write_text("count = 999\n", encoding="utf-8")
        return True

    gated = wrap_tool_with_permission(edit_file, policy, slow_approver)
    res = asyncio.run(gated(path="race.py", old_text="count = 1", new_text="count = 2"))
    assert asked == 1
    assert res.startswith("Error: old_text not found in race.py.")
    assert "wanted:" in res and "count = 1" in res
    assert "actual:" in res and "count = 999" in res
    # External change is preserved untouched
    assert target.read_text(encoding="utf-8") == "count = 999\n"


def test_f149_server_web_ui_and_vscode_never_emit_approval_for_broken_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-f149-server")
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    observed_errors: list[str] = []

    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        agent = build_agent_from_spec(agent_name, **kwargs)
        step = {"n": 0}

        def _fake_model(
            messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                # Broken edit: should fail immediately without ApprovalRequired
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="edit_file",
                            args={
                                "path": "app.py",
                                "old_text": "VALUE = 999",
                                "new_text": "VALUE = 2",
                            },
                            tool_call_id="edit_bad",
                        )
                    ]
                )
            for m in messages:
                if isinstance(m, ModelRequest):
                    for p in m.parts:
                        if (
                            isinstance(p, ToolReturnPart)
                            and p.tool_call_id == "edit_bad"
                        ):
                            observed_errors.append(str(p.content))
            if step["n"] == 2:
                # Valid edit: should ask for approval and succeed
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="edit_file",
                            args={
                                "path": "app.py",
                                "old_text": "VALUE = 1",
                                "new_text": "VALUE = 2",
                            },
                            tool_call_id="edit_good",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="Done.")])

        agent._agent.model = FunctionModel(_fake_model)
        return agent

    app = create_app(
        agent_builder=_builder,
        api_token="tok-f149",
        default_model="openai:gpt-4o",
        default_workspace_root=tmp_path,
        sessions_db_path=tmp_path / "sessions.db",
        session_locks=True,
        mcp_enabled=False,
        trace_sessions=False,
    )

    async def _run() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": "Bearer tok-f149"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420"
        ) as client:
            r_sess = await client.post(
                "/api/sessions",
                headers=headers,
                json={"permission_mode": "supervised", "workspace_root": str(tmp_path)},
            )
            assert r_sess.status_code == 200
            sid = r_sess.json()["session_id"]

            events: list[dict[str, Any]] = []
            async for ev in _stream_sse(
                app,
                f"/api/sessions/{sid}/turns",
                {"prompt": "Update app.py"},
                token="tok-f149",
            ):
                events.append(ev)
                if ev.get("event_type") == "ApprovalRequired":
                    resp = await client.post(
                        f"/api/sessions/{sid}/approvals/{ev['call_id']}",
                        headers=headers,
                        json={"decision": "allow"},
                    )
                    assert resp.status_code == 200
            return events

    try:
        events = asyncio.run(_run())
        approvals = [e for e in events if e.get("event_type") == "ApprovalRequired"]
        # Only the valid edit triggered an approval request
        assert len(approvals) == 1
        assert approvals[0]["args"]["old_text"] == "VALUE = 1"
        assert observed_errors and "old_text not found" in observed_errors[0]
        assert target.read_text(encoding="utf-8") == "VALUE = 2\n"
    finally:
        app.state.release_all_session_locks()
        app.state.session_store.close()


def test_f149_terminal_approver_not_prompted_for_unmatchable_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from maverick_harness.tui import app as tui_app
    from maverick_harness.tui.app import make_terminal_approver

    (tmp_path / "term.py").write_text("FLAG = False\n", encoding="utf-8")
    policy = PermissionPolicy(mode="supervised", workspace_root=tmp_path)

    prompts: list[str] = []

    async def fake_read_line(_console: Any, prompt: str = "", **_kwargs: Any) -> str:
        prompts.append(prompt)
        return "y"

    monkeypatch.setattr(tui_app, "_async_read_line", fake_read_line)
    approver = make_terminal_approver(Console(record=True), policy, async_prompt=True)

    step = 0

    def _model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "term.py",
                            "old_text": "FLAG = None",
                            "new_text": "FLAG = True",
                        },
                        "tui_bad",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "term.py",
                            "old_text": "FLAG = False",
                            "new_text": "FLAG = True",
                        },
                        "tui_good",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done in terminal.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=policy,
        approver=approver,
        include_lsp=False,
    )
    runner = HarnessRunner(agent)
    try:
        asyncio.run(_collect_events(runner, "Flip FLAG"))
    finally:
        agent.close()

    # Prompted only once (for the valid edit, never for the unmatchable one)
    assert len(prompts) == 1
    assert (tmp_path / "term.py").read_text(encoding="utf-8") == "FLAG = True\n"


async def _collect_events(runner: HarnessRunner, prompt: str) -> list[Any]:
    return [ev async for ev in runner.run_turn(prompt)]


def test_f149_zed_acp_skips_permission_prompt_for_unmatchable_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acp import schema as s

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.py").write_text("x = 1\n", encoding="utf-8")

    permission_requests: list[Any] = []

    class _FakeConn:
        async def session_update(self, **_kwargs: Any) -> None:
            return None

        async def request_permission(
            self, options: Any, session_id: str, tool_call: Any, **_kwargs: Any
        ) -> Any:
            permission_requests.append((session_id, tool_call))
            return s.RequestPermissionResponse(
                outcome=s.AllowedOutcome(
                    option_id=options[0].option_id, outcome="selected"
                )
            )

    step = 0

    def _model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "hello.py",
                            "old_text": "x = 999",
                            "new_text": "x = 2",
                        },
                        "acp_bad",
                    )
                ]
            )
        if step == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {"path": "hello.py", "old_text": "x = 1", "new_text": "x = 2"},
                        "acp_good",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Updated.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_model),
    )

    def _builder(agent_name: str = "build", **kwargs: Any) -> CodingAgent:
        return CodingAgent(
            model_spec=kwargs["model_spec"],
            policy=PermissionPolicy(
                mode="supervised", workspace_root=kwargs.get("workspace_root")
            ),
            approver=kwargs.get("approver"),
            sandbox=kwargs.get("sandbox"),
            workspace_root=kwargs.get("workspace_root"),
            agent_name=agent_name,
            include_lsp=False,
        )

    acp_agent = MelAcpAgent(
        agent_builder=_builder,
        mcp_enabled=False,
        trace_sessions=False,
    )
    acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]

    async def _run() -> None:
        try:
            created = await acp_agent.new_session(cwd=str(ws), mcp_servers=[])
            await acp_agent.prompt(
                prompt=[s.TextContentBlock(type="text", text="edit hello.py")],
                session_id=created.session_id,
            )
        finally:
            await acp_agent.close_all()

    asyncio.run(_run())
    # Only the valid second edit prompted Zed
    assert len(permission_requests) == 1
    assert (ws / "hello.py").read_text(encoding="utf-8") == "x = 2\n"


# ---------------------------------------------------------------------------
# F150: Consecutive failed edit tracking in loop detection
# ---------------------------------------------------------------------------


def test_f150_tracker_counts_failed_edits_even_with_different_text() -> None:
    assert FAILED_EDIT_NOTE_THRESHOLD == 3
    assert FAILED_EDIT_STOP_THRESHOLD == 5
    tracker = RepeatTracker()

    # 1st and 2nd failures with distinct arguments -> none
    for i in (1, 2):
        args = {"path": "src/app.py", "old_text": f"bad_{i}", "new_text": f"new_{i}"}
        assert tracker.record_call("edit_file", args).action == "none"
        assert not tracker.record_tool_result("edit_file", succeeded=False, args=args)
        dec = tracker.last_result_decision
        assert dec is not None
        assert dec.action == "none"
        assert dec.count == i

    # 3rd failure on same file (normalized path `./src/app.py`) -> note
    args3 = {"path": "./src/app.py", "old_text": "bad_3", "new_text": "new_3"}
    assert tracker.record_call("edit_file", args3).action == "none"
    assert not tracker.record_tool_result("edit_file", succeeded=False, args=args3)
    dec3 = tracker.last_result_decision
    assert dec3 is not None
    assert dec3.action == "note"
    assert dec3.count == 3
    assert dec3.reason == "failed_edits"
    assert "small" in dec3.note.lower()
    assert "rewrite" in dec3.note.lower()

    # 4th failure -> none
    args4 = {"path": "src/app.py", "old_text": "bad_4", "new_text": "new_4"}
    assert tracker.record_call("edit_file", args4).action == "none"
    assert not tracker.record_tool_result("edit_file", succeeded=False, args=args4)
    dec4 = tracker.last_result_decision
    assert dec4 is not None
    assert dec4.action == "none"
    assert dec4.count == 4

    # 5th failure -> stop
    args5 = {"path": "src/app.py", "old_text": "bad_5", "new_text": "new_5"}
    assert tracker.record_call("edit_file", args5).action == "none"
    assert not tracker.record_tool_result("edit_file", succeeded=False, args=args5)
    dec5 = tracker.last_result_decision
    assert dec5 is not None
    assert dec5.action == "stop"
    assert dec5.count == 5
    assert dec5.reason == "failed_edits"
    assert dec5.target_path == "src/app.py"


def test_f150_tracker_success_resets_and_reading_files_does_not() -> None:
    tracker = RepeatTracker()

    # Two failures on a.py
    for i in (1, 2):
        args = {"path": "a.py", "old_text": f"x{i}", "new_text": "y"}
        tracker.record_call("edit_file", args)
        tracker.record_tool_result("edit_file", succeeded=False, args=args)
    assert tracker.failed_edit_count_for("a.py") == 2

    # Reading files between edits must NOT reset the count
    for fname in ("a.py", "b.py"):
        rargs = {"path": fname}
        tracker.record_call("read_file", rargs)
        tracker.record_tool_result("read_file", succeeded=True, args=rargs)
    assert tracker.failed_edit_count_for("a.py") == 2

    # 3rd failure still triggers note
    args3 = {"path": "a.py", "old_text": "x3", "new_text": "y"}
    tracker.record_call("edit_file", args3)
    tracker.record_tool_result("edit_file", succeeded=False, args=args3)
    assert tracker.last_result_decision is not None
    assert tracker.last_result_decision.action == "note"
    assert tracker.failed_edit_count_for("a.py") == 3

    # A successful edit to a.py resets its count
    ok_args = {"path": "a.py", "old_text": "real", "new_text": "updated"}
    tracker.record_call("edit_file", ok_args)
    assert tracker.record_tool_result("edit_file", succeeded=True, args=ok_args)
    assert tracker.failed_edit_count_for("a.py") == 0

    # A subsequent failure starts again at 1
    again = {"path": "a.py", "old_text": "z1", "new_text": "z2"}
    tracker.record_call("edit_file", again)
    tracker.record_tool_result("edit_file", succeeded=False, args=again)
    assert tracker.failed_edit_count_for("a.py") == 1
    assert tracker.last_result_decision is not None
    assert tracker.last_result_decision.action == "none"

    # Rewriting via write_file also resets the count for that file
    wargs = {"path": "a.py", "content": "fresh\n"}
    tracker.record_call("write_file", wargs)
    assert tracker.record_tool_result("write_file", succeeded=True, args=wargs)
    assert tracker.failed_edit_count_for("a.py") == 0


def test_f150_tracker_failures_on_different_files_are_not_added_together() -> None:
    tracker = RepeatTracker()

    # 2 failures on a.py and 2 failures on b.py -> neither hits 3
    for i in (1, 2):
        a_args = {"path": "a.py", "old_text": f"a{i}", "new_text": "x"}
        tracker.record_call("edit_file", a_args)
        tracker.record_tool_result("edit_file", succeeded=False, args=a_args)
        assert tracker.last_result_decision is not None
        assert tracker.last_result_decision.action == "none"

        b_args = {"path": "b.py", "old_text": f"b{i}", "new_text": "y"}
        tracker.record_call("edit_file", b_args)
        tracker.record_tool_result("edit_file", succeeded=False, args=b_args)
        assert tracker.last_result_decision is not None
        assert tracker.last_result_decision.action == "none"

    assert tracker.failed_edit_count_for("a.py") == 2
    assert tracker.failed_edit_count_for("b.py") == 2

    # Successful edit on b.py resets only b.py, leaving a.py at 2
    ok_b = {"path": "b.py", "old_text": "real", "new_text": "done"}
    tracker.record_call("edit_file", ok_b)
    tracker.record_tool_result("edit_file", succeeded=True, args=ok_b)
    assert tracker.failed_edit_count_for("b.py") == 0
    assert tracker.failed_edit_count_for("a.py") == 2

    # Next failure on a.py hits 3 -> note for a.py only
    a3 = {"path": "a.py", "old_text": "a3", "new_text": "x"}
    tracker.record_call("edit_file", a3)
    tracker.record_tool_result("edit_file", succeeded=False, args=a3)
    assert tracker.last_result_decision is not None
    assert tracker.last_result_decision.action == "note"
    assert tracker.last_result_decision.count == 3
    assert tracker.last_result_decision.target_path == "a.py"


def test_f150_runner_notes_at_3_and_stops_at_5_failed_edits_even_with_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "target.py").write_text("value = 1\n", encoding="utf-8")

    step = 0
    seen_notes: list[str] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        if (info.model_settings or {}).get("tool_choice") == "none":
            return ModelResponse(
                parts=[
                    TextPart(
                        content="Repeated edits to target.py failed. Please confirm how you want it changed."
                    )
                ]
            )
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if (
                        isinstance(p, (SystemPromptPart, UserPromptPart))
                        and "[Mel note:" in str(p.content)
                        and str(p.content) not in seen_notes
                    ):
                        seen_notes.append(str(p.content))
        step += 1
        # Interleave read_file between failing edits with distinct old_text
        if step == 2:
            return ModelResponse(
                parts=[ToolCallPart("read_file", {"path": "target.py"}, f"r_{step}")]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "edit_file",
                    {
                        "path": "target.py",
                        "old_text": f"missing_snippet_{step}",
                        "new_text": f"replacement_{step}",
                    },
                    f"e_{step}",
                )
            ]
        )

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Edit target.py")]

    events = asyncio.run(_run())
    repeated = [e for e in events if isinstance(e, RepeatedCall)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert [r.action for r in repeated] == ["noted", "stopped"]
    assert [r.count for r in repeated] == [3, 5]
    assert len(seen_notes) == 1
    assert "small" in seen_notes[0].lower()
    assert "rewrite" in seen_notes[0].lower()
    assert len(replies) == 1
    assert len(errors) == 1
    assert errors[0].kind == "doom_loop"
    assert "edit_file" in errors[0].message
    assert "5 times in a row" in errors[0].message
    assert "target.py" in errors[0].message
    agent.close()


def test_f150_runner_resets_counter_after_successful_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "target.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")

    step = 0

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if step in (1, 2, 3):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "target.py",
                            "old_text": f"nope_{step}",
                            "new_text": "x",
                        },
                        f"fail_{step}",
                    )
                ]
            )
        if step == 4:
            # Succeed on step 4 -> resets consecutive failed edit counter
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "target.py",
                            "old_text": "alpha = 1",
                            "new_text": "alpha = 10",
                        },
                        "ok_4",
                    )
                ]
            )
        if step in (5, 6):
            # 2 more failures after reset must NOT stop (would have been 5 without reset)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "target.py",
                            "old_text": f"still_nope_{step}",
                            "new_text": "y",
                        },
                        f"fail_{step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Finished after recovery.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="auto_edits", workspace_root=tmp_path),
        include_lsp=False,
    )
    runner = HarnessRunner(agent)

    async def _run() -> list[Any]:
        return [ev async for ev in runner.run_turn("Update target.py")]

    events = asyncio.run(_run())
    repeated = [e for e in events if isinstance(e, RepeatedCall)]
    replies = [e for e in events if isinstance(e, AssistantReply)]
    errors = [e for e in events if isinstance(e, RunError)]

    assert [r.action for r in repeated] == ["noted"]
    assert repeated[0].count == 3
    assert len(replies) == 1
    assert "Finished after recovery" in replies[0].text
    assert not errors
    agent.close()


# ---------------------------------------------------------------------------
# F149 follow-up: Same-step write/edit ordering before preflight in Ask mode
# ---------------------------------------------------------------------------


def test_f149_same_step_create_then_edit_waits_for_write_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []
    seen_returns: dict[str, str] = {}
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, ToolReturnPart) and p.tool_call_id:
                        seen_returns[p.tool_call_id] = str(p.content)
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "write_file",
                        {"path": "new.txt", "content": "alpha = 1\nbeta = 2\n"},
                        "c_write",
                    ),
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "new.txt",
                            "old_text": "beta = 2",
                            "new_text": "beta = 20",
                        },
                        "c_edit",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Created and edited new.txt.")])

    async def slow_approver(tool_name: str, args: dict[str, Any]) -> bool:
        asked.append((tool_name, str(args.get("path"))))
        if tool_name == "write_file":
            # Give the concurrent edit_file task plenty of time to hit preflight first
            await asyncio.sleep(0.05)
        return True

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=slow_approver,
        include_lsp=False,
    )
    runner = HarnessRunner(agent)
    try:
        asyncio.run(_collect_events(runner, "Create and edit new.txt"))
    finally:
        agent.close()

    assert asked == [("write_file", "new.txt"), ("edit_file", "new.txt")]
    assert "Wrote" in seen_returns["c_write"]
    assert "Successfully edited new.txt" in seen_returns["c_edit"]
    assert (tmp_path / "new.txt").read_text(
        encoding="utf-8"
    ) == "alpha = 1\nbeta = 20\n"


def test_f149_same_step_two_dependent_edits_wait_and_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "chain.txt"
    target.write_text("stage = 1\n", encoding="utf-8")

    asked: list[str] = []
    seen_returns: dict[str, str] = {}
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, ToolReturnPart) and p.tool_call_id:
                        seen_returns[p.tool_call_id] = str(p.content)
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "chain.txt",
                            "old_text": "stage = 1",
                            "new_text": "stage = 2",
                        },
                        "e1",
                    ),
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "chain.txt",
                            "old_text": "stage = 2",
                            "new_text": "stage = 3",
                        },
                        "e2",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Both edits done.")])

    async def slow_approver(_tool_name: str, args: dict[str, Any]) -> bool:
        asked.append(str(args.get("old_text")))
        if args.get("old_text") == "stage = 1":
            await asyncio.sleep(0.05)
        return True

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=slow_approver,
        include_lsp=False,
    )
    runner = HarnessRunner(agent)
    try:
        asyncio.run(_collect_events(runner, "Apply two chained edits"))
    finally:
        agent.close()

    assert asked == ["stage = 1", "stage = 2"]
    assert "Successfully edited chain.txt" in seen_returns["e1"]
    assert "Successfully edited chain.txt" in seen_returns["e2"]
    assert target.read_text(encoding="utf-8") == "stage = 3\n"


def test_f149_same_step_first_denied_skips_prompt_for_dependent_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case A: write_file new.txt denied -> dependent edit_file asks nothing
    asked_a: list[str] = []
    returns_a: dict[str, str] = {}
    step_a = 0

    def model_a(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step_a
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, ToolReturnPart) and p.tool_call_id:
                        returns_a[p.tool_call_id] = str(p.content)
        step_a += 1
        if step_a == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "write_file",
                        {"path": "fresh.txt", "content": "x = 1\n"},
                        "w_deny",
                    ),
                    ToolCallPart(
                        "edit_file",
                        {"path": "fresh.txt", "old_text": "x = 1", "new_text": "x = 2"},
                        "e_after_deny",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Stopped after denial.")])

    async def deny_first(tool_name: str, _args: dict[str, Any]) -> bool:
        asked_a.append(tool_name)
        await asyncio.sleep(0.03)
        return False

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_a),
    )

    agent_a = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=deny_first,
        include_lsp=False,
    )
    runner_a = HarnessRunner(agent_a)
    try:
        asyncio.run(_collect_events(runner_a, "Create and edit fresh.txt"))
    finally:
        agent_a.close()

    assert asked_a == ["write_file"]
    assert "Permission denied" in returns_a["w_deny"]
    assert "file not found" in returns_a["e_after_deny"]
    assert not (tmp_path / "fresh.txt").exists()

    # Case B: first edit denied -> dependent second edit asks nothing
    existing = tmp_path / "dep.txt"
    existing.write_text("v1\n", encoding="utf-8")
    asked_b: list[str] = []
    returns_b: dict[str, str] = {}
    step_b = 0

    def model_b(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step_b
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, ToolReturnPart) and p.tool_call_id:
                        returns_b[p.tool_call_id] = str(p.content)
        step_b += 1
        if step_b == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {"path": "dep.txt", "old_text": "v1", "new_text": "v2"},
                        "e1_deny",
                    ),
                    ToolCallPart(
                        "edit_file",
                        {"path": "dep.txt", "old_text": "v2", "new_text": "v3"},
                        "e2_after_deny",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    async def deny_edit1(_tool_name: str, args: dict[str, Any]) -> bool:
        asked_b.append(str(args.get("old_text")))
        await asyncio.sleep(0.03)
        return False

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_b),
    )

    agent_b = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=deny_edit1,
        include_lsp=False,
    )
    runner_b = HarnessRunner(agent_b)
    try:
        asyncio.run(_collect_events(runner_b, "Two edits on dep.txt"))
    finally:
        agent_b.close()

    assert asked_b == ["v1"]
    assert "Permission denied" in returns_b["e1_deny"]
    assert "old_text not found" in returns_b["e2_after_deny"]
    assert existing.read_text(encoding="utf-8") == "v1\n"


def test_f149_stop_while_edit_waits_for_earlier_write_cancels_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    write_waiting = asyncio.Event()
    step = 0

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "write_file",
                    {"path": "stop.txt", "content": "a = 1\n"},
                    "w_stop",
                ),
                ToolCallPart(
                    "edit_file",
                    {"path": "stop.txt", "old_text": "a = 1", "new_text": "a = 2"},
                    "e_stop",
                ),
            ]
        )

    async def blocking_approver(tool_name: str, _args: dict[str, Any]) -> bool:
        asked.append(tool_name)
        write_waiting.set()
        await asyncio.sleep(60)
        return True

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=blocking_approver,
        include_lsp=False,
    )
    runner = HarnessRunner(agent)

    async def _run() -> None:
        task = asyncio.create_task(_collect_events(runner, "Create then edit stop.txt"))
        await asyncio.wait_for(write_waiting.wait(), timeout=5.0)
        # Allow edit_file to enter its wait on write_file before Stop cancels the turn
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    try:
        asyncio.run(_run())
    finally:
        agent.close()

    assert asked == ["write_file"]
    assert not (tmp_path / "stop.txt").exists()
    assert agent.policy.provenance_tracker is not None
    assert agent.policy.provenance_tracker._pending_writes == []


def test_f149_no_deadlock_with_later_calls_and_broken_first_edit_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "order.txt"
    target.write_text("line1 = 1\nline2 = 2\n", encoding="utf-8")

    asked: list[str] = []
    returns: dict[str, str] = {}
    step = 0

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, ToolReturnPart) and p.tool_call_id:
                        returns[p.tool_call_id] = str(p.content)
        step += 1
        if step == 1:
            # First edit cannot match; second edit is valid. First must not wait on
            # itself or the later call, must ask nothing, and second must proceed.
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "order.txt",
                            "old_text": "does_not_exist = 999",
                            "new_text": "x = 1",
                        },
                        "e_broken",
                    ),
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "order.txt",
                            "old_text": "line2 = 2",
                            "new_text": "line2 = 200",
                        },
                        "e_valid",
                    ),
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

    async def approve_all(_tool_name: str, args: dict[str, Any]) -> bool:
        asked.append(str(args.get("old_text")))
        return True

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=approve_all,
        include_lsp=False,
    )
    runner = HarnessRunner(agent)
    try:
        asyncio.run(_collect_events(runner, "Broken edit then valid edit"))
    finally:
        agent.close()

    assert asked == ["line2 = 2"]
    assert "old_text not found" in returns["e_broken"]
    assert "Successfully edited order.txt" in returns["e_valid"]
    assert target.read_text(encoding="utf-8") == "line1 = 1\nline2 = 200\n"


# ---------------------------------------------------------------------------
# F151: Denied edits are not counted as failed edits
# ---------------------------------------------------------------------------


def test_f151_denied_edits_do_not_count_as_failed_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Unit check on RepeatTracker
    tracker = RepeatTracker()
    for i in range(1, 6):
        args = {"path": "guarded.py", "old_text": f"a{i}", "new_text": f"b{i}"}
        tracker.record_call("edit_file", args)
        tracker.record_tool_result(
            "edit_file", succeeded=False, args=args, permission_denied=True
        )
        assert tracker.failed_edit_count_for("guarded.py") == 0
        assert tracker.last_result_decision is not None
        assert tracker.last_result_decision.action == "none"

    # 2. End-to-end runner check: 4 user-denied edits on the same file do not
    #    inject a "rewrite the file" note or stop for failed edits.
    (tmp_path / "guarded.py").write_text(
        "a = 1\nb = 2\nc = 3\nd = 4\n", encoding="utf-8"
    )
    step = 0
    seen_notes: list[str] = []

    def model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal step
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(
                        p, (SystemPromptPart, UserPromptPart)
                    ) and "[Mel note:" in str(p.content):
                        seen_notes.append(str(p.content))
        step += 1
        if step <= 4:
            keys = ["a = 1", "b = 2", "c = 3", "d = 4"]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "edit_file",
                        {
                            "path": "guarded.py",
                            "old_text": keys[step - 1],
                            "new_text": f"x_{step} = 99",
                        },
                        f"deny_{step}",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Respected user denials.")])

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _s: FunctionModel(model_fn),
    )

    agent = CodingAgent(
        workspace_root=tmp_path,
        policy=PermissionPolicy(mode="supervised", workspace_root=tmp_path),
        approver=lambda _t, _a: False,
        include_lsp=False,
    )
    runner = HarnessRunner(agent)
    try:
        events = asyncio.run(_collect_events(runner, "Try editing guarded.py"))
    finally:
        agent.close()

    repeated = [e for e in events if isinstance(e, RepeatedCall)]
    errors = [e for e in events if isinstance(e, RunError)]
    replies = [e for e in events if isinstance(e, AssistantReply)]

    assert repeated == []
    assert seen_notes == []
    assert errors == []
    assert len(replies) == 1
    assert "Respected user denials" in replies[0].text
