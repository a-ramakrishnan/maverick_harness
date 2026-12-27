"""Tests for F142 (concurrent approval status) and F143 (pending writes wait during approval)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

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

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.harness.events import AssistantReply
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions import provenance as prov_mod
from maverick_harness.permissions.gate import wrap_tool_with_permission
from maverick_harness.permissions.policy import PermissionPolicy, build_policy
from maverick_harness.permissions.provenance import ProvenanceTracker
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app

TOKEN = "f142-f143-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _extract_tool_returns(messages: list[ModelMessage]) -> dict[str, str]:
    out: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    out[part.tool_name] = str(part.content)
    return out


def test_f143_approval_wait_past_timeout_delays_command_and_sees_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F143: approval wait longer than the write timeout does not expire; command runs after write and sees the file."""
    monkeypatch.setattr(prov_mod, "PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS", 0.15)
    ws = (tmp_path / "proj_f143_allow").resolve()
    ws.mkdir()

    async def _run() -> None:
        tracker = ProvenanceTracker(session_id="s-allow", workspace_root=ws)
        policy = build_policy(
            mode="supervised", workspace_root=ws, provenance_tracker=tracker
        )
        sandbox = LocalSandbox(workspace_root=ws)

        prompt_order: list[str] = []
        file_existed_when_bash_prompted = {"value": False}

        async def approver(tool_name: str, _args: dict[str, Any]) -> bool:
            prompt_order.append(tool_name)
            if tool_name == "write_file":
                # Wait well past the 0.15s write timeout while waiting for user approval.
                await asyncio.sleep(0.45)
                return True
            if tool_name == "run_bash":
                file_existed_when_bash_prompted["value"] = (ws / "hello.py").is_file()
                return True
            return True

        step = {"n": 0}
        seen_returns: dict[str, str] = {}

        async def model_fn(
            messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={
                                "path": "hello.py",
                                "content": "print('f143-file-visible')\n",
                            },
                            tool_call_id="tc_w1",
                        ),
                        ToolCallPart(
                            tool_name="run_bash",
                            args={"command": f"{sys.executable} hello.py"},
                            tool_call_id="tc_b1",
                        ),
                    ]
                )
            seen_returns.update(_extract_tool_returns(messages))
            return ModelResponse(parts=[TextPart(content="All done.")])

        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            agent = CodingAgent(
                model_spec="openai:gpt-6.1-terra",
                policy=policy,
                approver=approver,
                sandbox=sandbox,
                workspace_root=ws,
                agent_name="build",
            )
            runner = HarnessRunner(agent)
            replies: list[AssistantReply] = []
            async for ev in runner.run_turn("Write hello.py and run it"):
                if isinstance(ev, AssistantReply):
                    replies.append(ev)

        assert len(replies) == 1
        assert prompt_order == ["write_file", "run_bash"]
        assert file_existed_when_bash_prompted["value"] is True
        assert "f143-file-visible" in seen_returns.get("run_bash", "")

    asyncio.run(_run())


def test_f143_denied_write_reports_to_model_and_blocks_dependent_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F143: when a same-step write is denied, the dependent command does not run and tells the model the file wasn't written."""
    monkeypatch.setattr(prov_mod, "PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS", 0.15)
    ws = (tmp_path / "proj_f143_deny").resolve()
    ws.mkdir()

    async def _run() -> None:
        tracker = ProvenanceTracker(session_id="s-deny", workspace_root=ws)
        policy = build_policy(
            mode="supervised", workspace_root=ws, provenance_tracker=tracker
        )
        sandbox = LocalSandbox(workspace_root=ws)

        prompt_order: list[str] = []

        async def approver(tool_name: str, _args: dict[str, Any]) -> bool:
            prompt_order.append(tool_name)
            if tool_name == "write_file":
                await asyncio.sleep(0.35)
                return False
            return True

        step = {"n": 0}
        seen_returns: dict[str, str] = {}

        async def model_fn(
            messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="write_file",
                            args={
                                "path": "script.py",
                                "content": "print('should-not-run')\n",
                            },
                            tool_call_id="tc_w_deny",
                        ),
                        ToolCallPart(
                            tool_name="run_bash",
                            args={"command": f"{sys.executable} script.py"},
                            tool_call_id="tc_b_deny",
                        ),
                    ]
                )
            seen_returns.update(_extract_tool_returns(messages))
            return ModelResponse(parts=[TextPart(content="Understood.")])

        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            agent = CodingAgent(
                model_spec="openai:gpt-6.1-terra",
                policy=policy,
                approver=approver,
                sandbox=sandbox,
                workspace_root=ws,
                agent_name="build",
            )
            runner = HarnessRunner(agent)
            async for _ev in runner.run_turn("Write script.py and run it"):
                pass

        assert prompt_order == ["write_file"]
        assert not (ws / "script.py").exists()
        bash_msg = seen_returns.get("run_bash", "").lower()
        assert "not written" in bash_msg
        assert "denied" in bash_msg
        assert "script.py" in bash_msg

    asyncio.run(_run())


def test_f143_stop_cancels_promptly_while_waiting_on_write_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F143: cancelling/stopping a turn while run_bash is waiting on a write approval stops promptly."""
    monkeypatch.setattr(prov_mod, "PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS", 0.15)
    ws = (tmp_path / "proj_f143_stop").resolve()
    ws.mkdir()

    async def _run() -> None:
        tracker = ProvenanceTracker(session_id="s-stop", workspace_root=ws)
        policy = build_policy(
            mode="supervised", workspace_root=ws, provenance_tracker=tracker
        )
        sandbox = LocalSandbox(workspace_root=ws)

        approval_started = asyncio.Event()
        never_answers = asyncio.Event()

        async def approver(tool_name: str, _args: dict[str, Any]) -> bool:
            if tool_name == "write_file":
                approval_started.set()
                await never_answers.wait()
            return False

        async def model_fn(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={"path": "pending.py", "content": "print(1)\n"},
                        tool_call_id="tc_w_stop",
                    ),
                    ToolCallPart(
                        tool_name="run_bash",
                        args={"command": f"{sys.executable} pending.py"},
                        tool_call_id="tc_b_stop",
                    ),
                ]
            )

        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(model_fn),
        ):
            agent = CodingAgent(
                model_spec="openai:gpt-6.1-terra",
                policy=policy,
                approver=approver,
                sandbox=sandbox,
                workspace_root=ws,
                agent_name="build",
            )
            runner = HarnessRunner(agent)

            async def _drive() -> None:
                async for _ev in runner.run_turn("Write and run"):
                    pass

            turn_task = asyncio.create_task(_drive())
            await asyncio.wait_for(approval_started.wait(), timeout=5.0)
            # Let run_bash enter wait_for_pending_writes beyond the 0.15s timeout
            await asyncio.sleep(0.25)

            t0 = time.monotonic()
            turn_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(turn_task, timeout=3.0)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.5
            # Pending writes are cleaned up so a subsequent call never blocks
            await asyncio.wait_for(
                tracker.wait_for_pending_writes(timeout=0.1), timeout=1.0
            )

    asyncio.run(_run())


def test_f143_write_timeout_still_applies_to_non_approval_write_and_sync_waiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F143: non-approval writes still time out at the limit, and sync wait_for_pending_writes_sync skips approval wait."""
    monkeypatch.setattr(prov_mod, "PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS", 0.12)
    ws = (tmp_path / "proj_f143_sync").resolve()
    ws.mkdir()

    # 1. A stuck write NOT awaiting approval still hits the timeout cleanly.
    tracker1 = ProvenanceTracker(session_id="s-timeout", workspace_root=ws)
    entry = tracker1.begin_pending_write("stuck.py", origin="write_file")
    t0 = time.monotonic()
    tracker1.wait_for_pending_writes_sync(timeout=0.12)
    elapsed = time.monotonic() - t0
    assert 0.08 <= elapsed < 1.0
    tracker1.end_pending_write(entry)

    # 2. Sync wrapper path: approval wait > timeout still waits, and denied write blocks run_bash.
    tracker2 = ProvenanceTracker(session_id="s-sync-deny", workspace_root=ws)
    policy = PermissionPolicy(
        mode="supervised", workspace_root=ws, provenance_tracker=tracker2
    )
    bash_ran = {"called": False}

    def write_file(path: str, content: str) -> str:
        (ws / path).write_text(content, encoding="utf-8")
        return "ok"

    def run_bash(command: str) -> str:
        bash_ran["called"] = True
        return f"ran:{command}"

    def slow_deny_approver(tool_name: str, _args: dict[str, Any]) -> bool:
        if tool_name == "write_file":
            time.sleep(0.30)
            return False
        return True

    gated_write = wrap_tool_with_permission(write_file, policy, slow_deny_approver)
    gated_bash = wrap_tool_with_permission(run_bash, policy, slow_deny_approver)

    write_started = threading.Event()

    def _do_write() -> None:
        write_started.set()
        gated_write(path="sync_file.py", content="print(1)\n")

    t_w = threading.Thread(target=_do_write)
    t_w.start()
    write_started.wait(timeout=2.0)
    # Give write thread a moment to enter awaiting_approval
    time.sleep(0.05)

    t_wait = time.monotonic()
    bash_result = gated_bash(command="python3 sync_file.py")
    wait_elapsed = time.monotonic() - t_wait
    t_w.join(timeout=2.0)

    assert wait_elapsed >= 0.20  # waited through the 0.30s approval (> 0.12s limit)
    assert bash_ran["called"] is False
    assert "not written" in str(bash_result).lower()


def test_f142_server_keeps_awaiting_approval_status_while_earlier_approval_unanswered(
    tmp_path: Path,
) -> None:
    """F142 backend: answering approval B while approval A is still pending keeps session status awaiting_approval."""
    ws = (tmp_path / "proj_f142_srv").resolve()
    ws.mkdir()

    async def _run() -> None:
        step = {"n": 0}

        def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
            async def _model_fn(
                _messages: list[ModelMessage], _info: AgentInfo
            ) -> ModelResponse:
                step["n"] += 1
                if step["n"] == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="write_file",
                                args={"path": "a.txt", "content": "A\n"},
                                tool_call_id="tc_a",
                            ),
                            ToolCallPart(
                                tool_name="write_file",
                                args={"path": "b.txt", "content": "B\n"},
                                tool_call_id="tc_b",
                            ),
                        ]
                    )
                return ModelResponse(parts=[TextPart(content="Both handled.")])

            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(_model_fn),
            ):
                return CodingAgent(
                    model_spec="openai:gpt-6.1-terra",
                    policy=kwargs["policy"],
                    approver=kwargs["approver"],
                    sandbox=kwargs["sandbox"],
                    workspace_root=kwargs["workspace_root"],
                    cache_ttl=kwargs.get("cache_ttl", "1h"),
                    agent_name=agent_name,
                )

        app = create_app(
            api_token=TOKEN,
            default_workspace_root=ws,
            sessions_db_path=tmp_path / "sessions.db",
            provenance_db_path=tmp_path / "prov.db",
            trace_sessions=False,
            mcp_enabled=False,
            agent_builder=_builder,
        )
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8420", headers=HEADERS
            ) as ac:
                sid = (
                    await ac.post(
                        "/api/sessions",
                        json={
                            "agent_name": "build",
                            "sandbox": "local",
                            "workspace_root": str(ws),
                        },
                    )
                ).json()["session_id"]

                seen_approvals: list[dict[str, Any]] = []
                two_seen = asyncio.Event()

                async def _consume() -> None:
                    body = json.dumps({"prompt": "Write a.txt and b.txt"}).encode(
                        "utf-8"
                    )
                    sent_body = False

                    async def _receive() -> dict[str, Any]:
                        nonlocal sent_body
                        if not sent_body:
                            sent_body = True
                            return {
                                "type": "http.request",
                                "body": body,
                                "more_body": False,
                            }
                        await asyncio.sleep(60)
                        return {"type": "http.disconnect"}

                    buf = ""

                    async def _send(message: dict[str, Any]) -> None:
                        nonlocal buf
                        if message.get("type") != "http.response.body":
                            return
                        chunk = message.get("body", b"")
                        if not chunk:
                            return
                        buf += chunk.decode("utf-8", errors="replace")
                        while "\n\n" in buf:
                            frame, buf = buf.split("\n\n", 1)
                            lines = [
                                ln[5:].strip()
                                for ln in frame.splitlines()
                                if ln.startswith("data:")
                            ]
                            if not lines:
                                continue
                            ev = json.loads("\n".join(lines))
                            if ev.get("event_type") == "ApprovalRequired":
                                seen_approvals.append(ev)
                                if len(seen_approvals) == 2:
                                    two_seen.set()

                    scope = {
                        "type": "http",
                        "asgi": {"version": "3.0"},
                        "http_version": "1.1",
                        "method": "POST",
                        "scheme": "http",
                        "path": f"/api/sessions/{sid}/turns",
                        "raw_path": f"/api/sessions/{sid}/turns".encode(),
                        "query_string": b"",
                        "headers": [
                            (b"host", b"127.0.0.1:8420"),
                            (b"authorization", f"Bearer {TOKEN}".encode()),
                            (b"content-type", b"application/json"),
                        ],
                    }
                    await app(scope, _receive, _send)

                stream_task = asyncio.create_task(_consume())
                await asyncio.wait_for(two_seen.wait(), timeout=10.0)

                call_a = seen_approvals[0]["call_id"]
                call_b = seen_approvals[1]["call_id"]

                # Answer B first -> A is still pending, so session status MUST remain awaiting_approval
                r_b = await ac.post(
                    f"/api/sessions/{sid}/approvals/{call_b}",
                    json={"decision": "allow"},
                )
                assert r_b.status_code == 200
                await asyncio.sleep(0.05)

                info_mid = (await ac.get(f"/api/sessions/{sid}")).json()
                assert info_mid["status"] == "awaiting_approval"

                # Now answer A -> turn completes cleanly
                r_a = await ac.post(
                    f"/api/sessions/{sid}/approvals/{call_a}",
                    json={"decision": "allow"},
                )
                assert r_a.status_code == 200
                await asyncio.wait_for(stream_task, timeout=10.0)

                assert (ws / "a.txt").read_text(encoding="utf-8") == "A\n"
                assert (ws / "b.txt").read_text(encoding="utf-8") == "B\n"
        finally:
            app.state.session_store.close()

    asyncio.run(_run())
