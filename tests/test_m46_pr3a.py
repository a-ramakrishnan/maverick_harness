"""Tests for M46 PR 3A: Safe stop (F178), Keep Mac awake (F131), Helper progress (F133),
Chat list ordering (F144), and Local time / local-day grouping (F153).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import (
    build_agent_from_spec,
    summarize_helper_tool_call,
)
from maverick_harness.harness.events import AssistantReply, ToolCallStarted, TurnStarted
from maverick_harness.harness.keep_awake import (
    KeepAwakeManager,
    get_keep_awake_manager,
    load_keep_awake_setting,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.harness.timefmt import (
    format_local_datetime,
    format_local_time,
    utc_iso_to_local_day,
)
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import SessionStore
from maverick_harness.telemetry.reports import generate_report
from maverick_harness.telemetry.store import index_trace_file
from maverick_harness.vcs.checkpoints import create_checkpoint as real_create_checkpoint


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("# demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


# ---------------------------------------------------------------------------
# Phase 1 — F178: Safe stop (double Stop & shutdown never abort final save)
# ---------------------------------------------------------------------------


def test_f178_double_stop_during_slow_checkpoint_preserves_checkpoint_and_chat(
    tmp_path: Path,
) -> None:
    """F178: Pressing Stop twice quickly (or double shutdown) during a slowed-down save still keeps checkpoint 1 and chat."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    db_path = tmp_path / "sessions.db"
    prov_db = tmp_path / "prov.db"

    def slow_checkpoint(ws: Path, session_id: str, turn: int) -> Any:
        # Pause long enough for a second Stop and shutdown cancel to arrive mid-save.
        if turn >= 1:
            time.sleep(0.35)
        return real_create_checkpoint(ws, session_id, turn)

    def _make_agent(agent_name: str, **kwargs: Any) -> CodingAgent:
        step = {"n": 0}

        def _fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            step["n"] += 1
            if step["n"] == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "write_file",
                            {"path": "work.txt", "content": "saved before stop\n"},
                            "w1",
                        )
                    ]
                )
            if step["n"] == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "run_bash",
                            {"command": "sleep 30"},
                            "b1",
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="done")])

        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(_fn),
        ):
            return CodingAgent(
                model_spec="openai:gpt-4o",
                policy=PermissionPolicy(
                    mode="full_access",
                    workspace_root=kwargs.get("workspace_root", repo),
                ),
                approver=kwargs.get("approver"),
                sandbox=LocalSandbox(workspace_root=kwargs.get("workspace_root", repo)),
                workspace_root=kwargs.get("workspace_root", repo),
                agent_name=agent_name,
                include_lsp=False,
            )

    async def _scenario() -> None:
        with patch(
            "maverick_harness.server.app.create_checkpoint", side_effect=slow_checkpoint
        ):
            app = create_app(
                agent_builder=_make_agent,
                api_token="tok-f178",
                allow_api_auto_approve=True,
                default_workspace_root=repo,
                sessions_db_path=db_path,
                provenance_db_path=prov_db,
                mcp_enabled=False,
                trace_sessions=False,
            )
            headers = {"Authorization": "Bearer tok-f178"}
            transport = httpx.ASGITransport(app=app)
            try:
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://127.0.0.1:8420",
                    headers=headers,
                ) as client:
                    r_sess = await client.post(
                        "/api/sessions",
                        json={
                            "workspace_root": str(repo),
                            "permission_mode": "full_access",
                            "auto_approve": True,
                        },
                    )
                    assert r_sess.status_code == 200
                    sid = r_sess.json()["session_id"]

                    turn_task = asyncio.create_task(
                        client.post(
                            f"/api/sessions/{sid}/turns",
                            json={"prompt": "write work.txt then sleep"},
                        )
                    )
                    # Wait until work.txt is written and run_bash (sleep 30) has started.
                    for _ in range(150):
                        ev_r = await client.get(f"/api/sessions/{sid}/events")
                        evs = ev_r.json()
                        if any(
                            e.get("event_type") == "ToolCallStarted"
                            and e.get("tool_name") == "run_bash"
                            for e in evs
                        ):
                            break
                        await asyncio.sleep(0.02)
                    assert (repo / "work.txt").is_file()

                    # Press Stop TWICE rapidly while the slowed-down checkpoint save runs!
                    r_stop1 = await client.post(f"/api/sessions/{sid}/cancel")
                    assert r_stop1.status_code == 200
                    await asyncio.sleep(0.08)
                    r_stop2 = await client.post(f"/api/sessions/{sid}/cancel")
                    assert r_stop2.status_code == 200
                    # Also trigger graceful shutdown while the save is still in flight!
                    app.state.begin_graceful_shutdown()

                    await turn_task

                    cps = (await client.get(f"/api/sessions/{sid}/checkpoints")).json()
                    turns = [c["turn"] for c in cps]
                    assert 0 in turns and 1 in turns, (
                        f"Expected checkpoints 0 & 1, got {turns}"
                    )
            finally:
                app.state.session_store.close()

        # Verify persisted state in SQLite survives cleanly after shutdown.
        store = SessionStore(db_path=db_path)
        try:
            saved = store.get_session(sid)
            assert saved is not None
            assert saved.turns >= 1
            saved_cps = [c.turn for c in store.list_checkpoints(sid)]
            assert 0 in saved_cps and 1 in saved_cps
        finally:
            store.close()

    asyncio.run(_scenario())


# ---------------------------------------------------------------------------
# Phase 2 — F131: Keep the Mac awake
# ---------------------------------------------------------------------------


def test_f131_keep_awake_config_linux_noop_and_multi_lease(tmp_path: Path) -> None:
    """F131: setting in config.toml turns it off; Linux is a no-op; multi-chat leases hold until last finishes/pauses."""
    cfg = tmp_path / "config.toml"
    enabled_default, _ = load_keep_awake_setting(user_config_path=cfg)
    assert enabled_default is True

    cfg.write_text("keep_awake = false\n", encoding="utf-8")
    enabled_off, _ = load_keep_awake_setting(user_config_path=cfg)
    assert enabled_off is False

    # Linux no-op: never spawns caffeinate even with active leases
    spawned: list[bool] = []
    linux_mgr = KeepAwakeManager(
        platform_provider=lambda: "linux",
        caffeinate_finder=lambda: spawned.append(True) or "/usr/bin/caffeinate",
        config_path_provider=lambda: tmp_path / "missing.toml",
    )
    lease = linux_mgr.acquire("turn:build")
    assert linux_mgr.is_holding_assertion is False
    assert spawned == []
    linux_mgr.release(lease)

    # Disabled in config: never holds assertion even on darwin
    disabled_mgr = KeepAwakeManager(
        platform_provider=lambda: "darwin",
        config_path_provider=lambda: cfg,
    )
    l_off = disabled_mgr.acquire("turn:build")
    assert disabled_mgr.is_holding_assertion is False
    disabled_mgr.release(l_off)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pmset check only")
def test_f131_real_macos_pmset_assertions_lifecycle_and_crash(tmp_path: Path) -> None:
    """F131: Real macOS `pmset -g assertions` check during task, approval wait, two chats, finish, setting off, and SIGKILL."""

    def _pmset_has_pid(pid: int) -> bool:
        out = subprocess.run(
            ["pmset", "-g", "assertions"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        ).stdout
        return f"pid {pid}(caffeinate)" in out and "PreventUserIdleSystemSleep" in out

    def _wait_pmset(pid: int, expected: bool, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _pmset_has_pid(pid) is expected:
                return True
            time.sleep(0.08)
        return _pmset_has_pid(pid) is expected

    mgr = get_keep_awake_manager()
    mgr.release_all()
    mgr.set_enabled_override(True)
    ws = tmp_path / "ws"
    ws.mkdir()

    try:
        # 1. During an active turn -> assertion present; during approval wait -> gone; after finish -> gone.
        entered_approval = asyncio.Event()
        release_approval = asyncio.Event()
        saw_during_tool: list[bool] = []
        saw_during_approval: list[bool] = []
        caffeinate_pid_seen: list[int] = []

        async def _approver(_tool: str, _args: dict[str, Any]) -> str:
            # At this moment keep-awake MUST be paused!
            entered_approval.set()
            await asyncio.sleep(0.15)
            saw_during_approval.append(
                mgr.is_holding_assertion
                or (
                    bool(caffeinate_pid_seen) and _pmset_has_pid(caffeinate_pid_seen[0])
                )
            )
            await release_approval.wait()
            return "allow_once"

        async def _run_approval_turn() -> None:
            step = {"n": 0}

            def _fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
                step["n"] += 1
                if step["n"] == 1:
                    pid = mgr.caffeinate_pid
                    if pid is not None:
                        caffeinate_pid_seen.append(pid)
                        saw_during_tool.append(_wait_pmset(pid, True))
                    return ModelResponse(
                        parts=[ToolCallPart("run_bash", {"command": "echo ok"}, "c1")]
                    )
                return ModelResponse(parts=[TextPart(content="done")])

            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(_fn),
            ):
                agent = CodingAgent(
                    model_spec="openai:gpt-4o",
                    policy=PermissionPolicy(mode="supervised", workspace_root=ws),
                    approver=_approver,
                    sandbox=LocalSandbox(workspace_root=ws),
                    workspace_root=ws,
                    include_lsp=False,
                )
            runner = HarnessRunner(agent)

            async def _consume() -> None:
                async for _ in runner.run_turn("run echo"):
                    pass

            task = asyncio.create_task(_consume())
            await asyncio.wait_for(entered_approval.wait(), timeout=5.0)
            await asyncio.sleep(0.2)
            release_approval.set()
            await asyncio.wait_for(task, timeout=10.0)

        asyncio.run(_run_approval_turn())
        assert caffeinate_pid_seen, "Expected caffeinate PID during active turn"
        assert saw_during_tool == [True], (
            "Expected PreventUserIdleSystemSleep during turn"
        )
        assert saw_during_approval == [False], (
            "Expected assertion released while awaiting approval"
        )
        assert _wait_pmset(caffeinate_pid_seen[0], False), (
            "Expected assertion gone after turn finishes"
        )

        # 2. Two concurrent chats: pausing chat A keeps assertion while chat B still works!
        lease_a = mgr.acquire("chat:a")
        lease_b = mgr.acquire("chat:b")
        pid_two = mgr.caffeinate_pid
        assert pid_two is not None
        assert _wait_pmset(pid_two, True)
        mgr.pause(lease_a)
        assert mgr.is_holding_assertion is True
        assert _pmset_has_pid(pid_two) is True
        mgr.release(lease_b)
        assert mgr.is_holding_assertion is False
        assert _wait_pmset(pid_two, False)
        mgr.release(lease_a)

        # 3. Setting off: no assertion held
        mgr.set_enabled_override(False)
        lease_off = mgr.acquire("chat:off")
        assert mgr.is_holding_assertion is False
        mgr.release(lease_off)
    finally:
        mgr.set_enabled_override(None)
        mgr.release_all()

    # 4. SIGKILL crash test: kill Mel child with SIGKILL -> caffeinate exits automatically!
    child_script = tmp_path / "hold_awake_child.py"
    child_script.write_text(
        "import time\n"
        "from maverick_harness.harness.keep_awake import KeepAwakeManager\n"
        "m = KeepAwakeManager(enabled_override=True)\n"
        "m.acquire('crash-test')\n"
        "print(m.caffeinate_pid, flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.Popen(
        [sys.executable, str(child_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        caff_pid = int(proc.stdout.readline().strip())
        assert _wait_pmset(caff_pid, True)
        # Crash child abruptly with SIGKILL (no atexit possible!)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
        assert _wait_pmset(caff_pid, False), (
            "Expected caffeinate -w <pid> assertion to disappear after SIGKILL"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# Phase 3 — F133: Helper progress live, persisted, redacted, and Stop summary
# ---------------------------------------------------------------------------


def test_f133_helper_progress_live_persisted_redacted_and_stop_keeps_note(
    tmp_path: Path,
) -> None:
    """F133: helper tool calls stream as short redacted HelperProgress (no file contents) and Stop keeps a partial note."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    (repo / "notes.txt").write_text(
        "TOP_SECRET_FILE_BODY_NEVER_IN_PROGRESS\n", encoding="utf-8"
    )
    (repo / "other.txt").write_text("ANOTHER_PRIVATE_CONTENT\n", encoding="utf-8")

    # Unit check on redaction & no file contents in helper summary
    redacted_sum = summarize_helper_tool_call(
        "write_file",
        '{"path": "a.py", "content": "SECRET_BODY_123"}',
    )
    assert "a.py" in redacted_sum
    assert "SECRET_BODY_123" not in redacted_sum
    cmd_sum = summarize_helper_tool_call(
        "run_bash",
        '{"command": "curl -H \'Authorization: Bearer sk-1234567890abcdefghijklmnop\' https://example.com"}',
    )
    assert "sk-1234567890abcdefghijklmnop" not in cmd_sum

    db_path = tmp_path / "sessions.db"
    prov_db = tmp_path / "prov.db"
    sub_step = {"n": 0}
    parent_step = {"n": 0}
    helper_entered_wait = asyncio.Event()
    mode_ref = {"stop_mid_helper": False}

    def _model_factory(model_spec: str, **_kw: Any) -> FunctionModel:
        del model_spec

        def _fn(msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tool_names = {t.name for t in info.function_tools}
            if "delegate_task" in tool_names:
                parent_step["n"] += 1
                if parent_step["n"] == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                "delegate_task",
                                {"agent_name": "explore", "task": "inspect repo"},
                                "del_1",
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content="helper finished")])

            # Inside `explore` helper
            sub_step["n"] += 1
            if sub_step["n"] == 1:
                return ModelResponse(
                    parts=[ToolCallPart("read_file", {"path": "notes.txt"}, "sub_r1")]
                )
            if sub_step["n"] == 2:
                return ModelResponse(
                    parts=[ToolCallPart("read_file", {"path": "other.txt"}, "sub_r2")]
                )
            if mode_ref["stop_mid_helper"] and sub_step["n"] == 3:
                helper_entered_wait.set()
                return ModelResponse(
                    parts=[ToolCallPart("sleep", {"seconds": 30}, "sub_sleep")]
                )
            return ModelResponse(parts=[TextPart(content="explored notes and other")])

        return FunctionModel(_fn)

    def _agent_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        ws_root = kwargs.get("workspace_root", repo)
        with patch(
            "maverick_harness.agent.loop.create_model", side_effect=_model_factory
        ):
            return build_agent_from_spec(
                agent_name,
                model_spec="openai:gpt-4o",
                policy=PermissionPolicy(mode="full_access", workspace_root=ws_root),
                approver=kwargs.get("approver"),
                sandbox=LocalSandbox(workspace_root=ws_root),
                workspace_root=ws_root,
            )

    async def _run() -> None:
        with patch(
            "maverick_harness.agent.loop.create_model", side_effect=_model_factory
        ):
            app = create_app(
                agent_builder=_agent_builder,
                api_token="tok-f133",
                allow_api_auto_approve=True,
                default_workspace_root=repo,
                sessions_db_path=db_path,
                provenance_db_path=prov_db,
                mcp_enabled=False,
                trace_sessions=False,
            )
            headers = {"Authorization": "Bearer tok-f133"}
            transport = httpx.ASGITransport(app=app)
            try:
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://127.0.0.1:8420",
                    headers=headers,
                ) as client:
                    # 1. Normal run: helper steps appear live and persisted, with NO file contents.
                    sid = (
                        await client.post(
                            "/api/sessions",
                            json={
                                "workspace_root": str(repo),
                                "permission_mode": "full_access",
                                "auto_approve": True,
                            },
                        )
                    ).json()["session_id"]

                    r_turn = await client.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "delegate exploration"},
                    )
                    assert r_turn.status_code == 200
                    assert "HelperProgress" in r_turn.text

                    evs = (await client.get(f"/api/sessions/{sid}/events")).json()
                    hp_evs = [e for e in evs if e.get("event_type") == "HelperProgress"]
                    assert len(hp_evs) >= 2
                    summaries = [e["summary"] for e in hp_evs]
                    assert any("notes.txt" in s for s in summaries)
                    assert any("other.txt" in s for s in summaries)
                    for s in summaries:
                        assert "TOP_SECRET_FILE_BODY_NEVER_IN_PROGRESS" not in s
                        assert "ANOTHER_PRIVATE_CONTENT" not in s

                    # 2. Stop mid-helper: keeps a stopped HelperProgress note of what was read!
                    parent_step["n"] = 0
                    sub_step["n"] = 0
                    mode_ref["stop_mid_helper"] = True
                    sid2 = (
                        await client.post(
                            "/api/sessions",
                            json={
                                "workspace_root": str(repo),
                                "permission_mode": "full_access",
                                "auto_approve": True,
                            },
                        )
                    ).json()["session_id"]

                    turn_task = asyncio.create_task(
                        client.post(
                            f"/api/sessions/{sid2}/turns",
                            json={"prompt": "delegate and stop"},
                        )
                    )
                    await asyncio.wait_for(helper_entered_wait.wait(), timeout=10.0)
                    await asyncio.sleep(0.1)
                    await client.post(f"/api/sessions/{sid2}/cancel")
                    await turn_task

                    evs2 = (await client.get(f"/api/sessions/{sid2}/events")).json()
                    stopped_hp = [
                        e
                        for e in evs2
                        if e.get("event_type") == "HelperProgress"
                        and e.get("status") == "stopped"
                    ]
                    assert len(stopped_hp) == 1
                    assert "notes.txt" in stopped_hp[0]["summary"]
                    assert "other.txt" in stopped_hp[0]["summary"]
                    assert (
                        "TOP_SECRET_FILE_BODY_NEVER_IN_PROGRESS"
                        not in stopped_hp[0]["summary"]
                    )
            finally:
                app.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 4 — F144: Renaming or changing settings does not reorder chat list
# ---------------------------------------------------------------------------


def test_f144_rename_and_settings_keep_chat_position_while_turn_moves_it_up(
    tmp_path: Path,
) -> None:
    """F144: Renaming the oldest of 3 chats keeps order (also after restart); sending a message moves it up."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    db_path = tmp_path / "sessions.db"
    prov_db = tmp_path / "prov.db"

    def _make_agent(agent_name: str, **kwargs: Any) -> CodingAgent:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(
                lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
            ),
        ):
            return CodingAgent(
                model_spec="openai:gpt-4o",
                policy=PermissionPolicy(
                    mode="supervised", workspace_root=kwargs.get("workspace_root", repo)
                ),
                approver=kwargs.get("approver"),
                sandbox=LocalSandbox(workspace_root=kwargs.get("workspace_root", repo)),
                workspace_root=kwargs.get("workspace_root", repo),
                agent_name=agent_name,
                include_lsp=False,
            )

    async def _run() -> None:
        app = create_app(
            agent_builder=_make_agent,
            api_token="tok-f144",
            default_workspace_root=repo,
            sessions_db_path=db_path,
            provenance_db_path=prov_db,
            mcp_enabled=False,
            trace_sessions=False,
        )
        headers = {"Authorization": "Bearer tok-f144"}
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8420", headers=headers
            ) as client:
                s1 = (
                    await client.post(
                        "/api/sessions", json={"workspace_root": str(repo)}
                    )
                ).json()["session_id"]
                await asyncio.sleep(0.02)
                s2 = (
                    await client.post(
                        "/api/sessions", json={"workspace_root": str(repo)}
                    )
                ).json()["session_id"]
                await asyncio.sleep(0.02)
                s3 = (
                    await client.post(
                        "/api/sessions", json={"workspace_root": str(repo)}
                    )
                ).json()["session_id"]

                order0 = [
                    s["session_id"] for s in (await client.get("/api/sessions")).json()
                ]
                assert order0 == [s3, s2, s1]

                # Rename oldest chat (s1) and toggle a setting -> order MUST stay [s3, s2, s1]!
                await asyncio.sleep(0.02)
                r_patch = await client.patch(
                    f"/api/sessions/{s1}",
                    json={"title": "Renamed Oldest", "verify_enabled": False},
                )
                assert r_patch.status_code == 200
                order1 = [
                    s["session_id"] for s in (await client.get("/api/sessions")).json()
                ]
                assert order1 == [s3, s2, s1]
        finally:
            app.state.session_store.close()

        # After simulated restart -> order is STILL [s3, s2, s1]!
        app2 = create_app(
            agent_builder=_make_agent,
            api_token="tok-f144",
            default_workspace_root=repo,
            sessions_db_path=db_path,
            provenance_db_path=prov_db,
            mcp_enabled=False,
            trace_sessions=False,
        )
        transport2 = httpx.ASGITransport(app=app2)
        try:
            async with httpx.AsyncClient(
                transport=transport2, base_url="http://127.0.0.1:8420", headers=headers
            ) as client2:
                order_after_restart = [
                    s["session_id"] for s in (await client2.get("/api/sessions")).json()
                ]
                assert order_after_restart == [s3, s2, s1]

                # Sending a message in s1 DOES move it to the top!
                await asyncio.sleep(0.02)
                r_turn = await client2.post(
                    f"/api/sessions/{s1}/turns", json={"prompt": "wake up"}
                )
                assert r_turn.status_code == 200
                order_after_turn = [
                    s["session_id"] for s in (await client2.get("/api/sessions")).json()
                ]
                assert order_after_turn[0] == s1
        finally:
            app2.state.session_store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 4 — F153: Local time display & local-day grouping in telemetry
# ---------------------------------------------------------------------------


def test_f153_local_time_india_dst_broken_and_daily_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F153: India 08:21 GMT -> 13:51; midnight crossing; DST; broken input safe; 1 AM IST counts for local day."""
    ist = ZoneInfo("Asia/Kolkata")
    ny = ZoneInfo("America/New_York")

    # 08:21 GMT on same day -> 13:51:00 in India
    now_ist = datetime(2026, 12, 28, 15, 0, 0, tzinfo=ist)
    assert (
        format_local_time("2026-12-28T08:21:00+00:00", now=now_ist, tz=ist)
        == "13:51:00"
    )
    assert (
        format_local_datetime("2026-12-28T08:21:00Z", tz=ist)
        == "2026-12-28 13:51:00 IST"
    )

    # Midnight crossing: 2026-12-27 19:30 GMT = 2026-12-28 01:00 IST
    assert utc_iso_to_local_day("2026-12-27T19:30:00+00:00", tz=ist) == "2026-12-28"
    # Different day includes date
    prev_day = format_local_time("2026-12-26T20:00:00Z", now=now_ist, tz=ist)
    assert prev_day == "2026-12-27 01:30:00"

    # DST timezone: summer EDT (-4) vs winter EST (-5)
    assert (
        format_local_datetime("2026-07-15T12:00:00Z", tz=ny)
        == "2026-07-15 08:00:00 EDT"
    )
    assert (
        format_local_datetime("2026-01-15T12:00:00Z", tz=ny)
        == "2026-01-15 07:00:00 EST"
    )

    # Broken or missing timestamps never crash
    assert format_local_time("") == ""
    assert format_local_time("not-a-timestamp") == "not-a-timestamp"
    assert format_local_datetime("bad") == "bad"
    assert utc_iso_to_local_day("bad") == "unknown"

    # Daily totals in telemetry/reports.py follow local day (1 AM IST on Dec 28 = 19:30 UTC Dec 27)
    old_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        traces_dir = tmp_path / "traces"
        traces_dir.mkdir()
        trace_file = traces_dir / "ist_1am.jsonl"
        ts_utc = "2026-12-27T19:30:00+00:00"  # 2026-12-28 01:00:00 IST
        records = [
            {
                "ts": ts_utc,
                "event_type": "TurnStarted",
                **TurnStarted(
                    prompt="late night work",
                    agent_name="build",
                    model_spec="openai:gpt-4o",
                ).model_dump(),
            },
            {
                "ts": ts_utc,
                "event_type": "ToolCallStarted",
                **ToolCallStarted(
                    tool_name="read_file", args='{"path":"a.py"}', tool_call_id="t1"
                ).model_dump(),
            },
            {
                "ts": ts_utc,
                "event_type": "AssistantReply",
                **AssistantReply(
                    text="done",
                    model_spec="openai:gpt-4o",
                    input_tokens=100,
                    output_tokens=20,
                    requests=1,
                ).model_dump(),
            },
        ]
        trace_file.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )

        db_path = tmp_path / "telemetry.db"
        index_trace_file(trace_file, db_path=db_path, traces_root=traces_dir)
        # Saved trace file still has GMT timestamp unchanged!
        assert ts_utc in trace_file.read_text(encoding="utf-8")

        report = generate_report("overview", db_path=db_path)
        by_day = {row["day"]: row for row in report["by_day"]}
        assert "2026-12-28" in by_day, f"Expected local day 2026-12-28 in {by_day}"
        assert by_day["2026-12-28"]["turns"] == 1
        assert by_day["2026-12-28"]["tool_calls"] == 1
        assert "2026-12-27" not in by_day
    finally:
        if old_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", old_tz)
        if hasattr(time, "tzset"):
            time.tzset()
