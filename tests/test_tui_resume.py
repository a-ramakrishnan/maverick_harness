"""Comprehensive tests for M35: resume terminal sessions everywhere (CLI, TUI, Web UI, Zed ACP)."""

from __future__ import annotations

import asyncio
import os
import time
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from rich.console import Console

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.cli import _run_doctor, main
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.evaluators import Decision
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import (
    StoredSession,
    deserialize_messages,
    serialize_messages,
)
from maverick_harness.store.tui_sessions import (
    SessionInUseError,
    SessionLookupError,
    TuiSessionManager,
    default_tui_sessions_db_path,
    redact_session_title,
    restore_history_onto_agent,
    safe_restore_mode,
)
from maverick_harness.tui.app import run_tui


def _echo_history_model(reply_prefix: str = "ACK") -> FunctionModel:
    """FunctionModel that echoes back all prior user prompts it saw in message history."""

    def handler(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen: list[str] = []
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(
                        part.content, str
                    ):
                        seen.append(part.content)
        return ModelResponse(
            parts=[TextPart(content=f"{reply_prefix}: {' | '.join(seen)}")]
        )

    return FunctionModel(handler)


def _seed_terminal_session(
    mgr: TuiSessionManager,
    *,
    session_id: str,
    workspace_root: Path,
    title: str = "Saved terminal session",
    model_spec: str = "openai:gpt-4o",
    agent_name: str = "build",
    permission_mode: Any = "supervised",
    turns: int = 1,
    input_tokens: int = 120,
    output_tokens: int = 45,
    prompt_text: str = "Remember alpha-99",
    reply_text: str = "Noted alpha-99.",
    include_thinking: bool = False,
) -> StoredSession:
    resp_parts: list[Any] = []
    if include_thinking:
        resp_parts.append(ThinkingPart(content="secret internal chain of thought"))
    resp_parts.append(TextPart(content=reply_text))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=prompt_text)]),
        ModelResponse(parts=resp_parts),
    ]
    rec = StoredSession(
        session_id=session_id,
        title=redact_session_title(title),
        agent_name=agent_name,
        model_spec=model_spec,
        sandbox_type="local",
        workspace_root=str(workspace_root.resolve()),
        permission_mode=permission_mode,
        auto_approve=permission_mode == "full_access",
        turns=turns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=10,
        requests=turns,
        compactions=0,
        conversation_json=serialize_messages(history),
    )
    mgr.save_session(rec)
    return mgr.get_session(session_id) or rec


class _FakePromptSession:
    """Deterministic prompt_toolkit replacement for driving run_tui in tests."""

    def __init__(self, inputs: list[str | BaseException]) -> None:
        self._iter = iter(inputs)

    async def prompt_async(self, _prompt: str = "") -> str:
        try:
            nxt = next(self._iter)
        except StopIteration as exc:
            raise EOFError from exc
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


# ---------------------------------------------------------------------------
# Phase 1: Save, Ctrl-C, 0600 permissions, redacted titles, /clear
# ---------------------------------------------------------------------------


def test_tui_save_after_turn_ctrl_c_and_file_mode_0600(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )
    monkeypatch.setattr(
        "maverick_harness.tui.app.PromptSession",
        lambda: _FakePromptSession(
            [
                "Fix login using sk-1234567890abcdefghij please",
                KeyboardInterrupt(),
            ]
        ),
    )

    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            workspace_root=ws,
            policy=PermissionPolicy(mode="auto_edits", workspace_root=ws),
        )
        runner = HarnessRunner(agent)
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=140)
        asyncio.run(
            run_tui(
                runner,
                console=console,
                session_manager=mgr,
                session_id="tui-save0001",
            )
        )

        # File permissions 0600
        if os.name == "posix":
            assert (mgr.db_path.stat().st_mode & 0o777) == 0o600

        # Record persisted with history, model, mode, workspace, totals, and redacted title
        saved = mgr.get_session("tui-save0001")
        assert saved is not None
        assert saved.model_spec == "openai:gpt-4o"
        assert saved.permission_mode == "auto_edits"
        assert Path(saved.workspace_root).resolve() == ws.resolve()
        assert saved.turns == 1
        assert saved.requests >= 1
        assert "sk-1234567890abcdefghij" not in saved.title
        assert "[REDACTED]" in saved.title

        restored_msgs = deserialize_messages(saved.conversation_json)
        assert len(restored_msgs) >= 2

        # Banner showed the session id
        assert "tui-save0001" in buf.getvalue()
        # Lock released cleanly on exit
        assert mgr.is_in_use("tui-save0001") is False
    finally:
        mgr.close()


def test_tui_clear_keeps_old_session_and_starts_new_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )
    monkeypatch.setattr(
        "maverick_harness.tui.app.PromptSession",
        lambda: _FakePromptSession(
            [
                "First session prompt",
                "/clear",
                "Second session prompt",
                "/exit",
            ]
        ),
    )

    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            workspace_root=ws,
            policy=PermissionPolicy(mode="supervised", workspace_root=ws),
        )
        runner = HarnessRunner(agent)
        console = Console(file=StringIO(), force_terminal=False, width=140)
        asyncio.run(
            run_tui(
                runner,
                console=console,
                session_manager=mgr,
                session_id="tui-first001",
            )
        )

        all_ws = mgr.list_for_workspace(ws)
        assert len(all_ws) == 2
        ids = {s.session_id for s in all_ws}
        assert "tui-first001" in ids
        first = mgr.get_session("tui-first001")
        assert first is not None
        assert first.title == "First session prompt"
        assert first.turns == 1
        other = next(s for s in all_ws if s.session_id != "tui-first001")
        assert other.title == "Second session prompt"
        assert other.turns == 1
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# Phase 2 & 3: Continue, resume, prefix lookup, locks, /sessions, /resume, CLI
# ---------------------------------------------------------------------------


def test_continue_picks_newest_in_folder_and_prefix_errors(tmp_path: Path) -> None:
    ws_a = tmp_path / "folder_a"
    ws_b = tmp_path / "folder_b"
    ws_a.mkdir()
    ws_b.mkdir()

    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        _seed_terminal_session(
            mgr, session_id="tui-aaaa1111", workspace_root=ws_a, title="Older A"
        )
        time.sleep(0.02)
        _seed_terminal_session(
            mgr, session_id="tui-aaaa2222", workspace_root=ws_a, title="Newer A"
        )
        time.sleep(0.02)
        _seed_terminal_session(
            mgr, session_id="tui-bbbb9999", workspace_root=ws_b, title="Other B"
        )

        latest_a = mgr.latest_for_workspace(ws_a)
        assert latest_a is not None
        assert latest_a.session_id == "tui-aaaa2222"

        # Unique prefix works
        assert (
            mgr.resolve_session("tui-aaaa1", workspace_root=ws_a).session_id
            == "tui-aaaa1111"
        )

        # Ambiguous prefix raises SessionLookupError(kind="ambiguous")
        with pytest.raises(SessionLookupError) as amb:
            mgr.resolve_session("tui-aaaa", workspace_root=ws_a)
        assert amb.value.kind == "ambiguous"

        # Unknown id (or id from another folder) raises not_found
        with pytest.raises(SessionLookupError) as nf:
            mgr.resolve_session("tui-bbbb", workspace_root=ws_a)
        assert nf.value.kind == "not_found"
    finally:
        mgr.close()


def test_session_lock_refuses_second_terminal(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        _seed_terminal_session(mgr, session_id="tui-lock0001", workspace_root=ws)
        with mgr.acquire_lock("tui-lock0001"):
            assert mgr.is_in_use("tui-lock0001") is True
            with pytest.raises(
                SessionInUseError, match="currently open in another terminal"
            ):
                mgr.acquire_lock("tui-lock0001")
            with pytest.raises(SessionInUseError, match="currently in use"):
                mgr.delete_session("tui-lock0001")
        assert mgr.is_in_use("tui-lock0001") is False
        assert mgr.delete_session("tui-lock0001") is True
    finally:
        mgr.close()


def test_tui_sessions_command_and_resume_by_number_switches_and_sees_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )

    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        _seed_terminal_session(
            mgr,
            session_id="tui-old00001",
            workspace_root=ws_a,
            title="Alpha investigation",
            prompt_text="Remember secret-code-42",
            reply_text="Got secret-code-42",
            permission_mode="full_access",
            include_thinking=True,
            model_spec="anthropic:claude-sonnet-4-6",
        )
        _seed_terminal_session(
            mgr,
            session_id="tui-other001",
            workspace_root=ws_b,
            title="Other folder session",
        )

        # Start a new session in ws_a, send a turn, run /sessions, then /resume 2 (Alpha), then send a follow-up turn
        monkeypatch.setattr(
            "maverick_harness.tui.app.PromptSession",
            lambda: _FakePromptSession(
                [
                    "Current session turn",
                    "/sessions",
                    "/status",
                    "/resume 2",
                    "What was the code?",
                    "/exit",
                ]
            ),
        )

        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            workspace_root=ws_a,
            policy=PermissionPolicy(
                mode="supervised",
                workspace_root=ws_a,
                allowed_tools={"web_fetch"},
            ),
        )
        runner = HarnessRunner(agent)
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=160)
        asyncio.run(
            run_tui(
                runner,
                console=console,
                session_manager=mgr,
                session_id="tui-cur00001",
            )
        )

        rendered = buf.getvalue()
        rendered_flat = " ".join(rendered.split())
        # /sessions lists only ws_a, never ws_b
        assert "Alpha investigation" in rendered
        assert "Other folder session" not in rendered
        # /status showed the active session id
        assert "tui-cur00001" in rendered
        # After /resume 2, model saw earlier prompt "Remember secret-code-42"
        assert "Remember secret-code-42" in rendered
        # Safe restore: full_access reset to supervised, allowed_tools cleared, ThinkingPart sanitized
        assert runner.agent.policy.mode == "supervised"
        assert runner.agent.policy.allowed_tools == set()
        assert "mode: supervised" in rendered_flat
        assert "sanitized 1 provider part" in rendered_flat
        assert "permission mode reset to supervised" in rendered_flat
        # Hard floor still asks
        floor_res = runner.agent.policy.evaluate_detailed(
            "write_file", {"path": ".maverick/mcp.json", "content": "{}"}
        )
        assert floor_res.decision is Decision.ASK
        assert floor_res.once_only is True

        # Current session was saved before switching
        cur_saved = mgr.get_session("tui-cur00001")
        assert cur_saved is not None
        assert cur_saved.turns == 1
        # Resumed session now has 2 turns
        alpha_saved = mgr.get_session("tui-old00001")
        assert alpha_saved is not None
        assert alpha_saved.turns == 2
    finally:
        mgr.close()


def test_cli_headless_continue_saves_while_plain_prompt_saves_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.chdir(ws)
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )
    monkeypatch.setattr(
        "maverick_harness.cli.check_ollama_model_ready", lambda _m: None
    )
    monkeypatch.setattr(
        "maverick_harness.cli.check_ollama_context_mismatch", lambda _m, **_kw: None
    )

    runner = CliRunner()

    # 1. Plain --prompt saves NOTHING to tui_sessions.db
    res_plain = runner.invoke(
        main,
        [
            "--model",
            "openai:gpt-4o",
            "--no-trace",
            "--no-mcp",
            "--prompt",
            "One-off question",
        ],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert "One-off question" in res_plain.output
    assert not default_tui_sessions_db_path().exists()

    # 2. Seed a session (with full_access and ThinkingPart) and run --continue --prompt
    mgr = TuiSessionManager()
    try:
        _seed_terminal_session(
            mgr,
            session_id="tui-head0001",
            workspace_root=ws,
            title="Headless base",
            model_spec="anthropic:claude-sonnet-4-6",
            permission_mode="full_access",
            prompt_text="Prior fact DELTA-7",
            reply_text="Stored DELTA-7",
            include_thinking=True,
        )
    finally:
        mgr.close()

    res_cont = runner.invoke(
        main,
        [
            "--continue",
            "--model",
            "openai:gpt-4o",
            "--no-trace",
            "--no-mcp",
            "--prompt",
            "Follow up now",
        ],
    )
    assert res_cont.exit_code == 0, res_cont.output
    # Scripted model saw earlier message from resumed session
    assert "Prior fact DELTA-7" in res_cont.output
    assert "Follow up now" in res_cont.output

    mgr2 = TuiSessionManager()
    try:
        updated = mgr2.get_session("tui-head0001")
        assert updated is not None
        assert updated.turns == 2
        assert updated.model_spec == "openai:gpt-4o"
        # full_access was NOT restored since user did not pass --auto-approve
        assert updated.permission_mode == "supervised"
        # ThinkingPart was stripped during cross-model resume
        msgs = deserialize_messages(updated.conversation_json)
        for m in msgs:
            if isinstance(m, ModelResponse):
                assert not any(isinstance(p, ThinkingPart) for p in m.parts)
    finally:
        mgr2.close()

    # 3. CLI `mel sessions list`, `mel doctor`, and `mel sessions delete`
    res_list = runner.invoke(main, ["sessions", "list"])
    assert res_list.exit_code == 0, res_list.output
    assert "tui-head0001" in res_list.output

    doc_buf = StringIO()
    doc_console = Console(file=doc_buf, force_terminal=False, width=140)
    with patch("maverick_harness.cli.detect_local_ollama_models", return_value=[]):
        _run_doctor(doc_console, mcp_enabled=False)
    assert "Terminal sessions" in doc_buf.getvalue()
    assert "1 saved" in doc_buf.getvalue()

    res_del = runner.invoke(main, ["sessions", "delete", "tui-head"])
    assert res_del.exit_code == 0, res_del.output
    assert "Deleted terminal session: tui-head0001" in res_del.output


def test_cli_resume_refuses_locked_session_and_unknown_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.chdir(ws)

    mgr = TuiSessionManager()
    try:
        _seed_terminal_session(mgr, session_id="tui-busy0001", workspace_root=ws)
        runner = CliRunner()
        res_nf = runner.invoke(
            main, ["--resume", "does-not-exist", "--prompt", "hi", "--no-mcp"]
        )
        assert res_nf.exit_code == 1
        assert "No saved terminal session" in res_nf.output

        with mgr.acquire_lock("tui-busy0001"):
            res_busy = runner.invoke(
                main, ["--resume", "tui-busy0001", "--prompt", "hi", "--no-mcp"]
            )
            assert res_busy.exit_code == 1
            assert "currently open in another terminal" in res_busy.output
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# Phase 4: Web API (/api/terminal-sessions)
# ---------------------------------------------------------------------------


def test_web_api_terminal_sessions_list_open_delete_auth_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws_main"
    ws_other = tmp_path / "ws_other"
    ws.mkdir()
    ws_other.mkdir()
    tui_db = tmp_path / "tui_sessions.db"

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )

    mgr = TuiSessionManager(tui_db)
    try:
        _seed_terminal_session(
            mgr,
            session_id="tui-web00001",
            workspace_root=ws,
            title="Web openable session",
            model_spec="anthropic:claude-sonnet-4-6",
            permission_mode="full_access",
            prompt_text="Remember OMEGA-88",
            reply_text="Noted OMEGA-88",
            include_thinking=True,
        )
        _seed_terminal_session(
            mgr,
            session_id="tui-web00002",
            workspace_root=ws_other,
            title="Other workspace session",
        )

        app = create_app(
            default_workspace_root=ws,
            default_model="openai:gpt-4o",
            sessions_db_path=tmp_path / "web_sessions.db",
            tui_sessions_db_path=tui_db,
            api_token="secret-web-token",
            mcp_enabled=False,
        )
        headers = {"Authorization": "Bearer secret-web-token"}

        async def _run() -> None:
            try:
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://127.0.0.1:8420",
                    ) as client,
                ):
                    # 1. Missing Bearer token -> 401
                    r_unauth = await client.get("/api/terminal-sessions")
                    assert r_unauth.status_code == 401

                    # 2. List shows ONLY this workspace and NO conversation_json/history
                    r_list = await client.get("/api/terminal-sessions", headers=headers)
                    assert r_list.status_code == 200
                    rows = r_list.json()
                    assert len(rows) == 1
                    assert rows[0]["session_id"] == "tui-web00001"
                    assert rows[0]["in_use"] is False
                    assert "conversation_json" not in rows[0]
                    assert "messages" not in rows[0]

                    # 3. Hold lock: in_use=True, DELETE -> 409, POST /open STILL works!
                    with mgr.acquire_lock("tui-web00001"):
                        r_list_busy = await client.get(
                            "/api/terminal-sessions", headers=headers
                        )
                        assert r_list_busy.json()[0]["in_use"] is True

                        r_del_busy = await client.delete(
                            "/api/terminal-sessions/tui-web00001", headers=headers
                        )
                        assert r_del_busy.status_code == 409

                        # Open copy with a different model -> triggers sanitize + safe-restore!
                        r_open = await client.post(
                            "/api/terminal-sessions/tui-web00001/open",
                            json={"model_spec": "openai:gpt-4o"},
                            headers=headers,
                        )
                        assert r_open.status_code == 200, r_open.text
                        opened = r_open.json()
                        assert opened["session_id"] != "tui-web00001"
                        assert opened["title"] == "Web openable session"
                        assert opened["permission_mode"] == "supervised"
                        assert opened["auto_approve"] is False
                        assert opened["stripped_parts"] == 1

                        # Events include earlier conversation
                        r_evs = await client.get(
                            f"/api/sessions/{opened['session_id']}/events",
                            headers=headers,
                        )
                        assert r_evs.status_code == 200
                        evs = r_evs.json()
                        assert any(
                            e.get("event_type") == "TurnStarted"
                            and "OMEGA-88" in e.get("prompt", "")
                            for e in evs
                        )
                        assert any(
                            e.get("event_type") == "AssistantReply"
                            and "OMEGA-88" in e.get("text", "")
                            for e in evs
                        )

                        # Policy on opened Web UI session has empty allowed_tools and supervised mode
                        r_pol = await client.get(
                            f"/api/sessions/{opened['session_id']}/policy",
                            headers=headers,
                        )
                        assert r_pol.status_code == 200
                        assert r_pol.json()["mode"] == "supervised"
                        assert r_pol.json()["allowed_tools"] == []

                    # Terminal original is completely unchanged
                    orig = mgr.get_session("tui-web00001")
                    assert orig is not None
                    assert orig.permission_mode == "full_access"
                    assert orig.model_spec == "anthropic:claude-sonnet-4-6"

                    # 4. Now unlocked -> DELETE succeeds
                    r_del = await client.delete(
                        "/api/terminal-sessions/tui-web00001", headers=headers
                    )
                    assert r_del.status_code == 200
                    assert mgr.get_session("tui-web00001") is None
            finally:
                app.state.session_store.close()

        asyncio.run(_run())
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# Phase 5: Zed ACP (list_sessions, load_session copy & dedupe, safety)
# ---------------------------------------------------------------------------


def test_zed_acp_lists_and_loads_terminal_sessions_without_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_a = tmp_path / "zed_ws_a"
    ws_b = tmp_path / "zed_ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    tui_db = tmp_path / "tui_sessions.db"
    acp_db = tmp_path / "acp_sessions.db"

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )

    mgr = TuiSessionManager(tui_db)
    try:
        orig_seed = _seed_terminal_session(
            mgr,
            session_id="tui-zed00001",
            workspace_root=ws_a,
            title="Debug Zed integration",
            model_spec="anthropic:claude-sonnet-4-6",
            permission_mode="full_access",
            prompt_text="Remember ZED-TOKEN-5",
            reply_text="Acknowledged ZED-TOKEN-5",
            include_thinking=True,
        )
        _seed_terminal_session(
            mgr,
            session_id="tui-zed00002",
            workspace_root=ws_b,
            title="Other repo thread",
        )

        updates: list[tuple[str, Any]] = []

        class _FakeConn:
            async def session_update(self, session_id: str, update: Any) -> None:
                updates.append((session_id, update))

        # Force fallback to openai:gpt-4o so we also verify cross-model history sanitization in Zed!
        def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
            if kwargs.get("model_spec") == "anthropic:claude-sonnet-4-6":
                raise RuntimeError("Missing ANTHROPIC_API_KEY")
            return CodingAgent(
                model_spec=kwargs.get("model_spec", "openai:gpt-4o"),
                agent_name=agent_name,
                policy=kwargs.get("policy"),
                approver=kwargs.get("approver"),
                sandbox=kwargs.get("sandbox"),
                workspace_root=kwargs.get("workspace_root"),
            )

        acp_agent = MelAcpAgent(
            default_model="openai:gpt-4o",
            agent_builder=_builder,
            acp_db_path=acp_db,
            tui_sessions_db_path=tui_db,
            mcp_enabled=False,
        )
        acp_agent.on_connect(_FakeConn())  # type: ignore[arg-type]

        async def _run() -> None:
            try:
                # 1. session/list for ws_a shows terminal session marked [terminal], not ws_b
                listed_before = await acp_agent.list_sessions(cwd=str(ws_a))
                assert len(listed_before.sessions) == 1
                assert listed_before.sessions[0].session_id == "tui-zed00001"
                assert (
                    listed_before.sessions[0].title
                    == "[terminal] Debug Zed integration"
                )

                # 2. load_session copies into acp_sessions.db and replays history
                await acp_agent.load_session(cwd=str(ws_a), session_id="tui-zed00001")

                replayed_texts = [
                    getattr(getattr(u, "content", None), "text", "")
                    for sid, u in updates
                    if sid == "tui-zed00001"
                ]
                assert any("ZED-TOKEN-5" in t for t in replayed_texts)
                assert any("Acknowledged ZED-TOKEN-5" in t for t in replayed_texts)

                # Safety: supervised mode, empty allow lists, hard floor asks, ThinkingPart stripped
                live = acp_agent._sessions["tui-zed00001"]
                assert live.runner.agent.policy.mode == "supervised"
                assert live.runner.agent.policy.allowed_tools == set()
                assert live.always_allowed_tools == set()
                floor_res = live.runner.agent.policy.evaluate_detailed(
                    "write_file", {"path": ".maverick/mcp.json", "content": "{}"}
                )
                assert floor_res.decision is Decision.ASK
                assert floor_res.once_only is True
                for m in live.runner.agent.message_history:
                    if isinstance(m, ModelResponse):
                        assert not any(isinstance(p, ThinkingPart) for p in m.parts)

                # 3. Subsequent session/list shows the Zed copy ONCE (no [terminal] duplicate)
                listed_after = await acp_agent.list_sessions(cwd=str(ws_a))
                assert len(listed_after.sessions) == 1
                assert listed_after.sessions[0].session_id == "tui-zed00001"
                assert listed_after.sessions[0].title == "Debug Zed integration"

                # 4. Terminal original in tui_sessions.db is completely unchanged
                after_orig = mgr.get_session("tui-zed00001")
                assert after_orig is not None
                assert after_orig.updated_at == orig_seed.updated_at
                assert after_orig.permission_mode == "full_access"
                assert after_orig.model_spec == "anthropic:claude-sonnet-4-6"
            finally:
                await acp_agent.close_all()

        asyncio.run(_run())
    finally:
        mgr.close()


def test_safe_restore_mode_and_restore_history_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert safe_restore_mode("full_access", None) == "supervised"
    assert safe_restore_mode("full_access", "full_access") == "full_access"
    assert safe_restore_mode("auto_edits", None) == "auto_edits"
    assert safe_restore_mode("supervised", None) == "supervised"

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )
    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        stored = _seed_terminal_session(
            mgr,
            session_id="tui-unit0001",
            workspace_root=tmp_path,
            model_spec="anthropic:claude-sonnet-4-6",
            include_thinking=True,
        )
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            workspace_root=tmp_path,
            policy=PermissionPolicy(
                mode="supervised",
                workspace_root=tmp_path,
                allowed_tools={"web_fetch", "web_search"},
            ),
        )
        stripped = restore_history_onto_agent(agent, stored)
        assert stripped == 1
        assert agent.policy.allowed_tools == set()
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# Review follow-ups F25–F28
# ---------------------------------------------------------------------------


def test_f25_banner_and_resume_show_restored_permission_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F25: Both the TUI banner and /resume line show the active/restored permission mode."""
    ws = tmp_path / "proj"
    ws.mkdir()
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )

    mgr = TuiSessionManager(tmp_path / "tui_sessions.db")
    try:
        auto_rec = _seed_terminal_session(
            mgr,
            session_id="tui-auto0001",
            workspace_root=ws,
            title="Auto-edits session",
            permission_mode="auto_edits",
        )
        _seed_terminal_session(
            mgr,
            session_id="tui-auto0002",
            workspace_root=ws,
            title="Second auto-edits session",
            permission_mode="auto_edits",
        )

        monkeypatch.setattr(
            "maverick_harness.tui.app.PromptSession",
            lambda: _FakePromptSession(["/resume tui-auto0002", "/exit"]),
        )

        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            workspace_root=ws,
            policy=PermissionPolicy(mode="auto_edits", workspace_root=ws),
        )
        runner = HarnessRunner(agent)
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=160)
        asyncio.run(
            run_tui(
                runner,
                console=console,
                session_manager=mgr,
                initial_session=auto_rec,
            )
        )
        rendered = buf.getvalue()
        # Banner shows auto_edits explicitly
        assert "auto_edits" in rendered
        # /resume line also prints mode: auto_edits
        assert "mode: auto_edits" in rendered
    finally:
        mgr.close()


def test_f26_damaged_session_gives_clear_error_in_cli_tui_web_and_acp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F26: Broken conversation JSON prints a clear delete hint instead of a raw pydantic error."""
    import acp

    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.chdir(ws)

    mgr = TuiSessionManager()
    try:
        broken = StoredSession(
            session_id="tui-bad00001",
            title="Corrupted session",
            agent_name="build",
            model_spec="openai:gpt-4o",
            sandbox_type="local",
            workspace_root=str(ws.resolve()),
            permission_mode="supervised",
            turns=1,
            conversation_json="{not valid json!!!",
        )
        mgr.save_session(broken)

        expected = (
            "Saved session tui-bad00001 is damaged; "
            "delete it with mel sessions delete tui-bad00001."
        )

        # 1. CLI --continue
        cli_runner = CliRunner()
        res_cli = cli_runner.invoke(main, ["--continue", "--no-mcp"])
        assert res_cli.exit_code == 1
        assert expected in res_cli.output

        # 2. TUI /resume keeps user in current session and prints clear error
        monkeypatch.setattr(
            "maverick_harness.agent.loop.create_model",
            lambda _spec: _echo_history_model(),
        )
        monkeypatch.setattr(
            "maverick_harness.tui.app.PromptSession",
            lambda: _FakePromptSession(["/resume tui-bad00001", "/exit"]),
        )
        agent = CodingAgent(
            model_spec="openai:gpt-4o",
            workspace_root=ws,
            policy=PermissionPolicy(mode="supervised", workspace_root=ws),
        )
        buf = StringIO()
        asyncio.run(
            run_tui(
                HarnessRunner(agent),
                console=Console(file=buf, force_terminal=False, width=160),
                session_manager=mgr,
                session_id="tui-good0001",
            )
        )
        assert expected in buf.getvalue()

        # 3. Web UI POST /api/terminal-sessions/{id}/open returns 400 with clear message
        app = create_app(
            default_workspace_root=ws,
            default_model="openai:gpt-4o",
            sessions_db_path=tmp_path / "web.db",
            tui_sessions_db_path=mgr.db_path,
            api_token="tok-f26",
            mcp_enabled=False,
        )

        async def _check_web() -> None:
            try:
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://127.0.0.1:8420",
                        headers={"Authorization": "Bearer tok-f26"},
                    ) as client,
                ):
                    r = await client.post("/api/terminal-sessions/tui-bad00001/open")
                    assert r.status_code == 400
                    assert expected in r.json()["detail"]
            finally:
                app.state.session_store.close()

        asyncio.run(_check_web())

        # 4. Zed ACP load_session raises RequestError with clear message
        acp_agent = MelAcpAgent(
            default_model="openai:gpt-4o",
            acp_db_path=tmp_path / "acp.db",
            tui_sessions_db_path=mgr.db_path,
            mcp_enabled=False,
        )

        async def _check_acp() -> None:
            try:
                with pytest.raises(acp.RequestError) as exc_info:
                    await acp_agent.load_session(cwd=str(ws), session_id="tui-bad00001")
                assert expected in str(exc_info.value.data)
            finally:
                await acp_agent.close_all()

        asyncio.run(_check_acp())
    finally:
        mgr.close()


def test_f27_web_open_uses_saved_docker_sandbox_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F27: Opening a Docker-sandboxed terminal session in Web UI uses DockerSandbox, not LocalSandbox."""
    ws = tmp_path / "ws_docker"
    ws.mkdir()
    tui_db = tmp_path / "tui_sessions.db"

    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: _echo_history_model(),
    )

    docker_calls: list[Path] = []

    class _FakeDockerSandbox:
        name = "docker"

        def __init__(self, *, workspace_root: Path, **_kwargs: Any) -> None:
            self.workspace_root = workspace_root
            docker_calls.append(workspace_root)

        def run(self, command: str, timeout_seconds: int = 30) -> Any:
            raise AssertionError("not called")

        def close(self) -> None:
            pass

    monkeypatch.setattr("maverick_harness.server.app.DockerSandbox", _FakeDockerSandbox)

    mgr = TuiSessionManager(tui_db)
    try:
        rec = _seed_terminal_session(
            mgr,
            session_id="tui-dock0001",
            workspace_root=ws,
            title="Docker session",
        )
        rec.sandbox_type = "docker"
        mgr.save_session(rec)

        app = create_app(
            default_workspace_root=ws,
            default_model="openai:gpt-4o",
            sessions_db_path=tmp_path / "web.db",
            tui_sessions_db_path=tui_db,
            api_token="tok-f27",
            mcp_enabled=False,
        )

        async def _run() -> None:
            try:
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://127.0.0.1:8420",
                        headers={"Authorization": "Bearer tok-f27"},
                    ) as client,
                ):
                    r = await client.post("/api/terminal-sessions/tui-dock0001/open")
                    assert r.status_code == 200, r.text
                    body = r.json()
                    assert body["sandbox"] == "docker"
                    assert docker_calls == [ws.resolve()]
            finally:
                app.state.session_store.close()

        asyncio.run(_run())
    finally:
        mgr.close()


def test_f28_zed_acp_refuses_terminal_session_from_other_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F28: Zed ACP load_session rejects loading a terminal session belonging to another folder."""
    import acp

    ws_a = tmp_path / "folder_a"
    ws_b = tmp_path / "folder_b"
    ws_a.mkdir()
    ws_b.mkdir()
    tui_db = tmp_path / "tui_sessions.db"

    mgr = TuiSessionManager(tui_db)
    try:
        _seed_terminal_session(
            mgr,
            session_id="tui-other099",
            workspace_root=ws_b,
            title="Belongs to folder B",
        )

        acp_agent = MelAcpAgent(
            default_model="openai:gpt-4o",
            acp_db_path=tmp_path / "acp.db",
            tui_sessions_db_path=tui_db,
            mcp_enabled=False,
        )

        async def _run() -> None:
            try:
                with pytest.raises(acp.RequestError) as exc_info:
                    await acp_agent.load_session(
                        cwd=str(ws_a), session_id="tui-other099"
                    )
                # resource_not_found (-32002)
                assert exc_info.value.code == -32002
                # Must NOT have copied into acp_sessions.db
                assert acp_agent._store.get_session("tui-other099") is None
            finally:
                await acp_agent.close_all()

        asyncio.run(_run())
    finally:
        mgr.close()
