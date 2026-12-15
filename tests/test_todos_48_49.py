"""Tests for TODOs 48–49: ACP slash/config persistence, delete, 90-day pruning, key warnings."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import acp
import pytest
from acp import schema as s
from click.testing import CliRunner
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.acp.server import MelAcpAgent
from maverick_harness.cli import main as cli_main
from maverick_harness.store.sessions import SessionStore, StoredSession
from tests.test_acp import _RecordingClient, _wire_acp_pair


def _history_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    last_user = ""
    for m in reversed(messages):
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                    last_user = p.content
                    break
            if last_user:
                break
    if last_user == "history?":
        prior = [
            p.content
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart) and isinstance(p.content, str)
        ]
        return ModelResponse(parts=[TextPart(content="history:" + "|".join(prior))])
    return ModelResponse(parts=[TextPart(content=f"reply:{last_user}")])


# ---------------------------------------------------------------------------
# #48: ACP persistence after slash commands & config changes, delete, pruning
# ---------------------------------------------------------------------------


def test_48_clear_model_agent_delete_persist_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_48"
    ws.mkdir()
    db_path = tmp_path / "acp_48.db"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(
        "maverick_harness.agent.loop.create_model",
        lambda _spec: FunctionModel(_history_model),
    )

    async def _run() -> None:
        # 1. Start agent #1: advertise delete capability, run "hello", then /clear
        agent1 = MelAcpAgent(default_model="openai:gpt-6.1-terra", acp_db_path=db_path)
        client1 = _RecordingClient()
        c1, a1 = await _wire_acp_pair(agent1, client1)
        try:
            init = await c1.initialize(protocol_version=1)
            assert init.agent_capabilities is not None
            assert init.agent_capabilities.session_capabilities is not None
            assert init.agent_capabilities.session_capabilities.delete is not None

            # Session A: prompt "hello", then /clear
            sa = await c1.new_session(cwd=str(ws))
            await c1.prompt(
                session_id=sa.session_id,
                prompt=[s.TextContentBlock(type="text", text="hello")],
            )
            await c1.prompt(
                session_id=sa.session_id,
                prompt=[s.TextContentBlock(type="text", text="/clear")],
            )

            # Session B: switch model via /model
            sb = await c1.new_session(cwd=str(ws))
            await c1.prompt(
                session_id=sb.session_id,
                prompt=[s.TextContentBlock(type="text", text="/model openai:gpt-4.1")],
            )

            # Session C: switch agent via set_config_option("agent", sid, "plan")
            sc = await c1.new_session(cwd=str(ws))
            await c1.set_config_option(
                config_id="agent", session_id=sc.session_id, value="plan"
            )
        finally:
            await c1.close()
            await a1.close()
            await agent1.close_all()

        # 2. Restart with agent #2 on the same acp_db_path
        agent2 = MelAcpAgent(default_model="openai:gpt-6.1-terra", acp_db_path=db_path)
        client2 = _RecordingClient()
        c2, a2 = await _wire_acp_pair(agent2, client2)
        try:
            await c2.initialize(protocol_version=1)

            # Verify Session A (/clear): nothing replayed, "history?" finds no "hello"
            before_load_a = len(client2.updates)
            await c2.load_session(cwd=str(ws), session_id=sa.session_id, mcp_servers=[])
            replay_a = [
                u
                for _sid, u in client2.updates[before_load_a:]
                if isinstance(u, (s.UserMessageChunk, s.AgentMessageChunk))
            ]
            assert replay_a == []

            before_hist = len(client2.updates)
            await c2.prompt(
                session_id=sa.session_id,
                prompt=[s.TextContentBlock(type="text", text="history?")],
            )
            hist_texts = [
                u.content.text
                for _sid, u in client2.updates[before_hist:]
                if isinstance(u, s.AgentMessageChunk)
                and isinstance(u.content, s.TextContentBlock)
            ]
            assert any("history:history?" in t for t in hist_texts)
            assert not any("hello" in t for t in hist_texts)

            # Verify Session B (/model): model config option shows openai:gpt-4.1
            load_b = await c2.load_session(
                cwd=str(ws), session_id=sb.session_id, mcp_servers=[]
            )
            assert load_b is not None and load_b.config_options is not None
            model_opt = next(o for o in load_b.config_options if o.id == "model")
            assert model_opt.current_value == "openai:gpt-4.1"

            # Verify Session C (set_config_option agent=plan): agent_name is "plan"
            load_c = await c2.load_session(
                cwd=str(ws), session_id=sc.session_id, mcp_servers=[]
            )
            assert load_c is not None and load_c.config_options is not None
            agent_opt = next(o for o in load_c.config_options if o.id == "agent")
            assert agent_opt.current_value == "plan"
            assert agent2._sessions[sc.session_id].runner.agent.agent_name == "plan"

            # Verify delete_session removes from list_sessions and load_session -> resource_not_found
            await agent2.delete_session(sa.session_id)
            listed = await c2.list_sessions(cwd=str(ws))
            assert sa.session_id not in {item.session_id for item in listed.sessions}
            with pytest.raises(acp.RequestError):
                await c2.load_session(
                    cwd=str(ws), session_id=sa.session_id, mcp_servers=[]
                )

            # Deleting a nonexistent session succeeds harmlessly
            del_missing = await agent2.delete_session("acp-nonexistent")
            assert isinstance(del_missing, s.DeleteSessionResponse)
        finally:
            await c2.close()
            await a2.close()
            await agent2.close_all()

    asyncio.run(_run())


def test_48_prunes_threads_older_than_90_days(tmp_path: Path) -> None:
    ws = tmp_path / "ws_prune"
    ws.mkdir()
    db_path = tmp_path / "acp_prune.db"

    store = SessionStore(db_path=db_path, exclusive_lock=False)
    try:
        store.save_session(
            StoredSession(
                session_id="acp-old-100d",
                title="Old thread",
                agent_name="build",
                model_spec="openai:gpt-6.1-terra",
                sandbox_type="local",
                workspace_root=str(ws),
            )
        )
        store.save_session(
            StoredSession(
                session_id="acp-recent-1d",
                title="Yesterday thread",
                agent_name="build",
                model_spec="openai:gpt-6.1-terra",
                sandbox_type="local",
                workspace_root=str(ws),
            )
        )
        old_ts = (datetime.now(UTC) - timedelta(days=100)).isoformat()
        recent_ts = (datetime.now(UTC) - timedelta(days=1)).isoformat()
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "UPDATE sessions SET created_at = ?, updated_at = ? WHERE session_id = ?",
                (old_ts, old_ts, "acp-old-100d"),
            )
            conn.execute(
                "UPDATE sessions SET created_at = ?, updated_at = ? WHERE session_id = ?",
                (recent_ts, recent_ts, "acp-recent-1d"),
            )
    finally:
        store.close()

    agent = MelAcpAgent(acp_db_path=db_path)
    try:
        listed = asyncio.run(agent.list_sessions())
        ids = [item.session_id for item in listed.sessions]
        assert "acp-old-100d" not in ids
        assert "acp-recent-1d" in ids
    finally:
        asyncio.run(agent.close_all())


# ---------------------------------------------------------------------------
# #49: Missing-key warning only when Mel picked the model or explicit paid key missing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cli_args", "env_keys", "expected_substr"),
    [
        (["acp"], {}, "No API keys found"),
        (["acp", "--model", "ollama:qwen3.5"], {}, None),
        (
            ["acp", "--model", "anthropic:claude-opus-5-5"],
            {},
            "ANTHROPIC_API_KEY isn't set",
        ),
        (
            ["acp", "--model", "anthropic:claude-opus-5-5"],
            {"ANTHROPIC_API_KEY": "sk-ant-test"},
            None,
        ),
    ],
)
def test_49_acp_missing_key_notice_rules(
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    env_keys: dict[str, str],
    expected_substr: str | None,
) -> None:
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env_keys.items():
        monkeypatch.setenv(k, v)

    monkeypatch.setattr("maverick_harness.cli.load_harness_env", lambda: None)
    monkeypatch.setattr(
        "maverick_harness.cli.detect_local_ollama_models",
        lambda: ["qwen3.5:4b"],
    )

    recorded: list[str | None] = []

    async def _fake_run_acp_stdio(**kwargs: Any) -> None:
        recorded.append(kwargs.get("startup_notice"))

    monkeypatch.setattr(
        "maverick_harness.acp.server.run_acp_stdio", _fake_run_acp_stdio
    )

    runner = CliRunner()
    res = runner.invoke(cli_main, cli_args)
    assert res.exit_code == 0, res.output
    assert len(recorded) == 1
    if expected_substr is None:
        assert recorded[0] is None
    else:
        assert recorded[0] is not None
        assert expected_substr in recorded[0]
