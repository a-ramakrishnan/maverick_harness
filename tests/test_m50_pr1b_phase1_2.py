"""Tests for M50 PR 1B Phases 1 & 2: live & saved thinking, and live command output."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingPart,
    DeltaToolCall,
    FunctionModel,
)

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.routing import ModelsConfig
from maverick_harness.context.compaction import (
    StreamingSecretRedactor,
    redact_secrets,
)
from maverick_harness.harness.events import (
    AssistantThinking,
    AssistantThinkingDelta,
    LiveThinkingReset,
    ToolOutputDelta,
    TurnStage,
)
from maverick_harness.harness.runner import HarnessRunner
from maverick_harness.permissions.gate import ACTIVE_TOOL_OUTPUT_CALLBACK
from maverick_harness.permissions.policy import PermissionPolicy
from maverick_harness.sandbox.docker import DockerSandbox
from maverick_harness.sandbox.local import LocalSandbox
from maverick_harness.server.app import MAX_LIVE_OUTPUT_TAIL_CHARS, create_app
from maverick_harness.store.sessions import (
    SCHEMA_VERSION,
    SessionStore,
    StoredSession,
)

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"],
        cwd=repo,
        env=_GIT_ENV,
        check=True,
    )


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
    return out


def _make_client(
    tmp_path: Path,
    repo: Path,
    *,
    live_text_flush_seconds: float = 0.01,
    live_output_flush_seconds: float = 0.01,
    thinking_quiet_seconds: float = 2.0,
) -> tuple[TestClient, dict[str, str], Path]:
    db_path = tmp_path / "sessions.db"
    app = create_app(
        default_workspace_root=repo,
        api_token="m50-pr1b-tok",
        sessions_db_path=db_path,
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        allow_api_auto_approve=True,
        mcp_enabled=False,
        live_text_flush_seconds=live_text_flush_seconds,
        live_output_flush_seconds=live_output_flush_seconds,
        thinking_quiet_seconds=thinking_quiet_seconds,
    )
    return (
        TestClient(app, base_url="http://127.0.0.1:8000"),
        {"Authorization": "Bearer m50-pr1b-tok"},
        db_path,
    )


def _create_session(client: TestClient, headers: dict[str, str]) -> str:
    resp = client.post(
        "/api/sessions",
        json={"permission_mode": "full_access", "auto_approve": True},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["session_id"])


def _install_fake_docker_cli(tmp_path: Path, workspace: Path) -> Path:
    bin_dir = tmp_path / "fake_docker_bin"
    bin_dir.mkdir(exist_ok=True)
    docker_bin = bin_dir / "docker"
    docker_bin.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        f"WORKSPACE = {str(workspace)!r}\n"
        "args = sys.argv[1:]\n"
        "if not args:\n"
        "    sys.exit(1)\n"
        "sub = args[0]\n"
        "if sub == 'info':\n"
        "    sys.exit(0)\n"
        "if sub == 'run':\n"
        "    print('fake-container-pr1b')\n"
        "    sys.exit(0)\n"
        "if sub == 'rm':\n"
        "    sys.exit(0)\n"
        "if sub == 'exec':\n"
        "    i = 1\n"
        "    cwd = WORKSPACE\n"
        "    env = os.environ.copy()\n"
        "    while i < len(args) and args[i].startswith('-'):\n"
        "        flag = args[i]\n"
        "        if flag == '-w' and i + 1 < len(args):\n"
        "            rel = args[i + 1].removeprefix('/workspace').lstrip('/')\n"
        "            cwd = os.path.join(WORKSPACE, rel) if rel else WORKSPACE\n"
        "            i += 2\n"
        "        elif flag == '-e' and i + 1 < len(args):\n"
        "            kv = args[i + 1]\n"
        "            if '=' in kv:\n"
        "                k, v = kv.split('=', 1)\n"
        "                env[k] = v\n"
        "            i += 2\n"
        "        else:\n"
        "            i += 1\n"
        "    cmd_argv = args[i + 1 :]\n"
        "    proc = subprocess.run(cmd_argv, cwd=cwd, env=env)\n"
        "    sys.exit(proc.returncode)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    docker_bin.chmod(0o755)
    return bin_dir


# ---------------------------------------------------------------------------
# Phase 1: live and saved thinking (engine + server)
# ---------------------------------------------------------------------------


def test_phase1_thinking_streams_equals_saved_reloads_in_order_and_legacy_unchanged(
    tmp_path: Path,
) -> None:
    """Thinking streams in pieces, matches saved thinking, reloads in order, and hides from legacy clients."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    step = [0]

    async def stream_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        step[0] += 1
        if step[0] == 1:
            yield {0: DeltaThinkingPart(content="First I will ")}
            await asyncio.sleep(0.03)
            yield {0: DeltaThinkingPart(content="read app.py to check x.")}
            await asyncio.sleep(0.02)
            yield {
                1: DeltaToolCall(
                    name="read_file",
                    json_args='{"path": "app.py"}',
                    tool_call_id="call_read_1",
                )
            }
        else:
            yield {0: DeltaThinkingPart(content="Now I know x is 1, ")}
            await asyncio.sleep(0.03)
            yield {0: DeltaThinkingPart(content="so I can reply clearly.")}
            await asyncio.sleep(0.02)
            yield "The value of x is 1."

    client, headers, db_path = _make_client(
        tmp_path, repo, live_text_flush_seconds=0.01
    )
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=stream_model),
    ):
        # 1. Opt-in live client
        sid_live = _create_session(client, headers)
        resp = client.post(
            f"/api/sessions/{sid_live}/turns",
            json={"prompt": "Inspect app.py", "include_live": True},
            headers=headers,
        )
        assert resp.status_code == 200
        live_events = _parse_sse_events(resp.text)

        # Live thinking deltas arrived in multiple pieces
        t_deltas = [
            e for e in live_events if e.get("event_type") == "AssistantThinkingDelta"
        ]
        assert len(t_deltas) >= 2
        req1_live = "".join(e["text"] for e in t_deltas if e.get("request_index") == 1)
        req2_live = "".join(e["text"] for e in t_deltas if e.get("request_index") == 2)
        assert req1_live == "First I will read app.py to check x."
        assert req2_live == "Now I know x is 1, so I can reply clearly."

        # AssistantThinking live notifications match persisted thinking
        t_saved_live = [
            e for e in live_events if e.get("event_type") == "AssistantThinking"
        ]
        assert len(t_saved_live) == 2

        # Reload via REST: saved thinking is in its own endpoint, NOT in /events
        events_resp = client.get(f"/api/sessions/{sid_live}/events", headers=headers)
        assert events_resp.status_code == 200
        saved_events = events_resp.json()
        saved_event_types = {e["event_type"] for e in saved_events}
        assert "AssistantThinkingDelta" not in saved_event_types
        assert "AssistantThinking" not in saved_event_types
        assert "LiveThinkingReset" not in saved_event_types

        thinking_resp = client.get(
            f"/api/sessions/{sid_live}/thinking", headers=headers
        )
        assert thinking_resp.status_code == 200
        saved_thinking = thinking_resp.json()
        assert len(saved_thinking) == 2
        assert saved_thinking[0]["text"] == req1_live
        assert saved_thinking[1]["text"] == req2_live
        assert saved_thinking[0]["duration_ms"] >= 0
        assert saved_thinking[1]["duration_ms"] >= 0

        # Verify exact after_seq placement:
        # req 1 thinking is after TurnStarted and before ToolCallStarted
        # req 2 thinking is after ToolCallFinished and before AssistantReply
        seq_by_type = {e["event_type"]: e["seq"] for e in saved_events}
        assert saved_thinking[0]["after_seq"] >= seq_by_type["TurnStarted"]
        assert saved_thinking[0]["after_seq"] < seq_by_type["ToolCallStarted"]
        assert saved_thinking[1]["after_seq"] >= seq_by_type["ToolCallFinished"]
        assert saved_thinking[1]["after_seq"] < seq_by_type["AssistantReply"]

        # 2. Legacy client (include_live omitted / False) gets ZERO thinking or live events
        step[0] = 0
        sid_legacy = _create_session(client, headers)
        resp_legacy = client.post(
            f"/api/sessions/{sid_legacy}/turns",
            json={"prompt": "Inspect app.py"},
            headers=headers,
        )
        assert resp_legacy.status_code == 200
        legacy_events = _parse_sse_events(resp_legacy.text)
        legacy_types = {e.get("event_type") for e in legacy_events}
        for forbidden in (
            "AssistantThinkingDelta",
            "AssistantThinking",
            "LiveThinkingReset",
            "AssistantTextDelta",
            "TurnStage",
            "ToolOutputDelta",
        ):
            assert forbidden not in legacy_types

        # Verify DB conversation_json still preserves exact pydantic-ai ThinkingPart history
        store = SessionStore(db_path)
        try:
            conv_live = store.load_conversation(sid_live)
            conv_legacy = store.load_conversation(sid_legacy)
            # Both runs executed the identical model sequence -> same parts
            thinking_parts_live = [
                p.content
                for m in conv_live
                if isinstance(m, ModelResponse)
                for p in m.parts
                if isinstance(p, ThinkingPart)
            ]
            assert thinking_parts_live == [req1_live, req2_live]
            assert len(conv_live) == len(conv_legacy)
        finally:
            store.close()


def test_phase1_model_history_byte_identical_to_non_live_runner(tmp_path: Path) -> None:
    """Enabling live thinking streaming does not alter a single byte of model message_history."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    def _make_model() -> FunctionModel:
        calls = [0]

        async def _stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[Any]:
            calls[0] += 1
            if calls[0] == 1:
                yield {0: DeltaThinkingPart(content="Check app.py first.")}
                yield {
                    1: DeltaToolCall(
                        name="read_file",
                        json_args='{"path": "app.py"}',
                        tool_call_id="c_hist_1",
                    )
                }
            else:
                yield {0: DeltaThinkingPart(content="Done reading.")}
                yield "x is 1"

        return FunctionModel(stream_function=_stream)

    async def _run(emit_live: bool) -> bytes:
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        with patch(
            "maverick_harness.agent.loop.create_model", return_value=_make_model()
        ):
            agent = CodingAgent(
                model_spec="openai:fake",
                workspace_root=repo,
                policy=PermissionPolicy(mode="full_access"),
                include_lsp=False,
            )
            runner = HarnessRunner(
                agent,
                stream_text=True,
                emit_live_stages=emit_live,
                verify_enabled=False,
            )
            async for _ in runner.run_turn("Read app.py"):
                pass
            # Normalize run-specific timing/ids which vary across runs; compare exact parts & roles
            raw = json.loads(
                ModelMessagesTypeAdapter.dump_json(agent.message_history).decode(
                    "utf-8"
                )
            )
            for msg in raw:
                msg.pop("timestamp", None)
                msg.pop("request_timestamp", None)
                msg.pop("duration", None)
                msg.pop("run_id", None)
                msg.pop("call_id", None)
                msg.pop("conversation_id", None)
                for part in msg.get("parts", []):
                    part.pop("timestamp", None)
            return json.dumps(raw, sort_keys=True).encode("utf-8")

    b_off = asyncio.run(_run(False))
    b_on = asyncio.run(_run(True))
    assert b_on == b_off


def test_phase1_600_thinking_entries_do_not_evict_session_events(
    tmp_path: Path,
) -> None:
    """600 saved thinking blocks sit in session_thinking and push 0 real events out."""
    store = SessionStore(tmp_path / "sessions.db")
    try:
        sid = "sess-600-think"
        store.save_session(
            StoredSession(
                session_id=sid,
                title="Thinking cap test",
                agent_name="build",
                model_spec="ollama:qwen3.5:9b",
                sandbox_type="local",
                workspace_root=str(tmp_path),
            )
        )
        for seq in range(1, 101):
            store.append_event(
                sid, {"seq": seq, "event_type": "AssistantReply", "text": f"msg {seq}"}
            )
        for idx in range(1, 601):
            store.append_thinking(
                sid,
                turn_index=1,
                after_seq=min(idx, 100),
                request_index=idx,
                text=f"Thought number {idx}",
                duration_ms=100,
            )

        events = store.load_events(sid)
        thinking = store.load_thinking(sid)
        assert len(events) == 100
        assert events[0]["seq"] == 1
        assert events[-1]["seq"] == 100
        assert len(thinking) == 600
    finally:
        store.close()


def test_phase1_secrets_and_private_keys_split_at_every_position_in_thinking_and_output(
    tmp_path: Path,
) -> None:
    """Fake API keys and PEM private keys split at EVERY position never leak live or on disk."""
    fake_api_key = "sk-ant-api03-" + "AbCdEf0123456789" * 3
    pem_key = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + ("MIIEpAIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1+fWIcPm1y8\n" * 3)
        + "-----END RSA PRIVATE KEY-----"
    )
    samples = [
        f"Before secret {fake_api_key} after secret.",
        f"Header note:\n{pem_key}\nTrailing normal sentence.",
    ]

    # 1. Exhaustive split at EVERY single position for StreamingSecretRedactor parity
    for text in samples:
        expected = redact_secrets(text)
        assert fake_api_key not in expected
        assert "MIIEpAIBAAKCAQEA" not in expected
        for pos in range(1, len(text)):
            r = StreamingSecretRedactor()
            live_out = r.feed(text[:pos]) + r.feed(text[pos:]) + r.flush()
            assert live_out == expected, f"Mismatch at split {pos}"
            assert fake_api_key not in live_out
            assert "MIIEpAIBAAKCAQEA" not in live_out

    # 2. Separate redactors for thinking vs answer text AND stdout vs stderr end-to-end
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    script = repo / "emit_secrets.py"
    script.write_text(
        "import sys, time\n"
        f"k = {fake_api_key!r}\n"
        "sys.stdout.write('out: ' + k[:18])\n"
        "sys.stdout.flush()\n"
        "sys.stderr.write('interleaved stderr warning\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(0.05)\n"
        "sys.stdout.write(k[18:] + '\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )

    step = [0]

    async def stream_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        step[0] += 1
        if step[0] == 1:
            # Split fake API key across two thinking chunks AND PEM key across two chunks
            yield {0: DeltaThinkingPart(content="Think key " + fake_api_key[:17])}
            await asyncio.sleep(0.02)
            yield {
                0: DeltaThinkingPart(content=fake_api_key[17:] + "\n" + pem_key[:40])
            }
            await asyncio.sleep(0.02)
            yield {0: DeltaThinkingPart(content=pem_key[40:] + "\nDone thinking.")}
            yield {
                1: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps({"command": f"{sys.executable} {script}"}),
                    tool_call_id="call_sec_bash",
                )
            }
        else:
            # Thinking ends with partial prefix 'sk-ant-', answer text starts with normal text
            yield {0: DeltaThinkingPart(content="Note prefix sk-ant-")}
            yield "Clean answer text without secret."

    client, headers, _db_path = _make_client(
        tmp_path, repo, live_text_flush_seconds=0.0, live_output_flush_seconds=0.0
    )
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=stream_model),
    ):
        sid = _create_session(client, headers)
        resp = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Check secrets", "include_live": True},
            headers=headers,
        )
        assert resp.status_code == 200
        # Neither raw API key nor PEM body may appear anywhere in SSE stream or saved DB
        assert fake_api_key not in resp.text
        assert "MIIEpAIBAAKCAQEA" not in resp.text

        saved_thinking = client.get(
            f"/api/sessions/{sid}/thinking", headers=headers
        ).json()
        assert len(saved_thinking) == 2
        for entry in saved_thinking:
            assert fake_api_key not in entry["text"]
            assert "MIIEpAIBAAKCAQEA" not in entry["text"]

        # Verify separate redactors didn't corrupt answer text
        events = _parse_sse_events(resp.text)
        live_answer = "".join(
            e["text"] for e in events if e.get("event_type") == "AssistantTextDelta"
        )
        assert live_answer == "Clean answer text without secret."

        # Verify live command output redacted the split stdout secret despite interleaved stderr
        out_deltas = [e for e in events if e.get("event_type") == "ToolOutputDelta"]
        assert out_deltas
        combined_out = "".join(e["text"] for e in out_deltas)
        assert fake_api_key not in combined_out
        assert "interleaved stderr warning" in combined_out


def test_phase1_revert_clear_delete_and_v7_db_migration(tmp_path: Path) -> None:
    """Old v7 DB migrates cleanly once to v8; Revert, Clear, and Delete remove saved thinking."""
    # 1. Build a real schema-v7 SQLite DB (no session_thinking table)
    v7_db = tmp_path / "legacy_v7.db"
    conn = sqlite3.connect(str(v7_db))
    conn.executescript(
        """
        CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_version VALUES (1, '2026-12-01T00:00:00Z');
        INSERT INTO schema_version VALUES (2, '2026-12-01T00:00:00Z');
        INSERT INTO schema_version VALUES (3, '2026-12-01T00:00:00Z');
        INSERT INTO schema_version VALUES (4, '2026-12-01T00:00:00Z');
        INSERT INTO schema_version VALUES (5, '2026-12-01T00:00:00Z');
        INSERT INTO schema_version VALUES (6, '2026-12-01T00:00:00Z');
        INSERT INTO schema_version VALUES (7, '2026-12-01T00:00:00Z');
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            model_spec TEXT NOT NULL,
            sandbox_type TEXT NOT NULL DEFAULT 'local',
            workspace_root TEXT NOT NULL,
            worktree_path TEXT NOT NULL DEFAULT '',
            worktree_repo_root TEXT NOT NULL DEFAULT '',
            worktree_branch TEXT NOT NULL DEFAULT '',
            permission_mode TEXT NOT NULL DEFAULT 'supervised',
            auto_approve INTEGER NOT NULL DEFAULT 0,
            plan_mode INTEGER NOT NULL DEFAULT 0,
            pre_plan_mode TEXT NOT NULL DEFAULT '',
            approved_plan TEXT NOT NULL DEFAULT '',
            max_steps INTEGER,
            context_window INTEGER,
            max_context_tokens INTEGER,
            compaction_target_tokens INTEGER,
            trace_summaries INTEGER NOT NULL DEFAULT 0,
            trace_path TEXT NOT NULL DEFAULT '',
            system_prompt TEXT NOT NULL DEFAULT '',
            cache_ttl TEXT NOT NULL DEFAULT '',
            last_request_at TEXT NOT NULL DEFAULT '',
            turns INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            context_tokens INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'idle',
            conversation_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            title_user_set INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE session_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            event_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );
        CREATE TABLE session_checkpoints (
            session_id TEXT NOT NULL,
            turn INTEGER NOT NULL,
            commit_sha TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            conversation_json TEXT NOT NULL DEFAULT '[]',
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            PRIMARY KEY (session_id, turn),
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );
        INSERT INTO sessions (
            session_id, title, agent_name, model_spec, workspace_root, created_at, updated_at
        ) VALUES ('old-v7', 'Old chat', 'build', 'ollama:qwen3.5:9b', '/tmp', '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    store1 = SessionStore(v7_db)
    try:
        assert store1.schema_version() == SCHEMA_VERSION
        assert store1.schema_version() >= 8
        assert store1.get_session("old-v7") is not None
        assert store1.load_thinking("old-v7") == []
    finally:
        store1.close()

    # Re-opening is idempotent (migrated once)
    store2 = SessionStore(v7_db)
    try:
        assert store2.schema_version() == SCHEMA_VERSION
        with sqlite3.connect(str(v7_db)) as c:
            vers = [
                r[0]
                for r in c.execute(
                    "SELECT version FROM schema_version ORDER BY version"
                ).fetchall()
            ]
            assert vers == list(range(1, SCHEMA_VERSION + 1))
    finally:
        store2.close()

    # 2. Server-level Revert, Reset (Clear), and Delete cleanup
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    turn_num = [0]

    def sync_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn_num[0] += 1
        return ModelResponse(
            parts=[
                ThinkingPart(content=f"Reasoning for turn {turn_num[0]}"),
                TextPart(content=f"Answer for turn {turn_num[0]}"),
            ]
        )

    client, headers, db_path = _make_client(tmp_path, repo)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(sync_model),
    ):
        sid = _create_session(client, headers)
        r1 = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Turn 1", "include_live": True},
            headers=headers,
        )
        assert r1.status_code == 200
        r2 = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Turn 2", "include_live": True},
            headers=headers,
        )
        assert r2.status_code == 200

        t_before = client.get(f"/api/sessions/{sid}/thinking", headers=headers).json()
        assert [t["text"] for t in t_before] == [
            "Reasoning for turn 1",
            "Reasoning for turn 2",
        ]

        # Revert to turn 1 -> turn 2 thinking removed, turn 1 thinking kept
        rev = client.post(
            f"/api/sessions/{sid}/revert/1", json={"force": True}, headers=headers
        )
        assert rev.status_code == 200, rev.text
        t_after_rev = client.get(
            f"/api/sessions/{sid}/thinking", headers=headers
        ).json()
        assert [t["text"] for t in t_after_rev] == ["Reasoning for turn 1"]

        # Reset (Clear) -> all thinking removed
        rst = client.post(f"/api/sessions/{sid}/reset", headers=headers)
        assert rst.status_code == 200
        assert client.get(f"/api/sessions/{sid}/thinking", headers=headers).json() == []

        # Create another turn, then DELETE session -> 0 rows left in SQLite session_thinking
        r3 = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Turn 3", "include_live": True},
            headers=headers,
        )
        assert r3.status_code == 200
        assert (
            len(client.get(f"/api/sessions/{sid}/thinking", headers=headers).json())
            == 1
        )

        d_resp = client.delete(f"/api/sessions/{sid}", headers=headers)
        assert d_resp.status_code == 200
        with sqlite3.connect(str(db_path)) as c:
            cnt = c.execute(
                "SELECT COUNT(*) FROM session_thinking WHERE session_id = ?", (sid,)
            ).fetchone()[0]
            assert cnt == 0


def test_phase1_preparing_next_step_after_quiet_pause_and_resumes_thinking(
    tmp_path: Path,
) -> None:
    """After thinking goes quiet for threshold seconds, stage switches to preparing_next_step."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    async def quiet_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        yield {0: DeltaThinkingPart(content="Planning a 60-line file write...")}
        # Quiet gap longer than thinking_quiet_seconds (0.12s)
        await asyncio.sleep(0.28)
        # Model resumes thinking briefly, then goes quiet again before answer
        yield {0: DeltaThinkingPart(content=" Adding one final check.")}
        await asyncio.sleep(0.28)
        yield "Finished writing."

    client, headers, _db = _make_client(
        tmp_path,
        repo,
        live_text_flush_seconds=0.0,
        thinking_quiet_seconds=0.12,
    )
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=quiet_stream),
    ):
        sid = _create_session(client, headers)
        resp = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Write file", "include_live": True},
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        stages = [e["stage"] for e in events if e.get("event_type") == "TurnStage"]
        assert "thinking" in stages
        assert "preparing_next_step" in stages
        # Verify thinking -> preparing_next_step -> thinking -> preparing_next_step -> writing
        first_think = stages.index("thinking")
        first_prep = stages.index("preparing_next_step", first_think + 1)
        second_think = stages.index("thinking", first_prep + 1)
        second_prep = stages.index("preparing_next_step", second_think + 1)
        assert first_think < first_prep < second_think < second_prep

        saved = client.get(f"/api/sessions/{sid}/thinking", headers=headers).json()
        assert len(saved) == 1
        assert (
            saved[0]["text"]
            == "Planning a 60-line file write... Adding one final check."
        )


def test_phase1_mid_thinking_reconnect_and_second_window(tmp_path: Path) -> None:
    """A second live window connecting mid-thinking gets the thinking snapshot + remaining pieces."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    first_chunk_sent = threading.Event()
    release_second = threading.Event()

    async def gated_thinking_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        yield {0: DeltaThinkingPart(content="Part one of thinking. ")}
        await asyncio.sleep(0.05)
        first_chunk_sent.set()
        while not release_second.is_set():
            await asyncio.sleep(0.01)
        yield {0: DeltaThinkingPart(content="Part two of thinking.")}
        yield "Final reply."

    client, headers, _db = _make_client(tmp_path, repo, live_text_flush_seconds=0.0)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=gated_thinking_model),
    ):
        sid = _create_session(client, headers)
        t1_events: list[dict[str, Any]] = []

        def _sender() -> None:
            r = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Think slowly", "include_live": True},
                headers=headers,
            )
            t1_events.extend(_parse_sse_events(r.text))

        th = threading.Thread(target=_sender, daemon=True)
        th.start()
        assert first_chunk_sent.wait(timeout=5.0)
        time.sleep(0.05)

        t2_events: list[dict[str, Any]] = []

        def _follower() -> None:
            r = client.get(
                f"/api/sessions/{sid}/stream?after_seq=0&live=true", headers=headers
            )
            t2_events.extend(_parse_sse_events(r.text))

        th2 = threading.Thread(target=_follower, daemon=True)
        th2.start()
        time.sleep(0.08)
        release_second.set()

        th.join(timeout=10.0)
        th2.join(timeout=10.0)
        assert not th.is_alive() and not th2.is_alive()

        t2_thinking = [
            e for e in t2_events if e.get("event_type") == "AssistantThinkingDelta"
        ]
        assert any(e.get("snapshot") is True for e in t2_thinking)
        assert (
            "".join(e["text"] for e in t2_thinking)
            == "Part one of thinking. Part two of thinking."
        )


def test_phase1_stop_keeps_partial_thinking_and_model_switch_drops_half_thinking(
    tmp_path: Path,
) -> None:
    """Stop saves redacted partial thinking; model switch emits LiveThinkingReset and discards half thinking."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    fake_secret = "sk-ant-api03-" + "ZzYyXx9876543210" * 3

    # 1. Stop mid-thinking keeps redacted partial thinking
    started = threading.Event()

    async def stall_thinking(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        yield {0: DeltaThinkingPart(content=f"Partial thought with {fake_secret} ...")}
        await asyncio.sleep(0.04)
        started.set()
        await asyncio.sleep(30.0)
        yield "never reached"

    client, headers, _db = _make_client(tmp_path, repo, live_text_flush_seconds=0.0)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=stall_thinking),
    ):
        sid = _create_session(client, headers)
        done_ev: list[str] = []

        def _run_req() -> None:
            r = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Think and hang", "include_live": True},
                headers=headers,
            )
            done_ev.append(r.text)

        th = threading.Thread(target=_run_req, daemon=True)
        th.start()
        assert started.wait(timeout=5.0)
        time.sleep(0.05)
        cancel = client.post(f"/api/sessions/{sid}/cancel", headers=headers)
        assert cancel.status_code == 200
        th.join(timeout=10.0)
        assert not th.is_alive()

        saved = client.get(f"/api/sessions/{sid}/thinking", headers=headers).json()
        assert len(saved) == 1
        assert saved[0]["partial"] is True
        assert "Partial thought" in saved[0]["text"]
        assert fake_secret not in saved[0]["text"]

    # 2. Model switch drops half thinking (LiveThinkingReset, not saved)
    class _Http503(RuntimeError):
        status_code = 503

    attempt = {"n": 0}

    async def failing_then_fallback(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        attempt["n"] += 1
        if attempt["n"] == 1:
            yield {0: DeltaThinkingPart(content="Half thinking before 503 failure")}
            await asyncio.sleep(0.02)
            raise _Http503("HTTP 503 service unavailable")
        yield {0: DeltaThinkingPart(content="Clean fallback thinking.")}
        yield "Fallback answer."

    from maverick_harness.agent.factory import build_model_pool as real_build_model_pool

    fake_pool = real_build_model_pool(default_model="openai:gpt-5")
    tmp2 = tmp_path / "fb"
    tmp2.mkdir()
    client2, headers2, _db2 = _make_client(tmp2, repo, live_text_flush_seconds=0.0)
    with (
        patch(
            "maverick_harness.agent.loop.create_model",
            return_value=FunctionModel(stream_function=failing_then_fallback),
        ),
        patch(
            "maverick_harness.harness.runner.load_models_config",
            return_value=ModelsConfig(fallback=("openai:gpt-4o-mini",)),
        ),
        patch(
            "maverick_harness.harness.runner.build_model_pool",
            return_value=fake_pool,
        ),
        patch(
            "maverick_harness.harness.runner.select_fallback_model",
            return_value=("openai:gpt-4o-mini", []),
        ),
    ):
        sid2 = _create_session(client2, headers2)
        resp_fb = client2.post(
            f"/api/sessions/{sid2}/turns",
            json={"prompt": "Trigger fallback", "include_live": True},
            headers=headers2,
        )
        assert resp_fb.status_code == 200
        ev2 = _parse_sse_events(resp_fb.text)
        resets = [e for e in ev2 if e.get("event_type") == "LiveThinkingReset"]
        assert resets, f"Expected LiveThinkingReset in {ev2}"
        assert any(e.get("reason") == "model_switch" for e in resets)
        # Half thinking from the failed attempt must NOT be persisted; fallback thinking IS persisted
        saved2 = client2.get(f"/api/sessions/{sid2}/thinking", headers=headers2).json()
        assert [item["text"] for item in saved2] == ["Clean fallback thinking."]


# ---------------------------------------------------------------------------
# Phase 2: live command output (engine + server)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner_kind", ["local", "persistent", "docker"])
def test_phase2_slow_command_streams_stdout_and_stderr_live_all_three_runners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_kind: str,
) -> None:
    """Slow command delivers stdout and stderr lines BEFORE exiting on all 3 runners."""
    ws = tmp_path / f"ws_{runner_kind}"
    ws.mkdir()
    if runner_kind == "docker":
        bin_dir = _install_fake_docker_cli(tmp_path, ws)
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
        sb: LocalSandbox | DockerSandbox = DockerSandbox(workspace_root=ws)
    else:
        sb = LocalSandbox(workspace_root=ws, persistent=(runner_kind == "persistent"))

    script = ws / "slow.py"
    script.write_text(
        "import sys, time\n"
        "print('stdout_first')\n"
        "print('stderr_first', file=sys.stderr)\n"
        "time.sleep(0.45)\n"
        "print('stdout_second')\n"
        "print('stderr_second', file=sys.stderr)\n",
        encoding="utf-8",
    )

    received: list[tuple[float, str, str]] = []
    try:
        res = sb.run(
            f"{sys.executable} {script}",
            timeout_seconds=15,
            on_output=lambda stream, chunk: received.append(
                (time.monotonic(), stream, chunk)
            ),
        )
        finished_at = time.monotonic()

        assert res.exit_code == 0
        assert res.stdout == "stdout_first\nstdout_second"
        assert res.stderr == "stderr_first\nstderr_second"

        # Find arrival times of first stdout and first stderr lines
        out_first_ts = next(
            (t for t, s, c in received if s == "stdout" and "stdout_first" in c),
            None,
        )
        err_first_ts = next(
            (t for t, s, c in received if s == "stderr" and "stderr_first" in c),
            None,
        )
        assert out_first_ts is not None, f"Missing live stdout_first: {received}"
        assert err_first_ts is not None, f"Missing live stderr_first: {received}"
        assert finished_at - out_first_ts >= 0.2, (
            f"stdout_first did not arrive live (delta={finished_at - out_first_ts:.3f}s)"
        )
        assert finished_at - err_first_ts >= 0.2, (
            f"stderr_first did not arrive live (delta={finished_at - err_first_ts:.3f}s)"
        )

        # Persistent shell must never leak internal marker into live output
        all_live = "".join(c for _, _, c in received)
        assert "__MAVERICK_RC_" not in all_live
    finally:
        sb.close()


@pytest.mark.parametrize("runner_kind", ["local", "persistent", "docker"])
def test_phase2_pythonunbuffered_default_and_respects_user_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_kind: str,
) -> None:
    """PYTHONUNBUFFERED=1 is set by default unless the user already set it."""
    ws = tmp_path / f"ws_pybuf_{runner_kind}"
    ws.mkdir()
    if runner_kind == "docker":
        bin_dir = _install_fake_docker_cli(tmp_path, ws)
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    # Default (unset in host env) -> set to "1"
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    sb1: LocalSandbox | DockerSandbox = (
        DockerSandbox(workspace_root=ws)
        if runner_kind == "docker"
        else LocalSandbox(workspace_root=ws, persistent=(runner_kind == "persistent"))
    )
    try:
        res1 = sb1.run(
            f"{sys.executable} -c \"import os; print(os.environ.get('PYTHONUNBUFFERED'))\""
        )
        assert res1.exit_code == 0
        assert res1.stdout == "1"
    finally:
        sb1.close()

    # User explicitly set PYTHONUNBUFFERED=0 -> respected
    monkeypatch.setenv("PYTHONUNBUFFERED", "0")
    sb2: LocalSandbox | DockerSandbox = (
        DockerSandbox(workspace_root=ws)
        if runner_kind == "docker"
        else LocalSandbox(workspace_root=ws, persistent=(runner_kind == "persistent"))
    )
    try:
        res2 = sb2.run(
            f"{sys.executable} -c \"import os; print(os.environ.get('PYTHONUNBUFFERED'))\""
        )
        assert res2.exit_code == 0
        assert res2.stdout == "0"
    finally:
        sb2.close()


@pytest.mark.parametrize("runner_kind", ["local", "persistent", "docker"])
def test_phase2_multibyte_utf8_split_across_chunks_stays_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_kind: str,
) -> None:
    """Multibyte UTF-8 characters written one byte at a time across flushes decode cleanly."""
    ws = tmp_path / f"ws_utf8_{runner_kind}"
    ws.mkdir()
    if runner_kind == "docker":
        bin_dir = _install_fake_docker_cli(tmp_path, ws)
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
        sb: LocalSandbox | DockerSandbox = DockerSandbox(workspace_root=ws)
    else:
        sb = LocalSandbox(workspace_root=ws, persistent=(runner_kind == "persistent"))

    script = ws / "split_utf8.py"
    script.write_text(
        "import os, time\n"
        "payload = 'café 日本語 🚀\\n'.encode('utf-8')\n"
        "for b in payload:\n"
        "    os.write(1, bytes([b]))\n"
        "    time.sleep(0.005)\n",
        encoding="utf-8",
    )
    live_stdout: list[str] = []
    try:
        res = sb.run(
            f"{sys.executable} {script}",
            timeout_seconds=15,
            on_output=lambda s, c: live_stdout.append(c) if s == "stdout" else None,
        )
        assert res.exit_code == 0
        assert res.stdout == "café 日本語 🚀"
        joined = "".join(live_stdout)
        assert "\ufffd" not in joined
        assert "café 日本語 🚀" in joined
    finally:
        sb.close()


def test_phase2_concurrent_commands_separate_and_mid_command_reconnect_snapshot(
    tmp_path: Path,
) -> None:
    """Two concurrent run_bash commands never mix output; mid-command reconnect gets snapshots."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    gate = repo / "release.flag"
    alpha_ready = repo / "alpha_ready.flag"
    beta_ready = repo / "beta_ready.flag"
    script_a = repo / "cmd_a.py"
    script_b = repo / "cmd_b.py"
    for p, tag, ready_flag in (
        (script_a, "ALPHA", alpha_ready),
        (script_b, "BETA", beta_ready),
    ):
        p.write_text(
            "import pathlib, time\n"
            f"print('{tag}_START', flush=True)\n"
            f"pathlib.Path({str(ready_flag)!r}).write_text('ready', encoding='utf-8')\n"
            f"gate = pathlib.Path({str(gate)!r})\n"
            "deadline = time.monotonic() + 15.0\n"
            "while not gate.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.02)\n"
            f"print('{tag}_END', flush=True)\n",
            encoding="utf-8",
        )

    step = [0]

    async def two_cmds_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        step[0] += 1
        if step[0] == 1:
            yield {
                0: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps({"command": f"{sys.executable} {script_a}"}),
                    tool_call_id="call_alpha",
                ),
                1: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps({"command": f"{sys.executable} {script_b}"}),
                    tool_call_id="call_beta",
                ),
            }
        else:
            yield "Both commands finished."

    client, headers, _db = _make_client(tmp_path, repo, live_output_flush_seconds=0.01)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=two_cmds_model),
    ):
        sid = _create_session(client, headers)
        w1_events: list[dict[str, Any]] = []
        w2_events: list[dict[str, Any]] = []
        legacy_events: list[dict[str, Any]] = []

        def _window1() -> None:
            r = client.post(
                f"/api/sessions/{sid}/turns",
                json={"prompt": "Run both", "include_live": True},
                headers=headers,
            )
            w1_events.extend(_parse_sse_events(r.text))

        th1 = threading.Thread(target=_window1, daemon=True)
        th1.start()

        # Deterministically wait until both commands have emitted their START line
        # and the server has buffered them for snapshot replay.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if alpha_ready.exists() and beta_ready.exists():
                break
            time.sleep(0.02)
        assert alpha_ready.exists() and beta_ready.exists()
        time.sleep(0.08)

        def _window2() -> None:
            r = client.get(
                f"/api/sessions/{sid}/stream?after_seq=0&live=true", headers=headers
            )
            w2_events.extend(_parse_sse_events(r.text))

        def _legacy() -> None:
            r = client.get(
                f"/api/sessions/{sid}/stream?after_seq=0&live=false", headers=headers
            )
            legacy_events.extend(_parse_sse_events(r.text))

        th2 = threading.Thread(target=_window2, daemon=True)
        th3 = threading.Thread(target=_legacy, daemon=True)
        th2.start()
        th3.start()
        time.sleep(0.25)
        gate.write_text("go\n", encoding="utf-8")

        th1.join(timeout=15.0)
        th2.join(timeout=15.0)
        th3.join(timeout=15.0)
        assert not th1.is_alive() and not th2.is_alive() and not th3.is_alive()

        # Window 1: outputs strictly isolated by tool_call_id
        alpha_text = "".join(
            e["text"]
            for e in w1_events
            if e.get("event_type") == "ToolOutputDelta"
            and e.get("tool_call_id") == "call_alpha"
        )
        beta_text = "".join(
            e["text"]
            for e in w1_events
            if e.get("event_type") == "ToolOutputDelta"
            and e.get("tool_call_id") == "call_beta"
        )
        assert "ALPHA_START" in alpha_text and "ALPHA_END" in alpha_text
        assert "BETA" not in alpha_text
        assert "BETA_START" in beta_text and "BETA_END" in beta_text
        assert "ALPHA" not in beta_text

        # Window 2 (mid-command reconnect): received snapshot(s) + END lines
        w2_out = [e for e in w2_events if e.get("event_type") == "ToolOutputDelta"]
        assert any(e.get("snapshot") is True for e in w2_out)
        w2_alpha = "".join(
            e["text"] for e in w2_out if e.get("tool_call_id") == "call_alpha"
        )
        w2_beta = "".join(
            e["text"] for e in w2_out if e.get("tool_call_id") == "call_beta"
        )
        assert "ALPHA_START" in w2_alpha and "ALPHA_END" in w2_alpha
        assert "BETA_START" in w2_beta and "BETA_END" in w2_beta

        # Legacy follower received ZERO ToolOutputDelta events
        assert not any(e.get("event_type") == "ToolOutputDelta" for e in legacy_events)


def test_phase2_yes_flood_is_rate_limited_and_memory_bounded(tmp_path: Path) -> None:
    """High-volume output (`yes` / rapid flood) stays rate-limited and capped in RAM."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    # Emit ~10 MB over ~1.0s via Python (deterministic across macOS/Linux, exercises full flood path)
    flood = repo / "flood.py"
    flood.write_text(
        "import sys, time\n"
        "line = ('y\\n' * 1024)\n"
        "end = time.monotonic() + 1.0\n"
        "while time.monotonic() < end:\n"
        "    sys.stdout.write(line)\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.005)\n",
        encoding="utf-8",
    )

    step = [0]

    async def flood_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        step[0] += 1
        if step[0] == 1:
            yield {
                0: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps({"command": f"{sys.executable} {flood}"}),
                    tool_call_id="call_yes_flood",
                )
            }
        else:
            yield "Flood complete."

    client, headers, _db = _make_client(tmp_path, repo, live_output_flush_seconds=0.12)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=flood_model),
    ):
        sid = _create_session(client, headers)
        resp = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Run flood", "include_live": True},
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        deltas = [e for e in events if e.get("event_type") == "ToolOutputDelta"]
        # Rate-limited at ~8 Hz over ~1s -> well under 25 events, never hundreds/thousands
        assert 1 <= len(deltas) <= 25, (
            f"Expected rate-limited deltas, got {len(deltas)}"
        )
        # Every single live chunk stays bounded to MAX_LIVE_OUTPUT_TAIL_CHARS
        for d in deltas:
            assert len(d["text"]) <= MAX_LIVE_OUTPUT_TAIL_CHARS + 64


def test_phase2_helpers_verify_and_terminal_zed_emit_no_live_events(
    tmp_path: Path,
) -> None:
    """Helpers (is_subagent=True), verify, and terminal/Zed (emit_live_stages=False) emit no live events."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    def _run_bash_model() -> FunctionModel:
        calls = [0]

        async def _stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[Any]:
            calls[0] += 1
            if calls[0] == 1:
                yield {0: DeltaThinkingPart(content="Hidden thinking")}
                yield {
                    1: DeltaToolCall(
                        name="run_bash",
                        json_args='{"command": "echo hi_there"}',
                        tool_call_id="c_quiet",
                    )
                }
            else:
                yield "All done."

        return FunctionModel(stream_function=_stream)

    async def _collect(
        *, emit_live: bool, is_subagent: bool, parent_cb: list[Any] | None = None
    ) -> list[Any]:
        tok = None
        if parent_cb is not None:
            tok = ACTIVE_TOOL_OUTPUT_CALLBACK.set(
                lambda cid, s, t: parent_cb.append((cid, s, t))
            )
        try:
            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=_run_bash_model(),
            ):
                agent = CodingAgent(
                    model_spec="openai:fake",
                    workspace_root=repo,
                    policy=PermissionPolicy(mode="full_access"),
                    include_lsp=False,
                )
                runner = HarnessRunner(
                    agent,
                    stream_text=True,
                    emit_live_stages=emit_live,
                    is_subagent=is_subagent,
                    verify_enabled=False,
                )
                out = []
                async for ev in runner.run_turn("Run echo"):
                    out.append(ev)
                return out
        finally:
            if tok is not None:
                ACTIVE_TOOL_OUTPUT_CALLBACK.reset(tok)

    # 1. Terminal & Zed (emit_live_stages=False) emit ZERO live thinking/stage/output events
    term_events = asyncio.run(_collect(emit_live=False, is_subagent=False))
    assert not any(
        isinstance(
            e,
            (
                AssistantThinkingDelta,
                AssistantThinking,
                LiveThinkingReset,
                ToolOutputDelta,
                TurnStage,
            ),
        )
        for e in term_events
    )

    # 2. Delegated helper (is_subagent=True) emits ZERO ToolOutputDelta and never leaks into parent callback
    parent_received: list[Any] = []
    sub_events = asyncio.run(
        _collect(emit_live=True, is_subagent=True, parent_cb=parent_received)
    )
    assert not any(isinstance(e, ToolOutputDelta) for e in sub_events)
    assert parent_received == []

    # 3. Verify command emits ZERO ToolOutputDelta
    async def _run_verify() -> list[Any]:
        with patch(
            "maverick_harness.agent.loop.create_model",
            return_value=_run_bash_model(),
        ):
            agent = CodingAgent(
                model_spec="openai:fake",
                workspace_root=repo,
                policy=PermissionPolicy(mode="full_access"),
                include_lsp=False,
            )
            runner = HarnessRunner(
                agent,
                stream_text=True,
                emit_live_stages=True,
                verify_command="echo verify_ok",
            )
            return [ev async for ev in runner.run_verify_now()]

    verify_events = asyncio.run(_run_verify())
    assert not any(isinstance(e, ToolOutputDelta) for e in verify_events)


def test_f245_live_output_bridge_redacts_api_key_and_private_key_across_trim_cut() -> (
    None
):
    """F245: _LiveToolOutputBridge redacts API keys and PEM private keys BEFORE cutting the buffer."""
    from maverick_harness.harness.runner import _LiveToolOutputBridge

    fake_api_key = "sk-ant-api03-" + "AbCdEf0123456789" * 3
    pem_key = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + ("MIIEpAIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1+fWIcPm1y8\n" * 4)
        + "-----END RSA PRIVATE KEY-----\n"
    )

    async def _run_case(secret_payload: str, forbidden_substrings: list[str]) -> str:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Any] = asyncio.Queue()
        # Small limits so we can deterministically place the secret right across the cut boundary:
        # buffer trims to last `trim_to` chars when length > `max_buf`.
        max_buf = 400
        trim_to = 200
        bridge = _LiveToolOutputBridge(
            loop, q, max_buffered_chars=max_buf, trim_to_chars=trim_to
        )
        # Position the secret so the trim cut (len - trim_to) falls right inside the secret!
        prefix = ("A" * 239) + "\n"
        suffix = "\n" + ("B" * 179)
        full = prefix + secret_payload + suffix
        # Push in chunks without yielding to the event loop so trim happens inside push()!
        step = 37
        for i in range(0, len(full), step):
            bridge.push("call_f245", "stdout", full[i : i + step])
        bridge.flush_call("call_f245")
        bridge.close()

        drained: list[str] = []
        while not q.empty():
            ev = q.get_nowait()
            if isinstance(ev, ToolOutputDelta):
                drained.append(ev.text)
        combined = "".join(drained)
        for bad in forbidden_substrings:
            assert bad not in combined, (
                f"Secret fragment {bad!r} leaked across trim cut!"
            )
        return combined

    # 1. API key spanning the trim cut (and check trailing suffix is still delivered)
    out_api = asyncio.run(_run_case(fake_api_key, [fake_api_key, "AbCdEf0123456789"]))
    assert "B" * 100 in out_api

    # 2. Multi-line PEM private key block spanning the trim cut
    out_pem = asyncio.run(
        _run_case(
            pem_key,
            [
                "MIIEpAIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4",
                "END RSA PRIVATE KEY",
            ],
        )
    )
    assert "B" * 100 in out_pem


def test_check2_command_output_redactor_releases_harmless_progress_and_protects_secrets() -> (
    None
):
    """Command-output redactor streams pytest marks, bars, and % live without leaking any secret."""
    from maverick_harness.context.compaction import redact_secrets

    # 1. Pytest dots appear one by one (without waiting for space/newline); trailing
    # letter marks (`F`/`E`/`s`/`x`/`X`) stay held until the next `.` or whitespace so
    # they cannot detach from a following secret key name or URL scheme (F248).
    r = StreamingSecretRedactor(command_output=True)
    assert r.feed(".") == "."
    assert r.feed(".") == "."
    assert r.feed("F") == ""
    assert r.feed(".") == "F."
    assert r.feed("E") == ""
    assert r.feed(".") == "E."
    assert r.feed("x") == ""
    assert r.feed(".") == "x."
    assert r.feed("X") == ""
    assert r.feed(".") == "X."
    assert r.feed("s") == ""
    assert r.feed(".") == "s."
    assert r.flush() == ""

    # 2. Progress bar symbols (#, =, *, .) emit immediately; `-` stays held (PEM header prefix)
    r_bar = StreamingSecretRedactor(command_output=True)
    assert r_bar.feed("#") == "#"
    assert r_bar.feed("=") == "="
    assert r_bar.feed("*") == "*"
    assert r_bar.feed(".") == "."
    assert r_bar.feed(" ") == " "
    assert r_bar.feed("-") == ""
    assert r_bar.feed("----") == ""
    assert r_bar.flush() == "-----"

    # 3. Percentages including `\rLoading 10%` / `50%` / `90%` appear immediately as printed
    r_pct = StreamingSecretRedactor(command_output=True)
    assert r_pct.feed("\rLoading 10%") == "\rLoading 10%"
    assert r_pct.feed("\rLoading 50%") == "\rLoading 50%"
    assert r_pct.feed("\rLoading 90%") == "\rLoading 90%"
    assert r_pct.feed("\rLoading 100%") == "\rLoading 100%"
    assert r_pct.flush() == ""

    # 4. Non-command redactor (default, used for answer/thinking text) keeps holding trailing words
    r_text = StreamingSecretRedactor()
    assert r_text.feed(".") == ""
    assert r_text.feed("..") == ""
    assert r_text.flush() == "..."
    r_text2 = StreamingSecretRedactor()
    assert r_text2.feed("Loading 10%") == "Loading "
    assert r_text2.flush() == "10%"

    # 5. Never release harmless words right after secret starters or inside a private key block
    for prefix, secret_val in (
        ("password=", "...topsecretvalue"),
        ("password= ", "...topsecretvalue"),
        ("password=", "Ftopsecretvalue"),
        ("password= ", "Ftopsecretvalue"),
        ("password=", "Etopsecretvalue"),
        ("password= ", "Etopsecretvalue"),
        ("password=", "stopsecretvalue"),
        ("password= ", "stopsecretvalue"),
        ("password=", "xtopsecretvalue"),
        ("password= ", "xtopsecretvalue"),
        ("API_KEY: ", "...topsecretvalue"),
        ("API_KEY: ", "Ftopsecretvalue"),
        ("API_KEY: ", "Etopsecretvalue"),
        ("API_KEY: ", "stopsecretvalue"),
        ("API_KEY: ", "xtopsecretvalue"),
        ("API_KEY: ", "10%topsecretvalue"),
        ("Bearer ", "...topsecret1234567890"),
        ("Bearer ", "Ftopsecret1234567890"),
        ("Bearer ", "Etopsecret1234567890"),
        ("Bearer ", "stopsecret1234567890"),
        ("Bearer ", "xtopsecret1234567890"),
        ("Authorization: Bearer ", "...topsecret1234567890"),
        ("Authorization: Bearer ", "10%topsecret1234567890"),
        ("https://alice:", "...topsecretpw@db.internal/app"),
        ("https://alice:", "Ftopsecretpw@db.internal/app"),
        ("https://ex.com?token=", "...topsecretval"),
        ("https://ex.com?token=", "Ftopsecretval"),
    ):
        full = prefix + secret_val
        expected = redact_secrets(full)
        assert "[REDACTED]" in expected
        assert "topsecret" not in expected
        # Test EVERY single split position and char-by-char feeding
        for pos in range(1, len(full)):
            rc = StreamingSecretRedactor(command_output=True)
            out1 = rc.feed(full[:pos])
            assert "topsecret" not in out1
            # Never leak even the leading dots / F / E / s / x / 10% of the secret value!
            if pos > len(prefix):
                assert out1 == "" or out1.endswith("[REDACTED]"), (
                    f"Leaked prefix of secret value for {full!r} at pos={pos}: {out1!r}"
                )
            out2 = rc.feed(full[pos:])
            out3 = rc.flush()
            combined = out1 + out2 + out3
            assert combined == expected, (
                f"Parity mismatch for {full!r} at split {pos}: {combined!r} != {expected!r}"
            )
            assert "topsecret" not in combined

        # Char-by-char feed: secret value must never appear even partially in any chunk
        rc_char = StreamingSecretRedactor(command_output=True)
        chunks_out: list[str] = []
        for idx, ch in enumerate(full):
            piece = rc_char.feed(ch)
            if piece:
                assert "topsecret" not in piece
                if idx >= len(prefix):
                    assert not piece.startswith((".", "F", "E", "s", "x", "10%")), (
                        f"Leaked secret start {piece!r} for {full!r} at char {idx}"
                    )
                chunks_out.append(piece)
        chunks_out.append(rc_char.flush())
        assert "".join(chunks_out) == expected

    # 6. All standalone secret formats + keys starting with F/E/s/x/X + PEM keys split at EVERY position
    pem_block = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEA7VJTUt9Us8cKjMzEfYyjiWA4R4/M2bS1+fWIcPm1y8\n"
        "....\n"
        "-----END RSA PRIVATE KEY-----\n"
        "after\n"
    )
    standalone_cases = [
        ("sk-ant-api03-1234567890abcdef1234", "1234567890abcdef"),
        ("..sk-ant-api03-1234567890abcdef1234", "1234567890abcdef"),
        ("ghp_1234567890abcdefghijklmnop", "7890abcdefgh"),
        ("AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7"),
        ("F_PW=supersecret999", "supersecret999"),
        ("FF_PW=supersecret999", "supersecret999"),
        ("F_SIGNING_KEY=supersecret999", "supersecret999"),
        ("ENCRYPTION_KEY=supersecret999", "supersecret999"),
        ("X-API-Key: supersecret999", "supersecret999"),
        ("x_auth_token=supersecret999", "supersecret999"),
        ("secret=supersecret999", "supersecret999"),
        ("F://alice:supersecret999@db.internal/app", "supersecret999"),
        (pem_block, "MIIEpAIBAAKCAQEA7VJTUt9Us8"),
    ]
    for payload, forbidden in standalone_cases:
        expected = redact_secrets(payload)
        assert forbidden not in expected
        for pos in range(1, len(payload)):
            rc = StreamingSecretRedactor(command_output=True)
            a = rc.feed(payload[:pos])
            b = rc.feed(payload[pos:])
            c = rc.flush()
            assert forbidden not in a and forbidden not in b and forbidden not in c
            assert a + b + c == expected, (
                f"Parity mismatch for {payload!r} at pos={pos}: {a + b + c!r} != {expected!r}"
            )
        # Also verify char-by-char never leaks
        rc_c = StreamingSecretRedactor(command_output=True)
        emitted = "".join(rc_c.feed(ch) for ch in payload) + rc_c.flush()
        assert forbidden not in emitted
        assert emitted == expected


def test_check2_live_command_output_streams_pytest_dots_and_cr_percentages_incrementally(
    tmp_path: Path,
) -> None:
    """End-to-end server test: pytest dots appear one by one and 10%/50%/90% each stream live."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    dots_script = repo / "dots.py"
    dots_script.write_text(
        "import sys, time\n"
        "for _ in range(4):\n"
        "    sys.stdout.write('.')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.08)\n"
        "sys.stdout.write('\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    pct_script = repo / "pct.py"
    pct_script.write_text(
        "import sys, time\n"
        "for pct in ('10%', '50%', '90%'):\n"
        "    sys.stdout.write(f'\\rLoading {pct}')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.09)\n"
        "sys.stdout.write('\\rLoading 100%\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )

    step = [0]

    async def progress_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        step[0] += 1
        if step[0] == 1:
            yield {
                0: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps(
                        {"command": f"{sys.executable} {dots_script}"}
                    ),
                    tool_call_id="call_dots",
                )
            }
        elif step[0] == 2:
            yield {
                0: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps({"command": f"{sys.executable} {pct_script}"}),
                    tool_call_id="call_pct",
                )
            }
        else:
            yield "Done."

    client, headers, _db = _make_client(tmp_path, repo, live_output_flush_seconds=0.01)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=progress_model),
    ):
        sid = _create_session(client, headers)
        resp = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Run progress checks", "include_live": True},
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)

        dot_deltas = [
            e["text"]
            for e in events
            if e.get("event_type") == "ToolOutputDelta"
            and e.get("tool_call_id") == "call_dots"
        ]
        # Dots arrived across multiple live chunks while the command was running (not held until \n)
        dot_chunks_with_dot = [t for t in dot_deltas if "." in t]
        assert len(dot_chunks_with_dot) >= 3, (
            f"Expected pytest dots to stream one by one, got {dot_deltas!r}"
        )
        assert "".join(dot_deltas) == "....\n"

        pct_deltas = [
            e["text"]
            for e in events
            if e.get("event_type") == "ToolOutputDelta"
            and e.get("tool_call_id") == "call_pct"
        ]
        idx_10 = next((i for i, t in enumerate(pct_deltas) if "10%" in t), None)
        idx_50 = next((i for i, t in enumerate(pct_deltas) if "50%" in t), None)
        idx_90 = next((i for i, t in enumerate(pct_deltas) if "90%" in t), None)
        assert idx_10 is not None and idx_50 is not None and idx_90 is not None, (
            f"Expected 10%, 50%, 90% in live deltas, got {pct_deltas!r}"
        )
        assert idx_10 < idx_50 < idx_90, (
            f"Expected 10%, 50%, 90% in separate live deltas, got {pct_deltas!r}"
        )


def test_f248_progress_marks_nested_assigns_and_live_filter_splits() -> None:
    """F248: secrets after line-start pytest marks and nested assignments stay hidden full & live."""
    # 1. Direct secrets after line-start pytest progress marks
    assert redact_secrets(".password=abc") == ".password=[REDACTED]"
    assert redact_secrets(".API_KEY=abc") == ".API_KEY=[REDACTED]"
    assert (
        redact_secrets("...postgres://user:abc@host")
        == "...postgres://user:[REDACTED]@host"
    )
    assert (
        redact_secrets("x..ssE.postgres://al:abc@db.x/app")
        == "x..ssE.postgres://al:[REDACTED]@db.x/app"
    )
    assert redact_secrets("..F.password: abc") == "..F.password: [REDACTED]"
    assert redact_secrets("..FAPI_KEY=abc") == "..FAPI_KEY=[REDACTED]"
    assert redact_secrets("Fs.API_KEY: abc") == "Fs.API_KEY: [REDACTED]"

    # 2. Nested assignments where the value itself starts with name= or name:
    assert redact_secrets("env=API_KEY=abc") == "env=API_KEY=[REDACTED]"
    assert redact_secrets("export X=password=abc") == "export X=password=[REDACTED]"
    assert redact_secrets("export X=password:abc") == "export X=password:[REDACTED]"
    assert redact_secrets("outer: password:abc") == "outer: password:[REDACTED]"
    assert redact_secrets('env="API_KEY=abc"') == 'env="API_KEY=[REDACTED]"'
    assert redact_secrets('env=API_KEY="my secret"') == 'env=API_KEY="[REDACTED]"'
    assert redact_secrets("a=b=password=abc") == "a=b=password=[REDACTED]"

    # 3. Normal code and F30 samples remain untouched
    normal_samples = [
        "config.password = value",
        "self.password = value",
        (
            "def login(password: str, token: Optional[str] = None) -> bool:\n"
            "    token = get_token()\n"
            '    api_key = os.environ["API_KEY"]\n'
            "    secret = config.client_secret\n"
            "    return bool(password and token and api_key and secret)\n"
        ),
    ]
    for sample in normal_samples:
        assert redact_secrets(sample) == sample
        for pos in range(1, len(sample)):
            r_norm = StreamingSecretRedactor(command_output=True)
            live_norm = (
                r_norm.feed(sample[:pos]) + r_norm.feed(sample[pos:]) + r_norm.flush()
            )
            assert live_norm == sample

    # 4. Exact reported live multi-piece example must hide the password
    r_exact = StreamingSecretRedactor(command_output=True)
    exact_pieces = ["x..ssE", ".postgres", "://al:abc", "@db.x/app"]
    exact_live = "".join(r_exact.feed(p) for p in exact_pieces) + r_exact.flush()
    assert exact_live == redact_secrets("".join(exact_pieces))
    assert "abc" not in exact_live

    # 5. Live filter split at every position & char-by-char with progress marks in front
    prefixes = ("", ".", "...", "x..ssE", "x..ssE.", "..F.", "..F", "Fs.", "E.x.X.")
    payloads = (
        ("password=mysecret123", "mysecret123"),
        ("API_KEY=mysecret123", "mysecret123"),
        ("password: mysecret123", "mysecret123"),
        ("API_KEY: mysecret123", "mysecret123"),
        ("password = mysecret123", "mysecret123"),
        ('password="my secret 123"', "my secret 123"),
        ("postgres://al:mysecret123@db.x/app", "mysecret123"),
        ("env=API_KEY=mysecret123", "mysecret123"),
        ("export X=password=mysecret123", "mysecret123"),
        ('env=API_KEY="my secret 123"', "my secret 123"),
        ("F_PW=mysecret123", "mysecret123"),
        ("ENCRYPTION_KEY=mysecret123", "mysecret123"),
        ("X-API-Key: mysecret123", "mysecret123"),
        ("F://al:mysecret123@db.x/app", "mysecret123"),
    )
    for pfx in prefixes:
        for body, secret in payloads:
            full = pfx + body
            expected = redact_secrets(full)
            assert secret not in expected, f"Full text missed {secret!r} in {full!r}"
            for pos in range(1, len(full)):
                r_split = StreamingSecretRedactor(command_output=True)
                p1 = r_split.feed(full[:pos])
                p2 = r_split.feed(full[pos:])
                p3 = r_split.flush()
                assert secret not in p1 and secret not in p2 and secret not in p3
                assert secret not in (p1 + p2 + p3)
                assert p1 + p2 + p3 == expected, (
                    f"Live mismatch for {full!r} at pos={pos}: {p1 + p2 + p3!r} != {expected!r}"
                )
            r_char = StreamingSecretRedactor(command_output=True)
            live_char = "".join(r_char.feed(ch) for ch in full) + r_char.flush()
            assert secret not in live_char
            assert live_char == expected


def test_f248_real_pytest_q_s_redacts_password_api_key_and_db_url_live_and_saved(
    tmp_path: Path,
) -> None:
    """F248: a real `pytest -q -s` run printing a password, API key, and DB URL hides all three live & saved."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    pw_val = "f248_pw_secret_9876"
    api_val = "f248_api_secret_5432"
    db_val = "f248_db_secret_1357"

    test_file = repo / "test_leak_check.py"
    test_file.write_text(
        "import pytest\n\n"
        "def test_1_pass():\n"
        "    assert True\n\n"
        "def test_2_print_password():\n"
        f"    print('password={pw_val}', flush=True)\n\n"
        "def test_3_print_api_key():\n"
        f"    print('API_KEY={api_val}', flush=True)\n\n"
        "def test_4_print_db_url():\n"
        f"    print('postgres://alice:{db_val}@db.internal/app', flush=True)\n\n"
        "@pytest.mark.skip(reason='emit s mark')\n"
        "def test_5_skip():\n"
        "    pass\n\n"
        "def test_6_nested_env():\n"
        f"    print('env=API_KEY={api_val}', flush=True)\n",
        encoding="utf-8",
    )

    # 1. Direct real `pytest -q -s` run via LocalSandbox with live StreamingSecretRedactor
    sb = LocalSandbox(workspace_root=repo)
    live_redactor = StreamingSecretRedactor(command_output=True)
    live_chunks: list[str] = []
    raw_chunks: list[str] = []
    try:
        res = sb.run(
            f"{sys.executable} -m pytest -q -s {test_file}",
            timeout_seconds=30,
            on_output=lambda stream, chunk: (
                (
                    raw_chunks.append(chunk),
                    live_chunks.append(live_redactor.feed(chunk)),
                )
                if stream == "stdout"
                else None
            ),
        )
    finally:
        sb.close()

    live_chunks.append(live_redactor.flush())
    raw_stdout = "".join(raw_chunks)
    # Confirm real pytest -q -s actually placed progress marks right before the prints!
    assert f".password={pw_val}" in raw_stdout or f".API_KEY={api_val}" in raw_stdout
    assert f".postgres://alice:{db_val}@db.internal/app" in raw_stdout

    live_joined = "".join(live_chunks)
    saved_redacted = redact_secrets(res.stdout)
    for secret in (pw_val, api_val, db_val):
        for chunk in live_chunks:
            assert secret not in chunk, f"Leaked {secret!r} in live chunk {chunk!r}"
        assert secret not in live_joined
        assert secret not in saved_redacted
    assert "[REDACTED]" in live_joined
    assert "[REDACTED]" in saved_redacted

    # 2. End-to-end through the real server SSE stream (ToolOutputDelta + ToolCallFinished)
    step = [0]

    async def pytest_model(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[Any]:
        step[0] += 1
        if step[0] == 1:
            yield {
                0: DeltaToolCall(
                    name="run_bash",
                    json_args=json.dumps(
                        {"command": f"{sys.executable} -m pytest -q -s {test_file}"}
                    ),
                    tool_call_id="call_f248_pytest",
                )
            }
        else:
            yield "Pytest finished."

    client, headers, _db = _make_client(tmp_path, repo, live_output_flush_seconds=0.01)
    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(stream_function=pytest_model),
    ):
        sid = _create_session(client, headers)
        resp = client.post(
            f"/api/sessions/{sid}/turns",
            json={"prompt": "Run pytest", "include_live": True},
            headers=headers,
        )
        assert resp.status_code == 200
        for secret in (pw_val, api_val, db_val):
            assert secret not in resp.text, f"Leaked {secret!r} in SSE stream!"
        events = _parse_sse_events(resp.text)
        deltas = [e for e in events if e.get("event_type") == "ToolOutputDelta"]
        assert deltas, "Expected live ToolOutputDelta events from real pytest -q -s"
        assert "[REDACTED]" in "".join(d["text"] for d in deltas)


def test_f248_check1_quoted_text_and_pytest_filename_prefix_full_and_live(
    tmp_path: Path,
) -> None:
    """F248 Check 1: quoted secrets in non-secret assignments and `<path>.py ` pytest prefixes."""
    # 1. Quoted text under non-secret outer names redacts secrets anywhere inside the quotes
    quoted_secret_cases = (
        (
            'self.dsn = "host=db password=abc"',
            'self.dsn = "host=db password=[REDACTED]"',
            "abc",
        ),
        (
            'dsn = "host=db password=abc"',
            'dsn = "host=db password=[REDACTED]"',
            "abc",
        ),
        (
            "r.x = 'pw secret=abc'",
            "r.x = 'pw secret=[REDACTED]'",
            "abc",
        ),
        (
            'cfg: "host=db password=abc"',
            'cfg: "host=db password=[REDACTED]"',
            "abc",
        ),
    )
    for raw, expected, secret in quoted_secret_cases:
        assert redact_secrets(raw) == expected
        for pos in range(1, len(raw)):
            r_split = StreamingSecretRedactor(command_output=True)
            live = r_split.feed(raw[:pos]) + r_split.feed(raw[pos:]) + r_split.flush()
            assert secret not in live
            assert live == expected
        r_char = StreamingSecretRedactor(command_output=True)
        live_c = "".join(r_char.feed(ch) for ch in raw) + r_char.flush()
        assert secret not in live_c
        assert live_c == expected

    # Code snippets inside or outside quotes must stay unchanged
    unchanged_cases = (
        '"key: ApiKey = Depends(require_key)"',
        '"token: str = Field(...)"',
        'sig = "key: ApiKey = Depends(require_key)"',
        'sig = "token: str = Field(...)"',
        "config.password = value",
    )
    for raw in unchanged_cases:
        assert redact_secrets(raw) == raw
        for pos in range(1, len(raw)):
            r_split = StreamingSecretRedactor(command_output=True)
            live = r_split.feed(raw[:pos]) + r_split.feed(raw[pos:]) + r_split.flush()
            assert live == raw

    # 2. Progress marks after `<path>.py ` (plain `pytest -s` output)
    pytest_path_cases = (
        (
            "tests/test_a.py .password=abc",
            "tests/test_a.py .password=[REDACTED]",
            "abc",
        ),
        (
            "tests/test_a.py ..F.password=abc",
            "tests/test_a.py ..F.password=[REDACTED]",
            "abc",
        ),
        (
            "tests/test_a.py ..FAPI_KEY=abc",
            "tests/test_a.py ..FAPI_KEY=[REDACTED]",
            "abc",
        ),
        (
            "tests/test_a.py ...postgres://al:abc@db.x/app",
            "tests/test_a.py ...postgres://al:[REDACTED]@db.x/app",
            "abc",
        ),
    )
    for raw, expected, secret in pytest_path_cases:
        assert redact_secrets(raw) == expected
        for pos in range(1, len(raw)):
            r_split = StreamingSecretRedactor(command_output=True)
            live = r_split.feed(raw[:pos]) + r_split.feed(raw[pos:]) + r_split.flush()
            assert secret not in live
            assert live == expected
        r_char = StreamingSecretRedactor(command_output=True)
        live_c = "".join(r_char.feed(ch) for ch in raw) + r_char.flush()
        assert secret not in live_c
        assert live_c == expected

    # 3. Real `pytest -s` run WITHOUT `-q` (prints `test_plain.py .password=...`)
    repo = tmp_path / "plain_pytest"
    repo.mkdir()
    pw_val = "plain_pw_secret_8877"
    api_val = "plain_api_secret_6655"
    db_val = "plain_db_secret_4433"
    test_file = repo / "test_plain.py"
    test_file.write_text(
        "def test_1_pass():\n"
        "    assert True\n\n"
        "def test_2_password():\n"
        f"    print('password={pw_val}', flush=True)\n\n"
        "def test_3_api_key():\n"
        f"    print('API_KEY={api_val}', flush=True)\n\n"
        "def test_4_db():\n"
        f"    print('postgres://alice:{db_val}@db.internal/app', flush=True)\n",
        encoding="utf-8",
    )

    sb = LocalSandbox(workspace_root=repo)
    live_redactor = StreamingSecretRedactor(command_output=True)
    raw_chunks: list[str] = []
    live_chunks: list[str] = []
    try:
        res = sb.run(
            f"{sys.executable} -m pytest -s {test_file.name}",
            timeout_seconds=30,
            on_output=lambda stream, chunk: (
                (
                    raw_chunks.append(chunk),
                    live_chunks.append(live_redactor.feed(chunk)),
                )
                if stream == "stdout"
                else None
            ),
        )
    finally:
        sb.close()

    live_chunks.append(live_redactor.flush())
    raw_stdout = "".join(raw_chunks)
    assert f"test_plain.py .password={pw_val}" in raw_stdout

    live_joined = "".join(live_chunks)
    saved_redacted = redact_secrets(res.stdout)
    for secret in (pw_val, api_val, db_val):
        for chunk in live_chunks:
            assert secret not in chunk, f"Leaked {secret!r} in live chunk {chunk!r}"
        assert secret not in live_joined
        assert secret not in saved_redacted
    assert "[REDACTED]" in live_joined
    assert "[REDACTED]" in saved_redacted


def test_f251_api_keys_after_test_marks_full_and_live(tmp_path: Path) -> None:
    """F251: API keys right after test marks at line start or `<path>.py ` are hidden live & saved."""
    sk_key = "sk-ant-api03-1234567890abcdef1234"
    gh_key = "ghp_1234567890abcdefghijklmnop"
    aws_key = "AKIAIOSFODNN7EXAMPLE"
    jwt_key = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc1234567890"

    secret_cases = (
        (f"F{sk_key}", "F[REDACTED]", "1234567890abcdef"),
        (f"..F{gh_key}", "..F[REDACTED]", "7890abcdefgh"),
        (f"test_a.py .s{aws_key}", "test_a.py .s[REDACTED]", aws_key),
        (
            f"tests/test_a.py .F{sk_key}",
            "tests/test_a.py .F[REDACTED]",
            "1234567890abcdef",
        ),
        (f"..F{jwt_key}", "..F[REDACTED]", "eyJhbGciOiJIUzI1NiJ9"),
        (f"ss{sk_key}", "ss[REDACTED]", "1234567890abcdef"),
        (f"test_a.py s{gh_key}", "test_a.py s[REDACTED]", "7890abcdefgh"),
    )
    for raw, expected, needle in secret_cases:
        assert redact_secrets(raw) == expected
        for pos in range(1, len(raw)):
            r_split = StreamingSecretRedactor(command_output=True)
            p1 = r_split.feed(raw[:pos])
            p2 = r_split.feed(raw[pos:])
            p3 = r_split.flush()
            assert needle not in p1 and needle not in p2 and needle not in p3
            assert p1 + p2 + p3 == expected, (
                f"F251 live mismatch for {raw!r} at pos={pos}: {p1 + p2 + p3!r} != {expected!r}"
            )
        r_char = StreamingSecretRedactor(command_output=True)
        live_c = "".join(r_char.feed(ch) for ch in raw) + r_char.flush()
        assert needle not in live_c
        assert live_c == expected

    # Ordinary words containing `sk-` or mid-word marks remain untouched
    ordinary_cases = (
        "flask-1234567890abcdef1234",
        "task-1234567890abcdef1234",
        "disk-1234567890abcdef1234",
        "myFsk-ant-1234567890abcdef1234",
        "test_a.py ask-ant-1234567890abcdef1234",
        "hello Fsk-ant-1234567890abcdef1234",
    )
    for raw in ordinary_cases:
        assert redact_secrets(raw) == raw

    # Real `pytest -s` where a failing test (`F`) runs immediately before a key print
    repo = tmp_path / "f251_pytest"
    repo.mkdir()
    test_file = repo / "test_fail_then_key.py"
    test_file.write_text(
        "def test_1_fail():\n"
        "    assert False\n\n"
        "def test_2_print_key():\n"
        f"    print('{sk_key}', flush=True)\n\n"
        "def test_3_fail():\n"
        "    assert False\n\n"
        "def test_4_print_gh():\n"
        f"    print('{gh_key}', flush=True)\n",
        encoding="utf-8",
    )
    sb = LocalSandbox(workspace_root=repo)
    live_redactor = StreamingSecretRedactor(command_output=True)
    raw_chunks: list[str] = []
    live_chunks: list[str] = []
    try:
        res = sb.run(
            f"{sys.executable} -m pytest -q -s {test_file.name}",
            timeout_seconds=30,
            on_output=lambda stream, chunk: (
                (
                    raw_chunks.append(chunk),
                    live_chunks.append(live_redactor.feed(chunk)),
                )
                if stream == "stdout"
                else None
            ),
        )
    finally:
        sb.close()

    live_chunks.append(live_redactor.flush())
    raw_stdout = "".join(raw_chunks)
    assert f"F{sk_key}" in raw_stdout
    live_joined = "".join(live_chunks)
    saved_redacted = redact_secrets(res.stdout)
    for needle in ("1234567890abcdef", "7890abcdefgh"):
        for chunk in live_chunks:
            assert needle not in chunk
        assert needle not in live_joined
        assert needle not in saved_redacted


def test_f252_dotted_assignments_full_and_live() -> None:
    """F252: dotted assignments redact quoted values and non-code ALL_CAPS values, preserving code."""
    secret_cases = (
        ('config.password = "abc"', 'config.password = "[REDACTED]"', "abc"),
        ("self.password = 'abc'", "self.password = '[REDACTED]'", "abc"),
        (
            'config.password = "my secret value"',
            'config.password = "[REDACTED]"',
            "my secret value",
        ),
        ("settings.API_KEY=abc", "settings.API_KEY=[REDACTED]", "abc"),
        ("settings.API_KEY = abc", "settings.API_KEY = [REDACTED]", "abc"),
        ('obj.secret: "abc"', 'obj.secret: "[REDACTED]"', "abc"),
        ("obj.API_KEY: abc", "obj.API_KEY: [REDACTED]", "abc"),
        ("foo config.password = 'xyz'", "foo config.password = '[REDACTED]'", "xyz"),
    )
    for raw, expected, secret in secret_cases:
        assert redact_secrets(raw) == expected
        for pos in range(1, len(raw)):
            r_split = StreamingSecretRedactor(command_output=True)
            p1 = r_split.feed(raw[:pos])
            p2 = r_split.feed(raw[pos:])
            p3 = r_split.flush()
            assert secret not in p1 and secret not in p2 and secret not in p3
            assert p1 + p2 + p3 == expected, (
                f"F252 live mismatch for {raw!r} at pos={pos}: {p1 + p2 + p3!r} != {expected!r}"
            )
        r_char = StreamingSecretRedactor(command_output=True)
        live_c = "".join(r_char.feed(ch) for ch in raw) + r_char.flush()
        assert secret not in live_c
        assert live_c == expected

    # Unquoted lowercase dotted assignments, code-like ALL_CAPS values, and F30 samples stay unchanged
    unchanged_cases = (
        "config.password = value",
        "self.password = pw",
        "config.secret = config.client_secret",
        "settings.API_KEY = None",
        "settings.API_KEY = str",
        "settings.API_KEY = get_key()",
        'settings.API_KEY = os.environ["API_KEY"]',
        (
            "def login(password: str, token: Optional[str] = None) -> bool:\n"
            "    token = get_token()\n"
            '    api_key = os.environ["API_KEY"]\n'
            "    secret = config.client_secret\n"
            "    return bool(password and token and api_key and secret)\n"
        ),
    )
    for raw in unchanged_cases:
        assert redact_secrets(raw) == raw
        for pos in range(1, len(raw)):
            r_split = StreamingSecretRedactor(command_output=True)
            live = r_split.feed(raw[:pos]) + r_split.feed(raw[pos:]) + r_split.flush()
            assert live == raw
