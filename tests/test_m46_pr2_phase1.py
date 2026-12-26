"""M46 PR 2 Phase 1 tests: M47 chat rename, F140 MRU ordering, and F139 clean shutdown."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import MAX_SESSION_TITLE_LEN, SessionStore

TOKEN = "m46-pr2-p1-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _make_reply_builder(reply_text: str = "Done.") -> Any:
    def _builder(agent_name: str, **kwargs: Any) -> CodingAgent:
        async def _model_fn(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart(content=reply_text)])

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

    return _builder


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk in body.split("\n\n"):
        lines = [
            line[5:].strip() for line in chunk.splitlines() if line.startswith("data:")
        ]
        if lines:
            out.append(json.loads("\n".join(lines)))
    return out


def test_m47_rename_persists_across_reload_and_restart(tmp_path: Path) -> None:
    """Renamed title survives GET reload and a fresh server restart on the same DB."""
    ws = (tmp_path / "proj_rename").resolve()
    ws.mkdir()
    db_path = tmp_path / "sessions.db"

    app1 = create_app(
        api_token=TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("ok"),
    )
    client1 = TestClient(app1, base_url="http://127.0.0.1:8420")
    sid = client1.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(ws)},
        headers=HEADERS,
    ).json()["session_id"]

    r_patch = client1.patch(
        f"/api/sessions/{sid}",
        json={"title": "Refactor auth middleware"},
        headers=HEADERS,
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "Refactor auth middleware"
    assert r_patch.json()["title_user_set"] is True

    # Reload via GET /api/sessions
    listed = client1.get("/api/sessions", headers=HEADERS).json()
    assert listed[0]["session_id"] == sid
    assert listed[0]["title"] == "Refactor auth middleware"
    assert listed[0]["title_user_set"] is True
    app1.state.session_store.close()

    # Full restart on the same sessions.db
    app2 = create_app(
        api_token=TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("ok"),
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    listed2 = client2.get("/api/sessions", headers=HEADERS).json()
    assert listed2[0]["session_id"] == sid
    assert listed2[0]["title"] == "Refactor auth middleware"
    assert listed2[0]["title_user_set"] is True

    hydrated = client2.get(f"/api/sessions/{sid}", headers=HEADERS).json()
    assert hydrated["title"] == "Refactor auth middleware"
    assert hydrated["title_user_set"] is True
    app2.state.session_store.close()


def test_m47_rename_before_first_message_is_not_overwritten_by_auto_naming(
    tmp_path: Path,
) -> None:
    """Renaming before turn 1 (even to 'New session') prevents automatic first-prompt naming."""
    ws = (tmp_path / "proj_pre_rename").resolve()
    ws.mkdir()
    db_path = tmp_path / "sessions.db"

    app = create_app(
        api_token=TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("All good."),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    # 1. Custom rename before first message
    sid_custom = client.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(ws)},
        headers=HEADERS,
    ).json()["session_id"]
    assert (
        client.patch(
            f"/api/sessions/{sid_custom}",
            json={"title": "My custom plan"},
            headers=HEADERS,
        ).status_code
        == 200
    )
    r_turn = client.post(
        f"/api/sessions/{sid_custom}/turns",
        json={"prompt": "Please rewrite the billing module completely"},
        headers=HEADERS,
    )
    assert r_turn.status_code == 200
    assert any(
        e.get("event_type") == "AssistantReply" for e in _parse_sse_events(r_turn.text)
    )
    info = client.get(f"/api/sessions/{sid_custom}", headers=HEADERS).json()
    assert info["title"] == "My custom plan"
    assert info["title_user_set"] is True

    # 2. Explicitly keeping "New session" via PATCH also locks out auto-naming
    sid_explicit_default = client.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(ws)},
        headers=HEADERS,
    ).json()["session_id"]
    client.patch(
        f"/api/sessions/{sid_explicit_default}",
        json={"title": "New session"},
        headers=HEADERS,
    )
    client.post(
        f"/api/sessions/{sid_explicit_default}/turns",
        json={"prompt": "Should not overwrite explicit name"},
        headers=HEADERS,
    )
    info_explicit = client.get(
        f"/api/sessions/{sid_explicit_default}", headers=HEADERS
    ).json()
    assert info_explicit["title"] == "New session"
    assert info_explicit["title_user_set"] is True

    # 3. Untouched session still auto-names on its first prompt
    sid_auto = client.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(ws)},
        headers=HEADERS,
    ).json()["session_id"]
    client.post(
        f"/api/sessions/{sid_auto}/turns",
        json={"prompt": "Inspect database migrations"},
        headers=HEADERS,
    )
    info_auto = client.get(f"/api/sessions/{sid_auto}", headers=HEADERS).json()
    assert info_auto["title"] == "Inspect database migrations"
    assert info_auto["title_user_set"] is False
    app.state.session_store.close()


def test_m47_rename_blank_long_and_special_character_names(tmp_path: Path) -> None:
    """Blank keeps old title; long titles are capped; special characters round-trip verbatim."""
    ws = (tmp_path / "proj_edge_names").resolve()
    ws.mkdir()
    db_path = tmp_path / "sessions.db"

    app = create_app(
        api_token=TOKEN,
        default_workspace_root=ws,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("ok"),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")
    sid = client.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(ws)},
        headers=HEADERS,
    ).json()["session_id"]

    # Blank / whitespace-only keeps old title and does not mark title_user_set
    r_blank = client.patch(
        f"/api/sessions/{sid}", json={"title": "   \n\t  "}, headers=HEADERS
    )
    assert r_blank.status_code == 200
    assert r_blank.json()["title"] == "New session"
    assert r_blank.json()["title_user_set"] is False

    # Special characters survive PATCH and DB reload verbatim
    special = """Fix <script>&"quotes"' / café 🚀 [v2]"""
    r_special = client.patch(
        f"/api/sessions/{sid}", json={"title": f"  {special}  "}, headers=HEADERS
    )
    assert r_special.status_code == 200
    assert r_special.json()["title"] == special
    assert r_special.json()["title_user_set"] is True

    # Blank after custom rename still keeps the custom title
    r_blank2 = client.patch(f"/api/sessions/{sid}", json={"title": ""}, headers=HEADERS)
    assert r_blank2.status_code == 200
    assert r_blank2.json()["title"] == special

    # Very long title is truncated to MAX_SESSION_TITLE_LEN
    very_long = "A" * (MAX_SESSION_TITLE_LEN + 80)
    r_long = client.patch(
        f"/api/sessions/{sid}", json={"title": very_long}, headers=HEADERS
    )
    assert r_long.status_code == 200
    assert len(r_long.json()["title"]) == MAX_SESSION_TITLE_LEN
    assert r_long.json()["title"] == "A" * MAX_SESSION_TITLE_LEN

    # Newlines in title collapse cleanly to single spaces
    r_nl = client.patch(
        f"/api/sessions/{sid}",
        json={"title": "Line one\nLine two\tthree"},
        headers=HEADERS,
    )
    assert r_nl.status_code == 200
    assert r_nl.json()["title"] == "Line one Line two three"
    app.state.session_store.close()


def test_m47_rename_during_running_task_does_not_disturb_it(tmp_path: Path) -> None:
    """PATCH title while a turn is actively running succeeds and preserves the title after completion."""
    ws = (tmp_path / "proj_live_rename").resolve()
    ws.mkdir()
    db_path = tmp_path / "sessions.db"

    async def _run() -> None:
        in_model = asyncio.Event()
        release_model = asyncio.Event()

        def _slow_builder(agent_name: str, **kwargs: Any) -> CodingAgent:
            async def _slow_fn(
                _messages: list[ModelMessage], _info: AgentInfo
            ) -> ModelResponse:
                in_model.set()
                await release_model.wait()
                return ModelResponse(parts=[TextPart(content="Finished undisturbed.")])

            with patch(
                "maverick_harness.agent.loop.create_model",
                return_value=FunctionModel(_slow_fn),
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
            sessions_db_path=db_path,
            provenance_db_path=tmp_path / "prov.db",
            trace_sessions=False,
            mcp_enabled=False,
            agent_builder=_slow_builder,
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

                turn_task = asyncio.create_task(
                    ac.post(
                        f"/api/sessions/{sid}/turns",
                        json={"prompt": "Start a long task"},
                    )
                )
                await asyncio.wait_for(in_model.wait(), timeout=5.0)

                r_patch = await ac.patch(
                    f"/api/sessions/{sid}",
                    json={"title": "Renamed mid-flight"},
                )
                assert r_patch.status_code == 200
                assert r_patch.json()["title"] == "Renamed mid-flight"
                assert r_patch.json()["title_user_set"] is True
                assert r_patch.json()["status"] == "running"

                release_model.set()
                turn_resp = await asyncio.wait_for(turn_task, timeout=5.0)
                assert turn_resp.status_code == 200
                events = _parse_sse_events(turn_resp.text)
                replies = [e for e in events if e.get("event_type") == "AssistantReply"]
                assert len(replies) == 1
                assert replies[0]["text"] == "Finished undisturbed."

                after = (await ac.get(f"/api/sessions/{sid}")).json()
                assert after["title"] == "Renamed mid-flight"
                assert after["title_user_set"] is True
                assert after["status"] == "idle"
        finally:
            app.state.session_store.close()

    asyncio.run(_run())


def test_f140_three_chats_in_three_folders_orders_most_recently_used_first(
    tmp_path: Path,
) -> None:
    """F140: GET /api/sessions returns the most recently used chat first before and after restart."""
    dir_a = (tmp_path / "proj_alpha").resolve()
    dir_b = (tmp_path / "proj_beta").resolve()
    dir_c = (tmp_path / "proj_gamma").resolve()
    for d in (dir_a, dir_b, dir_c):
        d.mkdir()
    db_path = tmp_path / "sessions.db"

    app1 = create_app(
        api_token=TOKEN,
        default_workspace_root=dir_a,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("Done."),
    )
    client1 = TestClient(app1, base_url="http://127.0.0.1:8420")

    sid_a = client1.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(dir_a)},
        headers=HEADERS,
    ).json()["session_id"]
    time.sleep(0.02)
    sid_b = client1.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(dir_b)},
        headers=HEADERS,
    ).json()["session_id"]
    time.sleep(0.02)
    sid_c = client1.post(
        "/api/sessions",
        json={"agent_name": "build", "sandbox": "local", "workspace_root": str(dir_c)},
        headers=HEADERS,
    ).json()["session_id"]

    # Immediately after creation: C, B, A
    ids_initial = [
        s["session_id"] for s in client1.get("/api/sessions", headers=HEADERS).json()
    ]
    assert ids_initial == [sid_c, sid_b, sid_a]

    # Now use chat A (oldest created) -> A becomes most recently used
    time.sleep(0.02)
    r_turn = client1.post(
        f"/api/sessions/{sid_a}/turns",
        json={"prompt": "Work in alpha"},
        headers=HEADERS,
    )
    assert r_turn.status_code == 200
    ids_after_turn = [
        s["session_id"] for s in client1.get("/api/sessions", headers=HEADERS).json()
    ]
    assert ids_after_turn == [sid_a, sid_c, sid_b]
    app1.state.session_store.close()

    # Restart server -> A is still first (opened on reload)
    app2 = create_app(
        api_token=TOKEN,
        default_workspace_root=dir_c,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("Done."),
    )
    client2 = TestClient(app2, base_url="http://127.0.0.1:8420")
    listed2 = client2.get("/api/sessions", headers=HEADERS).json()
    assert [s["session_id"] for s in listed2] == [sid_a, sid_c, sid_b]
    assert listed2[0]["workspace_root"] == str(dir_a)
    app2.state.session_store.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGINT test")
def test_f139_ctrl_c_during_running_task_exits_cleanly_and_saves_chat(
    tmp_path: Path,
) -> None:
    """F139: SIGINT while a turn is actively running cancels like Stop, saves the chat, and exits 0 with no tracebacks."""
    ws = (tmp_path / "proj_f139").resolve()
    ws.mkdir()
    db_path = tmp_path / "sessions.db"
    marker_file = tmp_path / "turn_started.marker"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    # Launch a real ReadyNotifyingServer hosting create_app with a deterministic slow turn
    # so we can exercise real uvicorn SIGINT shutdown during an active SSE turn.
    server_script = tmp_path / "run_f139_server.py"
    server_script.write_text(
        f"""
from __future__ import annotations
import asyncio
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch
import uvicorn
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.server.app import create_app
from maverick_harness.server.lifecycle import ReadyNotifyingServer

marker = Path({str(marker_file)!r})

def _slow_builder(agent_name: str, **kwargs):
    async def _slow_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        marker.write_text("started", encoding="utf-8")
        await asyncio.sleep(30)
        return ModelResponse(parts=[TextPart(content="never")])

    with patch(
        "maverick_harness.agent.loop.create_model",
        return_value=FunctionModel(_slow_fn),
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
    api_token={TOKEN!r},
    default_workspace_root=Path({str(ws)!r}),
    sessions_db_path=Path({str(db_path)!r}),
    provenance_db_path=Path({str(tmp_path / "prov.db")!r}),
    trace_sessions=False,
    mcp_enabled=False,
    agent_builder=_slow_builder,
)
uv_config = uvicorn.Config(app, host="127.0.0.1", port={port}, timeout_graceful_shutdown=5)
uv_server = ReadyNotifyingServer(uv_config, on_exit=app.state.begin_graceful_shutdown)
try:
    with suppress(KeyboardInterrupt):
        uv_server.run()
finally:
    app.state.session_store.close()
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.Popen(
        [sys.executable, str(server_script)],
        cwd=ws,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output_lines: list[str] = []
    client_proc: subprocess.Popen[str] | None = None
    try:
        assert proc.stdout is not None
        deadline = time.monotonic() + 20.0
        ready = False
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            output_lines.append(line)
            if "Application startup complete." in line:
                ready = True
                break
        assert ready, f"F139 server failed to start:\n{''.join(output_lines)}"

        # Create a session and start a streaming turn in a client subprocess
        client_script = tmp_path / "run_f139_client.py"
        client_script.write_text(
            f"""
import httpx
headers = {{"Authorization": "Bearer {TOKEN}"}}
with httpx.Client(base_url="http://127.0.0.1:{port}", headers=headers, timeout=30.0) as c:
    sid = c.post("/api/sessions", json={{"agent_name": "build", "sandbox": "local", "workspace_root": {str(ws)!r}}}).json()["session_id"]
    print(sid, flush=True)
    try:
        with c.stream("POST", f"/api/sessions/{{sid}}/turns", json={{"prompt": "Run long work"}}) as r:
            for _chunk in r.iter_text():
                pass
    except Exception:
        pass
""",
            encoding="utf-8",
        )
        client_proc = subprocess.Popen(
            [sys.executable, str(client_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert client_proc.stdout is not None
        sid = client_proc.stdout.readline().strip()
        assert sid.startswith("sess-"), f"Failed to create session: {sid!r}"

        # Wait until the turn is actually executing inside the model call
        turn_deadline = time.monotonic() + 15.0
        while not marker_file.exists() and time.monotonic() < turn_deadline:
            time.sleep(0.05)
        assert marker_file.exists(), "Turn never entered model execution"

        # Send real Ctrl-C (SIGINT) while the turn is running
        t0 = time.monotonic()
        proc.send_signal(signal.SIGINT)
        rest, _ = proc.communicate(timeout=10)
        elapsed = time.monotonic() - t0
        output_lines.append(rest or "")
    finally:
        if client_proc is not None and client_proc.poll() is None:
            client_proc.kill()
            client_proc.wait(timeout=5)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    combined = "".join(output_lines)
    assert proc.returncode == 0, f"Expected exit 0, got {proc.returncode}:\n{combined}"
    assert elapsed < 4.0, (
        f"Expected prompt shutdown (<4s, not 5s timeout), took {elapsed:.2f}s:\n{combined}"
    )
    assert "Traceback" not in combined, f"Unexpected traceback:\n{combined}"
    assert "Aborted!" not in combined, f"Unexpected Aborted!:\n{combined}"
    assert "timeout graceful shutdown" not in combined.lower(), (
        f"Hit uvicorn graceful shutdown timeout:\n{combined}"
    )

    # Verify the chat was saved cleanly in SQLite with status == idle and TurnStopped recorded
    store = SessionStore(db_path=db_path)
    try:
        saved = store.get_session(sid)
        assert saved is not None
        assert saved.status == "idle"
        assert saved.title == "Run long work"
        events = store.load_events(sid)
        assert any(e.get("event_type") == "TurnStopped" for e in events)
    finally:
        store.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGINT test")
def test_f139_ctrl_c_after_file_edit_preserves_turn_checkpoint_on_restart(
    tmp_path: Path,
) -> None:
    """F139 checkpoint preservation: turn writes a file then runs a long command; Ctrl-C saves checkpoints 0 and 1."""
    repo = (tmp_path / "repo_f139_cp").resolve()
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "README.md").write_text("# test\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    db_path = tmp_path / "sessions.db"
    cmd_marker = tmp_path / "cmd_running.marker"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server_script = tmp_path / "run_f139_cp_server.py"
    server_script.write_text(
        f"""
from __future__ import annotations
import shlex
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch
import uvicorn
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.server.app import create_app
from maverick_harness.server.lifecycle import ReadyNotifyingServer

marker_cmd = f"echo running > {{shlex.quote({str(cmd_marker)!r})}} && sleep 30"

def _edit_then_sleep_builder(agent_name: str, **kwargs):
    step = {{"n": 0}}

    async def _model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="write_file",
                        args={{"path": "edited.txt", "content": "from stopped turn\\n"}},
                        tool_call_id="tc_write_1",
                    )
                ]
            )
        if step["n"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_bash",
                        args={{"command": marker_cmd}},
                        tool_call_id="tc_cmd_2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Done.")])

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
    api_token={TOKEN!r},
    default_workspace_root=Path({str(repo)!r}),
    sessions_db_path=Path({str(db_path)!r}),
    provenance_db_path=Path({str(tmp_path / "prov.db")!r}),
    allow_api_auto_approve=True,
    trace_sessions=False,
    mcp_enabled=False,
    agent_builder=_edit_then_sleep_builder,
)
uv_config = uvicorn.Config(app, host="127.0.0.1", port={port}, timeout_graceful_shutdown=5)
uv_server = ReadyNotifyingServer(uv_config, on_exit=app.state.begin_graceful_shutdown)
try:
    with suppress(KeyboardInterrupt):
        uv_server.run()
finally:
    app.state.session_store.close()
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.Popen(
        [sys.executable, str(server_script)],
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output_lines: list[str] = []
    client_proc: subprocess.Popen[str] | None = None
    try:
        assert proc.stdout is not None
        deadline = time.monotonic() + 20.0
        ready = False
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            output_lines.append(line)
            if "Application startup complete." in line:
                ready = True
                break
        assert ready, (
            f"F139 checkpoint server failed to start:\n{''.join(output_lines)}"
        )

        client_script = tmp_path / "run_f139_cp_client.py"
        client_script.write_text(
            f"""
import httpx
headers = {{"Authorization": "Bearer {TOKEN}"}}
with httpx.Client(base_url="http://127.0.0.1:{port}", headers=headers, timeout=30.0) as c:
    sid = c.post(
        "/api/sessions",
        json={{
            "agent_name": "build",
            "sandbox": "local",
            "workspace_root": {str(repo)!r},
            "permission_mode": "full_access",
            "auto_approve": True,
        }},
    ).json()["session_id"]
    print(sid, flush=True)
    try:
        with c.stream("POST", f"/api/sessions/{{sid}}/turns", json={{"prompt": "Edit file then sleep"}}) as r:
            for _chunk in r.iter_text():
                pass
    except Exception:
        pass
""",
            encoding="utf-8",
        )
        client_proc = subprocess.Popen(
            [sys.executable, str(client_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert client_proc.stdout is not None
        sid = client_proc.stdout.readline().strip()
        assert sid.startswith("sess-"), f"Failed to create session: {sid!r}"

        # Wait until write_file succeeded AND the long shell command is running
        edited_file = repo / "edited.txt"
        wait_deadline = time.monotonic() + 15.0
        while (
            not (edited_file.exists() and cmd_marker.exists())
            and time.monotonic() < wait_deadline
        ):
            time.sleep(0.05)
        assert edited_file.exists(), "write_file did not run before Ctrl-C"
        assert cmd_marker.exists(), "run_command did not start before Ctrl-C"

        t0 = time.monotonic()
        proc.send_signal(signal.SIGINT)
        rest, _ = proc.communicate(timeout=10)
        elapsed = time.monotonic() - t0
        output_lines.append(rest or "")
    finally:
        if client_proc is not None and client_proc.poll() is None:
            client_proc.kill()
            client_proc.wait(timeout=5)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    combined = "".join(output_lines)
    assert proc.returncode == 0, f"Expected exit 0, got {proc.returncode}:\n{combined}"
    assert elapsed < 4.0, (
        f"Expected prompt shutdown (<4s), took {elapsed:.2f}s:\n{combined}"
    )
    assert "Traceback" not in combined, f"Unexpected traceback:\n{combined}"
    assert "Aborted!" not in combined, f"Unexpected Aborted!:\n{combined}"
    assert "timeout graceful shutdown" not in combined.lower(), (
        f"Hit uvicorn graceful shutdown timeout:\n{combined}"
    )

    # Restart server on the same DB and verify checkpoints 0 and 1 are both present
    app_restarted = create_app(
        api_token=TOKEN,
        default_workspace_root=repo,
        sessions_db_path=db_path,
        provenance_db_path=tmp_path / "prov.db",
        trace_sessions=False,
        mcp_enabled=False,
        agent_builder=_make_reply_builder("ok"),
    )
    try:
        client_restarted = TestClient(app_restarted, base_url="http://127.0.0.1:8420")
        listed = client_restarted.get("/api/sessions", headers=HEADERS).json()
        assert listed[0]["session_id"] == sid
        assert listed[0]["checkpoints"] == [0, 1]
        assert listed[0]["status"] == "idle"
        hydrated = client_restarted.get(f"/api/sessions/{sid}", headers=HEADERS).json()
        assert hydrated["checkpoints"] == [0, 1]
    finally:
        app_restarted.state.session_store.close()
