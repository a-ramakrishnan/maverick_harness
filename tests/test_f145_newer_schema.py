"""Tests for F145 (clear one-line error on newer DB schema) and /api/health active_turns."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from maverick_harness.store.sessions import NewerSchemaError, SessionStore


def _make_future_schema_db(db_path: Path, version: int = 999) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_version "
        "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
        (version, "2026-12-27T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()


def test_session_store_raises_clear_newer_schema_error(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    _make_future_schema_db(db_path, 999)

    with pytest.raises(NewerSchemaError) as exc_info:
        SessionStore(db_path=db_path)

    msg = str(exc_info.value)
    assert "Update Mel" in msg
    assert "999" in msg
    assert "\n" not in msg


def test_mel_serve_prints_one_clean_line_on_newer_schema_db(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    maverick_dir = fake_home / ".maverick"
    maverick_dir.mkdir(parents=True)
    db_path = maverick_dir / "sessions.db"
    _make_future_schema_db(db_path, 999)

    workspace = tmp_path / "project"
    workspace.mkdir()

    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["OPENAI_API_KEY"] = "sk-f145-test"
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{prev_pp}" if prev_pp else repo_src

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from maverick_harness.cli import main; main()",
            "--serve",
            "--port",
            "0",
            "--no-browser",
            "--no-mcp",
            "--no-trace",
        ],
        cwd=str(workspace),
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 1
    assert "Update Mel" in combined
    assert "newer Mel" in combined
    assert "Traceback (most recent call last)" not in combined


def test_health_counts_active_swarm_and_eval_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F159: /api/health active_turns counts running swarm and eval runs as well as chats."""
    import asyncio
    import json

    import httpx

    from maverick_harness.evals.runner import EvalRunner
    from maverick_harness.harness.swarm import SwarmRunner
    from maverick_harness.server.app import create_app

    class _FakeReport:
        def model_dump(self) -> dict[str, object]:
            return {"results": []}

    eval_file = tmp_path / "mini_evals.json"
    eval_file.write_text(
        json.dumps([{"id": "c1", "prompt": "say ok", "expected_files": []}]),
        encoding="utf-8",
    )

    swarm_started = asyncio.Event()
    swarm_release = asyncio.Event()
    eval_started = asyncio.Event()
    eval_release = asyncio.Event()

    async def fake_swarm_run_all(self: SwarmRunner, tasks: object) -> _FakeReport:
        swarm_started.set()
        await swarm_release.wait()
        return _FakeReport()

    async def fake_eval_run(self: EvalRunner, cases: object) -> _FakeReport:
        eval_started.set()
        await eval_release.wait()
        return _FakeReport()

    monkeypatch.setattr(SwarmRunner, "run_all", fake_swarm_run_all)
    monkeypatch.setattr(EvalRunner, "run", fake_eval_run)

    app = create_app(
        default_workspace_root=tmp_path,
        api_token="test-f159-token",
        sessions_db_path=tmp_path / "sessions.db",
        mcp_enabled=False,
    )
    headers = {"Authorization": "Bearer test-f159-token"}

    async def run_scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8420", headers=headers
        ) as client:
            h0 = (await client.get("/api/health")).json()
            assert h0["active_turns"] == 0
            assert h0["active_swarm_runs"] == 0
            assert h0["active_eval_runs"] == 0

            # 1. Active swarm run increments active_turns and active_swarm_runs.
            swarm_task = asyncio.create_task(
                client.post(
                    "/api/swarm/run",
                    json={"tasks": [{"id": "t1", "prompt": "hi"}]},
                )
            )
            await asyncio.wait_for(swarm_started.wait(), timeout=5.0)
            h_swarm = (await client.get("/api/health")).json()
            assert h_swarm["active_turns"] == 1
            assert h_swarm["active_swarm_runs"] == 1
            assert h_swarm["active_eval_runs"] == 0

            swarm_release.set()
            swarm_resp = await swarm_task
            assert swarm_resp.status_code == 200

            h_after_swarm = (await client.get("/api/health")).json()
            assert h_after_swarm["active_turns"] == 0
            assert h_after_swarm["active_swarm_runs"] == 0

            # 2. Active eval run increments active_turns and active_eval_runs.
            eval_task = asyncio.create_task(
                client.post(
                    "/api/evals/run",
                    json={"eval_file": "mini_evals.json", "save_traces": False},
                )
            )
            await asyncio.wait_for(eval_started.wait(), timeout=5.0)
            h_eval = (await client.get("/api/health")).json()
            assert h_eval["active_turns"] == 1
            assert h_eval["active_swarm_runs"] == 0
            assert h_eval["active_eval_runs"] == 1

            eval_release.set()
            eval_resp = await eval_task
            assert eval_resp.status_code == 200

            h_after_eval = (await client.get("/api/health")).json()
            assert h_after_eval["active_turns"] == 0
            assert h_after_eval["active_eval_runs"] == 0

    asyncio.run(run_scenario())
