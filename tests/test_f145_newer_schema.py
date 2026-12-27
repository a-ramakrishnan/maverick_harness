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
    assert "newer version of Mel" in combined
    assert "Traceback (most recent call last)" not in combined
