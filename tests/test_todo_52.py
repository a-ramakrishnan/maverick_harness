"""Regression tests for TODO #52: Traces page discovers ~/.maverick/traces and ./traces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from maverick_harness.server.app import create_app

TEST_TOKEN = "test-todo-52-token"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _write_trace(path: Path, text: str = "hello from trace") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": "2026-12-14T10:00:00+00:00",
        "event_type": "AssistantReply",
        "text": text,
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_tokens": 0,
        "steps": 1,
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _make_client(tmp_path: Path, *, traces_dir: Path | None = None) -> TestClient:
    app = create_app(
        api_token=TEST_TOKEN,
        traces_dir=traces_dir,
        sessions_db_path=tmp_path / "sessions.db",
    )
    return TestClient(app, base_url="http://127.0.0.1:8420")


def test_52_finds_and_analyzes_trace_in_home_maverick_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_cwd = tmp_path / "empty_project"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    home_trace = Path.home() / ".maverick" / "traces" / "20261214-home-build.jsonl"
    _write_trace(home_trace, text="from home traces")

    client = _make_client(tmp_path, traces_dir=None)

    listed = client.get("/api/traces", headers=AUTH_HEADERS)
    assert listed.status_code == 200
    names = [item["name"] for item in listed.json()]
    assert names == ["20261214-home-build.jsonl"]

    analyzed = client.get(
        "/api/traces/20261214-home-build.jsonl/analyze", headers=AUTH_HEADERS
    )
    assert analyzed.status_code == 200
    body = analyzed.json()
    assert len(body["events"]) == 1
    assert body["events"][0]["text"] == "from home traces"


def test_52_cwd_traces_still_work_and_home_wins_on_duplicate_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    home_traces = Path.home() / ".maverick" / "traces"
    cwd_traces = project_dir / "traces"

    _write_trace(cwd_traces / "cwd-only.jsonl", text="from cwd")
    _write_trace(home_traces / "shared.jsonl", text="home wins")
    _write_trace(cwd_traces / "shared.jsonl", text="cwd loses")

    client = _make_client(tmp_path, traces_dir=None)

    listed = client.get("/api/traces", headers=AUTH_HEADERS)
    assert listed.status_code == 200
    names = [item["name"] for item in listed.json()]
    assert sorted(names) == ["cwd-only.jsonl", "shared.jsonl"]
    assert len(names) == 2

    cwd_analyzed = client.get(
        "/api/traces/cwd-only.jsonl/analyze", headers=AUTH_HEADERS
    )
    assert cwd_analyzed.status_code == 200
    assert cwd_analyzed.json()["events"][0]["text"] == "from cwd"

    shared_analyzed = client.get(
        "/api/traces/shared.jsonl/analyze", headers=AUTH_HEADERS
    )
    assert shared_analyzed.status_code == 200
    assert shared_analyzed.json()["events"][0]["text"] == "home wins"


def test_52_explicit_traces_dir_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    _write_trace(Path.home() / ".maverick" / "traces" / "home.jsonl", text="home")
    _write_trace(project_dir / "traces" / "cwd.jsonl", text="cwd")

    custom_dir = tmp_path / "custom_traces"
    _write_trace(custom_dir / "only-custom.jsonl", text="custom")

    client = _make_client(tmp_path, traces_dir=custom_dir)

    listed = client.get("/api/traces", headers=AUTH_HEADERS)
    assert listed.status_code == 200
    assert [item["name"] for item in listed.json()] == ["only-custom.jsonl"]

    assert (
        client.get("/api/traces/home.jsonl/analyze", headers=AUTH_HEADERS).status_code
        == 404
    )
    assert (
        client.get("/api/traces/cwd.jsonl/analyze", headers=AUTH_HEADERS).status_code
        == 404
    )
    ok = client.get("/api/traces/only-custom.jsonl/analyze", headers=AUTH_HEADERS)
    assert ok.status_code == 200
    assert ok.json()["events"][0]["text"] == "custom"


def test_52_only_bare_jsonl_trace_files_are_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    home_traces = Path.home() / ".maverick" / "traces"
    home_traces.mkdir(parents=True, exist_ok=True)
    (home_traces / "notes.txt").write_text("not a trace\n", encoding="utf-8")
    _write_trace(home_traces / "nested" / "sub.jsonl", text="nested")

    client = _make_client(tmp_path, traces_dir=None)

    assert (
        client.get("/api/traces/notes.txt/analyze", headers=AUTH_HEADERS).status_code
        == 404
    )
    assert (
        client.get(
            "/api/traces/does-not-exist.jsonl/analyze", headers=AUTH_HEADERS
        ).status_code
        == 404
    )
    assert (
        client.get(
            "/api/traces/nested%5Csub.jsonl/analyze", headers=AUTH_HEADERS
        ).status_code
        == 404
    )


def test_52_symlink_pointing_outside_traces_dir_is_not_listed_or_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    outside = tmp_path / "outside.jsonl"
    _write_trace(outside, text="outside secret")

    home_traces = Path.home() / ".maverick" / "traces"
    home_traces.mkdir(parents=True, exist_ok=True)
    _write_trace(home_traces / "good.jsonl", text="inside")
    (home_traces / "escape.jsonl").symlink_to(outside)

    client = _make_client(tmp_path, traces_dir=None)

    listed = client.get("/api/traces", headers=AUTH_HEADERS)
    assert listed.status_code == 200
    assert [item["name"] for item in listed.json()] == ["good.jsonl"]

    assert (
        client.get("/api/traces/escape.jsonl/analyze", headers=AUTH_HEADERS).status_code
        == 404
    )
