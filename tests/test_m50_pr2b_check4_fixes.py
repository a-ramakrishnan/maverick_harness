"""Tests for M50 PR 2B Check 4 fixes:
1. Shown model == used model across Settings default, --model, agent roles, and worker files
   (using a real test HOME so build_agent_from_spec reads the same config.toml as the server).
2. Unreadable config.toml (bytes 0xff 0xfe) in user HOME and project folder: new chat still starts,
   and all TOML config readers handle UnicodeDecodeError without crashing.
3. F273: Swarm, eval, and reopened old chats without a model work when server starts without --model.
4. F274: Invalid Ollama/LM Studio URLs (e.g. impossible port) are rejected with 400 before writing,
   an already-saved bad URL doesn't break Settings or leak passwords, and POST /api/settings/providers
   preserves saved passwords when the sanitized URL is sent back unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.models.test import TestModel

from maverick_harness.agent import loop as loop_mod
from maverick_harness.harness.cache import resolve_cache_ttl
from maverick_harness.harness.keep_awake import load_keep_awake_setting
from maverick_harness.harness.verify import resolve_verify_auto_enabled
from maverick_harness.lsp.config import load_lsp_config
from maverick_harness.permissions.readonly_commands import (
    load_read_only_commands_setting,
)
from maverick_harness.server import app as server_app_mod
from maverick_harness.server.app import create_app
from maverick_harness.store.sessions import StoredSession
from maverick_harness.store.tui_sessions import TuiSessionManager
from maverick_harness.telemetry.checks import load_checks
from maverick_harness.tools.lsp import _python_server_include_roots
from maverick_harness.tools.sleep import load_sleep_config

HEADERS = {"Authorization": "Bearer tok-check4"}


def _setup_home_and_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    """Point HOME at an isolated temp directory and configure OpenAI + Anthropic keys."""
    # Use the isolated test HOME (Path.home() is also patched by conftest.py)
    fake_home = Path.home()
    fake_home.mkdir(parents=True, exist_ok=True)
    ws = tmp_path / "project"
    ws.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-check4")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-check4")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_ollama_models",
        lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(
        "maverick_harness.agent.factory.detect_local_lmstudio_models",
        lambda *_a, **_kw: [],
    )
    # Run the real build_agent_from_spec, only stubbing the LLM model object itself.
    monkeypatch.setattr(
        loop_mod, "create_model", lambda *_a, **_kw: TestModel(custom_output_text="ok")
    )
    return fake_home, ws


def _make_real_home_server(
    tmp_path: Path,
    ws: Path,
    *,
    default_model: str = "",
    default_model_explicit: bool = False,
) -> Any:
    """Create the FastAPI app using default Path.home()-based settings/config/env paths."""
    return create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        api_token="tok-check4",
        default_model=default_model,
        default_model_explicit=default_model_explicit,
        default_workspace_root=ws,
        sessions_db_path=tmp_path / "sessions.db",
        tui_sessions_db_path=tmp_path / "tui_sessions.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        mcp_enabled=False,
        trace_sessions=False,
    )


def _assert_shown_equals_used(
    client: TestClient,
    *,
    agent_name: str,
    expected_model: str,
    workspace_root: Path | None = None,
) -> None:
    params: dict[str, str] = {"agent_name": agent_name}
    body: dict[str, Any] = {"agent_name": agent_name}
    if workspace_root is not None:
        params["workspace_root"] = str(workspace_root)
        body["workspace_root"] = str(workspace_root)

    shown_resp = client.get(
        "/api/sessions/default-model", params=params, headers=HEADERS
    )
    assert shown_resp.status_code == 200, shown_resp.text
    shown_model = shown_resp.json()["model_spec"]
    assert shown_model == expected_model

    created_resp = client.post("/api/sessions", json=body, headers=HEADERS)
    assert created_resp.status_code == 200, created_resp.text
    used_model = created_resp.json()["model_spec"]
    assert used_model == expected_model
    assert used_model == shown_model


def test_shown_model_equals_used_model_with_real_home_and_agent_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1: shown model == used model across Settings default, --model, plan role, and project build worker."""
    fake_home, ws = _setup_home_and_providers(tmp_path, monkeypatch)
    user_mav = fake_home / ".maverick"
    user_mav.mkdir(parents=True, exist_ok=True)

    model_aaa = "openai:gpt-5.4"
    model_bbb = "openai:gpt-5.4-mini"
    model_ccc = "anthropic:claude-sonnet-4-6"

    # Case 1: Settings default = bbb + ~/.maverick/config.toml main = ccc -> Build shows & uses bbb
    (user_mav / "config.toml").write_text(
        f'[models]\nmain = "{model_ccc}"\n', encoding="utf-8"
    )
    app_default = _make_real_home_server(
        tmp_path / "run1", ws, default_model="", default_model_explicit=False
    )
    with TestClient(app_default, base_url="http://127.0.0.1:8000") as client:
        r_patch = client.patch(
            "/api/settings", json={"default_model": model_bbb}, headers=HEADERS
        )
        assert r_patch.status_code == 200
        _assert_shown_equals_used(client, agent_name="build", expected_model=model_bbb)

    # Case 2: --model bbb + ~/.maverick/config.toml main = ccc (no Settings default) -> Build shows & uses bbb
    (user_mav / "settings.json").unlink(missing_ok=True)
    app_cli = _make_real_home_server(
        tmp_path / "run2", ws, default_model=model_bbb, default_model_explicit=True
    )
    with TestClient(app_cli, base_url="http://127.0.0.1:8000") as client:
        _assert_shown_equals_used(client, agent_name="build", expected_model=model_bbb)

    # Case 3: Settings default = aaa + ~/.maverick/config.toml plan = ccc
    #   -> Plan shows & uses ccc; Build shows & uses aaa
    (user_mav / "config.toml").write_text(
        f'[models]\nplan = "{model_ccc}"\n', encoding="utf-8"
    )
    app_plan = _make_real_home_server(
        tmp_path / "run3", ws, default_model="", default_model_explicit=False
    )
    with TestClient(app_plan, base_url="http://127.0.0.1:8000") as client:
        r_patch = client.patch(
            "/api/settings", json={"default_model": model_aaa}, headers=HEADERS
        )
        assert r_patch.status_code == 200
        _assert_shown_equals_used(client, agent_name="plan", expected_model=model_ccc)
        _assert_shown_equals_used(client, agent_name="build", expected_model=model_aaa)

        # Explicitly picking a model still wins even for Plan
        r_pick = client.post(
            "/api/sessions",
            json={"agent_name": "plan", "model_spec": model_bbb},
            headers=HEADERS,
        )
        assert r_pick.status_code == 200
        assert r_pick.json()["model_spec"] == model_bbb

    # Case 4: Project build worker file keeps working (beats Settings default aaa)
    proj_workers = ws / ".maverick" / "workers"
    proj_workers.mkdir(parents=True, exist_ok=True)
    (proj_workers / "build.md").write_text(
        f"---\nname: build\ndescription: Project build\nmodel: {model_ccc}\n---\nBuild.\n",
        encoding="utf-8",
    )
    with TestClient(app_plan, base_url="http://127.0.0.1:8000") as client:
        _assert_shown_equals_used(
            client, agent_name="build", expected_model=model_ccc, workspace_root=ws
        )

    # Case 5: Non-build project worker/role beats user role
    (proj_workers / "plan.md").write_text(
        f"---\nname: plan\ndescription: Project plan\nread_only: true\nmodel: {model_bbb}\n---\nPlan.\n",
        encoding="utf-8",
    )
    with TestClient(app_plan, base_url="http://127.0.0.1:8000") as client:
        _assert_shown_equals_used(
            client, agent_name="plan", expected_model=model_bbb, workspace_root=ws
        )


def test_unreadable_config_toml_in_user_and_project_still_starts_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 2: bytes 0xff 0xfe in user and project config.toml never break chat start or config readers."""
    fake_home, ws = _setup_home_and_providers(tmp_path, monkeypatch)

    user_cfg = fake_home / ".maverick" / "config.toml"
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_bytes(b"\xff\xfe")

    proj_cfg = ws / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True, exist_ok=True)
    proj_cfg.write_bytes(b"\xff\xfe")

    # Also test other TOML readers in the plan directly with unreadable bytes
    bad_check = ws / ".maverick" / "checks.toml"
    bad_check.parent.mkdir(parents=True, exist_ok=True)
    bad_check.write_bytes(b"\xff\xfe")
    (ws / "pyproject.toml").write_bytes(b"\xff\xfe")
    (ws / "pyrightconfig.json").write_bytes(b"\xff\xfe")

    assert resolve_cache_ttl("web", workspace_root=ws) in {"off", "5m", "1h"}
    assert load_sleep_config(workspace_root=ws).max_seconds > 0
    assert load_lsp_config(workspace_root=ws) is not None
    assert isinstance(load_read_only_commands_setting(ws)[0], bool)
    assert isinstance(resolve_verify_auto_enabled(ws), bool)
    assert isinstance(load_keep_awake_setting()[0], bool)
    checks_loaded = load_checks(workspace_root=ws)
    assert checks_loaded.errors
    assert isinstance(_python_server_include_roots(ws), list)

    app = _make_real_home_server(
        tmp_path / "run", ws, default_model="", default_model_explicit=False
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_health = client.get("/api/health", headers=HEADERS)
        assert r_health.status_code == 200
        r_settings = client.get(
            "/api/settings", params={"probe_local": "false"}, headers=HEADERS
        )
        assert r_settings.status_code == 200
        r_sess = client.post("/api/sessions", json={}, headers=HEADERS)
        assert r_sess.status_code == 200, r_sess.text
        assert r_sess.json()["model_spec"]


def test_f273_swarm_eval_and_reopen_without_model_when_server_has_no_cli_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F273: swarm, eval, and reopened old chats resolve the automatic model when started without --model."""
    _fake_home, ws = _setup_home_and_providers(tmp_path, monkeypatch)

    captured_swarm_models: list[str] = []
    captured_eval_models: list[str] = []

    class _FakeReport:
        def model_dump(self) -> dict[str, Any]:
            return {"ok": True, "results": []}

    class _FakeSwarmRunner:
        def __init__(self, *, default_model: str, **_kw: Any) -> None:
            captured_swarm_models.append(default_model)

        async def run_all(self, _tasks: Any) -> _FakeReport:
            return _FakeReport()

    class _FakeEvalRunner:
        def __init__(self, *, default_model: str, **_kw: Any) -> None:
            captured_eval_models.append(default_model)

        async def run(self, _cases: Any) -> _FakeReport:
            return _FakeReport()

    monkeypatch.setattr(server_app_mod, "SwarmRunner", _FakeSwarmRunner)
    monkeypatch.setattr(server_app_mod, "EvalRunner", _FakeEvalRunner)

    eval_file = ws / "sample.eval.json"
    eval_file.write_text(
        '[{"id": "c1", "prompt": "say hi"}]',
        encoding="utf-8",
    )

    tui_db = tmp_path / "run" / "tui_sessions.db"
    tui_mgr = TuiSessionManager(tui_db)
    stored_id = "tui-legacy-1"
    tui_mgr.save_session(
        StoredSession(
            session_id=stored_id,
            title="Legacy chat",
            agent_name="build",
            model_spec="",
            sandbox_type="local",
            workspace_root=str(ws),
        )
    )
    tui_mgr.close()

    app = _make_real_home_server(
        tmp_path / "run", ws, default_model="", default_model_explicit=False
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_health = client.get("/api/health", headers=HEADERS)
        assert r_health.status_code == 200
        auto_model = r_health.json()["default_model"]
        assert auto_model

        r_swarm = client.post(
            "/api/swarm/run",
            json={"tasks": [{"id": "t1", "prompt": "hi"}]},
            headers=HEADERS,
        )
        assert r_swarm.status_code == 200, r_swarm.text
        assert captured_swarm_models == [auto_model]

        r_eval = client.post(
            "/api/evals/run",
            json={"eval_file": "sample.eval.json"},
            headers=HEADERS,
        )
        assert r_eval.status_code == 200, r_eval.text
        assert captured_eval_models == [auto_model]

        r_reopen = client.post(
            f"/api/terminal-sessions/{stored_id}/open",
            json={},
            headers=HEADERS,
        )
        assert r_reopen.status_code == 200, r_reopen.text
        assert r_reopen.json()["model_spec"] == auto_model


def test_f274_invalid_provider_url_refused_and_legacy_providers_keeps_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F274: bad port returns 400 without writing .env; bad saved URL still opens Settings; legacy route keeps password."""
    fake_home, ws = _setup_home_and_providers(tmp_path, monkeypatch)
    env_path = fake_home / ".maverick" / ".env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    initial_env = "# original\n"
    env_path.write_text(initial_env, encoding="utf-8")

    app = _make_real_home_server(
        tmp_path / "run", ws, default_model="", default_model_explicit=False
    )
    bad_pw = "impossible-port-pw-99"
    bad_url = f"http://alice:{bad_pw}@127.0.0.1:99999/v1"

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # 1. Impossible port rejected by /api/settings/keys -> 400, .env untouched, Settings still opens
        r_bad1 = client.post(
            "/api/settings/keys",
            json={"ollama_base_url": bad_url, "save_to_env": True},
            headers=HEADERS,
        )
        assert r_bad1.status_code == 400
        assert env_path.read_text(encoding="utf-8") == initial_env
        assert os.getenv("OLLAMA_BASE_URL") is None
        r_get1 = client.get(
            "/api/settings", params={"probe_local": "false"}, headers=HEADERS
        )
        assert r_get1.status_code == 200

        # 2. Impossible port also rejected by older /api/settings/providers -> 400, .env untouched
        r_bad2 = client.post(
            "/api/settings/providers",
            json={"ollama_base_url": bad_url, "save_to_env": True},
            headers=HEADERS,
        )
        assert r_bad2.status_code == 400
        assert env_path.read_text(encoding="utf-8") == initial_env

        # 3. Bad address ALREADY present in .env & env -> Settings still opens and hides password
        monkeypatch.setenv("OLLAMA_BASE_URL", bad_url)
        env_path.write_text(f"OLLAMA_BASE_URL={bad_url}\n", encoding="utf-8")
        r_get_bad = client.get(
            "/api/settings", params={"probe_local": "false"}, headers=HEADERS
        )
        assert r_get_bad.status_code == 200, r_get_bad.text
        assert bad_pw not in r_get_bad.text
        assert r_get_bad.json()["providers"]["ollama"]["has_password"] is True

        # 4. Valid URL with password saved, then sanitized URL sent through older /api/settings/providers
        #    keeps the saved password intact in both os.environ and .env!
        good_pw = "keep-this-pw-42"
        good_url = f"http://alice:{good_pw}@127.0.0.1:11434/v1"
        r_save = client.post(
            "/api/settings/providers",
            json={"ollama_base_url": good_url, "save_to_env": True},
            headers=HEADERS,
        )
        assert r_save.status_code == 200, r_save.text
        assert good_pw not in r_save.text
        assert r_save.json()["ollama"]["base_url"] == "http://alice@127.0.0.1:11434/v1"
        assert r_save.json()["ollama"]["has_password"] is True
        assert os.getenv("OLLAMA_BASE_URL") == good_url

        r_unchanged = client.post(
            "/api/settings/providers",
            json={
                "ollama_base_url": "http://alice@127.0.0.1:11434/v1",
                "save_to_env": True,
            },
            headers=HEADERS,
        )
        assert r_unchanged.status_code == 200, r_unchanged.text
        assert good_pw not in r_unchanged.text
        assert os.getenv("OLLAMA_BASE_URL") == good_url
        assert good_pw in env_path.read_text(encoding="utf-8")
