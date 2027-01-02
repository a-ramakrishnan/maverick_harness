"""Tests for M50 PR 2B Check 3: new-chat model precedence and F266–F272 backend fixes."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from maverick_harness.agent import loop as loop_mod
from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agents.delegate import build_agent_from_spec
from maverick_harness.server import app as server_app_mod
from maverick_harness.server.app import create_app


def _make_server(
    tmp_path: Path,
    *,
    default_model: str = "",
    default_model_explicit: bool | None = False,
    workspace_root: Path | None = None,
    mcp_enabled: bool = False,
    mcp_config_path: Path | None = None,
    mcp_client_overrides: dict[str, Any] | None = None,
) -> tuple[Any, Path, Path, Path, Path]:
    ws = workspace_root or (tmp_path / "server_ws")
    ws.mkdir(parents=True, exist_ok=True)
    settings_path = tmp_path / "home" / ".maverick" / "settings.json"
    config_path = tmp_path / "home" / ".maverick" / "config.toml"
    env_path = tmp_path / "home" / ".maverick" / ".env"

    def builder(
        agent_name: str,
        **kwargs: Any,
    ) -> CodingAgent:
        orig_create = loop_mod.create_model
        loop_mod.create_model = lambda *_a, **_kw: FunctionModel(  # type: ignore[assignment]
            lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
        )
        try:
            return build_agent_from_spec(agent_name, **kwargs)
        finally:
            loop_mod.create_model = orig_create

    app = create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        sessions_db_path=tmp_path / "sessions.db",
        tui_sessions_db_path=tmp_path / "tui_sessions.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        default_workspace_root=ws,
        default_model=default_model,
        default_model_explicit=default_model_explicit,
        agent_builder=builder,
        api_token="tok-check3",
        settings_path=settings_path,
        user_config_path=config_path,
        user_env_path=env_path,
        acquire_db_lock=False,
        mcp_enabled=mcp_enabled,
        mcp_config_path=mcp_config_path,
        mcp_client_overrides=mcp_client_overrides,
    )
    return app, ws, settings_path, config_path, env_path


def test_new_chat_model_precedence_live_without_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact 5-level new-chat model order (plus --model) with 3 models, no restart."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-val")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-val")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        server_app_mod, "detect_local_ollama_models", lambda *_a, **_kw: []
    )
    monkeypatch.setattr(
        server_app_mod, "detect_local_lmstudio_models", lambda *_a, **_kw: []
    )

    proj_with_main = tmp_path / "proj_custom"
    (proj_with_main / ".maverick").mkdir(parents=True)
    m_proj = "anthropic:claude-haiku-4-5"
    (proj_with_main / ".maverick" / "config.toml").write_text(
        f'[models]\nmain = "{m_proj}"\n', encoding="utf-8"
    )

    app, _ws, _settings_path, _config_path, _env_path = _make_server(
        tmp_path, default_model="", default_model_explicit=False
    )
    headers = {"Authorization": "Bearer tok-check3"}

    m_settings = "openai:gpt-5.4-mini"
    m_user_cfg = "anthropic:claude-sonnet-4-6"
    m_picked = "openai:gpt-5.4"

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # 5. Automatic choice (no Settings default, no user config main, no project main)
        r_auto_def = client.get("/api/sessions/default-model", headers=headers)
        assert r_auto_def.status_code == 200
        auto_model = r_auto_def.json()["model_spec"]
        assert auto_model
        assert r_auto_def.json()["source"] == "auto"

        r_s0 = client.post("/api/sessions", headers=headers, json={})
        assert r_s0.status_code == 200
        assert r_s0.json()["model_spec"] == auto_model

        # 3. Choose default model in Settings -> takes effect immediately, no restart
        r_set = client.patch(
            "/api/settings", headers=headers, json={"default_model": m_settings}
        )
        assert r_set.status_code == 200
        assert r_set.json()["effective_default_model"] == m_settings
        assert (
            client.get("/api/sessions/default-model", headers=headers).json()[
                "model_spec"
            ]
            == m_settings
        )
        r_s1 = client.post("/api/sessions", headers=headers, json={})
        assert r_s1.status_code == 200
        assert r_s1.json()["model_spec"] == m_settings

        # Switch Settings default back to "Auto" ("") -> immediately back to auto choice
        r_auto_back = client.patch(
            "/api/settings", headers=headers, json={"default_model": ""}
        )
        assert r_auto_back.status_code == 200
        assert r_auto_back.json()["effective_default_model"] == auto_model
        r_s2 = client.post("/api/sessions", headers=headers, json={})
        assert r_s2.status_code == 200
        assert r_s2.json()["model_spec"] == auto_model

        # 4. Change `main` in user's config.toml via Settings -> read fresh, takes effect immediately
        r_role = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"main": m_user_cfg}},
        )
        assert r_role.status_code == 200
        assert r_role.json()["effective_default_model"] == m_user_cfg
        assert (
            client.get("/api/sessions/default-model", headers=headers).json()[
                "model_spec"
            ]
            == m_user_cfg
        )
        r_s3 = client.post("/api/sessions", headers=headers, json={})
        assert r_s3.status_code == 200
        assert r_s3.json()["model_spec"] == m_user_cfg

        # Settings default (3) beats user config.toml `main` (4)
        client.patch(
            "/api/settings", headers=headers, json={"default_model": m_settings}
        )
        r_s4 = client.post("/api/sessions", headers=headers, json={})
        assert r_s4.status_code == 200
        assert r_s4.json()["model_spec"] == m_settings

        # 2. Project's own `main` beats Settings default (3) and user config `main` (4)
        r_proj_def = client.get(
            "/api/sessions/default-model",
            headers=headers,
            params={"workspace_root": str(proj_with_main)},
        )
        assert r_proj_def.status_code == 200
        assert r_proj_def.json()["model_spec"] == m_proj
        assert r_proj_def.json()["source"] == "project"

        r_s5 = client.post(
            "/api/sessions",
            headers=headers,
            json={"workspace_root": str(proj_with_main)},
        )
        assert r_s5.status_code == 200
        assert r_s5.json()["model_spec"] == m_proj

        # 1. Explicit model picked on FirstScreen beats project's own `main` (2)
        r_s6 = client.post(
            "/api/sessions",
            headers=headers,
            json={"workspace_root": str(proj_with_main), "model_spec": m_picked},
        )
        assert r_s6.status_code == 200
        assert r_s6.json()["model_spec"] == m_picked


def test_cli_model_flag_wins_over_user_config_and_auto_but_not_settings_or_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-val")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-val")
    monkeypatch.setattr(
        server_app_mod, "detect_local_ollama_models", lambda *_a, **_kw: []
    )
    monkeypatch.setattr(
        server_app_mod, "detect_local_lmstudio_models", lambda *_a, **_kw: []
    )

    m_cli = "openai:gpt-5.4-mini"
    m_user_cfg = "anthropic:claude-sonnet-4-6"
    m_settings = "openai:gpt-5.4"

    app, _ws, _sp, config_path, _ep = _make_server(
        tmp_path, default_model=m_cli, default_model_explicit=True
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(f'[models]\nmain = "{m_user_cfg}"\n', encoding="utf-8")
    headers = {"Authorization": "Bearer tok-check3"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # --model beats user config.toml `main` (4) and automatic choice (5)
        r_cli = client.post("/api/sessions", headers=headers, json={})
        assert r_cli.status_code == 200
        assert r_cli.json()["model_spec"] == m_cli

        # Settings default (3) still wins over --model
        client.patch(
            "/api/settings", headers=headers, json={"default_model": m_settings}
        )
        r_set = client.post("/api/sessions", headers=headers, json={})
        assert r_set.status_code == 200
        assert r_set.json()["model_spec"] == m_settings


def test_f266_slow_ollama_does_not_freeze_other_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F266: a 5s stalled Ollama probe during GET /api/settings must not block other requests."""

    def slow_ollama(_url: str | None = None, **_kw: Any) -> list[str]:
        time.sleep(1.5)
        return []

    monkeypatch.setattr(server_app_mod, "detect_local_ollama_models", slow_ollama)
    monkeypatch.setattr(
        server_app_mod, "detect_local_lmstudio_models", lambda *_a, **_kw: []
    )
    app, _ws, _sp, _cp, _ep = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-check3"}

    async def _run() -> tuple[float, int, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as client:
            settings_task = asyncio.create_task(
                client.get("/api/settings", headers=headers)
            )
            await asyncio.sleep(0.1)
            t0 = time.monotonic()
            r_fast = await client.get(
                "/api/settings", params={"probe_local": "false"}, headers=headers
            )
            fast_elapsed = time.monotonic() - t0
            r_slow = await settings_task
            return fast_elapsed, r_fast.status_code, r_slow.status_code

    fast_elapsed, fast_status, slow_status = asyncio.run(_run())
    assert fast_status == 200
    assert slow_status == 200
    assert fast_elapsed < 0.5, f"Fast request was blocked for {fast_elapsed:.2f}s"


def test_f267_unreadable_utf8_and_symlinked_settings_and_config_files(
    tmp_path: Path,
) -> None:
    """F267: invalid UTF-8 bytes fall back cleanly; symlinks stay links and update real files."""
    app, _ws, settings_path, config_path, _ep = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-check3"}
    settings_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Invalid UTF-8 bytes (0xff 0xfe) in both settings.json and config.toml
    settings_path.write_bytes(b"\xff\xfe")
    config_path.write_bytes(b"\xff\xfe")

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_get = client.get(
            "/api/settings", params={"probe_local": "false"}, headers=headers
        )
        assert r_get.status_code == 200
        data = r_get.json()
        assert data["settings"]["appearance"] == "system"
        assert data["warnings"]
        assert data["config_error"]

        # Refuses to modify unreadable config.toml
        r_role = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"plan": "openai:gpt-5.4"}},
        )
        assert r_role.status_code == 400
        assert config_path.read_bytes() == b"\xff\xfe"

    # 2. Symlinks (dotfiles): writing updates the target file and keeps the symlink intact
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    real_settings = dotfiles / "mel-settings.json"
    real_config = dotfiles / "mel-config.toml"
    real_settings.write_text(json.dumps({"appearance": "light"}), encoding="utf-8")
    real_config.write_text("# keep dotfile comment\n[models]\n", encoding="utf-8")

    settings_path.unlink()
    config_path.unlink()
    settings_path.symlink_to(real_settings)
    config_path.symlink_to(real_config)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_p1 = client.patch(
            "/api/settings", headers=headers, json={"appearance": "dark"}
        )
        assert r_p1.status_code == 200
        assert settings_path.is_symlink()
        assert (
            json.loads(real_settings.read_text(encoding="utf-8"))["appearance"]
            == "dark"
        )

        r_p2 = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"plan": "openai:gpt-5.4-mini"}},
        )
        assert r_p2.status_code == 200
        assert config_path.is_symlink()
        cfg_text = real_config.read_text(encoding="utf-8")
        assert "# keep dotfile comment" in cfg_text
        assert 'plan = "openai:gpt-5.4-mini"' in cfg_text


def test_f268_readonly_dotenv_does_not_lock_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F268: failing to write read-only .env keeps old state and allows retry once writable."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        server_app_mod, "detect_local_ollama_models", lambda *_a, **_kw: []
    )
    monkeypatch.setattr(
        server_app_mod, "detect_local_lmstudio_models", lambda *_a, **_kw: []
    )

    app, _ws, _sp, _cp, env_path = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-check3"}
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("# existing\n", encoding="utf-8")
    os.chmod(env_path, 0o400)

    try:
        with TestClient(app, base_url="http://127.0.0.1:8000") as client:
            r_fail = client.post(
                "/api/settings/keys",
                headers=headers,
                json={"openai_api_key": "test-val-first", "save_to_env": True},
            )
            assert r_fail.status_code == 500
            assert ".env" in r_fail.json()["detail"]
            assert os.getenv("OPENAI_API_KEY") is None

            # Field must NOT be locked as "Set by environment"
            r_check = client.get(
                "/api/settings", params={"probe_local": "false"}, headers=headers
            )
            assert r_check.status_code == 200
            assert r_check.json()["providers"]["openai"]["env_override"] is False
            assert r_check.json()["providers"]["openai"]["configured"] is False

            # Once writable, retry succeeds cleanly
            os.chmod(env_path, 0o600)
            r_ok = client.post(
                "/api/settings/keys",
                headers=headers,
                json={"openai_api_key": "test-val-second", "save_to_env": True},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["providers"]["openai"]["configured"] is True
            assert r_ok.json()["providers"]["openai"]["source"] == "dotenv"
            assert "test-val-second" in env_path.read_text(encoding="utf-8")
    finally:
        if env_path.exists():
            os.chmod(env_path, 0o600)


def test_f271_delete_refused_during_attach_and_worktree_cleaned_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F271: DELETE returns 409 during folder attach, and failed attach removes created worktree & branch."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-val")
    monkeypatch.setattr(
        server_app_mod, "detect_local_ollama_models", lambda *_a, **_kw: []
    )
    monkeypatch.setattr(
        server_app_mod, "detect_local_lmstudio_models", lambda *_a, **_kw: []
    )

    repo = tmp_path / "git_proj"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "hello.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )

    entered_connect = asyncio.Event()
    release_connect = asyncio.Event()

    async def fake_connect(_self: Any) -> None:
        entered_connect.set()
        await release_connect.wait()
        raise RuntimeError("MCP server crashed during attach")

    monkeypatch.setattr(server_app_mod.McpSession, "connect", fake_connect)

    app, _ws, _sp, _cp, _ep = _make_server(
        tmp_path,
        default_model="openai:gpt-5.4-mini",
        default_model_explicit=True,
        mcp_enabled=False,
    )
    headers = {"Authorization": "Bearer tok-check3"}

    async def _run() -> tuple[int, int, str]:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as client:
            r_create = await client.post(
                "/api/sessions", headers=headers, json={"no_workspace": True}
            )
            assert r_create.status_code == 200
            sid = r_create.json()["session_id"]

            attach_task = asyncio.create_task(
                client.post(
                    f"/api/sessions/{sid}/workspace",
                    headers=headers,
                    json={"workspace_root": str(repo), "use_worktree": True},
                )
            )
            await asyncio.wait_for(entered_connect.wait(), timeout=5.0)

            # DELETE while attaching MUST return 409!
            r_del = await client.delete(f"/api/sessions/{sid}", headers=headers)
            release_connect.set()
            r_attach = await attach_task
            return r_del.status_code, r_attach.status_code, sid

    del_status, attach_status, sid = asyncio.run(_run())
    assert del_status == 409
    assert attach_status == 500

    # Verify the failed attach cleaned up BOTH the worktree folder and its git branch!
    branches = subprocess.run(
        ["git", "branch", "--list", f"mel/{sid}*"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert branches == "", f"Leftover branch after failed attach: {branches}"
    wt_list = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert sid not in wt_list, f"Leftover worktree after failed attach:\n{wt_list}"


def test_f272_ollama_url_password_hidden_in_response_and_preserved_on_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F272: password in OLLAMA_BASE_URL is never returned in API responses, yet still used and preserved."""
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)

    probed_urls: list[str] = []

    def fake_ollama(url: str | None = None, **_kw: Any) -> list[str]:
        if url:
            probed_urls.append(url)
        return ["ollama:qwen3.5:9b"]

    monkeypatch.setattr(server_app_mod, "detect_local_ollama_models", fake_ollama)
    monkeypatch.setattr(
        server_app_mod, "detect_local_lmstudio_models", lambda *_a, **_kw: []
    )

    app, _ws, _sp, _cp, env_path = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-check3"}
    secret_pw = "my-ollama-pass-7788"
    raw_url = f"http://alice:{secret_pw}@127.0.0.1:11434/v1"

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Save URL with password
        r_save = client.post(
            "/api/settings/keys",
            headers=headers,
            json={"ollama_base_url": raw_url, "save_to_env": True},
        )
        assert r_save.status_code == 200
        assert secret_pw not in r_save.text
        assert (
            r_save.json()["providers"]["ollama"]["base_url"]
            == "http://alice@127.0.0.1:11434/v1"
        )
        assert r_save.json()["providers"]["ollama"]["has_password"] is True
        assert raw_url in probed_urls

        # GET /api/settings also hides the password
        r_get = client.get("/api/settings", headers=headers)
        assert r_get.status_code == 200
        assert secret_pw not in r_get.text
        assert (
            r_get.json()["providers"]["ollama"]["base_url"]
            == "http://alice@127.0.0.1:11434/v1"
        )

        # Resubmitting the sanitized display URL keeps the saved password intact!
        probed_urls.clear()
        r_keep = client.post(
            "/api/settings/keys",
            headers=headers,
            json={
                "ollama_base_url": "http://alice@127.0.0.1:11434/v1",
                "save_to_env": True,
            },
        )
        assert r_keep.status_code == 200
        assert secret_pw not in r_keep.text
        assert os.environ["OLLAMA_BASE_URL"] == raw_url
        assert raw_url in probed_urls
        assert raw_url in env_path.read_text(encoding="utf-8")
