"""Tests for M50 PR 2B Phase 5: ~/.maverick/settings.json & safe tomlkit config.toml editing."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.server.app import create_app
from maverick_harness.store.settings import (
    ConfigFileError,
    SettingsValidationError,
    load_user_settings,
    save_user_settings_patch,
    update_user_role_models,
)


def _make_server(
    tmp_path: Path,
    *,
    api_token: str = "tok-phase5",
    allow_api_auto_approve: bool = False,
    workspace_root: Path | None = None,
) -> tuple[Any, Path, Path, Path]:
    ws = workspace_root or (tmp_path / "project")
    ws.mkdir(parents=True, exist_ok=True)
    settings_path = tmp_path / "home" / ".maverick" / "settings.json"
    config_path = tmp_path / "home" / ".maverick" / "config.toml"
    env_path = tmp_path / "home" / ".maverick" / ".env"

    def builder(
        model_spec: str,
        root: Path | None,
        sandbox: Any,
        policy: Any,
        **_kwargs: Any,
    ) -> CodingAgent:
        return CodingAgent(
            model=FunctionModel(
                lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")])
            ),
            model_spec=model_spec,
            workspace_root=root,
            sandbox=sandbox,
            policy=policy,
            auto_approve=False,
        )

    app = create_app(
        traces_dir=tmp_path / "traces",
        outputs_dir=tmp_path / "outputs",
        sessions_db_path=tmp_path / "sessions.db",
        tui_sessions_db_path=tmp_path / "tui_sessions.db",
        telemetry_db_path=tmp_path / "telemetry.db",
        provenance_db_path=tmp_path / "provenance.db",
        default_workspace_root=ws,
        agent_builder=builder,
        api_token=api_token,
        allow_api_auto_approve=allow_api_auto_approve,
        settings_path=settings_path,
        user_config_path=config_path,
        user_env_path=env_path,
        acquire_db_lock=False,
        mcp_enabled=False,
    )
    return app, settings_path, config_path, env_path


def test_settings_defaults_persist_and_file_mode(tmp_path: Path) -> None:
    app, settings_path, _cfg, _env = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-phase5"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r0 = client.get("/api/settings", headers=headers)
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["settings"] == {
            "appearance": "system",
            "text_size": "default",
            "send_key": "enter",
            "default_model": "",
            "default_permission_mode": "supervised",
            "default_use_worktree": False,
            "default_sandbox": "local",
            "trace_summaries": False,
        }
        assert d0["warnings"] == []
        assert not settings_path.exists()

        r1 = client.patch(
            "/api/settings",
            headers=headers,
            json={
                "appearance": "dark",
                "text_size": "large",
                "send_key": "cmd_enter",
                "default_model": "openai:gpt-5.4-mini",
                "default_permission_mode": "auto_edits",
                "default_use_worktree": True,
                "default_sandbox": "docker",
                "trace_summaries": True,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["settings"]["appearance"] == "dark"
        assert d1["settings"]["text_size"] == "large"
        assert d1["settings"]["send_key"] == "cmd_enter"
        assert d1["settings"]["default_model"] == "openai:gpt-5.4-mini"
        assert d1["settings"]["default_permission_mode"] == "auto_edits"
        assert d1["settings"]["default_use_worktree"] is True
        assert d1["settings"]["default_sandbox"] == "docker"
        assert d1["settings"]["trace_summaries"] is True

    assert settings_path.is_file()
    if os.name == "posix":
        mode = stat.S_IMODE(settings_path.stat().st_mode)
        assert mode == 0o600

    # Reload in a fresh app instance: settings must persist.
    app2, _, _, _ = _make_server(tmp_path)
    with TestClient(app2, base_url="http://127.0.0.1:8000") as client2:
        r2 = client2.get("/api/settings", headers=headers)
        assert r2.status_code == 200
        assert r2.json()["settings"]["appearance"] == "dark"
        assert r2.json()["settings"]["default_permission_mode"] == "auto_edits"
        assert r2.json()["settings"]["send_key"] == "cmd_enter"


def test_full_access_refused_in_request_and_hand_edited_file(tmp_path: Path) -> None:
    # Even when allow_api_auto_approve=True on the server, full_access must NEVER be saved as default!
    app, settings_path, _cfg, _env = _make_server(tmp_path, allow_api_auto_approve=True)
    headers = {"Authorization": "Bearer tok-phase5"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_bad = client.patch(
            "/api/settings",
            headers=headers,
            json={"default_permission_mode": "full_access"},
        )
        assert r_bad.status_code == 400
        assert "full access" in r_bad.json()["detail"].lower()
        assert not settings_path.exists()

    # Now hand-write full_access directly into settings.json.
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(
            {
                "appearance": "dark",
                "default_permission_mode": "full_access",
            }
        ),
        encoding="utf-8",
    )

    loaded = load_user_settings(settings_path)
    assert loaded.settings.default_permission_mode == "supervised"
    assert loaded.settings.appearance == "dark"
    assert any("full_access" in w for w in loaded.warnings)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_get = client.get("/api/settings", headers=headers)
        assert r_get.status_code == 200
        data = r_get.json()
        assert data["settings"]["default_permission_mode"] == "supervised"
        assert data["allow_api_auto_approve"] is True
        assert any("full_access" in w for w in data["warnings"])


def test_broken_settings_json_falls_back_to_defaults(tmp_path: Path) -> None:
    app, settings_path, _cfg, _env = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-phase5"}
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text("{not valid json", encoding="utf-8")

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r = client.get("/api/settings", headers=headers)
        assert r.status_code == 200
        data = r.json()
        assert data["settings"]["appearance"] == "system"
        assert data["settings"]["default_permission_mode"] == "supervised"
        assert data["warnings"]


def test_keys_never_enter_settings_json_or_api_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OLLAMA_BASE_URL",
        "LMSTUDIO_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    app, settings_path, _cfg, env_path = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-phase5"}
    fake_secret = "test-value-neverleak-987654321"

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # 1. Trying to store a key via PATCH /api/settings is refused.
        r_refuse = client.patch(
            "/api/settings",
            headers=headers,
            json={"openai_api_key": fake_secret},
        )
        assert r_refuse.status_code == 400
        assert not settings_path.exists()

        # 2. Save key for session only (save_to_env=False): nothing written to .env or settings.json,
        #    and NO part of the key appears anywhere in the response!
        r_sess = client.post(
            "/api/settings/keys",
            headers=headers,
            json={"openai_api_key": fake_secret, "save_to_env": False},
        )
        assert r_sess.status_code == 200
        body_text = r_sess.text
        assert fake_secret not in body_text
        assert "neverleak" not in body_text
        assert "987654321" not in body_text
        assert "masked_key" not in body_text
        assert r_sess.json()["providers"]["openai"]["configured"] is True
        assert r_sess.json()["providers"]["openai"]["status"] == "saved"
        assert r_sess.json()["providers"]["openai"]["source"] == "session"
        assert not env_path.exists()
        assert not settings_path.exists()

        # 3. Save key to ~/.maverick/.env (save_to_env=True): stored ONLY in .env (0600),
        #    never in settings.json, never in GET /api/settings response.
        r_save = client.post(
            "/api/settings/keys",
            headers=headers,
            json={"openai_api_key": fake_secret, "save_to_env": True},
        )
        assert r_save.status_code == 200
        assert fake_secret not in r_save.text
        assert "987654321" not in r_save.text
        assert r_save.json()["providers"]["openai"]["source"] == "dotenv"
        assert env_path.is_file()
        assert fake_secret in env_path.read_text(encoding="utf-8")
        if os.name == "posix":
            assert stat.S_IMODE(env_path.stat().st_mode) == 0o600

        r_get = client.get("/api/settings", headers=headers)
        assert r_get.status_code == 200
        assert fake_secret not in r_get.text
        assert "987654321" not in r_get.text
        assert "masked_key" not in r_get.text

    # 4. Hand-editing a key into settings.json is ignored with a warning and stripped on next save.
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps({"appearance": "light", "anthropic_api_key": fake_secret}),
        encoding="utf-8",
    )
    loaded = load_user_settings(settings_path)
    assert any("anthropic_api_key" in w for w in loaded.warnings)
    save_user_settings_patch({"text_size": "small"}, path=settings_path)
    assert fake_secret not in settings_path.read_text(encoding="utf-8")


def test_env_override_reported_and_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_val = "test-value-env-123456"
    monkeypatch.setenv("ANTHROPIC_API_KEY", env_val)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app, _settings, _cfg, env_path = _make_server(tmp_path)
    headers = {"Authorization": "Bearer tok-phase5"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_get = client.get("/api/settings", headers=headers)
        assert r_get.status_code == 200
        anth = r_get.json()["providers"]["anthropic"]
        assert anth["configured"] is True
        assert anth["status"] == "saved"
        assert anth["source"] == "env"
        assert anth["env_override"] is True
        assert env_val not in r_get.text

        # Attempting to overwrite an environment-controlled key is refused.
        r_post = client.post(
            "/api/settings/keys",
            headers=headers,
            json={"anthropic_api_key": "test-replacement-key", "save_to_env": True},
        )
        assert r_post.status_code == 400
        assert "environment" in r_post.json()["detail"].lower()
        assert os.environ["ANTHROPIC_API_KEY"] == env_val
        assert not env_path.exists()


def test_config_toml_role_editing_preserves_comments_and_refuses_broken_toml(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "project"
    ws.mkdir(parents=True)
    app, _settings, config_path, _env = _make_server(tmp_path, workspace_root=ws)
    headers = {"Authorization": "Bearer tok-phase5"}

    original_toml = (
        "# Top comment that must stay\n"
        "[cache]\n"
        'ttl = "5m"  # keep inline cache comment\n\n'
        "[models]\n"
        "# Role comment for main\n"
        'main = "openai:gpt-5.4-mini"  # favorite fast model\n'
        'explore = "ollama:qwen3.5:9b"\n'
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(original_toml, encoding="utf-8")

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_patch = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={
                "roles": {
                    "plan": "anthropic:claude-sonnet-4-6",
                    "fallback": ["openai:gpt-5.4", "anthropic:claude-haiku-4-5"],
                }
            },
        )
        assert r_patch.status_code == 200
        updated_text = config_path.read_text(encoding="utf-8")
        assert "# Top comment that must stay" in updated_text
        assert "# keep inline cache comment" in updated_text
        assert "# Role comment for main" in updated_text
        assert "# favorite fast model" in updated_text
        assert 'explore = "ollama:qwen3.5:9b"' in updated_text
        assert 'plan = "anthropic:claude-sonnet-4-6"' in updated_text

        # Clearing a role deletes only that key and keeps everything else + comments.
        r_clear = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"explore": ""}},
        )
        assert r_clear.status_code == 200
        cleared_text = config_path.read_text(encoding="utf-8")
        assert "explore =" not in cleared_text
        assert "# Top comment that must stay" in cleared_text
        assert 'plan = "anthropic:claude-sonnet-4-6"' in cleared_text

    # Broken TOML must be refused WITHOUT modifying the file.
    broken = "[models\nmain = 'unterminated\n"
    config_path.write_text(broken, encoding="utf-8")
    with pytest.raises(ConfigFileError):
        update_user_role_models({"plan": "openai:gpt-5.4"}, config_path=config_path)
    assert config_path.read_text(encoding="utf-8") == broken

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_broken = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"plan": "openai:gpt-5.4"}},
        )
        assert r_broken.status_code == 400
        assert config_path.read_text(encoding="utf-8") == broken


def test_project_config_role_override_reported_and_not_overwritten(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "project"
    proj_cfg = ws / ".maverick" / "config.toml"
    proj_cfg.parent.mkdir(parents=True)
    proj_text = '[models]\nreviewer = "anthropic:claude-sonnet-4-6"\n'
    proj_cfg.write_text(proj_text, encoding="utf-8")

    app, _settings, config_path, _env = _make_server(tmp_path, workspace_root=ws)
    headers = {"Authorization": "Bearer tok-phase5"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r_get = client.get("/api/settings", headers=headers)
        assert r_get.status_code == 200
        roles = {r["role"]: r for r in r_get.json()["role_models"]}
        assert roles["reviewer"]["project_override"] is True
        assert roles["reviewer"]["project_value"] == ["anthropic:claude-sonnet-4-6"]
        assert roles["plan"]["project_override"] is False

        # Refused for project-overridden role; project file stays untouched.
        r_refuse = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"reviewer": "openai:gpt-5.4-mini"}},
        )
        assert r_refuse.status_code == 400
        assert "project" in r_refuse.json()["detail"].lower()
        assert proj_cfg.read_text(encoding="utf-8") == proj_text
        assert not config_path.exists()

        # Non-overridden role can still be saved to user config.toml.
        r_ok = client.patch(
            "/api/settings/roles",
            headers=headers,
            json={"roles": {"plan": "openai:gpt-5.4-mini"}},
        )
        assert r_ok.status_code == 200
        assert config_path.is_file()
        assert proj_cfg.read_text(encoding="utf-8") == proj_text


def test_settings_endpoints_require_api_token(tmp_path: Path) -> None:
    app, _settings, _cfg, _env = _make_server(tmp_path, api_token="secret-abc")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        assert client.get("/api/settings").status_code == 401
        assert (
            client.patch("/api/settings", json={"appearance": "dark"}).status_code
            == 401
        )
        assert (
            client.patch(
                "/api/settings/roles", json={"roles": {"plan": ""}}
            ).status_code
            == 401
        )
        assert (
            client.post("/api/settings/keys", json={"save_to_env": False}).status_code
            == 401
        )


def test_settings_validation_rejects_unknown_and_invalid_values(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    with pytest.raises(SettingsValidationError):
        save_user_settings_patch({"unknown_field": 123}, path=p)
    with pytest.raises(SettingsValidationError):
        save_user_settings_patch({"appearance": "neon"}, path=p)
    with pytest.raises(SettingsValidationError):
        save_user_settings_patch({"default_permission_mode": "full_access"}, path=p)
    with pytest.raises(SettingsValidationError):
        save_user_settings_patch({"default_model": "not-a-provider-spec"}, path=p)
