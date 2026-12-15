"""Unit tests for Phase 1 of #65: MCP dependency and config loader."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from maverick_harness.agent.factory import default_user_env_path
from maverick_harness.mcp.config import (
    DEFAULT_MCP_TIMEOUT,
    config_file_sha256,
    default_user_mcp_config_path,
    load_mcp_config,
    project_mcp_config_path,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_mcp_toolset_importable_from_pydantic_ai() -> None:
    from pydantic_ai.mcp import MCPToolset

    assert MCPToolset is not None


def test_missing_or_empty_files_return_no_servers(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    # Neither user nor project file exists
    res = load_mcp_config(workspace_root=workspace)
    assert res.servers == []
    assert res.errors == []

    # Empty (0-byte) user file and whitespace-only project file
    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_cfg.write_text("", encoding="utf-8")

    proj_cfg = project_mcp_config_path(workspace)
    proj_cfg.parent.mkdir(parents=True, exist_ok=True)
    proj_cfg.write_text("   \n\t  ", encoding="utf-8")

    res_empty = load_mcp_config(workspace_root=workspace)
    assert res_empty.servers == []
    assert res_empty.errors == []

    # Empty JSON object with no mcpServers key
    _write_json(user_cfg, {})
    res_obj = load_mcp_config(workspace_root=workspace)
    assert res_obj.servers == []
    assert res_obj.errors == []


def test_merge_order_user_then_project_override(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "shared": {
                    "command": sys.executable,
                    "args": ["-c", "print('user')"],
                    "timeout": 15,
                },
                "user_only": {
                    "url": "https://user.example.com/mcp",
                    "read_only": True,
                },
            }
        },
    )
    _write_json(
        project_mcp_config_path(workspace),
        {
            "mcpServers": {
                "shared": {
                    "command": sys.executable,
                    "args": ["-c", "print('project')"],
                    "timeout": 45,
                },
                "project_only": {
                    "url": "https://project.example.com/sse",
                },
            }
        },
    )

    res = load_mcp_config(workspace_root=workspace)
    assert res.errors == []
    assert [s.name for s in res.servers] == ["shared", "user_only", "project_only"]

    by_name = {s.name: s for s in res.servers}
    assert by_name["shared"].status == "ready"
    assert by_name["shared"].source == "project"
    assert by_name["shared"].args == ["-c", "print('project')"]
    assert by_name["shared"].timeout == 45.0
    assert by_name["shared"].runs_on_host is True

    assert by_name["user_only"].status == "ready"
    assert by_name["user_only"].source == "user"
    assert by_name["user_only"].transport == "http"
    assert by_name["user_only"].read_only is True
    assert by_name["user_only"].runs_on_host is False

    assert by_name["project_only"].status == "ready"
    assert by_name["project_only"].source == "project"
    assert by_name["project_only"].transport == "sse"
    assert by_name["project_only"].timeout == DEFAULT_MCP_TIMEOUT


def test_missing_env_var_marks_server_skipped_without_raising(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "stdio_missing": {
                    "command": sys.executable,
                    "args": ["--token", "${SECRET_A}"],
                    "env": {"API_KEY": "${SECRET_B}"},
                },
                "http_missing": {
                    "url": "https://api.example.com/mcp",
                    "headers": {"Authorization": "Bearer ${EMPTY_TOKEN}"},
                },
                "http_ok": {
                    "url": "https://${API_HOST}/mcp",
                    "headers": {"Authorization": "Bearer ${GOOD_TOKEN}"},
                },
            }
        },
    )

    res = load_mcp_config(
        workspace_root=workspace,
        env={
            "API_HOST": "mcp.example.com",
            "GOOD_TOKEN": "super-secret-value-1234",
            "EMPTY_TOKEN": "",
        },
    )
    assert res.errors == []
    by_name = {s.name: s for s in res.servers}

    assert by_name["stdio_missing"].status == "skipped"
    assert "SECRET_A" in by_name["stdio_missing"].reason
    assert "SECRET_B" in by_name["stdio_missing"].reason

    assert by_name["http_missing"].status == "skipped"
    assert "EMPTY_TOKEN" in by_name["http_missing"].reason

    ok = by_name["http_ok"]
    assert ok.status == "ready"
    assert ok.url == "https://mcp.example.com/mcp"
    assert ok.headers == {"Authorization": "Bearer super-secret-value-1234"}
    assert "super-secret-value-1234" not in json.dumps(ok.safe_summary())


def test_disabled_server_is_skipped(tmp_path: Path) -> None:
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "off_server": {
                    "command": "nonexistent-binary-xyz",
                    "env": {"TOKEN": "${UNSET_VAR}"},
                    "disabled": True,
                }
            }
        },
    )

    res = load_mcp_config(env={})
    assert res.errors == []
    assert len(res.servers) == 1
    srv = res.servers[0]
    assert srv.status == "skipped"
    assert srv.disabled is True
    assert "disabled" in srv.reason.lower()
    assert res.ready_servers == []
    assert len(res.skipped_servers) == 1


def test_invalid_json_gives_clear_error_without_dropping_other_file(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    user_cfg = default_user_mcp_config_path()
    _write_json(
        user_cfg,
        {"mcpServers": {"good": {"url": "https://ok.example.com/mcp"}}},
    )

    proj_cfg = project_mcp_config_path(workspace)
    proj_cfg.parent.mkdir(parents=True, exist_ok=True)
    proj_cfg.write_text('{"mcpServers": {bad json', encoding="utf-8")

    res = load_mcp_config(workspace_root=workspace)
    assert len(res.errors) == 1
    assert res.errors[0].path == proj_cfg
    assert res.errors[0].source == "project"
    assert "Invalid JSON" in res.errors[0].message
    assert "line 1" in res.errors[0].message
    assert [s.name for s in res.ready_servers] == ["good"]

    # Non-object root and non-object mcpServers also report clear errors
    proj_cfg.write_text("[]", encoding="utf-8")
    res_list = load_mcp_config(workspace_root=workspace)
    assert len(res_list.errors) == 1
    assert "JSON object" in res_list.errors[0].message

    _write_json(proj_cfg, {"mcpServers": ["not-a-dict"]})
    res_bad_map = load_mcp_config(workspace_root=workspace)
    assert len(res_bad_map.errors) == 1
    assert "mcpServers" in res_bad_map.errors[0].message


def test_entry_with_both_command_and_url_uses_command(tmp_path: Path) -> None:
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "dual": {
                    "command": sys.executable,
                    "args": ["-m", "http.server"],
                    "url": "https://ignored.example.com/mcp",
                    "headers": {"Authorization": "Bearer ${UNUSED_URL_VAR}"},
                }
            }
        },
    )

    res = load_mcp_config(env={})
    assert res.errors == []
    assert len(res.servers) == 1
    srv = res.servers[0]
    assert srv.status == "ready"
    assert srv.transport == "stdio"
    assert srv.command == sys.executable
    assert srv.args == ["-m", "http.server"]
    assert srv.url is None


def test_missing_command_and_mel_only_options_validation(tmp_path: Path) -> None:
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "missing_bin": {
                    "command": "definitely-not-a-real-binary-99999",
                },
                "neither_transport": {
                    "read_only": True,
                },
                "bad_trust": {
                    "url": "https://ok.example.com/mcp",
                    "trust": "trust_everything",
                },
                "bad_timeout": {
                    "url": "https://ok.example.com/mcp",
                    "timeout": -5,
                },
                "mel_options": {
                    "url": "https://docs.example.com/mcp",
                    "tools": ["search_docs", "get_page"],
                    "read_only": True,
                    "trust": "read_only_hints",
                    "timeout": 12.5,
                },
            }
        },
    )

    res = load_mcp_config()
    assert res.errors == []
    by_name = {s.name: s for s in res.servers}

    assert by_name["missing_bin"].status == "skipped"
    assert "not found" in by_name["missing_bin"].reason.lower()

    assert by_name["neither_transport"].status == "skipped"
    assert "command" in by_name["neither_transport"].reason.lower()

    assert by_name["bad_trust"].status == "skipped"
    assert "trust" in by_name["bad_trust"].reason.lower()

    assert by_name["bad_timeout"].status == "skipped"
    assert "timeout" in by_name["bad_timeout"].reason.lower()

    ok = by_name["mel_options"]
    assert ok.status == "ready"
    assert ok.tools == ["search_docs", "get_page"]
    assert ok.read_only is True
    assert ok.trust == "read_only_hints"
    assert ok.timeout == 12.5


def test_explicit_config_path_and_sha256(tmp_path: Path) -> None:
    _write_json(
        default_user_mcp_config_path(),
        {"mcpServers": {"from_user": {"url": "https://user.example.com/mcp"}}},
    )

    explicit = tmp_path / "custom-mcp.json"
    missing_res = load_mcp_config(explicit_config_path=explicit)
    assert missing_res.servers == []
    assert len(missing_res.errors) == 1
    assert "not found" in missing_res.errors[0].message.lower()

    _write_json(
        explicit,
        {"mcpServers": {"from_explicit": {"url": "https://explicit.example.com/mcp"}}},
    )
    res = load_mcp_config(explicit_config_path=explicit)
    assert res.errors == []
    assert [s.name for s in res.ready_servers] == ["from_explicit"]
    assert res.ready_servers[0].source == "explicit"
    assert len(config_file_sha256(explicit)) == 64


def test_80_invalid_server_names_are_skipped() -> None:
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "my server": {"url": "https://a.example.com/mcp"},
                "a.b": {"url": "https://b.example.com/mcp"},
                "x" * 33: {"url": "https://c.example.com/mcp"},
                "x" * 70: {"url": "https://d.example.com/mcp"},
                " valid": {"url": "https://e.example.com/mcp"},
                "abc\n": {"url": "https://f.example.com/mcp"},
                "good_name-1": {"url": "https://ok.example.com/mcp"},
                "a" * 32: {"url": "https://max.example.com/mcp"},
            }
        },
    )

    res = load_mcp_config()
    assert res.errors == []
    by_name = {s.name: s for s in res.servers}

    for bad in ("my server", "a.b", "x" * 33, "x" * 70, " valid", "abc\n"):
        assert by_name[bad].status == "skipped"
        assert "server name" in by_name[bad].reason.lower()

    assert by_name["good_name-1"].status == "ready"
    assert by_name["a" * 32].status == "ready"


def test_81_secrets_not_leaked_in_repr_or_skip_reasons() -> None:
    secret_tok = "sk-super-secret-token-987654"
    secret_env = "env-secret-value-54321"
    secret_url_key = "url-secret-key-112233"
    secret_arg = "arg-secret-token-445566"
    secret_cwd = "cwd-secret-dir-778899"

    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "ok_http": {
                    "url": "https://mcp.example.com/mcp?key=${URL_KEY}",
                    "headers": {"Authorization": "Bearer ${API_TOK}"},
                },
                "ok_stdio": {
                    "command": sys.executable,
                    "args": ["--token", "${ARG_SEC}"],
                    "env": {"MY_SECRET": "${ENV_SEC}"},
                    "cwd": "/tmp/${CWD_SEC}",
                },
                "bad_url": {
                    "url": "ftp://mcp.example.com/${URL_KEY}",
                },
                "bad_cmd": {
                    "command": "missing-bin-${API_TOK}",
                },
            }
        },
    )

    res = load_mcp_config(
        env={
            "API_TOK": secret_tok,
            "ENV_SEC": secret_env,
            "URL_KEY": secret_url_key,
            "ARG_SEC": secret_arg,
            "CWD_SEC": secret_cwd,
        }
    )
    by_name = {s.name: s for s in res.servers}

    # repr() must not expose command, args, cwd, env, headers, or url secrets
    for entry in (by_name["ok_http"], by_name["ok_stdio"]):
        assert entry.status == "ready"
        rendered = repr(entry)
        assert secret_tok not in rendered
        assert secret_env not in rendered
        assert secret_url_key not in rendered
        assert secret_arg not in rendered
        assert secret_cwd not in rendered

    # Skip reasons and safe_summary() must use raw unexpanded command / URL
    bad_url = by_name["bad_url"]
    assert bad_url.status == "skipped"
    assert secret_url_key not in bad_url.reason
    assert "${URL_KEY}" in bad_url.reason
    assert secret_url_key not in json.dumps(bad_url.safe_summary())

    bad_cmd = by_name["bad_cmd"]
    assert bad_cmd.status == "skipped"
    assert secret_tok not in bad_cmd.reason
    assert "${API_TOK}" in bad_cmd.reason
    assert secret_tok not in json.dumps(bad_cmd.safe_summary())


def test_82_env_var_default_syntax_is_expanded() -> None:
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "default_port": {
                    "url": "http://localhost:${PORT:-8080}/mcp",
                    "headers": {"X-Mode": "${MODE:-dev}", "X-Opt": "${OPT:-}"},
                },
                "override_port": {
                    "url": "http://localhost:${SET_PORT:-8080}/mcp",
                },
                "empty_uses_default": {
                    "url": "http://localhost:${EMPTY_PORT:-9090}/mcp",
                },
            }
        },
    )

    res = load_mcp_config(env={"SET_PORT": "7070", "EMPTY_PORT": ""})
    assert res.errors == []
    by_name = {s.name: s for s in res.servers}

    assert by_name["default_port"].status == "ready"
    assert by_name["default_port"].url == "http://localhost:8080/mcp"
    assert by_name["default_port"].headers == {"X-Mode": "dev", "X-Opt": ""}

    assert by_name["override_port"].status == "ready"
    assert by_name["override_port"].url == "http://localhost:7070/mcp"

    assert by_name["empty_uses_default"].status == "ready"
    assert by_name["empty_uses_default"].url == "http://localhost:9090/mcp"


def test_83_relative_command_and_cwd_resolve_against_workspace_and_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    workspace = tmp_path / "my_project"
    (workspace / "sub").mkdir(parents=True)
    proj_script = workspace / "server.sh"
    proj_script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    proj_script.chmod(stat.S_IRWXU)

    user_cfg = default_user_mcp_config_path()
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    user_script = user_cfg.parent / "user_srv.sh"
    user_script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    user_script.chmod(stat.S_IRWXU)

    _write_json(
        user_cfg,
        {
            "mcpServers": {
                "user_rel": {
                    "command": "./user_srv.sh",
                }
            }
        },
    )
    _write_json(
        project_mcp_config_path(workspace),
        {
            "mcpServers": {
                "proj_rel_cwd": {
                    "command": "./server.sh",
                    "cwd": "./sub",
                },
                "proj_default_cwd": {
                    "command": "./server.sh",
                },
            }
        },
    )

    res = load_mcp_config(workspace_root=workspace)
    assert res.errors == []
    by_name = {s.name: s for s in res.servers}

    assert by_name["user_rel"].status == "ready"
    assert by_name["user_rel"].command == str(user_script.resolve())
    assert by_name["user_rel"].cwd == str(workspace.resolve())

    assert by_name["proj_rel_cwd"].status == "ready"
    assert by_name["proj_rel_cwd"].command == str(proj_script.resolve())
    assert by_name["proj_rel_cwd"].cwd == str((workspace / "sub").resolve())

    assert by_name["proj_default_cwd"].status == "ready"
    assert by_name["proj_default_cwd"].command == str(proj_script.resolve())
    assert by_name["proj_default_cwd"].cwd == str(workspace.resolve())


def test_84_loads_keys_from_user_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.delenv("MAVERICK_TEST_MCP_TOKEN_84", raising=False)

    env_file = default_user_env_path()
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text(
        "MAVERICK_TEST_MCP_TOKEN_84=loaded-from-maverick-dotenv\n",
        encoding="utf-8",
    )
    _write_json(
        default_user_mcp_config_path(),
        {
            "mcpServers": {
                "dotenv_srv": {
                    "url": "https://api.example.com/mcp",
                    "headers": {
                        "Authorization": "Bearer ${MAVERICK_TEST_MCP_TOKEN_84}"
                    },
                }
            }
        },
    )

    try:
        res = load_mcp_config(workspace_root=workspace)
        assert res.errors == []
        assert len(res.ready_servers) == 1
        assert res.ready_servers[0].headers == {
            "Authorization": "Bearer loaded-from-maverick-dotenv"
        }
    finally:
        os.environ.pop("MAVERICK_TEST_MCP_TOKEN_84", None)
