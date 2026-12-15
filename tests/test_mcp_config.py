"""Unit tests for Phase 1 of #65: MCP dependency and config loader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
