"""MCP server config discovery, ${VAR} expansion, validation, and merging.

Supports the standard ``mcpServers`` JSON format used by Claude Desktop, Claude Code,
and Cursor across:
- User config: ``~/.maverick/mcp.json``
- Project config: ``<workspace>/.maverick/mcp.json`` (same server name replaces user)
- Optional explicit config file (for ``--mcp-config``)

Mel-only per-server options:
- ``disabled`` (bool, default False)
- ``tools`` (list[str] | None, allow list of tool names)
- ``read_only`` (bool, default False; whether read-only agents receive this server)
- ``trust`` (``"default"`` | ``"read_only_hints"``, default ``"default"``)
- ``timeout`` (float seconds, default 30.0)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

from maverick_harness.agent import factory as _agent_factory

DEFAULT_MCP_TIMEOUT: float = 30.0
VALID_TRUST_VALUES: frozenset[str] = frozenset({"default", "read_only_hints"})
VALID_HTTP_SCHEMES: frozenset[str] = frozenset({"http", "https"})

McpServerSource = Literal["user", "project", "explicit", "acp"]
McpTransportKind = Literal["stdio", "http", "sse"]
McpTrustMode = Literal["default", "read_only_hints"]
McpConfigStatus = Literal["ready", "skipped"]

_SERVER_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def default_user_mcp_config_path() -> Path:
    """Return the per-user MCP config path (~/.maverick/mcp.json)."""
    return Path.home() / ".maverick" / "mcp.json"


def project_mcp_config_path(workspace_root: Path) -> Path:
    """Return the per-project MCP config path (<workspace>/.maverick/mcp.json)."""
    return workspace_root / ".maverick" / "mcp.json"


def config_file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of an MCP config file's raw bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class McpConfigError:
    """A file-level error encountered while loading an MCP config file."""

    path: Path
    source: McpServerSource
    message: str


@dataclass
class McpServerEntry:
    """Normalized MCP server configuration, marked either ready or skipped."""

    name: str
    status: McpConfigStatus
    reason: str = ""
    source: McpServerSource = "user"
    source_path: Path | None = None
    transport: McpTransportKind | None = None

    # Stdio transport fields
    command: str | None = field(default=None, repr=False)
    args: list[str] = field(default_factory=list, repr=False)
    env: dict[str, str] = field(default_factory=dict, repr=False)
    cwd: str | None = field(default=None, repr=False)

    # HTTP / SSE transport fields
    url: str | None = field(default=None, repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)

    # Mel-only options
    disabled: bool = False
    tools: list[str] | None = None
    read_only: bool = False
    trust: McpTrustMode = "default"
    timeout: float = DEFAULT_MCP_TIMEOUT

    @property
    def runs_on_host(self) -> bool:
        """True for stdio servers, which execute on the host even under --sandbox docker."""
        return self.transport == "stdio"

    def safe_summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary without exposing env/header secrets."""
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "source": self.source,
            "transport": self.transport,
            "disabled": self.disabled,
            "tools": list(self.tools) if self.tools is not None else None,
            "read_only": self.read_only,
            "trust": self.trust,
            "timeout": self.timeout,
            "runs_on_host": self.runs_on_host,
        }


@dataclass
class McpConfigLoadResult:
    """Merged MCP server entries and any file-level config errors."""

    servers: list[McpServerEntry] = field(default_factory=list)
    errors: list[McpConfigError] = field(default_factory=list)
    user_config_path: Path | None = None
    project_config_path: Path | None = None
    explicit_config_path: Path | None = None

    @property
    def ready_servers(self) -> list[McpServerEntry]:
        return [s for s in self.servers if s.status == "ready"]

    @property
    def skipped_servers(self) -> list[McpServerEntry]:
        return [s for s in self.servers if s.status == "skipped"]


def _expand_env_vars(text: str, env_map: Mapping[str, str]) -> tuple[str, list[str]]:
    """Expand ``${VAR}`` and ``${VAR:-default}`` references; returns (expanded, missing)."""
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2)
        val = env_map.get(var_name)
        if val is None or val == "":
            if default_val is not None:
                return default_val
            if var_name not in missing:
                missing.append(var_name)
            return match.group(0)
        return val

    return _ENV_VAR_RE.sub(_replace, text), missing


def _is_path_command(command: str) -> bool:
    """Return True if ``command`` looks like a filesystem path rather than a bare binary name."""
    return (
        "/" in command
        or os.sep in command
        or "\\" in command
        or command.startswith("~")
    )


def _resolve_base_dir(
    *,
    source: McpServerSource,
    source_path: Path | None,
    workspace_root: Path | None,
) -> Path | None:
    if source == "project":
        if workspace_root is not None:
            return workspace_root.resolve()
        return source_path.parent.resolve() if source_path is not None else None
    if source in ("user", "explicit"):
        if source_path is not None:
            return source_path.parent.resolve()
        return workspace_root.resolve() if workspace_root is not None else None
    return workspace_root.resolve() if workspace_root is not None else None


def _command_exists(command: str) -> bool:
    """Return True if ``command`` resolves to an executable file on disk or PATH."""
    expanded = os.path.expanduser(command)
    if shutil.which(expanded) is not None:
        return True
    # Also accept direct file paths that exist and are executable
    if "/" in expanded or (os.sep in expanded) or ("\\" in expanded):
        candidate = Path(expanded)
        return candidate.is_file() and os.access(candidate, os.X_OK)
    return False


def _skipped(
    name: str,
    reason: str,
    *,
    source: McpServerSource,
    source_path: Path | None,
    transport: McpTransportKind | None = None,
    disabled: bool = False,
    tools: list[str] | None = None,
    read_only: bool = False,
    trust: McpTrustMode = "default",
    timeout: float = DEFAULT_MCP_TIMEOUT,
) -> McpServerEntry:
    return McpServerEntry(
        name=name,
        status="skipped",
        reason=reason,
        source=source,
        source_path=source_path,
        transport=transport,
        disabled=disabled,
        tools=tools,
        read_only=read_only,
        trust=trust,
        timeout=timeout,
    )


def parse_mcp_server_entry(
    name: str,
    raw: Any,
    *,
    source: McpServerSource = "user",
    source_path: Path | None = None,
    workspace_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    check_command_exists: bool = True,
) -> McpServerEntry:
    """Validate and expand one server entry from ``mcpServers``."""
    if not isinstance(name, str) or not name.strip():
        return _skipped(
            str(name),
            "Server name must be a non-empty string.",
            source=source,
            source_path=source_path,
        )
    if not _SERVER_NAME_RE.fullmatch(name):
        return _skipped(
            name,
            f"Invalid server name {name!r}: must match [A-Za-z0-9_-] and be 1-32 characters.",
            source=source,
            source_path=source_path,
        )
    clean_name = name

    if not isinstance(raw, dict):
        return _skipped(
            clean_name,
            "Server configuration must be a JSON object.",
            source=source,
            source_path=source_path,
        )

    env_map: Mapping[str, str] = env if env is not None else os.environ

    # Mel-only options
    raw_disabled = raw.get("disabled", False)
    if not isinstance(raw_disabled, bool):
        return _skipped(
            clean_name,
            "'disabled' must be a boolean.",
            source=source,
            source_path=source_path,
        )

    raw_read_only = raw.get("read_only", False)
    if not isinstance(raw_read_only, bool):
        return _skipped(
            clean_name,
            "'read_only' must be a boolean.",
            source=source,
            source_path=source_path,
            disabled=raw_disabled,
        )

    raw_trust = raw.get("trust", "default")
    if not isinstance(raw_trust, str) or raw_trust not in VALID_TRUST_VALUES:
        allowed = ", ".join(sorted(VALID_TRUST_VALUES))
        return _skipped(
            clean_name,
            f"Invalid 'trust' value {raw_trust!r}. Expected one of: {allowed}.",
            source=source,
            source_path=source_path,
            disabled=raw_disabled,
            read_only=raw_read_only,
        )
    trust: McpTrustMode = cast(McpTrustMode, raw_trust)

    raw_timeout = raw.get("timeout", DEFAULT_MCP_TIMEOUT)
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or float(raw_timeout) <= 0
    ):
        return _skipped(
            clean_name,
            "'timeout' must be a positive number of seconds.",
            source=source,
            source_path=source_path,
            disabled=raw_disabled,
            read_only=raw_read_only,
            trust=trust,
        )
    timeout = float(raw_timeout)

    raw_tools = raw.get("tools")
    tools: list[str] | None = None
    if raw_tools is not None:
        if not isinstance(raw_tools, list) or not all(
            isinstance(t, str) and t.strip() for t in raw_tools
        ):
            return _skipped(
                clean_name,
                "'tools' must be a list of non-empty tool names.",
                source=source,
                source_path=source_path,
                disabled=raw_disabled,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )
        tools = [t.strip() for t in raw_tools]

    if raw_disabled:
        return _skipped(
            clean_name,
            "Disabled in config.",
            source=source,
            source_path=source_path,
            disabled=True,
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    has_command = "command" in raw and raw["command"] is not None
    has_url = "url" in raw and raw["url"] is not None

    if not has_command and not has_url:
        return _skipped(
            clean_name,
            "Server entry must specify either 'command' (stdio) or 'url' (HTTP/SSE).",
            source=source,
            source_path=source_path,
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    # When both 'command' and 'url' are present, prefer 'command' (stdio).
    if has_command:
        raw_cmd = raw["command"]
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            return _skipped(
                clean_name,
                "'command' must be a non-empty string.",
                source=source,
                source_path=source_path,
                transport="stdio",
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )

        raw_args = raw.get("args", [])
        if not isinstance(raw_args, list) or not all(
            isinstance(a, str) for a in raw_args
        ):
            return _skipped(
                clean_name,
                "'args' must be a list of strings.",
                source=source,
                source_path=source_path,
                transport="stdio",
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )

        raw_env = raw.get("env", {})
        if not isinstance(raw_env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_env.items()
        ):
            return _skipped(
                clean_name,
                "'env' must be an object mapping variable names to string values.",
                source=source,
                source_path=source_path,
                transport="stdio",
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )

        raw_cwd = raw.get("cwd")
        if raw_cwd is not None and (
            not isinstance(raw_cwd, str) or not raw_cwd.strip()
        ):
            return _skipped(
                clean_name,
                "'cwd' must be a non-empty string.",
                source=source,
                source_path=source_path,
                transport="stdio",
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )

        missing_vars: list[str] = []

        def _collect_missing(found: list[str]) -> None:
            for v in found:
                if v not in missing_vars:
                    missing_vars.append(v)

        raw_cmd_stripped = raw_cmd.strip()
        cmd_expanded, m = _expand_env_vars(raw_cmd_stripped, env_map)
        _collect_missing(m)

        expanded_args: list[str] = []
        for arg in raw_args:
            exp_arg, m = _expand_env_vars(arg, env_map)
            _collect_missing(m)
            expanded_args.append(exp_arg)

        expanded_env: dict[str, str] = {}
        for k, v in raw_env.items():
            exp_v, m = _expand_env_vars(v, env_map)
            _collect_missing(m)
            expanded_env[k] = exp_v

        expanded_cwd: str | None = None
        if raw_cwd is not None:
            expanded_cwd, m = _expand_env_vars(raw_cwd.strip(), env_map)
            _collect_missing(m)

        if missing_vars:
            return _skipped(
                clean_name,
                f"Missing environment variable(s): {', '.join(missing_vars)}.",
                source=source,
                source_path=source_path,
                transport="stdio",
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )

        base_dir = _resolve_base_dir(
            source=source,
            source_path=source_path,
            workspace_root=workspace_root,
        )
        resolved_command = cmd_expanded
        if _is_path_command(cmd_expanded):
            cmd_path = Path(os.path.expanduser(cmd_expanded))
            if not cmd_path.is_absolute() and base_dir is not None:
                cmd_path = (base_dir / cmd_path).resolve()
            resolved_command = str(cmd_path)

        resolved_cwd: str | None = None
        if expanded_cwd is not None:
            cwd_path = Path(os.path.expanduser(expanded_cwd))
            if not cwd_path.is_absolute() and base_dir is not None:
                cwd_path = (base_dir / cwd_path).resolve()
            resolved_cwd = str(cwd_path)
        elif workspace_root is not None:
            resolved_cwd = str(workspace_root.resolve())

        if check_command_exists and not _command_exists(resolved_command):
            return _skipped(
                clean_name,
                f"Command '{raw_cmd_stripped}' not found on PATH.",
                source=source,
                source_path=source_path,
                transport="stdio",
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
            )

        return McpServerEntry(
            name=clean_name,
            status="ready",
            source=source,
            source_path=source_path,
            transport="stdio",
            command=resolved_command,
            args=expanded_args,
            env=expanded_env,
            cwd=resolved_cwd,
            disabled=False,
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    # HTTP / SSE transport
    raw_url = raw["url"]
    if not isinstance(raw_url, str) or not raw_url.strip():
        return _skipped(
            clean_name,
            "'url' must be a non-empty string.",
            source=source,
            source_path=source_path,
            transport="http",
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    raw_headers = raw.get("headers", {})
    if not isinstance(raw_headers, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw_headers.items()
    ):
        return _skipped(
            clean_name,
            "'headers' must be an object mapping header names to string values.",
            source=source,
            source_path=source_path,
            transport="http",
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    raw_transport = raw.get("transport") or raw.get("type")
    if raw_transport is not None and (
        not isinstance(raw_transport, str)
        or raw_transport.lower()
        not in {"http", "streamable_http", "streamable-http", "sse"}
    ):
        return _skipped(
            clean_name,
            f"Unsupported HTTP transport {raw_transport!r}. Expected 'http' or 'sse'.",
            source=source,
            source_path=source_path,
            transport="http",
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    missing_vars = []
    raw_url_stripped = raw_url.strip()
    url_expanded, m_url = _expand_env_vars(raw_url_stripped, env_map)
    for v in m_url:
        if v not in missing_vars:
            missing_vars.append(v)

    expanded_headers: dict[str, str] = {}
    for k, v in raw_headers.items():
        exp_v, m_h = _expand_env_vars(v, env_map)
        for mv in m_h:
            if mv not in missing_vars:
                missing_vars.append(mv)
        expanded_headers[k] = exp_v

    if missing_vars:
        return _skipped(
            clean_name,
            f"Missing environment variable(s): {', '.join(missing_vars)}.",
            source=source,
            source_path=source_path,
            transport="http",
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    parsed_url = urlparse(url_expanded)
    if parsed_url.scheme.lower() not in VALID_HTTP_SCHEMES or not parsed_url.netloc:
        return _skipped(
            clean_name,
            f"Invalid MCP server URL {raw_url_stripped!r}; must use http:// or https://.",
            source=source,
            source_path=source_path,
            transport="http",
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    transport_kind: McpTransportKind = "http"
    if (
        isinstance(raw_transport, str) and raw_transport.lower() == "sse"
    ) or parsed_url.path.rstrip("/").endswith("/sse"):
        transport_kind = "sse"

    return McpServerEntry(
        name=clean_name,
        status="ready",
        source=source,
        source_path=source_path,
        transport=transport_kind,
        url=url_expanded,
        headers=expanded_headers,
        disabled=False,
        tools=tools,
        read_only=raw_read_only,
        trust=trust,
        timeout=timeout,
    )


def _read_config_file(
    path: Path,
    *,
    source: McpServerSource,
    workspace_root: Path | None,
    env: Mapping[str, str],
    check_command_exists: bool,
    missing_is_error: bool = False,
) -> tuple[list[McpServerEntry], McpConfigError | None]:
    if not path.exists():
        if missing_is_error:
            return [], McpConfigError(
                path=path,
                source=source,
                message=f"MCP config file not found: '{path}'.",
            )
        return [], None

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [], McpConfigError(
            path=path,
            source=source,
            message=f"Could not read MCP config '{path}': {exc}",
        )

    if not raw_text.strip():
        return [], None

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [], McpConfigError(
            path=path,
            source=source,
            message=(
                f"Invalid JSON in MCP config '{path}' "
                f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
            ),
        )

    if not isinstance(data, dict):
        return [], McpConfigError(
            path=path,
            source=source,
            message=f"Invalid MCP config '{path}': top-level value must be a JSON object.",
        )

    servers_obj = data.get("mcpServers")
    if servers_obj is None:
        return [], None

    if not isinstance(servers_obj, dict):
        return [], McpConfigError(
            path=path,
            source=source,
            message=f"Invalid MCP config '{path}': 'mcpServers' must be a JSON object.",
        )

    entries: list[McpServerEntry] = []
    for srv_name, srv_raw in servers_obj.items():
        entries.append(
            parse_mcp_server_entry(
                srv_name,
                srv_raw,
                source=source,
                source_path=path,
                workspace_root=workspace_root,
                env=env,
                check_command_exists=check_command_exists,
            )
        )
    return entries, None


def load_mcp_config(
    *,
    workspace_root: Path | None = None,
    user_config_path: Path | None = None,
    explicit_config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    check_command_exists: bool = True,
) -> McpConfigLoadResult:
    """Load, validate, expand, and merge MCP server configs.

    - If ``explicit_config_path`` is provided, loads only that file.
    - Otherwise loads ``~/.maverick/mcp.json`` (or ``user_config_path``) followed by
      ``<workspace_root>/.maverick/mcp.json``; a project server with the same name
      replaces the user server.
    """
    if env is None:
        _agent_factory.load_harness_env()
        env_map: Mapping[str, str] = os.environ
    else:
        env_map = env
    result = McpConfigLoadResult()
    merged: dict[str, McpServerEntry] = {}

    if explicit_config_path is not None:
        resolved = explicit_config_path.expanduser()
        result.explicit_config_path = resolved
        entries, err = _read_config_file(
            resolved,
            source="explicit",
            workspace_root=workspace_root,
            env=env_map,
            check_command_exists=check_command_exists,
            missing_is_error=True,
        )
        if err is not None:
            result.errors.append(err)
        for entry in entries:
            merged[entry.name] = entry
        result.servers = list(merged.values())
        return result

    user_path = (
        user_config_path.expanduser()
        if user_config_path is not None
        else default_user_mcp_config_path()
    )
    result.user_config_path = user_path
    user_entries, user_err = _read_config_file(
        user_path,
        source="user",
        workspace_root=workspace_root,
        env=env_map,
        check_command_exists=check_command_exists,
        missing_is_error=False,
    )
    if user_err is not None:
        result.errors.append(user_err)
    for entry in user_entries:
        merged[entry.name] = entry

    if workspace_root is not None:
        proj_path = project_mcp_config_path(workspace_root)
        same_file = False
        try:
            same_file = proj_path.resolve() == user_path.resolve()
        except OSError:
            same_file = False
        if not same_file:
            result.project_config_path = proj_path
            proj_entries, proj_err = _read_config_file(
                proj_path,
                source="project",
                workspace_root=workspace_root,
                env=env_map,
                check_command_exists=check_command_exists,
                missing_is_error=False,
            )
            if proj_err is not None:
                result.errors.append(proj_err)
            for entry in proj_entries:
                merged[entry.name] = entry

    result.servers = list(merged.values())
    return result
