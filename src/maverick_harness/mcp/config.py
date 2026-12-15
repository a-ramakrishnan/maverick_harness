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
- ``risk`` (str risk class or ``{"default": ..., "tools": {name: risk}}``)
- ``always_ask`` (list[str], tool names that always require once-only approval)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

from dotenv import dotenv_values

from maverick_harness.agent import factory as _agent_factory
from maverick_harness.permissions.risk import RiskClass

DEFAULT_MCP_TIMEOUT: float = 30.0
VALID_TRUST_VALUES: frozenset[str] = frozenset({"default", "read_only_hints"})
VALID_RISK_VALUES: frozenset[str] = frozenset(r.value for r in RiskClass)
VALID_HTTP_SCHEMES: frozenset[str] = frozenset({"http", "https"})

McpServerSource = Literal["user", "project", "explicit", "acp"]
McpTransportKind = Literal["stdio", "http", "sse"]
McpTrustMode = Literal["default", "read_only_hints"]
McpConfigStatus = Literal["ready", "skipped"]

_SERVER_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
_INVALID_NAME_CHAR_RE = re.compile(r"[^A-Za-z0-9_-]")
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
    risk_default: RiskClass | None = None
    risk_tools: dict[str, RiskClass] = field(default_factory=dict)
    always_ask: list[str] = field(default_factory=list)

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
            "risk_default": self.risk_default.value
            if self.risk_default is not None
            else None,
            "risk_tools": {k: v.value for k, v in self.risk_tools.items()},
            "always_ask": list(self.always_ask),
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
    project_config_bytes: bytes | None = field(default=None, repr=False)
    project_config_sha256: str | None = None
    replaced_user_servers: dict[str, McpServerEntry] = field(default_factory=dict)

    @property
    def ready_servers(self) -> list[McpServerEntry]:
        return [s for s in self.servers if s.status == "ready"]

    @property
    def skipped_servers(self) -> list[McpServerEntry]:
        return [s for s in self.servers if s.status == "skipped"]

    @property
    def project_servers(self) -> list[McpServerEntry]:
        return [s for s in self.servers if s.source == "project"]

    @property
    def ready_project_servers(self) -> list[McpServerEntry]:
        return [
            s for s in self.servers if s.source == "project" and s.status == "ready"
        ]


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
    risk_default: RiskClass | None = None,
    risk_tools: dict[str, RiskClass] | None = None,
    always_ask: list[str] | None = None,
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
        risk_default=risk_default,
        risk_tools=dict(risk_tools) if risk_tools is not None else {},
        always_ask=list(always_ask) if always_ask is not None else [],
    )


def _parse_risk_config(
    raw_risk: Any,
) -> tuple[RiskClass | None, dict[str, RiskClass], str | None]:
    """Parse ``risk`` option (string or ``{default, tools}`` dict). Returns (default, tools, error)."""
    if raw_risk is None:
        return None, {}, None
    allowed_str = ", ".join(sorted(VALID_RISK_VALUES))
    if isinstance(raw_risk, str):
        if raw_risk not in VALID_RISK_VALUES:
            return (
                None,
                {},
                f"Invalid 'risk' value {raw_risk!r}. Expected one of: {allowed_str}.",
            )
        return RiskClass(raw_risk), {}, None
    if isinstance(raw_risk, dict):
        unknown = set(raw_risk.keys()) - {"default", "tools"}
        if unknown:
            return (
                None,
                {},
                f"Unknown key(s) in 'risk': {', '.join(sorted(unknown))}. Expected 'default' and/or 'tools'.",
            )
        risk_default: RiskClass | None = None
        if "default" in raw_risk and raw_risk["default"] is not None:
            raw_def = raw_risk["default"]
            if not isinstance(raw_def, str) or raw_def not in VALID_RISK_VALUES:
                return (
                    None,
                    {},
                    f"Invalid 'risk.default' value {raw_def!r}. Expected one of: {allowed_str}.",
                )
            risk_default = RiskClass(raw_def)
        risk_tools: dict[str, RiskClass] = {}
        if "tools" in raw_risk and raw_risk["tools"] is not None:
            raw_map = raw_risk["tools"]
            if not isinstance(raw_map, dict):
                return (
                    None,
                    {},
                    "'risk.tools' must be an object mapping tool names to risk classes.",
                )
            for tname, tval in raw_map.items():
                if not isinstance(tname, str) or not tname.strip():
                    return (
                        None,
                        {},
                        "'risk.tools' keys must be non-empty tool names.",
                    )
                if not isinstance(tval, str) or tval not in VALID_RISK_VALUES:
                    return (
                        None,
                        {},
                        f"Invalid 'risk.tools' value {tval!r} for tool '{tname}'. Expected one of: {allowed_str}.",
                    )
                risk_tools[tname.strip()] = RiskClass(tval)
        return risk_default, risk_tools, None
    return (
        None,
        {},
        "'risk' must be a risk class string or an object with 'default' and/or 'tools'.",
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

    risk_default, risk_tools, risk_err = _parse_risk_config(raw.get("risk"))
    if risk_err is not None:
        return _skipped(
            clean_name,
            risk_err,
            source=source,
            source_path=source_path,
            disabled=raw_disabled,
            tools=tools,
            read_only=raw_read_only,
            trust=trust,
            timeout=timeout,
        )

    raw_always_ask = raw.get("always_ask")
    always_ask: list[str] = []
    if raw_always_ask is not None:
        if not isinstance(raw_always_ask, list) or not all(
            isinstance(t, str) and t.strip() for t in raw_always_ask
        ):
            return _skipped(
                clean_name,
                "'always_ask' must be a list of non-empty tool names.",
                source=source,
                source_path=source_path,
                disabled=raw_disabled,
                tools=tools,
                read_only=raw_read_only,
                trust=trust,
                timeout=timeout,
                risk_default=risk_default,
                risk_tools=risk_tools,
            )
        always_ask = [t.strip() for t in raw_always_ask]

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
            risk_default=risk_default,
            risk_tools=risk_tools,
            always_ask=always_ask,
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
            risk_default=risk_default,
            risk_tools=risk_tools,
            always_ask=always_ask,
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
        risk_default=risk_default,
        risk_tools=risk_tools,
        always_ask=always_ask,
    )


def _read_config_file(
    path: Path,
    *,
    source: McpServerSource,
    workspace_root: Path | None,
    env: Mapping[str, str],
    check_command_exists: bool,
    missing_is_error: bool = False,
) -> tuple[list[McpServerEntry], McpConfigError | None, bytes | None]:
    if not path.exists():
        if missing_is_error:
            return (
                [],
                McpConfigError(
                    path=path,
                    source=source,
                    message=f"MCP config file not found: '{path}'.",
                ),
                None,
            )
        return [], None, None

    try:
        raw_bytes = path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return (
            [],
            McpConfigError(
                path=path,
                source=source,
                message=f"Could not read MCP config '{path}': {exc}",
            ),
            None,
        )

    if not raw_text.strip():
        return [], None, raw_bytes

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return (
            [],
            McpConfigError(
                path=path,
                source=source,
                message=(
                    f"Invalid JSON in MCP config '{path}' "
                    f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
                ),
            ),
            raw_bytes,
        )

    if not isinstance(data, dict):
        return (
            [],
            McpConfigError(
                path=path,
                source=source,
                message=f"Invalid MCP config '{path}': top-level value must be a JSON object.",
            ),
            raw_bytes,
        )

    servers_obj = data.get("mcpServers")
    if servers_obj is None:
        return [], None, raw_bytes

    if not isinstance(servers_obj, dict):
        return (
            [],
            McpConfigError(
                path=path,
                source=source,
                message=f"Invalid MCP config '{path}': 'mcpServers' must be a JSON object.",
            ),
            raw_bytes,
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
    return entries, None, raw_bytes


def _default_mcp_env() -> dict[str, str]:
    """Build an env mapping from ~/.maverick/.env + os.environ without mutating os.environ."""
    env_map: dict[str, str] = {}
    user_env = _agent_factory.default_user_env_path()
    if user_env.is_file():
        for k, v in dotenv_values(user_env).items():
            if k and v is not None:
                env_map[k] = v
    env_map.update(os.environ)
    return env_map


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
    env_map: Mapping[str, str] = _default_mcp_env() if env is None else env
    result = McpConfigLoadResult()
    merged: dict[str, McpServerEntry] = {}

    if explicit_config_path is not None:
        resolved = explicit_config_path.expanduser()
        result.explicit_config_path = resolved
        entries, err, _ = _read_config_file(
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
    user_entries, user_err, _ = _read_config_file(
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
            proj_entries, proj_err, proj_bytes = _read_config_file(
                proj_path,
                source="project",
                workspace_root=workspace_root,
                env=env_map,
                check_command_exists=check_command_exists,
                missing_is_error=False,
            )
            if proj_bytes is not None:
                result.project_config_bytes = proj_bytes
                result.project_config_sha256 = hashlib.sha256(proj_bytes).hexdigest()
            if proj_err is not None:
                result.errors.append(proj_err)
            for entry in proj_entries:
                prev = merged.get(entry.name)
                if prev is not None and prev.source == "user":
                    result.replaced_user_servers[entry.name] = prev
                merged[entry.name] = entry

    result.servers = list(merged.values())
    return result


def resolve_mcp_config(
    *,
    workspace_root: Path | None = None,
    mcp_config_path: Path | None = None,
    mcp_enabled: bool = True,
    env: Mapping[str, str] | None = None,
    check_command_exists: bool = True,
) -> McpConfigLoadResult:
    """Resolve MCP config according to CLI/server flags (--mcp-config / --no-mcp).

    - When ``mcp_enabled`` is False (``--no-mcp``), returns an empty result without reading files.
    - When ``mcp_config_path`` is set (``--mcp-config PATH``), loads only that file.
    - Otherwise loads ``~/.maverick/mcp.json`` + ``<workspace>/.maverick/mcp.json``.
    """
    if not mcp_enabled:
        return McpConfigLoadResult()
    return load_mcp_config(
        workspace_root=workspace_root,
        explicit_config_path=mcp_config_path,
        env=env,
        check_command_exists=check_command_exists,
    )


def format_mcp_config_warnings(config_result: McpConfigLoadResult) -> list[str]:
    """Return human-readable startup warning strings for any MCP config file errors."""
    return [
        f"MCP config warning ({err.path}): {err.message}"
        for err in config_result.errors
    ]


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _kv_pairs_to_dict(items: Any) -> dict[str, str]:
    """Convert ACP EnvVariable/HttpHeader lists (or plain dicts) into a dict[str, str]."""
    if items is None:
        return {}
    if isinstance(items, Mapping):
        return {str(k): str(v) for k, v in items.items()}
    out: dict[str, str] = {}
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        for item in items:
            name = _get_field(item, "name")
            value = _get_field(item, "value")
            if isinstance(name, str) and name:
                out[name] = "" if value is None else str(value)
    return out


def clean_acp_server_name(raw_name: str, seen: set[str]) -> str:
    """Sanitize a client-supplied MCP server name to [A-Za-z0-9_-]{1,32} and deduplicate."""
    base = _INVALID_NAME_CHAR_RE.sub("_", raw_name or "")
    if not base:
        base = "mcp_server"
    base = base[:32]
    candidate = base
    n = 2
    while candidate in seen:
        suffix = f"_{n}"
        candidate = f"{base[: 32 - len(suffix)]}{suffix}"
        n += 1
    seen.add(candidate)
    return candidate


def convert_acp_mcp_servers(
    acp_servers: Sequence[Any] | None,
    *,
    workspace_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    check_command_exists: bool = True,
) -> list[McpServerEntry]:
    """Convert ACP MCP server descriptors (Zed/editor) into validated McpServerEntry items."""
    if not acp_servers:
        return []
    env_map: Mapping[str, str] = _default_mcp_env() if env is None else env

    entries: list[McpServerEntry] = []
    seen_names: set[str] = set()
    for srv in acp_servers:
        raw_name = str(_get_field(srv, "name", "") or "")
        clean_name = clean_acp_server_name(raw_name, seen_names)
        srv_type = _get_field(srv, "type")
        cls_name = type(srv).__name__

        if srv_type == "acp" or cls_name in {"AcpMcpServer", "McpServerAcp"}:
            entries.append(
                _skipped(
                    clean_name,
                    "runs through the editor; not supported",
                    source="acp",
                    source_path=None,
                    transport="stdio",
                )
            )
            continue

        if srv_type in {"http", "sse"} or cls_name in {
            "HttpMcpServer",
            "McpServerHttp",
            "SseMcpServer",
            "McpServerSse",
        }:
            transport_str = (
                str(srv_type).lower()
                if isinstance(srv_type, str) and srv_type
                else ("sse" if "Sse" in cls_name else "http")
            )
            raw_obj: dict[str, Any] = {
                "type": transport_str,
                "url": _get_field(srv, "url"),
                "headers": _kv_pairs_to_dict(_get_field(srv, "headers")),
            }
            entries.append(
                parse_mcp_server_entry(
                    clean_name,
                    raw_obj,
                    source="acp",
                    source_path=None,
                    workspace_root=workspace_root,
                    env=env_map,
                    check_command_exists=check_command_exists,
                )
            )
            continue

        # Default: stdio (McpServerStdio has command/args/env and no type field)
        raw_args = _get_field(srv, "args", [])
        raw_stdio: dict[str, Any] = {
            "type": "stdio",
            "command": _get_field(srv, "command"),
            "args": list(raw_args)
            if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes))
            else [],
            "env": _kv_pairs_to_dict(_get_field(srv, "env")),
        }
        entries.append(
            parse_mcp_server_entry(
                clean_name,
                raw_stdio,
                source="acp",
                source_path=None,
                workspace_root=workspace_root,
                env=env_map,
                check_command_exists=check_command_exists,
            )
        )

    return entries


def merge_mcp_config_with_acp(
    base: McpConfigLoadResult,
    acp_entries: Sequence[McpServerEntry],
) -> McpConfigLoadResult:
    """Merge ACP-supplied MCP servers onto a loaded config; ACP servers win on name clashes."""
    merged: dict[str, McpServerEntry] = {e.name: e for e in base.servers}
    replaced = dict(base.replaced_user_servers)
    for entry in acp_entries:
        merged[entry.name] = entry
        replaced.pop(entry.name, None)
    return McpConfigLoadResult(
        servers=list(merged.values()),
        errors=list(base.errors),
        user_config_path=base.user_config_path,
        project_config_path=base.project_config_path,
        explicit_config_path=base.explicit_config_path,
        project_config_bytes=base.project_config_bytes,
        project_config_sha256=base.project_config_sha256,
        replaced_user_servers=replaced,
    )
