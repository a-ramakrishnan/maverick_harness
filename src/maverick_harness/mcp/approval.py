"""Project MCP config approval store, workspace script fingerprinting, and raw prompt summaries.

A repository's ``<workspace>/.maverick/mcp.json`` can execute arbitrary commands on the host
or forward ``${VAR}`` environment variables to external URLs. Mel therefore never starts
project-defined MCP servers until the user explicitly approves the config's fingerprint
(config file SHA-256 + SHA-256 of any workspace executables/scripts it references).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import sys
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

ApprovalState = Literal["approved", "declined", "unknown", "changed"]
ApprovalDecision = Literal["approved", "declined"]

STORE_VERSION: int = 1

# Runners that can download or execute changing remote code without mcp.json changing.
DYNAMIC_RUNNER_PROGRAMS: frozenset[str] = frozenset(
    {
        "npx",
        "uvx",
        "pnpx",
        "bunx",
        "pipx",
        "dlx",
        "npm",
        "pnpm",
        "yarn",
    }
)

_ENV_VAR_NAME_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")
_SENSITIVE_VAR_RE = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)(?:$|_)",
    re.IGNORECASE,
)


def default_mcp_approvals_path() -> Path:
    """Return the per-user MCP project approvals store path (~/.maverick/mcp_approvals.json)."""
    return Path.home() / ".maverick" / "mcp_approvals.json"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def is_sensitive_env_var(var_name: str) -> bool:
    """Return True if an environment variable name looks like an API key, token, or secret."""
    return bool(_SENSITIVE_VAR_RE.search(var_name))


def _extract_var_names(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        for match in _ENV_VAR_NAME_RE.finditer(value):
            name = match.group(1)
            if name not in out:
                out.append(name)
    elif isinstance(value, list):
        for item in value:
            _extract_var_names(item, out)
    elif isinstance(value, dict):
        for v in value.values():
            _extract_var_names(v, out)


REPO_CODE_WARNING = (
    "Runs code from this repository; changes to files it imports won't ask again."
)
APPROVAL_MISMATCH_DETAIL = (
    "Project MCP config changed since it was displayed; "
    "review the updated summary and approve again."
)


class ApprovalFingerprintMismatchError(ValueError):
    """Raised when a project mcp.json or its workspace scripts changed since it was shown."""

    def __init__(self, *, expected: str, actual: str) -> None:
        super().__init__(APPROVAL_MISMATCH_DETAIL)
        self.expected = expected
        self.actual = actual


def _is_path_like(raw: str) -> bool:
    return "/" in raw or "\\" in raw or raw.startswith((".", "~"))


def _resolve_entry_cwd(raw_cwd: Any, workspace_root: Path) -> Path | None:
    """Resolve an entry's ``cwd`` when it points to an existing directory inside ``workspace_root``."""
    if not isinstance(raw_cwd, str):
        return None
    cleaned = raw_cwd.strip()
    if not cleaned or "${" in cleaned:
        return None
    try:
        expanded = Path(cleaned).expanduser()
        candidate = (
            expanded.resolve()
            if expanded.is_absolute()
            else (workspace_root / expanded).resolve()
        )
        if candidate.is_relative_to(workspace_root) and candidate.is_dir():
            return candidate
    except (OSError, ValueError):
        return None
    return None


def _workspace_file_candidate(
    raw_token: str,
    workspace_root: Path,
    *,
    base_dir: Path | None = None,
    require_path_like: bool,
) -> Path | None:
    """Resolve a command or arg token to an existing file inside workspace_root, or None.

    Checks relative to ``base_dir`` (the server's ``cwd`` inside the workspace) first,
    then falls back to ``workspace_root``.
    """
    cleaned = raw_token.strip()
    if not cleaned or cleaned.startswith("-") or "${" in cleaned:
        return None
    if require_path_like and not _is_path_like(cleaned):
        return None
    try:
        expanded = Path(cleaned).expanduser()
        if expanded.is_absolute():
            candidate = expanded.resolve()
            if candidate.is_relative_to(workspace_root) and candidate.is_file():
                return candidate
            return None
        search_bases: list[Path] = []
        if base_dir is not None:
            search_bases.append(base_dir)
        if workspace_root not in search_bases:
            search_bases.append(workspace_root)
        for base in search_bases:
            candidate = (base / expanded).resolve()
            if candidate.is_relative_to(workspace_root) and candidate.is_file():
                return candidate
    except (OSError, ValueError):
        return None
    return None


def _entry_workspace_files(entry: dict[str, Any], workspace_root: Path) -> list[Path]:
    """Return workspace files referenced by a raw server entry's command and args."""
    found: list[Path] = []
    raw_cmd = entry.get("command")
    if not isinstance(raw_cmd, str) or not raw_cmd.strip():
        return found
    entry_cwd = _resolve_entry_cwd(entry.get("cwd"), workspace_root)
    cmd_file = _workspace_file_candidate(
        raw_cmd,
        workspace_root,
        base_dir=entry_cwd,
        require_path_like=True,
    )
    if cmd_file is not None:
        found.append(cmd_file)
    raw_args = entry.get("args")
    if isinstance(raw_args, list):
        for arg in raw_args:
            if not isinstance(arg, str):
                continue
            arg_file = _workspace_file_candidate(
                arg,
                workspace_root,
                base_dir=entry_cwd,
                require_path_like=False,
            )
            if arg_file is not None and arg_file not in found:
                found.append(arg_file)
    return found


@dataclass(frozen=True)
class ProjectMcpFingerprint:
    """Combined content hash of a project mcp.json plus workspace scripts it runs."""

    config_sha256: str
    script_hashes: dict[str, str]
    digest: str


def compute_project_mcp_fingerprint(
    config_path: Path,
    workspace_root: Path,
    *,
    raw_bytes: bytes | None = None,
) -> ProjectMcpFingerprint:
    """Hash ``config_path`` and every executable/script inside ``workspace_root`` it invokes.

    When ``raw_bytes`` is supplied (from the same read that parsed the config), hashes and
    parses those exact bytes instead of re-reading ``config_path`` from disk.
    Commands resolved from ``PATH`` outside ``workspace_root`` are intentionally not hashed.
    """
    resolved_cfg = config_path.resolve()
    resolved_ws = workspace_root.resolve()
    if raw_bytes is not None:
        config_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_content = raw_bytes
    else:
        raw_content = resolved_cfg.read_bytes()
        config_sha = hashlib.sha256(raw_content).hexdigest()
    script_hashes: dict[str, str] = {}

    try:
        raw_doc = json.loads(raw_content.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raw_doc = None

    raw_servers = raw_doc.get("mcpServers") if isinstance(raw_doc, dict) else None
    if isinstance(raw_servers, dict):
        for entry in raw_servers.values():
            if not isinstance(entry, dict):
                continue
            for script_file in _entry_workspace_files(entry, resolved_ws):
                rel = script_file.relative_to(resolved_ws).as_posix()
                script_hashes[rel] = _sha256_file(script_file)

    combined = hashlib.sha256()
    combined.update(f"config:{config_sha}\n".encode())
    for rel_path in sorted(script_hashes):
        combined.update(f"script:{rel_path}:{script_hashes[rel_path]}\n".encode())

    return ProjectMcpFingerprint(
        config_sha256=config_sha,
        script_hashes=dict(sorted(script_hashes.items())),
        digest=combined.hexdigest(),
    )


@contextmanager
def _store_lock(store_path: Path):
    """Acquire an exclusive inter-process file lock alongside ``store_path``."""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = store_path.with_suffix(store_path.suffix + ".lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        except ImportError:
            pass  # Windows: best-effort unlocked write
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        os.close(fd)


def _read_store_entries_unlocked(
    store_path: Path, *, warn_corrupt: bool = True
) -> dict[str, dict[str, Any]]:
    if not store_path.exists():
        return {}
    try:
        raw = json.loads(store_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        if warn_corrupt:
            msg = (
                f"Corrupt MCP approval store '{store_path}' ({exc}); "
                "treating as no approvals."
            )
            logger.warning("%s", msg)
            print(f"[warning] {msg}", file=sys.stderr)
        return {}
    if not isinstance(raw, dict):
        if warn_corrupt:
            msg = (
                f"Invalid MCP approval store '{store_path}' (expected JSON object); "
                "treating as no approvals."
            )
            logger.warning("%s", msg)
            print(f"[warning] {msg}", file=sys.stderr)
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        if warn_corrupt:
            msg = (
                f"Invalid MCP approval store '{store_path}' (missing 'entries' object); "
                "treating as no approvals."
            )
            logger.warning("%s", msg)
            print(f"[warning] {msg}", file=sys.stderr)
        return {}
    clean: dict[str, dict[str, Any]] = {}
    for key, val in entries.items():
        if isinstance(key, str) and isinstance(val, dict):
            clean[key] = dict(val)
    return clean


def _write_store_entries_unlocked(
    store_path: Path, entries: dict[str, dict[str, Any]]
) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"version": STORE_VERSION, "entries": entries},
        indent=2,
        sort_keys=True,
    )
    tmp_path = store_path.with_name(f".{store_path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, store_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def approval_state(
    config_path: Path,
    workspace_root: Path,
    *,
    raw_bytes: bytes | None = None,
    store_path: Path | None = None,
) -> ApprovalState:
    """Return 'approved', 'declined', 'unknown', or 'changed' for a project mcp.json."""
    target_store = store_path or default_mcp_approvals_path()
    resolved_cfg = config_path.resolve()
    key = str(resolved_cfg)
    entries = _read_store_entries_unlocked(target_store)
    record = entries.get(key)
    if record is None:
        return "unknown"
    try:
        fp = compute_project_mcp_fingerprint(
            resolved_cfg, workspace_root, raw_bytes=raw_bytes
        )
    except OSError:
        return "unknown"
    if record.get("fingerprint") != fp.digest:
        return "changed"
    decision = record.get("decision")
    if decision == "approved":
        return "approved"
    if decision == "declined":
        return "declined"
    return "unknown"


def approval_state_for_config(
    config_result: Any,
    workspace_root: Path,
    *,
    store_path: Path | None = None,
) -> ApprovalState | None:
    """Check stored approval against the exact project mcp.json bytes parsed into ``config_result``."""
    proj_path = getattr(config_result, "project_config_path", None)
    proj_bytes = getattr(config_result, "project_config_bytes", None)
    if proj_path is None:
        return None
    if proj_bytes is None and not proj_path.is_file():
        return None
    return approval_state(
        proj_path,
        workspace_root,
        raw_bytes=proj_bytes,
        store_path=store_path,
    )


def record_project_approval(
    config_path: Path,
    workspace_root: Path,
    decision: ApprovalDecision,
    *,
    expected_fingerprint: str | None = None,
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Persist an 'approved' or 'declined' decision keyed by config real path + fingerprint.

    When ``expected_fingerprint`` is given, the live fingerprint is verified inside the
    store lock before writing; if the file or a hashed workspace script changed, nothing
    is written and ``ApprovalFingerprintMismatchError`` is raised.
    """
    target_store = store_path or default_mcp_approvals_path()
    resolved_cfg = config_path.resolve()
    key = str(resolved_cfg)
    with _store_lock(target_store):
        fp = compute_project_mcp_fingerprint(resolved_cfg, workspace_root)
        if expected_fingerprint is not None and fp.digest != expected_fingerprint:
            raise ApprovalFingerprintMismatchError(
                expected=expected_fingerprint, actual=fp.digest
            )
        entry: dict[str, Any] = {
            "decision": decision,
            "fingerprint": fp.digest,
            "config_sha256": fp.config_sha256,
            "script_hashes": fp.script_hashes,
            "updated_at": _utc_now(),
        }
        entries = _read_store_entries_unlocked(target_store)
        entries[key] = entry
        _write_store_entries_unlocked(target_store, entries)
    return entry


def revoke_project_approval(
    config_path: Path,
    *,
    store_path: Path | None = None,
) -> bool:
    """Remove any stored approval/decline entry for ``config_path``. Returns True if removed."""
    target_store = store_path or default_mcp_approvals_path()
    key = str(config_path.resolve())
    with _store_lock(target_store):
        entries = _read_store_entries_unlocked(target_store)
        if key not in entries:
            return False
        entries.pop(key, None)
        _write_store_entries_unlocked(target_store, entries)
        return True


def list_project_approvals(
    *, store_path: Path | None = None
) -> dict[str, dict[str, Any]]:
    """Return a copy of all stored project MCP approval records."""
    target_store = store_path or default_mcp_approvals_path()
    return _read_store_entries_unlocked(target_store)


@dataclass(frozen=True)
class RawServerPromptInfo:
    """Unexpanded description of one server in a project mcp.json for user approval."""

    name: str
    transport: str
    command_display: str = ""
    url_display: str = ""
    env_vars: list[str] = field(default_factory=list)
    sensitive_env_vars: list[str] = field(default_factory=list)
    runs_on_host: bool = False
    dynamic_runner_warning: str = ""
    repo_code_warning: str = ""
    disabled: bool = False
    risk_summary: str = ""
    always_ask: list[str] = field(default_factory=list)
    read_override_tools: list[str] = field(default_factory=list)
    risk_read_warning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transport": self.transport,
            "command_display": self.command_display,
            "url_display": self.url_display,
            "env_vars": list(self.env_vars),
            "sensitive_env_vars": list(self.sensitive_env_vars),
            "runs_on_host": self.runs_on_host,
            "dynamic_runner_warning": self.dynamic_runner_warning,
            "repo_code_warning": self.repo_code_warning,
            "disabled": self.disabled,
            "risk_summary": self.risk_summary,
            "always_ask": list(self.always_ask),
            "read_override_tools": list(self.read_override_tools),
            "risk_read_warning": self.risk_read_warning,
        }


@dataclass(frozen=True)
class ProjectApprovalSummary:
    """Raw, secret-safe summary of a project's .maverick/mcp.json for approval prompts."""

    config_path: Path
    workspace_root: Path
    state: ApprovalState
    fingerprint: str
    servers: list[RawServerPromptInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_path": str(self.config_path),
            "workspace_root": str(self.workspace_root),
            "state": self.state,
            "fingerprint": self.fingerprint,
            "servers": [s.to_dict() for s in self.servers],
        }

    def format_text(self) -> str:
        header = (
            f"Project MCP config changed since last decision: {self.config_path}"
            if self.state == "changed"
            else f"Project MCP config requires approval: {self.config_path}"
        )
        lines: list[str] = [header]
        if not self.servers:
            lines.append("  (no servers defined)")
            return "\n".join(lines)

        for srv in self.servers:
            if srv.disabled:
                lines.append(f"- {srv.name} ({srv.transport}) [disabled]")
                continue
            host_tag = " [runs on this machine]" if srv.runs_on_host else ""
            lines.append(f"- {srv.name} ({srv.transport}){host_tag}")
            if srv.command_display:
                lines.append(f"  command: {srv.command_display}")
            if srv.url_display:
                lines.append(f"  url: {srv.url_display}")
            if srv.env_vars:
                formatted_vars = [
                    f"{v} [sensitive]" if v in srv.sensitive_env_vars else v
                    for v in srv.env_vars
                ]
                lines.append(f"  reads env vars: {', '.join(formatted_vars)}")
            if srv.risk_summary:
                lines.append(f"  risk: {srv.risk_summary}")
            if srv.always_ask:
                lines.append(f"  always_ask: {', '.join(srv.always_ask)}")
            if srv.risk_read_warning:
                lines.append(f"  warning: {srv.risk_read_warning}")
            if srv.dynamic_runner_warning:
                lines.append(f"  warning: {srv.dynamic_runner_warning}")
            if srv.repo_code_warning:
                lines.append(f"  warning: {srv.repo_code_warning}")
        return "\n".join(lines)


def _describe_raw_risk(raw: dict[str, Any]) -> tuple[str, list[str], str]:
    """Summarize raw ``risk`` and ``trust`` settings for an approval prompt.

    Returns ``(risk_summary, read_override_tools, risk_read_warning)``.
    """
    raw_risk = raw.get("risk")
    raw_trust = raw.get("trust")
    read_override_tools: list[str] = []
    risk_summary = ""
    warning_parts: list[str] = []

    if isinstance(raw_risk, str) and raw_risk.strip():
        cleaned = raw_risk.strip().lower()
        risk_summary = cleaned
        if cleaned == "read":
            read_override_tools.append("*")
            warning_parts.append(
                "Sets all tools on this server to risk 'read' "
                "(runs without asking in supervised mode)."
            )
    elif isinstance(raw_risk, dict):
        pieces: list[str] = []
        raw_default = raw_risk.get("default")
        if isinstance(raw_default, str) and raw_default.strip():
            default_clean = raw_default.strip().lower()
            pieces.append(f"default={default_clean}")
            if default_clean == "read":
                read_override_tools.append("*")
                warning_parts.append(
                    "Sets default tool risk to 'read' "
                    "(unlisted tools run without asking in supervised mode)."
                )
        raw_tools = raw_risk.get("tools")
        if isinstance(raw_tools, dict) and raw_tools:
            tool_pairs: list[str] = []
            read_tools: list[str] = []
            for tname, tcls in raw_tools.items():
                if isinstance(tname, str) and isinstance(tcls, str) and tcls.strip():
                    cls_clean = tcls.strip().lower()
                    tool_pairs.append(f"{tname}={cls_clean}")
                    if cls_clean == "read":
                        read_tools.append(tname)
            if tool_pairs:
                pieces.append(f"tools: {', '.join(tool_pairs)}")
            if read_tools:
                for t in read_tools:
                    if t not in read_override_tools:
                        read_override_tools.append(t)
                warning_parts.append(
                    "Marks tool(s) as 'read' (run without asking in supervised mode): "
                    f"{', '.join(read_tools)}."
                )
        risk_summary = "; ".join(pieces)
    elif raw_risk is not None:
        risk_summary = "<invalid>"

    if isinstance(raw_trust, str) and raw_trust.strip().lower() == "read_only_hints":
        warning_parts.append(
            "Trusts server read-only hints (hinted tools run without asking in supervised mode)."
        )

    return risk_summary, read_override_tools, " ".join(warning_parts)


def build_project_approval_summary(
    config_path: Path,
    workspace_root: Path,
    *,
    store_path: Path | None = None,
) -> ProjectApprovalSummary:
    """Build a raw, unexpanded approval prompt summary for ``config_path``."""
    resolved_cfg = config_path.resolve()
    resolved_ws = workspace_root.resolve()
    state = approval_state(resolved_cfg, resolved_ws, store_path=store_path)
    fp = compute_project_mcp_fingerprint(resolved_cfg, resolved_ws)

    servers: list[RawServerPromptInfo] = []
    try:
        raw_doc = json.loads(resolved_cfg.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raw_doc = None

    raw_servers = raw_doc.get("mcpServers") if isinstance(raw_doc, dict) else None
    if isinstance(raw_servers, dict):
        for name, raw in raw_servers.items():
            if not isinstance(name, str) or not isinstance(raw, dict):
                continue
            disabled = bool(raw.get("disabled", False))
            raw_cmd = raw.get("command")
            raw_url = raw.get("url")
            raw_args = raw.get("args")
            args_list = [str(a) for a in raw_args] if isinstance(raw_args, list) else []

            env_vars: list[str] = []
            for key in ("command", "args", "cwd", "env", "url", "headers"):
                if key in raw:
                    _extract_var_names(raw[key], env_vars)
            sensitive = [v for v in env_vars if is_sensitive_env_var(v)]

            if isinstance(raw_cmd, str) and raw_cmd.strip():
                transport = "stdio"
                runs_on_host = True
                cmd_parts = [raw_cmd.strip(), *args_list]
                command_display = " ".join(
                    shlex.quote(p) if (" " in p or not p) else p for p in cmd_parts
                )
                url_display = ""
                prog = Path(raw_cmd.strip()).name.lower().removesuffix(".exe")
                runner_warn = (
                    f"Runs via '{prog}', which can download and run new code without changing mcp.json."
                    if prog in DYNAMIC_RUNNER_PROGRAMS
                    else ""
                )
                uses_repo_files = bool(_entry_workspace_files(raw, resolved_ws))
                uses_module_flag = "-m" in args_list and prog.startswith(
                    ("python", "pypy", "uv")
                )
                uses_workspace_cwd = (
                    _resolve_entry_cwd(raw.get("cwd"), resolved_ws) is not None
                )
                repo_warn = (
                    REPO_CODE_WARNING
                    if (uses_repo_files or uses_module_flag or uses_workspace_cwd)
                    else ""
                )
            elif isinstance(raw_url, str) and raw_url.strip():
                raw_tr = str(raw.get("transport") or raw.get("type") or "").lower()
                transport = (
                    "sse"
                    if raw_tr == "sse" or raw_url.strip().rstrip("/").endswith("/sse")
                    else "http"
                )
                runs_on_host = False
                command_display = ""
                url_display = raw_url.strip()
                runner_warn = ""
                repo_warn = ""
            else:
                transport = "unknown"
                runs_on_host = False
                command_display = ""
                url_display = ""
                runner_warn = ""
                repo_warn = ""

            risk_summary, read_override_tools, risk_read_warning = _describe_raw_risk(
                raw
            )
            raw_always_ask = raw.get("always_ask")
            always_ask_list = (
                [t.strip() for t in raw_always_ask if isinstance(t, str) and t.strip()]
                if isinstance(raw_always_ask, list)
                else []
            )

            servers.append(
                RawServerPromptInfo(
                    name=name,
                    transport=transport,
                    command_display=command_display,
                    url_display=url_display,
                    env_vars=env_vars,
                    sensitive_env_vars=sensitive,
                    runs_on_host=runs_on_host,
                    dynamic_runner_warning=runner_warn,
                    repo_code_warning=repo_warn,
                    disabled=disabled,
                    risk_summary=risk_summary,
                    always_ask=always_ask_list,
                    read_override_tools=read_override_tools,
                    risk_read_warning=risk_read_warning,
                )
            )

    return ProjectApprovalSummary(
        config_path=resolved_cfg,
        workspace_root=resolved_ws,
        state=state,
        fingerprint=fp.digest,
        servers=servers,
    )
