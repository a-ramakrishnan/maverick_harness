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


def _is_path_like(raw: str) -> bool:
    return "/" in raw or "\\" in raw or raw.startswith((".", "~"))


def _workspace_file_candidate(
    raw_token: str, workspace_root: Path, *, require_path_like: bool
) -> Path | None:
    """Resolve a command or arg token to an existing file inside workspace_root, or None."""
    cleaned = raw_token.strip()
    if not cleaned or cleaned.startswith("-") or "${" in cleaned:
        return None
    if require_path_like and not _is_path_like(cleaned):
        return None
    try:
        expanded = Path(cleaned).expanduser()
        candidate = (
            expanded.resolve()
            if expanded.is_absolute()
            else (workspace_root / expanded).resolve()
        )
        if candidate.is_relative_to(workspace_root) and candidate.is_file():
            return candidate
    except (OSError, ValueError):
        return None
    return None


@dataclass(frozen=True)
class ProjectMcpFingerprint:
    """Combined content hash of a project mcp.json plus workspace scripts it runs."""

    config_sha256: str
    script_hashes: dict[str, str]
    digest: str


def compute_project_mcp_fingerprint(
    config_path: Path, workspace_root: Path
) -> ProjectMcpFingerprint:
    """Hash ``config_path`` and every executable/script inside ``workspace_root`` it invokes.

    Commands resolved from ``PATH`` outside ``workspace_root`` are intentionally not hashed.
    """
    resolved_cfg = config_path.resolve()
    resolved_ws = workspace_root.resolve()
    config_sha = _sha256_file(resolved_cfg)
    script_hashes: dict[str, str] = {}

    try:
        raw_doc = json.loads(resolved_cfg.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raw_doc = None

    raw_servers = raw_doc.get("mcpServers") if isinstance(raw_doc, dict) else None
    if isinstance(raw_servers, dict):
        for entry in raw_servers.values():
            if not isinstance(entry, dict):
                continue
            raw_cmd = entry.get("command")
            if isinstance(raw_cmd, str) and raw_cmd.strip():
                cmd_file = _workspace_file_candidate(
                    raw_cmd, resolved_ws, require_path_like=True
                )
                if cmd_file is not None:
                    rel = cmd_file.relative_to(resolved_ws).as_posix()
                    script_hashes[rel] = _sha256_file(cmd_file)

                # Also hash script arguments pointing to files inside the workspace
                # (e.g. `python ./scripts/mcp_server.py` or `sh scripts/run.sh`).
                raw_args = entry.get("args")
                if isinstance(raw_args, list):
                    for arg in raw_args:
                        if not isinstance(arg, str):
                            continue
                        arg_file = _workspace_file_candidate(
                            arg, resolved_ws, require_path_like=False
                        )
                        if arg_file is not None:
                            rel = arg_file.relative_to(resolved_ws).as_posix()
                            script_hashes[rel] = _sha256_file(arg_file)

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
        fp = compute_project_mcp_fingerprint(resolved_cfg, workspace_root)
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


def record_project_approval(
    config_path: Path,
    workspace_root: Path,
    decision: ApprovalDecision,
    *,
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Persist an 'approved' or 'declined' decision keyed by config real path + fingerprint."""
    target_store = store_path or default_mcp_approvals_path()
    resolved_cfg = config_path.resolve()
    key = str(resolved_cfg)
    fp = compute_project_mcp_fingerprint(resolved_cfg, workspace_root)
    entry: dict[str, Any] = {
        "decision": decision,
        "fingerprint": fp.digest,
        "config_sha256": fp.config_sha256,
        "script_hashes": fp.script_hashes,
        "updated_at": _utc_now(),
    }
    with _store_lock(target_store):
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
    disabled: bool = False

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
            "disabled": self.disabled,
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
            if srv.dynamic_runner_warning:
                lines.append(f"  warning: {srv.dynamic_runner_warning}")
        return "\n".join(lines)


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
            else:
                transport = "unknown"
                runs_on_host = False
                command_display = ""
                url_display = ""
                runner_warn = ""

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
                    disabled=disabled,
                )
            )

    return ProjectApprovalSummary(
        config_path=resolved_cfg,
        workspace_root=resolved_ws,
        state=state,
        fingerprint=fp.digest,
        servers=servers,
    )
