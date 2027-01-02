"""Agent-written/downloaded file provenance tracking and execution guard (M11).

Tracks files created or modified by the agent (via ``write_file``, ``edit_file``,
git snapshots around ``run_bash``, and best-effort command output parsing) in a
private per-user SQLite store (``~/.maverick/provenance.db``, mode ``0600``).

Before ``run_bash`` executes an unreviewed agent-made file, Mel asks for approval
and shows which file(s) would run along with a preview of their contents.
"""

from __future__ import annotations

import asyncio
import codecs
import fnmatch
import hashlib
import logging
import os
import re
import shlex
import sqlite3
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import unquote, urlparse

from maverick_harness.context.compaction import redact_secrets
from maverick_harness.vcs.safe_git import SafeGitConfigError, run_safe_git

logger = logging.getLogger(__name__)

ProvenanceCheckSetting = Literal["off", "default", "always"]
VALID_PROVENANCE_SETTINGS: frozenset[str] = frozenset({"off", "default", "always"})

PROVENANCE_RETENTION_DAYS = 30
PROVENANCE_MAX_GIT_FILES = 20_000
PROVENANCE_MAX_CLONE_WALK_FILES = 2_000
PROVENANCE_SNAPSHOT_TIMEOUT_SECONDS = 2
PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS = 30.0
PROVENANCE_PREVIEW_LINES = 20
PROVENANCE_MAX_PREVIEW_BYTES = 16_384
PROVENANCE_MAX_LINE_COUNT_BYTES = 262_144
DEFAULT_BUSY_TIMEOUT_MS = 10_000

_PYTHON_PROG_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?)$")
_SHELL_PROGS: frozenset[str] = frozenset({"bash", "sh", "zsh", "dash", "ksh", "ash"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_COMMAND_WRAPPERS: frozenset[str] = frozenset(
    {"env", "command", "exec", "nohup", "time", "sudo", "nice"}
)
_WRAPPERS_WITH_ARG: dict[str, set[str]] = {
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "sudo": {"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U"},
    "nice": {"-n"},
    "timeout": {"-k", "-s", "--kill-after", "--signal"},
    "stdbuf": {"-i", "-o", "-e"},
}
_NPM_INFO_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "ls",
        "list",
        "ll",
        "la",
        "view",
        "info",
        "show",
        "search",
        "whoami",
        "config",
        "help",
        "help-search",
        "outdated",
        "audit",
        "explain",
        "why",
        "version",
        "root",
        "prefix",
        "bin",
        "cache",
        "doctor",
        "ping",
        "fund",
        "repo",
        "docs",
        "home",
        "bugs",
        "owner",
        "access",
        "team",
        "token",
        "profile",
        "org",
        "stars",
        "star",
        "unstar",
    }
)
_BUN_NON_EXEC_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "add",
        "a",
        "remove",
        "rm",
        "install",
        "i",
        "update",
        "upgrade",
        "init",
        "create",
        "link",
        "unlink",
        "pm",
        "outdated",
        "patch",
        "help",
        "completions",
        "repl",
        "eval",
        "build",
    }
)
_PYTHON_VALUE_FLAGS: frozenset[str] = frozenset({"-W", "-X", "--check-hash-based-pycs"})
_UV_RUN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-p",
        "--python",
        "--with",
        "--with-editable",
        "--with-requirements",
        "--group",
        "--extra",
        "--env-file",
        "--directory",
        "--project",
        "--package",
        "--index",
        "--default-index",
        "--index-url",
        "--extra-index-url",
        "--find-links",
        "--config-file",
        "--cache-dir",
        "-C",
    }
)
_NODE_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-r",
        "--require",
        "--import",
        "--loader",
        "--experimental-loader",
        "-C",
        "--conditions",
        "--env-file",
        "--env-file-if-exists",
        "--max-old-space-size",
        "--inspect",
        "--inspect-brk",
        "--inspect-port",
        "--title",
        "--redirect-warnings",
        "--heapsnapshot-signal",
        "--diagnostic-dir",
    }
)
_DENO_RUN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "--config",
        "--import-map",
        "--lock",
        "--env-file",
        "--cert",
        "--location",
        "--seed",
        "--v8-flags",
        "--inspect",
        "--inspect-brk",
        "--inspect-wait",
        "--ext",
    }
)


def normalize_provenance_check(value: str | None) -> ProvenanceCheckSetting:
    """Validate and normalize a ``provenance_check`` setting (defaults to ``'default'``)."""
    if value is None:
        return "default"
    norm = str(value).strip().lower()
    if norm in VALID_PROVENANCE_SETTINGS:
        return cast(ProvenanceCheckSetting, norm)
    raise ValueError(
        f"Unknown provenance_check '{value}'. Expected one of: off, default, always."
    )


def default_provenance_db_path() -> Path:
    """Return the default private SQLite path (``~/.maverick/provenance.db``)."""
    return Path.home() / ".maverick" / "provenance.db"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _ensure_private_file(path: Path) -> None:
    """Best-effort tighten parent directory to 0700 and file to 0600."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, stat.S_IRWXU)
    except OSError:
        pass
    for candidate in (
        path,
        Path(f"{path}-wal"),
        Path(f"{path}-shm"),
    ):
        if candidate.exists():
            try:
                os.chmod(candidate, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass


def hash_file_sha256(path: Path) -> tuple[str, int] | None:
    """Return ``(hex_sha256, size_bytes)`` for a regular file, or None if unavailable."""
    try:
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
        hasher = hashlib.sha256()
        total = 0
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65_536)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
        return hasher.hexdigest(), total
    except OSError:
        return None


def format_file_size(size_bytes: int) -> str:
    """Format a byte count into a short human-readable string."""
    size = max(0, int(size_bytes))
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def format_relative_age(created_at_iso: str, now: datetime | None = None) -> str:
    """Format an ISO-8601 UTC timestamp as a concise relative age like ``'2 min ago'``."""
    ref = now or datetime.now(UTC)
    try:
        dt = datetime.fromisoformat(created_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
    except ValueError:
        return "recently"
    delta_s = max(0.0, (ref - dt).total_seconds())
    if delta_s < 45:
        return "just now"
    if delta_s < 3600:
        mins = max(1, round(delta_s / 60))
        return f"{mins} min ago"
    if delta_s < 86_400:
        hrs = max(1, round(delta_s / 3600))
        return f"{hrs} hr ago"
    days = max(1, round(delta_s / 86_400))
    return f"{days} day{'s' if days != 1 else ''} ago"


def build_file_preview(
    path: Path,
    *,
    max_lines: int = PROVENANCE_PREVIEW_LINES,
) -> tuple[int, bool, tuple[str, ...], int, bool]:
    """Read a safe preview of ``path``.

    Returns ``(size_bytes, is_binary, preview_lines, total_lines, truncated)``.
    Binary files return ``is_binary=True`` and an empty preview.
    """
    try:
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            return 0, False, (), 0, False
        size_bytes = st.st_size
        with path.open("rb") as fh:
            sample = fh.read(PROVENANCE_MAX_PREVIEW_BYTES)
    except OSError:
        return 0, False, (), 0, False

    if b"\x00" in sample[:8192]:
        return size_bytes, True, (), 0, False

    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    try:
        decoded = decoder.decode(sample, final=(size_bytes <= len(sample)))
    except UnicodeDecodeError:
        return size_bytes, True, (), 0, False

    redacted = redact_secrets(decoded)
    sample_lines = redacted.splitlines()
    if size_bytes <= PROVENANCE_MAX_PREVIEW_BYTES:
        total_lines = len(sample_lines)
        truncated = total_lines > max_lines
    elif size_bytes <= PROVENANCE_MAX_LINE_COUNT_BYTES:
        try:
            full_bytes = path.read_bytes()
            total_lines = full_bytes.count(b"\n") + (
                0 if full_bytes.endswith(b"\n") else 1
            )
        except OSError:
            total_lines = len(sample_lines)
        truncated = True
    else:
        total_lines = len(sample_lines)
        truncated = True

    preview = tuple(sample_lines[:max_lines])
    return size_bytes, False, preview, total_lines, truncated


def _display_path_for(
    resolved: Path, workspace_root: Path | None
) -> tuple[str, bool, str | None]:
    """Return ``(display_path, in_workspace, rel_path_or_none)``."""
    if workspace_root is not None:
        try:
            ws = workspace_root.resolve()
            if resolved.is_relative_to(ws):
                rel = resolved.relative_to(ws).as_posix()
                return rel, True, rel
        except OSError:
            pass
    return str(resolved), False, None


@dataclass(frozen=True)
class ProvenanceRecord:
    """One agent-written or agent-downloaded file tracked for a session."""

    session_id: str
    path: str
    display_path: str
    sha256: str
    origin: str
    surface: str = ""
    tool_call_id: str = ""
    agent_name: str = ""
    size_bytes: int = 0
    created_at: str = ""


@dataclass(frozen=True)
class ProvenanceMatch:
    """An unreviewed agent-made file that a proposed ``run_bash`` command would execute."""

    record: ProvenanceRecord
    current_sha256: str
    size_bytes: int
    is_binary: bool
    preview_lines: tuple[str, ...]
    total_lines: int
    truncated: bool
    reason_note: str
    in_workspace: bool
    rel_path: str | None = None
    via_tool: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.record.path,
            "display_path": self.record.display_path,
            "rel_path": self.rel_path,
            "in_workspace": self.in_workspace,
            "origin": self.record.origin,
            "created_at": self.record.created_at,
            "size_bytes": self.size_bytes,
            "is_binary": self.is_binary,
            "preview_lines": list(self.preview_lines),
            "total_lines": self.total_lines,
            "truncated": self.truncated,
            "reason_note": self.reason_note,
            "via_tool": self.via_tool,
        }


def format_provenance_note(
    display_path: str,
    origin: str,
    created_at: str,
    *,
    via_tool: str = "",
    now: datetime | None = None,
) -> str:
    """Build a concise human-readable provenance card note for one file."""
    verb = "downloaded" if origin == "bash_download" else "written"
    age = format_relative_age(created_at, now=now)
    via_part = f" (via `{via_tool}`)" if via_tool else ""
    return f"Runs `{display_path}`{via_part}, {verb} by the agent {age}, not reviewed"


def format_provenance_reason(matches: Sequence[ProvenanceMatch]) -> str:
    """Build a summary reason string for one or more matched agent-made files."""
    if not matches:
        return "Runs an agent-written file that has not been reviewed."
    if len(matches) == 1:
        return matches[0].reason_note
    names = ", ".join(f"`{m.record.display_path}`" for m in matches)
    return f"Runs {len(matches)} agent-written files ({names}), not reviewed"


def format_provenance_preview_markdown(matches: Sequence[ProvenanceMatch]) -> str:
    """Render matched files and previews as compact markdown (used by ACP/Zed)."""
    blocks: list[str] = []
    for m in matches:
        size_label = format_file_size(m.size_bytes)
        if m.is_binary:
            blocks.append(f"{m.reason_note}\nSize: {size_label} (binary — no preview)")
            continue
        header = f"{m.reason_note}\nSize: {size_label}"
        if m.preview_lines:
            body = "\n".join(m.preview_lines)
            more = ""
            if m.truncated:
                remaining = max(0, m.total_lines - len(m.preview_lines))
                more = (
                    f"\n… ({remaining} more lines)"
                    if remaining > 0
                    else "\n… (truncated)"
                )
            blocks.append(f"{header}\n```\n{body}{more}\n```")
        else:
            blocks.append(f"{header}\n(empty file)")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# SQLite Store (~/.maverick/provenance.db)
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS provenance_files (
    surface TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL,
    path TEXT NOT NULL,
    display_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    origin TEXT NOT NULL,
    tool_call_id TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (surface, session_id, path)
);

CREATE TABLE IF NOT EXISTS provenance_approvals (
    surface TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL,
    path TEXT NOT NULL,
    approved_sha256 TEXT NOT NULL,
    approved_at TEXT NOT NULL,
    PRIMARY KEY (surface, session_id, path)
);

CREATE INDEX IF NOT EXISTS idx_prov_files_session ON provenance_files(surface, session_id);
CREATE INDEX IF NOT EXISTS idx_prov_files_updated ON provenance_files(updated_at);
CREATE INDEX IF NOT EXISTS idx_prov_appr_session ON provenance_approvals(surface, session_id);
CREATE INDEX IF NOT EXISTS idx_prov_appr_at ON provenance_approvals(approved_at);
"""


class ProvenanceStore:
    """Private SQLite store for per-session file provenance and hash-scoped approvals."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path: Path = (
            db_path.expanduser()
            if db_path is not None
            else default_provenance_db_path()
        )
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=DEFAULT_BUSY_TIMEOUT_MS / 1000.0,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA busy_timeout={DEFAULT_BUSY_TIMEOUT_MS}")
        return conn

    def _init_db(self) -> None:
        _ensure_private_file(self.db_path)
        with self._connect() as conn:
            # Migrate legacy pre-surface schema if present
            cols = [
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(provenance_files)").fetchall()
            ]
            if cols and "surface" not in cols:
                conn.executescript(
                    """
                    ALTER TABLE provenance_files RENAME TO _legacy_provenance_files;
                    ALTER TABLE provenance_approvals RENAME TO _legacy_provenance_approvals;
                    """
                )
                conn.executescript(_SCHEMA_SQL)
                conn.executescript(
                    """
                    INSERT OR REPLACE INTO provenance_files (
                        surface, session_id, path, display_path, sha256, origin,
                        tool_call_id, agent_name, size_bytes, created_at, updated_at
                    )
                    SELECT '', session_id, path, display_path, sha256, origin,
                           tool_call_id, agent_name, size_bytes, created_at, updated_at
                    FROM _legacy_provenance_files;

                    INSERT OR REPLACE INTO provenance_approvals (
                        surface, session_id, path, approved_sha256, approved_at
                    )
                    SELECT '', session_id, path, approved_sha256, approved_at
                    FROM _legacy_provenance_approvals;

                    DROP TABLE _legacy_provenance_files;
                    DROP TABLE _legacy_provenance_approvals;
                    """
                )
            else:
                conn.executescript(_SCHEMA_SQL)
        _ensure_private_file(self.db_path)

    def record_file(self, record: ProvenanceRecord) -> None:
        """Upsert a provenance record and invalidate any stale hash approval for that path."""
        now = record.created_at or _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO provenance_files (
                    surface, session_id, path, display_path, sha256, origin,
                    tool_call_id, agent_name, size_bytes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(surface, session_id, path) DO UPDATE SET
                    display_path = excluded.display_path,
                    sha256 = excluded.sha256,
                    origin = excluded.origin,
                    tool_call_id = excluded.tool_call_id,
                    agent_name = excluded.agent_name,
                    size_bytes = excluded.size_bytes,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at
                """,
                (
                    record.surface,
                    record.session_id,
                    record.path,
                    record.display_path,
                    record.sha256,
                    record.origin,
                    record.tool_call_id,
                    record.agent_name,
                    record.size_bytes,
                    now,
                    now,
                ),
            )
            # Re-writing the file with the agent invalidates any prior approval.
            conn.execute(
                "DELETE FROM provenance_approvals WHERE surface = ? AND session_id = ? AND path = ?",
                (record.surface, record.session_id, record.path),
            )
        _ensure_private_file(self.db_path)

    def get_records(
        self, session_id: str, *, surface: str = ""
    ) -> dict[str, ProvenanceRecord]:
        """Load all tracked files for ``(surface, session_id)`` keyed by canonical path."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT surface, session_id, path, display_path, sha256, origin,
                       tool_call_id, agent_name, size_bytes, created_at
                FROM provenance_files
                WHERE surface = ? AND session_id = ?
                """,
                (surface, session_id),
            ).fetchall()
        return {
            str(r["path"]): ProvenanceRecord(
                surface=str(r["surface"]),
                session_id=str(r["session_id"]),
                path=str(r["path"]),
                display_path=str(r["display_path"]),
                sha256=str(r["sha256"]),
                origin=str(r["origin"]),
                tool_call_id=str(r["tool_call_id"]),
                agent_name=str(r["agent_name"]),
                size_bytes=int(r["size_bytes"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        }

    def approve_file(
        self, session_id: str, path: str, sha256: str, *, surface: str = ""
    ) -> None:
        """Record an 'allow until it changes' approval for ``(surface, session_id, path, sha256)``."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO provenance_approvals (
                    surface, session_id, path, approved_sha256, approved_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(surface, session_id, path) DO UPDATE SET
                    approved_sha256 = excluded.approved_sha256,
                    approved_at = excluded.approved_at
                """,
                (surface, session_id, path, sha256, now),
            )
        _ensure_private_file(self.db_path)

    def get_approvals(self, session_id: str, *, surface: str = "") -> dict[str, str]:
        """Return ``{path: approved_sha256}`` for ``(surface, session_id)``."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, approved_sha256 FROM provenance_approvals WHERE surface = ? AND session_id = ?",
                (surface, session_id),
            ).fetchall()
        return {str(r["path"]): str(r["approved_sha256"]) for r in rows}

    def is_approved(
        self, session_id: str, path: str, sha256: str, *, surface: str = ""
    ) -> bool:
        """Return True if ``path`` is approved for ``(surface, session_id)`` at ``sha256``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT approved_sha256 FROM provenance_approvals WHERE surface = ? AND session_id = ? AND path = ?",
                (surface, session_id, path),
            ).fetchone()
        return row is not None and str(row["approved_sha256"]) == sha256

    def get_all_project_records(
        self, project_root: Path
    ) -> dict[str, list[ProvenanceRecord]]:
        """Return all provenance records per path across ALL chats in ``project_root``, newest first (M49)."""
        root_resolved = project_root.expanduser().resolve()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT surface, session_id, path, display_path, sha256, origin,
                       tool_call_id, agent_name, size_bytes, created_at, updated_at
                FROM provenance_files
                ORDER BY updated_at DESC, created_at DESC
                """
            ).fetchall()
        grouped: dict[str, list[ProvenanceRecord]] = {}
        for r in rows:
            raw_path = str(r["path"])
            try:
                p = Path(raw_path).resolve()
                if not p.is_relative_to(root_resolved):
                    continue
            except OSError:
                continue
            rec = ProvenanceRecord(
                surface=str(r["surface"]),
                session_id=str(r["session_id"]),
                path=raw_path,
                display_path=str(r["display_path"]),
                sha256=str(r["sha256"]),
                origin=str(r["origin"]),
                tool_call_id=str(r["tool_call_id"]),
                agent_name=str(r["agent_name"]),
                size_bytes=int(r["size_bytes"]),
                created_at=str(r["created_at"]),
            )
            grouped.setdefault(raw_path, []).append(rec)
        return grouped

    def get_project_records(self, project_root: Path) -> dict[str, ProvenanceRecord]:
        """Return the latest provenance record per path across ALL chats in ``project_root`` (M49)."""
        root_resolved = project_root.expanduser().resolve()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT surface, session_id, path, display_path, sha256, origin,
                       tool_call_id, agent_name, size_bytes, created_at, updated_at
                FROM provenance_files
                ORDER BY updated_at ASC, created_at ASC
                """
            ).fetchall()
        latest: dict[str, ProvenanceRecord] = {}
        for r in rows:
            raw_path = str(r["path"])
            try:
                p = Path(raw_path).resolve()
                if not p.is_relative_to(root_resolved):
                    continue
            except OSError:
                continue
            latest[raw_path] = ProvenanceRecord(
                surface=str(r["surface"]),
                session_id=str(r["session_id"]),
                path=raw_path,
                display_path=str(r["display_path"]),
                sha256=str(r["sha256"]),
                origin=str(r["origin"]),
                tool_call_id=str(r["tool_call_id"]),
                agent_name=str(r["agent_name"]),
                size_bytes=int(r["size_bytes"]),
                created_at=str(r["created_at"]),
            )
        return latest

    def is_approved_anywhere(self, path: str, sha256: str) -> bool:
        """Return True if ANY chat/surface approved ``path`` at exact hash ``sha256`` (M49)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM provenance_approvals WHERE path = ? AND approved_sha256 = ? LIMIT 1",
                (path, sha256),
            ).fetchone()
        return row is not None

    def copy_session(
        self,
        src_session_id: str,
        dst_session_id: str,
        *,
        src_surface: str = "",
        dst_surface: str | None = None,
    ) -> None:
        """Copy all provenance records and approvals from source to destination session."""
        target_surface = src_surface if dst_surface is None else dst_surface
        if (
            not src_session_id
            or not dst_session_id
            or (src_session_id == dst_session_id and src_surface == target_surface)
        ):
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO provenance_files (
                    surface, session_id, path, display_path, sha256, origin,
                    tool_call_id, agent_name, size_bytes, created_at, updated_at
                )
                SELECT ?, ?, path, display_path, sha256, origin,
                       tool_call_id, agent_name, size_bytes, created_at, updated_at
                FROM provenance_files
                WHERE surface = ? AND session_id = ?
                """,
                (target_surface, dst_session_id, src_surface, src_session_id),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO provenance_approvals (
                    surface, session_id, path, approved_sha256, approved_at
                )
                SELECT ?, ?, path, approved_sha256, approved_at
                FROM provenance_approvals
                WHERE surface = ? AND session_id = ?
                """,
                (target_surface, dst_session_id, src_surface, src_session_id),
            )
        _ensure_private_file(self.db_path)

    def delete_session(self, session_id: str, *, surface: str | None = None) -> int:
        """Remove provenance rows and approvals for ``session_id`` (scoped to ``surface`` when given)."""
        if not session_id:
            return 0
        with self._connect() as conn:
            if surface is None:
                cur1 = conn.execute(
                    "DELETE FROM provenance_files WHERE session_id = ?",
                    (session_id,),
                )
                cur2 = conn.execute(
                    "DELETE FROM provenance_approvals WHERE session_id = ?",
                    (session_id,),
                )
            else:
                cur1 = conn.execute(
                    "DELETE FROM provenance_files WHERE surface = ? AND session_id = ?",
                    (surface, session_id),
                )
                cur2 = conn.execute(
                    "DELETE FROM provenance_approvals WHERE surface = ? AND session_id = ?",
                    (surface, session_id),
                )
        return (cur1.rowcount or 0) + (cur2.rowcount or 0)

    def prune_older_than(
        self,
        days: int = PROVENANCE_RETENTION_DAYS,
        *,
        now: datetime | None = None,
    ) -> int:
        """Delete provenance records and approvals older than ``days`` days."""
        cutoff = ((now or datetime.now(UTC)) - timedelta(days=max(0, days))).isoformat()
        with self._connect() as conn:
            cur1 = conn.execute(
                "DELETE FROM provenance_files WHERE updated_at < ?",
                (cutoff,),
            )
            cur2 = conn.execute(
                "DELETE FROM provenance_approvals WHERE approved_at < ?",
                (cutoff,),
            )
        return (cur1.rowcount or 0) + (cur2.rowcount or 0)


# ---------------------------------------------------------------------------
# Fast git snapshot for run_bash
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitSnapshot:
    """Lightweight map of dirty/untracked files and nested git dirs in a git repo."""

    files: dict[str, tuple[int, int]]
    untracked_dirs: frozenset[str]


def is_git_repo(workspace_root: Path | None) -> bool:
    """Return True iff ``workspace_root`` is the root of a git repo or worktree."""
    if workspace_root is None:
        return False
    try:
        return (workspace_root.resolve() / ".git").exists()
    except OSError:
        return False


def snapshot_git_workspace(
    workspace_root: Path | None,
    *,
    max_files: int = PROVENANCE_MAX_GIT_FILES,
) -> tuple[GitSnapshot | None, str | None]:
    """Capture a fast git status + lstat snapshot for ``workspace_root``.

    Returns ``(snapshot, warning)``. Returns ``(None, None)`` outside git repos
    without spawning a subprocess. Skips and returns a warning if more than
    ``max_files`` changed or untracked entries are present.
    """
    if not is_git_repo(workspace_root):
        return None, None
    assert workspace_root is not None
    root = workspace_root.resolve()
    try:
        proc = run_safe_git(
            [
                "--no-optional-locks",
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
            ],
            cwd=root,
            timeout=PROVENANCE_SNAPSHOT_TIMEOUT_SECONDS,
            text=False,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, SafeGitConfigError):
        return None, None

    if proc.returncode != 0:
        return None, None

    raw = proc.stdout
    if not raw:
        return GitSnapshot(files={}, untracked_dirs=frozenset()), None

    tokens = raw.split(b"\x00")
    raw_entries: list[tuple[str, str]] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        status_xy = entry[:2].decode("ascii", errors="ignore")
        rel_str = entry[3:].decode("utf-8", errors="surrogateescape")
        # Renames and copies consume an extra NUL-separated source path
        if status_xy[0] in {"R", "C"} or status_xy[1] in {"R", "C"}:
            idx += 1
        raw_entries.append((status_xy, rel_str))
        if len(raw_entries) > max_files:
            warning = (
                f"Skipped provenance git snapshot: more than {max_files:,} "
                "changed or untracked files in workspace."
            )
            return None, warning

    files: dict[str, tuple[int, int]] = {}
    untracked_dirs: set[str] = set()
    root_str = str(root)
    lstat = os.lstat
    path_join = os.path.join
    is_reg = stat.S_ISREG
    for status_xy, rel_str in raw_entries:
        if status_xy == " D" or status_xy == "D " or status_xy == "DD":
            continue
        if rel_str.endswith("/"):
            untracked_dirs.add(rel_str.rstrip("/"))
            continue
        try:
            st = lstat(path_join(root_str, rel_str))
            if is_reg(st.st_mode):
                files[rel_str] = (st.st_mtime_ns, st.st_size)
        except OSError:
            continue

    return GitSnapshot(files=files, untracked_dirs=frozenset(untracked_dirs)), None


# ---------------------------------------------------------------------------
# Shell lexer: splitting segments, subshells, substitutions, and tokens
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParsedToken:
    text: str
    quoted: bool = False


@dataclass(frozen=True)
class _ShellSegment:
    raw: str
    tokens: tuple[_ParsedToken, ...]
    redirections: tuple[tuple[str, str], ...]  # (operator, target)
    in_subshell: bool = False


def _extract_embedded_commands(text: str) -> list[str]:
    """Extract shell commands inside ``$(...)`` and backticks outside single quotes."""
    found: list[str] = []
    i = 0
    n = len(text)
    in_single = False
    in_double = False
    while i < n:
        ch = text[i]
        if ch == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single and ch == "$" and i + 1 < n and text[i + 1] == "(":
            if i + 2 < n and text[i + 2] == "(":
                # Arithmetic $(( ... )) — skip
                i += 3
                continue
            start = i + 2
            depth = 1
            j = start
            sub_s = False
            sub_d = False
            while j < n and depth > 0:
                c = text[j]
                if c == "\\" and not sub_s and j + 1 < n:
                    j += 2
                    continue
                if c == "'" and not sub_d:
                    sub_s = not sub_s
                elif c == '"' and not sub_s:
                    sub_d = not sub_d
                elif not sub_s and not sub_d:
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                j += 1
            if depth == 0:
                inner = text[start : j - 1].strip()
                if inner:
                    found.append(inner)
                i = j
                continue
        if not in_single and ch == "`":
            start = i + 1
            j = start
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "`":
                    break
                j += 1
            if j < n:
                inner = text[start:j].strip()
                if inner:
                    found.append(inner)
                i = j + 1
                continue
        i += 1
    return found


def _split_top_level_segments(command: str) -> list[tuple[str, str]]:
    """Split a shell command on ``&&``, ``||``, ``;``, ``|``, ``&``, and newlines.

    Returns ``[(segment_text, separator_after), ...]`` while respecting quotes,
    backslashes, parentheses, and ``$(...)``.
    """
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    i = 0
    n = len(command)
    in_single = False
    in_double = False
    paren_depth = 0
    in_backtick = False

    def _emit(sep: str) -> None:
        seg = "".join(buf).strip()
        if seg:
            segments.append((seg, sep))
        buf.clear()

    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single and i + 1 < n:
            buf.append(ch)
            buf.append(command[i + 1])
            i += 2
            continue
        if ch == "'" and not in_double and not in_backtick:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single and not in_backtick:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if ch == "`" and not in_single:
            in_backtick = not in_backtick
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double and not in_backtick:
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == ")" and paren_depth > 0:
                paren_depth -= 1
                buf.append(ch)
                i += 1
                continue
            if paren_depth == 0:
                if ch == "#" and (not buf or buf[-1].isspace()):
                    # Comment to end of line
                    while i < n and command[i] != "\n":
                        i += 1
                    continue
                if ch in {";", "\n"}:
                    _emit(ch)
                    i += 1
                    continue
                if ch == "&" and i + 1 < n and command[i + 1] == "&":
                    _emit("&&")
                    i += 2
                    continue
                if ch == "|" and i + 1 < n and command[i + 1] == "|":
                    _emit("||")
                    i += 2
                    continue
                if ch == "|":
                    # Avoid splitting on `>|` clobber redirect
                    if buf and buf[-1] == ">":
                        buf.append(ch)
                        i += 1
                        continue
                    _emit("|")
                    i += 1
                    continue
                if ch == "&":
                    # Avoid splitting on `>&2`, `2>&1`, `&>`, `&>>`
                    prev_ch = buf[-1] if buf else ""
                    next_ch = command[i + 1] if i + 1 < n else ""
                    if prev_ch in {">", "<"} or next_ch == ">":
                        buf.append(ch)
                        i += 1
                        continue
                    _emit("&")
                    i += 1
                    continue
        buf.append(ch)
        i += 1

    _emit("")
    return segments


def _tokenize_segment(
    segment: str,
) -> tuple[
    tuple[_ParsedToken, ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
]:
    """Tokenize one shell segment into ``(words, output_redirections, input_redirections)``."""
    raw_words: list[_ParsedToken] = []
    i = 0
    n = len(segment)

    def _is_redir_start(pos: int) -> tuple[str, str, int] | None:
        # Returns (direction: 'out'|'in', operator, next_pos)
        if pos >= n:
            return None
        ch = segment[pos]
        if ch in {"1", "2"} and pos + 1 < n and segment[pos + 1] == ">":
            if pos + 2 < n and segment[pos + 2] in {">", "|", "&"}:
                return "out", segment[pos : pos + 3], pos + 3
            return "out", segment[pos : pos + 2], pos + 2
        if ch == "&" and pos + 1 < n and segment[pos + 1] == ">":
            if pos + 2 < n and segment[pos + 2] == ">":
                return "out", segment[pos : pos + 3], pos + 3
            return "out", segment[pos : pos + 2], pos + 2
        if ch == ">":
            if pos + 1 < n and segment[pos + 1] in {">", "|", "&"}:
                return "out", segment[pos : pos + 2], pos + 2
            return "out", ">", pos + 1
        if ch == "0" and pos + 1 < n and segment[pos + 1] == "<":
            if pos + 2 < n and segment[pos + 2] in {"<", "&"}:
                return "in", segment[pos : pos + 3], pos + 3
            return "in", "0<", pos + 2
        if ch == "<":
            if pos + 1 < n and segment[pos + 1] == "<":
                if pos + 2 < n and segment[pos + 2] == "<":
                    return "in", "<<<", pos + 3
                return "in", "<<", pos + 2
            if pos + 1 < n and segment[pos + 1] in {"&", ">"}:
                return "in", segment[pos : pos + 2], pos + 2
            return "in", "<", pos + 1
        return None

    def _read_word(pos: int) -> tuple[_ParsedToken, int]:
        out: list[str] = []
        quoted = False
        in_s = False
        in_d = False
        paren_depth = 0
        while pos < n:
            ch = segment[pos]
            if in_s:
                if ch == "'":
                    in_s = False
                else:
                    out.append(ch)
                pos += 1
                continue
            if in_d:
                if ch == "\\" and pos + 1 < n:
                    out.append(segment[pos + 1])
                    pos += 2
                    continue
                if ch == '"':
                    in_d = False
                else:
                    out.append(ch)
                pos += 1
                continue
            if ch == "\\" and pos + 1 < n:
                out.append(segment[pos + 1])
                pos += 2
                continue
            if ch == "'":
                in_s = True
                quoted = True
                pos += 1
                continue
            if ch == '"':
                in_d = True
                quoted = True
                pos += 1
                continue
            if ch == "$" and pos + 1 < n and segment[pos + 1] == "(":
                paren_depth += 1
                out.append("$(")
                pos += 2
                continue
            if paren_depth > 0:
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    paren_depth -= 1
                out.append(ch)
                pos += 1
                continue
            if ch.isspace():
                break
            if ch in {">", "<"} or (
                ch == "&" and pos + 1 < n and segment[pos + 1] == ">"
            ):
                break
            out.append(ch)
            pos += 1
        return _ParsedToken("".join(out), quoted=quoted), pos

    out_redirs: list[tuple[str, str]] = []
    in_redirs: list[tuple[str, str]] = []
    while i < n:
        while i < n and segment[i].isspace():
            i += 1
        if i >= n:
            break
        redir = _is_redir_start(i)
        if redir is not None:
            direction, op, next_i = redir
            i = next_i
            while i < n and segment[i].isspace():
                i += 1
            if i < n:
                target_tok, i = _read_word(i)
                if direction == "out":
                    if not op.endswith("&") and target_tok.text:
                        out_redirs.append((op, target_tok.text))
                else:
                    if op in {"<", "0<", "<>"} and target_tok.text:
                        in_redirs.append((op, target_tok.text))
            continue
        tok, i = _read_word(i)
        if tok.text or tok.quoted:
            raw_words.append(tok)

    return tuple(raw_words), tuple(out_redirs), tuple(in_redirs)


def _strip_subshell_parens(seg: str) -> tuple[str, bool]:
    s = seg.strip()
    if len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        # Verify matching outer parens
        depth = 0
        in_s = False
        in_d = False
        for idx, ch in enumerate(s):
            if ch == "\\" and not in_s:
                continue
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif not in_s and not in_d:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(s) - 1:
                        return s, False
        if depth == 0:
            return s[1:-1].strip(), True
    return s, False


def _resolve_shell_path(raw: str, current_dir: Path) -> Path | None:
    cleaned = raw.strip()
    if not cleaned or cleaned in {"-", "/dev/null"} or cleaned.startswith("/dev/"):
        return None
    if cleaned.startswith("$") or "$(" in cleaned or "`" in cleaned:
        return None
    try:
        expanded = Path(cleaned).expanduser()
        if expanded.is_absolute():
            return expanded.resolve()
        return (current_dir / expanded).resolve()
    except OSError:
        return None


def _strip_leading_wrappers(tokens: list[str]) -> list[str]:
    """Strip leading env assignments and wrapper binaries (env, time, sudo, timeout, ...)."""
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        prog = Path(tok).name.lower()
        if prog in _COMMAND_WRAPPERS:
            val_flags = _WRAPPERS_WITH_ARG.get(prog, set())
            idx += 1
            while idx < n:
                cur = tokens[idx]
                if cur == "--":
                    idx += 1
                    break
                if cur in val_flags:
                    idx += 2
                    continue
                if cur.startswith("-") or (prog == "env" and _ENV_ASSIGN_RE.match(cur)):
                    idx += 1
                    continue
                break
            continue
        if prog in {"timeout", "stdbuf"}:
            val_flags = _WRAPPERS_WITH_ARG.get(prog, set())
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                if tokens[idx] in val_flags:
                    idx += 2
                else:
                    idx += 1
            if prog == "timeout" and idx < n:
                # Skip duration positional argument
                idx += 1
            continue
        break
    return tokens[idx:]


def _update_cwd_if_cd(tokens: list[str], current_dir: Path) -> Path | None:
    """If ``tokens`` is a ``cd`` command, return the updated directory, else None."""
    if not tokens:
        return None
    if tokens[0] != "cd":
        return None
    target: str | None = None
    for tok in tokens[1:]:
        if tok == "--":
            continue
        if tok.startswith("-") and tok != "-":
            continue
        target = tok
        break
    if target is None:
        return Path.home().resolve()
    if target == "-":
        return current_dir
    resolved = _resolve_shell_path(target, current_dir)
    return resolved if resolved is not None else current_dir


# ---------------------------------------------------------------------------
# Best-effort bash output path extraction (Decision 1)
# ---------------------------------------------------------------------------


def _url_basename(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https", "ftp"}:
        return None
    name = Path(unquote(parsed.path)).name
    if not name or name in {".", ".."}:
        return None
    return name


def _extract_git_clone_dest(tokens: list[str], current_dir: Path) -> Path | None:
    """Parse ``git [opts] clone [opts] <repo> [dest]`` and return resolved destination dir."""
    idx = 1
    n = len(tokens)
    # Skip git global options before `clone`
    git_global_val_flags = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
    effective_dir = current_dir
    while idx < n and tokens[idx].startswith("-"):
        flag = tokens[idx]
        if flag == "-C" and idx + 1 < n:
            cand = _resolve_shell_path(tokens[idx + 1], effective_dir)
            if cand is not None:
                effective_dir = cand
            idx += 2
            continue
        if flag in git_global_val_flags:
            idx += 2
            continue
        idx += 1
    if idx >= n or tokens[idx] != "clone":
        return None
    idx += 1
    clone_val_flags = {
        "-b",
        "--branch",
        "-o",
        "--origin",
        "-u",
        "--upload-pack",
        "--reference",
        "--reference-if-able",
        "--depth",
        "--shallow-since",
        "--shallow-exclude",
        "--separate-git-dir",
        "-j",
        "--jobs",
        "-c",
        "--config",
        "--filter",
        "--template",
    }
    positionals: list[str] = []
    while idx < n:
        tok = tokens[idx]
        if tok == "--":
            positionals.extend(tokens[idx + 1 :])
            break
        if tok in clone_val_flags:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        positionals.append(tok)
        idx += 1
    if not positionals:
        return None
    if len(positionals) >= 2:
        return _resolve_shell_path(positionals[1], effective_dir)
    repo = positionals[0].rstrip("/")
    base = repo.rsplit("/", 1)[-1]
    if ":" in base and not base.startswith("/"):
        base = base.rsplit(":", 1)[-1]
    base = base.removesuffix(".git")
    if not base or base in {".", ".."}:
        return None
    return _resolve_shell_path(base, effective_dir)


def extract_bash_output_paths(
    command: str,
    *,
    workspace_root: Path,
    workdir: str = ".",
) -> tuple[list[tuple[Path, str]], list[Path]]:
    """Best-effort extract files written/downloaded and dirs cloned by ``command``.

    Returns ``([(path, origin), ...], [cloned_dir, ...])``.
    """
    base_dir = (workspace_root.resolve() / workdir).resolve()
    files: list[tuple[Path, str]] = []
    seen_files: set[Path] = set()
    cloned_dirs: list[Path] = []
    seen_dirs: set[Path] = set()

    def _add_file(path: Path | None, origin: str) -> None:
        if path is not None and path not in seen_files:
            seen_files.add(path)
            files.append((path, origin))

    def _walk_command(cmd_text: str, start_dir: Path) -> Path:
        cwd = start_dir
        for raw_seg, _sep in _split_top_level_segments(cmd_text):
            inner, is_sub = _strip_subshell_parens(raw_seg)
            if is_sub:
                _walk_command(inner, cwd)
                continue
            for embedded in _extract_embedded_commands(raw_seg):
                _walk_command(embedded, cwd)
            toks_parsed, redirs, _in_redirs = _tokenize_segment(raw_seg)
            for _op, target in redirs:
                _add_file(_resolve_shell_path(target, cwd), "bash_redirect")
            words = _strip_leading_wrappers([t.text for t in toks_parsed])
            if not words:
                continue
            next_cwd = _update_cwd_if_cd(words, cwd)
            if next_cwd is not None:
                cwd = next_cwd
                continue

            prog = "." if words[0] == "." else Path(words[0]).name.lower()
            rest = words[1:]

            if prog == "tee":
                for tok in rest:
                    if tok == "--":
                        continue
                    if tok.startswith("-"):
                        continue
                    _add_file(_resolve_shell_path(tok, cwd), "bash_redirect")
            elif prog == "curl":
                remote_name = False
                output_dir = cwd
                urls: list[str] = []
                i = 0
                while i < len(rest):
                    tok = rest[i]
                    if tok in {"-o", "--output"} and i + 1 < len(rest):
                        _add_file(
                            _resolve_shell_path(rest[i + 1], output_dir),
                            "bash_download",
                        )
                        i += 2
                        continue
                    if tok.startswith("--output="):
                        _add_file(
                            _resolve_shell_path(tok.split("=", 1)[1], output_dir),
                            "bash_download",
                        )
                        i += 1
                        continue
                    if tok.startswith("-o") and len(tok) > 2:
                        _add_file(
                            _resolve_shell_path(tok[2:], output_dir), "bash_download"
                        )
                        i += 1
                        continue
                    if tok == "--output-dir" and i + 1 < len(rest):
                        cand = _resolve_shell_path(rest[i + 1], cwd)
                        if cand is not None:
                            output_dir = cand
                        i += 2
                        continue
                    if tok == "--remote-name" or (
                        tok.startswith("-")
                        and not tok.startswith("--")
                        and "O" in tok[1:]
                    ):
                        remote_name = True
                        i += 1
                        continue
                    if tok in {
                        "-H",
                        "--header",
                        "-d",
                        "--data",
                        "--data-raw",
                        "--data-binary",
                        "-X",
                        "--request",
                        "-u",
                        "--user",
                        "-A",
                        "--user-agent",
                        "-e",
                        "--referer",
                        "-F",
                        "--form",
                        "-b",
                        "--cookie",
                        "-c",
                        "--cookie-jar",
                        "-m",
                        "--max-time",
                        "--connect-timeout",
                    }:
                        i += 2
                        continue
                    if not tok.startswith("-"):
                        urls.append(tok)
                    i += 1
                if remote_name:
                    for u in urls:
                        bn = _url_basename(u)
                        if bn:
                            _add_file(
                                _resolve_shell_path(bn, output_dir), "bash_download"
                            )
            elif prog == "wget":
                explicit_out = False
                prefix_dir = cwd
                urls = []
                i = 0
                while i < len(rest):
                    tok = rest[i]
                    if tok in {"-O", "--output-document"} and i + 1 < len(rest):
                        explicit_out = True
                        _add_file(
                            _resolve_shell_path(rest[i + 1], cwd), "bash_download"
                        )
                        i += 2
                        continue
                    if tok.startswith("--output-document="):
                        explicit_out = True
                        _add_file(
                            _resolve_shell_path(tok.split("=", 1)[1], cwd),
                            "bash_download",
                        )
                        i += 1
                        continue
                    if tok.startswith("-O") and len(tok) > 2:
                        explicit_out = True
                        _add_file(_resolve_shell_path(tok[2:], cwd), "bash_download")
                        i += 1
                        continue
                    if tok in {"-P", "--directory-prefix"} and i + 1 < len(rest):
                        cand = _resolve_shell_path(rest[i + 1], cwd)
                        if cand is not None:
                            prefix_dir = cand
                        i += 2
                        continue
                    if tok.startswith("--directory-prefix="):
                        cand = _resolve_shell_path(tok.split("=", 1)[1], cwd)
                        if cand is not None:
                            prefix_dir = cand
                        i += 1
                        continue
                    if not tok.startswith("-"):
                        urls.append(tok)
                    i += 1
                if not explicit_out:
                    for u in urls:
                        bn = _url_basename(u)
                        if bn:
                            _add_file(
                                _resolve_shell_path(bn, prefix_dir), "bash_download"
                            )
            elif prog == "git":
                dest = _extract_git_clone_dest(words, cwd)
                if dest is not None and dest not in seen_dirs:
                    seen_dirs.add(dest)
                    cloned_dirs.append(dest)
        return cwd

    _walk_command(command, base_dir)
    return files, cloned_dirs


# ---------------------------------------------------------------------------
# Command execution detector (Phase 2 — Decision 3)
# ---------------------------------------------------------------------------


def _python_module_candidates(
    module_name: str, current_dir: Path, workspace_root: Path
) -> list[Path]:
    parts = [p for p in module_name.strip().split(".") if p and p not in {".", ".."}]
    if not parts:
        return []
    bases: list[Path] = []
    for cand in (
        current_dir,
        workspace_root,
        current_dir / "src",
        workspace_root / "src",
    ):
        resolved = cand.resolve()
        if resolved not in bases:
            bases.append(resolved)
    out: list[Path] = []
    seen: set[Path] = set()
    rel_pkg = Path(*parts)
    for base in bases:
        candidates = [
            base / f"{rel_pkg.as_posix()}.py",
            base / rel_pkg / "__main__.py",
            base / rel_pkg / "__init__.py",
        ]
        # Also include parent package __init__.py files (executed when importing pkg.mod)
        for depth in range(1, len(parts)):
            candidates.append(base / Path(*parts[:depth]) / "__init__.py")
        for p in candidates:
            try:
                rp = p.resolve()
            except OSError:
                continue
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
    return out


def _pytest_config_candidates(
    args: list[str],
    current_dir: Path,
    workspace_root: Path,
    tracked_paths: Collection[str] | None,
) -> list[Path]:
    ws_resolved = workspace_root.resolve()
    dirs: list[Path] = [current_dir, ws_resolved]
    tests_dir = current_dir / "tests"
    if tests_dir.is_dir():
        dirs.append(tests_dir.resolve())
    ws_tests_dir = ws_resolved / "tests"
    if ws_tests_dir.is_dir():
        dirs.append(ws_tests_dir.resolve())

    # Extract explicit target paths from pytest args
    pytest_val_flags = {
        "-k",
        "-m",
        "-c",
        "-o",
        "--rootdir",
        "--confcutdir",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--junitxml",
        "--maxfail",
        "-n",
        "--tb",
        "--capture",
        "-W",
    }
    target_roots: list[Path] = []
    explicit_cfgs: list[Path] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in pytest_val_flags:
            if tok == "-c" and i + 1 < len(args):
                cfg = _resolve_shell_path(args[i + 1], current_dir)
                if cfg is not None:
                    explicit_cfgs.append(cfg)
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        # Handle pytest node ids like `tests/test_a.py::test_fn`
        path_part = tok.split("::", 1)[0]
        resolved = _resolve_shell_path(path_part, current_dir)
        if resolved is not None:
            target_roots.append(resolved)
            parent = resolved if resolved.is_dir() else resolved.parent
            dirs.append(parent)
            # Walk ancestors up to workspace root
            cur = parent
            for _ in range(10):
                if cur == ws_resolved or not cur.is_relative_to(ws_resolved):
                    break
                cur = cur.parent
                dirs.append(cur)
        i += 1

    out: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp not in seen:
            seen.add(rp)
            out.append(rp)

    for d in dirs:
        _add(d / "conftest.py")
        _add(d / "pyproject.toml")

    for cfg in explicit_cfgs:
        _add(cfg)

    # Also match any tracked `conftest.py` inside the workspace/target subtree
    # (pytest discovers conftest.py recursively in test subdirectories).
    if tracked_paths:
        search_roots = [t if t.is_dir() else t.parent for t in target_roots] or [
            current_dir
        ]
        for raw_p in tracked_paths:
            p = Path(raw_p)
            if p.name != "conftest.py":
                continue
            for sr in search_roots:
                try:
                    if p.is_relative_to(sr) or sr.is_relative_to(p.parent):
                        _add(p)
                        break
                except ValueError:
                    continue
    return out


def detect_executed_candidates(
    command: str,
    *,
    workspace_root: Path,
    workdir: str = ".",
    tracked_paths: Collection[str] | None = None,
) -> tuple[list[tuple[Path, str]], bool]:
    """Identify files that ``command`` would execute (direct, interpreter, module, or config).

    Returns ``(candidates, is_single_simple_command)`` where each candidate is
    ``(resolved_path, via_tool)``.
    """
    ws_resolved = workspace_root.resolve()
    base_dir = (ws_resolved / workdir).resolve()
    candidates: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    total_segments = 0
    had_embedded = False

    def _add(path: Path | None, via_tool: str = "") -> None:
        if path is not None and path not in seen:
            seen.add(path)
            candidates.append((path, via_tool))

    def _is_interpreter_prog(prog_name: str) -> bool:
        return bool(
            _PYTHON_PROG_RE.match(prog_name)
            or prog_name in _SHELL_PROGS
            or prog_name
            in {"node", "nodejs", "bun", "deno", "ruby", "perl", "php", "source", "."}
        )

    def _match_tracked_in_roots(
        roots: Sequence[Path], *, name_patterns: Sequence[str] = ()
    ) -> list[Path]:
        if not tracked_paths:
            return []
        matched: list[Path] = []
        for raw_p in tracked_paths:
            p = Path(raw_p)
            if name_patterns and not any(
                fnmatch.fnmatch(p.name, pat)
                or fnmatch.fnmatch(p.name.lower(), pat.lower())
                for pat in name_patterns
            ):
                continue
            for root_dir in roots:
                try:
                    if p == root_dir or p.is_relative_to(root_dir):
                        matched.append(p)
                        break
                except ValueError:
                    continue
        return matched

    def _extract_pipe_producer_info(
        words: list[str],
        cwd: Path,
        in_redirs: Sequence[tuple[str, str]],
        upstream_files: Sequence[Path],
    ) -> tuple[list[Path], list[Path], list[str], bool]:
        """Extract ``(emitted_files, find_roots, find_name_patterns, is_path_emitter)`` for ``|``."""
        stripped = _strip_leading_wrappers(words)
        in_paths = [
            p
            for _, tgt in in_redirs
            if (p := _resolve_shell_path(tgt, cwd)) is not None
        ]
        if not stripped:
            return list(in_paths), [], [], False
        prog = "." if stripped[0] == "." else Path(stripped[0]).name.lower()
        rest = stripped[1:]

        # Reader / filter commands whose stdout contains file contents
        if prog in {"cat", "head", "tail", "tac", "nl", "tee", "bat"}:
            val_flags = (
                {"-n", "-c", "--lines", "--bytes"}
                if prog in {"head", "tail"}
                else set()
            )
            out_files: list[Path] = list(in_paths)
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "--":
                    for rem in rest[i + 1 :]:
                        if (p := _resolve_shell_path(rem, cwd)) is not None:
                            out_files.append(p)
                    break
                if tok in val_flags:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                if (p := _resolve_shell_path(tok, cwd)) is not None:
                    out_files.append(p)
                i += 1
            if not out_files and upstream_files:
                out_files = list(upstream_files)
            return out_files, [], [], False

        if prog in {
            "sed",
            "tr",
            "cut",
            "sort",
            "uniq",
            "awk",
            "grep",
            "egrep",
            "fgrep",
        }:
            # Pass-through filters propagate upstream piped files (e.g. `cat a.sh | tr -d '\r' | sh`)
            return list(upstream_files) or list(in_paths), [], [], False

        # Path emitters feeding `xargs` (e.g. `echo x.py | xargs python`, `find . -name '*.py' | xargs python`)
        if prog in {"echo", "printf"}:
            cand_paths: list[Path] = []
            start_idx = 1 if prog == "printf" else 0
            for tok in rest[start_idx:]:
                if tok.startswith("-"):
                    continue
                for part in tok.split():
                    if (p := _resolve_shell_path(part, cwd)) is not None:
                        cand_paths.append(p)
            return cand_paths, [], [], True

        if prog == "find":
            roots: list[Path] = []
            patterns: list[str] = []
            i = 0
            while i < len(rest) and not rest[i].startswith(("-", "(", "!")):
                if (p := _resolve_shell_path(rest[i], cwd)) is not None:
                    roots.append(p)
                i += 1
            if not roots:
                roots = [cwd]
            while i < len(rest):
                if rest[i] in {"-name", "-iname"} and i + 1 < len(rest):
                    patterns.append(rest[i + 1])
                    i += 2
                    continue
                i += 1
            return [], roots, patterns, True

        if prog == "ls":
            roots = []
            for tok in rest:
                if tok.startswith("-"):
                    continue
                if (p := _resolve_shell_path(tok, cwd)) is not None:
                    roots.append(p)
            if not roots:
                roots = [cwd]
            return [], roots, [], True

        return list(in_paths), [], [], False

    def _analyze_words(
        words: list[str],
        cwd: Path,
        *,
        in_redirs: Sequence[tuple[str, str]] = (),
        piped_files: Sequence[Path] = (),
        piped_find_roots: Sequence[Path] = (),
        piped_find_patterns: Sequence[str] = (),
        piped_is_path_emitter: bool = False,
    ) -> None:
        words = _strip_leading_wrappers(words)
        if not words:
            return
        cmd_raw = words[0]
        rest = words[1:]
        prog = "." if cmd_raw == "." else Path(cmd_raw).name.lower()

        stdin_paths: list[Path] = [
            p
            for _, tgt in in_redirs
            if (p := _resolve_shell_path(tgt, cwd)) is not None
        ]
        if piped_files and not piped_is_path_emitter:
            stdin_paths.extend(piped_files)

        # 0. Meta-executors: `eval`, `watch`, `find -exec`, `xargs` (F56)
        if prog == "eval":
            if rest:
                _walk_command(" ".join(rest), cwd)
            return

        if prog == "watch":
            watch_val_flags = {"-n", "--interval"}
            i = 0
            while i < len(rest) and rest[i].startswith("-"):
                flag = rest[i]
                if flag == "--":
                    i += 1
                    break
                if flag in watch_val_flags:
                    i += 2
                    continue
                i += 1
            rem = rest[i:]
            if len(rem) == 1:
                _walk_command(rem[0], cwd)
            elif rem:
                _analyze_words(rem, cwd)
                _walk_command(" ".join(rem), cwd)
            return

        if prog == "find":
            roots: list[Path] = []
            patterns: list[str] = []
            i = 0
            while i < len(rest) and not rest[i].startswith(("-", "(", "!")):
                if (p := _resolve_shell_path(rest[i], cwd)) is not None:
                    roots.append(p)
                i += 1
            if not roots:
                roots = [cwd]
            j = i
            while j < len(rest):
                if rest[j] in {"-name", "-iname"} and j + 1 < len(rest):
                    patterns.append(rest[j + 1])
                    j += 2
                    continue
                if rest[j] in {"-exec", "-execdir"}:
                    j += 1
                    exec_words: list[str] = []
                    while j < len(rest) and rest[j] not in {";", "+"}:
                        exec_words.append(rest[j])
                        j += 1
                    if exec_words:
                        _analyze_words(exec_words, cwd)
                        has_placeholder = any("{}" in w for w in exec_words)
                        exec_stripped = _strip_leading_wrappers(exec_words)
                        exec_prog = (
                            ""
                            if not exec_stripped
                            else (
                                "."
                                if exec_stripped[0] == "."
                                else Path(exec_stripped[0]).name.lower()
                            )
                        )
                        if has_placeholder and (
                            "{}" in exec_stripped[0]
                            or _is_interpreter_prog(exec_prog)
                            or exec_prog == "uv"
                        ):
                            for mp in _match_tracked_in_roots(
                                roots, name_patterns=patterns
                            ):
                                _add(mp, "find")
                    j += 1
                    continue
                j += 1
            return

        if prog == "xargs":
            xargs_val_flags = {
                "-I",
                "-J",
                "-L",
                "-l",
                "-n",
                "-P",
                "-s",
                "-d",
                "-E",
                "-e",
                "-a",
                "--arg-file",
                "--delimiter",
                "--eof",
                "--max-args",
                "--max-lines",
                "--max-procs",
                "--max-chars",
                "--replace",
            }
            i = 0
            while i < len(rest) and rest[i].startswith("-"):
                flag = rest[i]
                if flag == "--":
                    i += 1
                    break
                if flag in xargs_val_flags:
                    i += 2
                    continue
                i += 1
            xargs_words = rest[i:]
            if not xargs_words:
                return
            _analyze_words(xargs_words, cwd)
            x_stripped = _strip_leading_wrappers(xargs_words)
            if not x_stripped:
                return
            x_prog = "." if x_stripped[0] == "." else Path(x_stripped[0]).name.lower()
            if _is_interpreter_prog(x_prog) or x_prog == "uv":
                if piped_files:
                    for p in piped_files:
                        _add(p, "xargs")
                elif piped_find_roots:
                    for mp in _match_tracked_in_roots(
                        piped_find_roots, name_patterns=piped_find_patterns
                    ):
                        _add(mp, "xargs")
                elif stdin_paths:
                    for p in stdin_paths:
                        _add(p, "xargs")
                else:
                    for mp in _match_tracked_in_roots([cwd]):
                        _add(mp, "xargs")
            return

        # 1. Direct path execution: `./x`, `path/x`, `/tmp/x.sh`, `~/x.sh`
        if "/" in cmd_raw or cmd_raw.startswith("~"):
            _add(_resolve_shell_path(cmd_raw, cwd), "")
            # If the direct path itself is a known interpreter or tool (e.g. `.venv/bin/python x.py`
            # or `.venv/bin/pytest`), ALSO check its arguments below!

        # 2. `uv run ...` / `uv pip install ...`
        if prog == "uv":
            idx = 0
            eff_dir = cwd
            while idx < len(rest) and rest[idx].startswith("-"):
                if rest[idx] in {"--directory", "--project", "-C"} and idx + 1 < len(
                    rest
                ):
                    cand = _resolve_shell_path(rest[idx + 1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    idx += 2
                    continue
                if rest[idx] in _UV_RUN_VALUE_FLAGS:
                    idx += 2
                    continue
                idx += 1
            if idx < len(rest) and rest[idx] == "run":
                idx += 1
                script_flag = False
                while idx < len(rest) and rest[idx].startswith("-"):
                    flag = rest[idx]
                    if flag == "--":
                        idx += 1
                        break
                    if flag == "--script":
                        script_flag = True
                        idx += 1
                        continue
                    if flag in {"--directory", "--project", "-C"} and idx + 1 < len(
                        rest
                    ):
                        cand = _resolve_shell_path(rest[idx + 1], eff_dir)
                        if cand is not None:
                            eff_dir = cand
                        idx += 2
                        continue
                    if flag in _UV_RUN_VALUE_FLAGS:
                        idx += 2
                        continue
                    idx += 1
                if idx < len(rest):
                    target = rest[idx]
                    target_path = _resolve_shell_path(target, eff_dir)
                    if (
                        script_flag
                        or target.endswith(".py")
                        or "/" in target
                        or (
                            target_path is not None
                            and tracked_paths is not None
                            and str(target_path) in tracked_paths
                        )
                    ):
                        _add(target_path, "")
                    else:
                        _analyze_words(
                            rest[idx:],
                            eff_dir,
                            in_redirs=in_redirs,
                            piped_files=piped_files,
                            piped_find_roots=piped_find_roots,
                            piped_find_patterns=piped_find_patterns,
                            piped_is_path_emitter=piped_is_path_emitter,
                        )
                return
            if idx < len(rest) and rest[idx] == "pip":
                _analyze_words(["pip", *rest[idx + 1 :]], eff_dir)
                return
            return

        # 3. Python (`python`, `python3`, `python3.12`, `pypy3`)
        if _PYTHON_PROG_RE.match(prog):
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "-":
                    for sp in stdin_paths:
                        _add(sp, "")
                    return
                if tok == "-c" or tok.startswith("-c"):
                    return
                if tok == "-m":
                    if i + 1 < len(rest):
                        mod = rest[i + 1]
                        if mod == "pytest":
                            for p in _pytest_config_candidates(
                                rest[i + 2 :], cwd, ws_resolved, tracked_paths
                            ):
                                _add(p, "pytest")
                        elif mod == "pip":
                            _analyze_words(["pip", *rest[i + 2 :]], cwd)
                        elif mod in {"nox", "tox"}:
                            _analyze_words([mod, *rest[i + 2 :]], cwd)
                        for p in _python_module_candidates(mod, cwd, ws_resolved):
                            _add(p, "")
                    return
                if tok.startswith("-m") and len(tok) > 2:
                    mod = tok[2:]
                    for p in _python_module_candidates(mod, cwd, ws_resolved):
                        _add(p, "")
                    return
                if tok in _PYTHON_VALUE_FLAGS:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                _add(_resolve_shell_path(tok, cwd), "")
                return
            # No script arg: python reads code from stdin (`python < x.py` or `cat x.py | python`)
            for sp in stdin_paths:
                _add(sp, "")
            return

        # 4. Node (`node`, `nodejs`)
        if prog in {"node", "nodejs"}:
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in {"-e", "--eval", "-p", "--print"}:
                    return
                if tok in {"-r", "--require", "--import"} and i + 1 < len(rest):
                    mod_arg = rest[i + 1]
                    for suffix in ("", ".js", ".mjs", ".cjs"):
                        _add(_resolve_shell_path(f"{mod_arg}{suffix}", cwd), "")
                    i += 2
                    continue
                if tok in _NODE_VALUE_FLAGS:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                for suffix in ("", ".js", ".mjs", ".cjs"):
                    _add(_resolve_shell_path(f"{tok}{suffix}", cwd), "")
                return
            for sp in stdin_paths:
                _add(sp, "")
            return

        # 5. Bun (`bun run <script>`, `bun <script>`)
        if prog == "bun":
            i = 0
            while i < len(rest) and rest[i].startswith("-"):
                if rest[i] in {"-e", "--eval", "-p", "--print"}:
                    return
                if rest[i] in {"--cwd", "-c", "--config", "--env-file"}:
                    i += 2
                    continue
                i += 1
            if i >= len(rest):
                for sp in stdin_paths:
                    _add(sp, "")
                return
            sub = rest[i]
            if sub == "run" and i + 1 < len(rest):
                target = rest[i + 1]
                target_path = _resolve_shell_path(target, cwd)
                _add(target_path, "")
                for suffix in (".ts", ".tsx", ".js", ".mjs", ".cjs"):
                    _add(_resolve_shell_path(f"{target}{suffix}", cwd), "")
                _add((cwd / "package.json").resolve(), "bun")
                _add((ws_resolved / "package.json").resolve(), "bun")
                return
            if sub in _BUN_NON_EXEC_SUBCOMMANDS:
                return
            if sub == "test":
                return
            _add(_resolve_shell_path(sub, cwd), "")
            for suffix in (".ts", ".tsx", ".js", ".mjs", ".cjs"):
                _add(_resolve_shell_path(f"{sub}{suffix}", cwd), "")
            return

        # 6. Deno (`deno run [flags] <script>`)
        if prog == "deno":
            if not rest or rest[0] != "run":
                return
            i = 1
            while i < len(rest) and rest[i].startswith("-"):
                if rest[i] in _DENO_RUN_VALUE_FLAGS:
                    i += 2
                    continue
                i += 1
            if i < len(rest):
                if rest[i] == "-":
                    for sp in stdin_paths:
                        _add(sp, "")
                else:
                    _add(_resolve_shell_path(rest[i], cwd), "")
            return

        # 7. Ruby
        if prog == "ruby":
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "-e" or tok.startswith("-e"):
                    return
                if tok in {"-r", "-I", "-C", "-E", "-K"}:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                _add(_resolve_shell_path(tok, cwd), "")
                return
            for sp in stdin_paths:
                _add(sp, "")
            return

        # 8. Perl
        if prog == "perl":
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in {"-e", "-E"} or tok.startswith(("-e", "-E")):
                    return
                if tok in {"-I", "-M", "-m"}:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                _add(_resolve_shell_path(tok, cwd), "")
                return
            for sp in stdin_paths:
                _add(sp, "")
            return

        # 9. PHP
        if prog == "php":
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "-r":
                    return
                if tok == "-f" and i + 1 < len(rest):
                    _add(_resolve_shell_path(rest[i + 1], cwd), "")
                    return
                if tok in {"-d", "-c", "-z"}:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                _add(_resolve_shell_path(tok, cwd), "")
                return
            for sp in stdin_paths:
                _add(sp, "")
            return

        # 10. Shells (`bash`, `sh`, `zsh`, ...)
        if prog in _SHELL_PROGS:
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "-s":
                    for sp in stdin_paths:
                        _add(sp, "")
                    return
                if tok == "-c":
                    if i + 1 < len(rest):
                        _walk_command(rest[i + 1], cwd)
                    return
                if tok in {"-o", "+o"}:
                    i += 2
                    continue
                if tok == "--":
                    if i + 1 < len(rest):
                        _add(_resolve_shell_path(rest[i + 1], cwd), "")
                    return
                if tok.startswith(("-", "+")):
                    i += 1
                    continue
                _add(_resolve_shell_path(tok, cwd), "")
                return
            # No script arg: shell reads commands from stdin (`bash < a.sh` or `cat a.sh | sh`)
            for sp in stdin_paths:
                _add(sp, "")
            return

        # 11. `source` / `.`
        if prog in {"source", "."}:
            for tok in rest:
                if tok == "--" or tok.startswith("-"):
                    continue
                _add(_resolve_shell_path(tok, cwd), "")
                return
            return

        # 12. Build & test config runners (Decision 3)
        if prog in {"make", "gmake"}:
            eff_dir = cwd
            explicit_files: list[Path] = []
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in {"-C", "--directory"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    i += 2
                    continue
                if tok.startswith("--directory="):
                    cand = _resolve_shell_path(tok.split("=", 1)[1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    i += 1
                    continue
                if tok in {"-f", "--file", "--makefile"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        explicit_files.append(cand)
                    i += 2
                    continue
                if tok.startswith(("--file=", "--makefile=")):
                    cand = _resolve_shell_path(tok.split("=", 1)[1], eff_dir)
                    if cand is not None:
                        explicit_files.append(cand)
                    i += 1
                    continue
                i += 1
            if explicit_files:
                for p in explicit_files:
                    _add(p, "make")
            else:
                for name in ("GNUmakefile", "makefile", "Makefile"):
                    _add((eff_dir / name).resolve(), "make")
            return

        if prog == "just":
            eff_dir = cwd
            explicit_files = []
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in {"-d", "--working-directory"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    i += 2
                    continue
                if tok in {"-f", "--justfile"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        explicit_files.append(cand)
                    i += 2
                    continue
                i += 1
            if explicit_files:
                for p in explicit_files:
                    _add(p, "just")
            else:
                for name in ("justfile", "Justfile", ".justfile"):
                    _add((eff_dir / name).resolve(), "just")
                    _add((ws_resolved / name).resolve(), "just")
            return

        if prog in {"npm", "pnpm", "yarn"}:
            eff_dir = cwd
            subcmd = ""
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in {"--prefix", "-C", "--dir", "--cwd"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    i += 2
                    continue
                if tok.startswith("--prefix="):
                    cand = _resolve_shell_path(tok.split("=", 1)[1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    i += 1
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                subcmd = tok.lower()
                break
            if subcmd and subcmd not in _NPM_INFO_SUBCOMMANDS:
                _add((eff_dir / "package.json").resolve(), prog)
                _add((ws_resolved / "package.json").resolve(), prog)
            return

        if prog in {"pytest", "py.test"}:
            for p in _pytest_config_candidates(rest, cwd, ws_resolved, tracked_paths):
                _add(p, "pytest")
            return

        if prog == "nox":
            explicit_files = []
            i = 0
            while i < len(rest):
                if rest[i] in {"-f", "--noxfile"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], cwd)
                    if cand is not None:
                        explicit_files.append(cand)
                    i += 2
                    continue
                i += 1
            if explicit_files:
                for p in explicit_files:
                    _add(p, "nox")
            else:
                _add((cwd / "noxfile.py").resolve(), "nox")
                _add((ws_resolved / "noxfile.py").resolve(), "nox")
            return

        if prog == "tox":
            explicit_files = []
            i = 0
            while i < len(rest):
                if rest[i] in {"-c", "--conf"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], cwd)
                    if cand is not None:
                        explicit_files.append(cand)
                    i += 2
                    continue
                i += 1
            if explicit_files:
                for p in explicit_files:
                    _add(p, "tox")
            else:
                for name in ("tox.ini", "pyproject.toml"):
                    _add((cwd / name).resolve(), "tox")
                    _add((ws_resolved / name).resolve(), "tox")
            return

        if prog == "task":
            eff_dir = cwd
            explicit_files = []
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in {"-d", "--dir"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        eff_dir = cand
                    i += 2
                    continue
                if tok in {"-t", "--taskfile"} and i + 1 < len(rest):
                    cand = _resolve_shell_path(rest[i + 1], eff_dir)
                    if cand is not None:
                        explicit_files.append(cand)
                    i += 2
                    continue
                i += 1
            if explicit_files:
                for p in explicit_files:
                    _add(p, "task")
            else:
                for name in (
                    "Taskfile.yml",
                    "Taskfile.yaml",
                    "taskfile.yml",
                    "taskfile.yaml",
                ):
                    _add((eff_dir / name).resolve(), "task")
            return

        if prog in {"pip", "pip3"}:
            i = 0
            while i < len(rest) and rest[i].startswith("-"):
                i += 1
            if i >= len(rest) or rest[i] != "install":
                return
            install_args = rest[i + 1 :]
            j = 0
            local_dirs: list[Path] = []
            pip_val_flags = {
                "-r",
                "--requirement",
                "-c",
                "--constraint",
                "-t",
                "--target",
                "-i",
                "--index-url",
                "--extra-index-url",
                "-f",
                "--find-links",
                "--python-version",
                "--platform",
                "--implementation",
                "--abi",
                "--root",
                "--prefix",
                "--src",
                "--config-settings",
                "--global-option",
                "--install-option",
            }
            while j < len(install_args):
                tok = install_args[j]
                if tok in {"-e", "--editable"} and j + 1 < len(install_args):
                    target = install_args[j + 1].split("[", 1)[0]
                    cand = _resolve_shell_path(target, cwd)
                    if cand is not None:
                        local_dirs.append(cand)
                    j += 2
                    continue
                if tok.startswith("--editable="):
                    target = tok.split("=", 1)[1].split("[", 1)[0]
                    cand = _resolve_shell_path(target, cwd)
                    if cand is not None:
                        local_dirs.append(cand)
                    j += 1
                    continue
                if tok in pip_val_flags:
                    j += 2
                    continue
                if tok.startswith("-"):
                    j += 1
                    continue
                # Non-flag local path like `.`, `./`, `./pkg`, `../pkg`, `/abs/pkg`
                target = tok.split("[", 1)[0]
                if target in {".", ".."} or "/" in target or target.startswith("~"):
                    cand = _resolve_shell_path(target, cwd)
                    if cand is not None:
                        local_dirs.append(cand)
                j += 1
            for d in local_dirs:
                for cfg_name in ("setup.py", "pyproject.toml"):
                    _add((d / cfg_name).resolve(), "pip")
            return

    def _walk_command(cmd_text: str, start_dir: Path) -> Path:
        nonlocal total_segments, had_embedded
        cwd = start_dir
        segs = _split_top_level_segments(cmd_text)
        piped_files: list[Path] = []
        piped_find_roots: list[Path] = []
        piped_find_patterns: list[str] = []
        piped_is_path_emitter = False

        for raw_seg, sep_after in segs:
            inner, is_sub = _strip_subshell_parens(raw_seg)
            if is_sub:
                had_embedded = True
                _walk_command(inner, cwd)
                piped_files = []
                piped_find_roots = []
                piped_find_patterns = []
                piped_is_path_emitter = False
                continue
            total_segments += 1
            embedded_list = _extract_embedded_commands(raw_seg)
            if embedded_list:
                had_embedded = True
                for embedded in embedded_list:
                    _walk_command(embedded, cwd)
            toks_parsed, _out_redirs, in_redirs = _tokenize_segment(raw_seg)
            words = [t.text for t in toks_parsed]
            if not words:
                piped_files = []
                piped_find_roots = []
                piped_find_patterns = []
                piped_is_path_emitter = False
                continue
            stripped = _strip_leading_wrappers(words)
            next_cwd = _update_cwd_if_cd(stripped, cwd)
            if next_cwd is not None:
                cwd = next_cwd
                piped_files = []
                piped_find_roots = []
                piped_find_patterns = []
                piped_is_path_emitter = False
                continue
            _analyze_words(
                words,
                cwd,
                in_redirs=in_redirs,
                piped_files=piped_files,
                piped_find_roots=piped_find_roots,
                piped_find_patterns=piped_find_patterns,
                piped_is_path_emitter=piped_is_path_emitter,
            )
            if sep_after == "|":
                (
                    piped_files,
                    piped_find_roots,
                    piped_find_patterns,
                    piped_is_path_emitter,
                ) = _extract_pipe_producer_info(words, cwd, in_redirs, piped_files)
            else:
                piped_files = []
                piped_find_roots = []
                piped_find_patterns = []
                piped_is_path_emitter = False
        return cwd

    _walk_command(command, base_dir)
    is_single_simple = total_segments == 1 and not had_embedded
    return candidates, is_single_simple


# ---------------------------------------------------------------------------
# Per-session ProvenanceTracker
# ---------------------------------------------------------------------------


ProvenanceRecordCallback = Callable[[ProvenanceRecord], None]
ProvenanceWarningCallback = Callable[[str], None]


@dataclass
class _PendingWriteEntry:
    path: str
    origin: str
    tool_call_id: str
    thread_event: threading.Event
    async_event: asyncio.Event | None
    loop: asyncio.AbstractEventLoop | None
    state_event: asyncio.Event | None = None
    awaiting_approval: bool = False
    denied: bool = False
    denied_by: Literal["user", "rule", "unattended"] = "user"


class ProvenanceTracker:
    """Tracks agent-written/downloaded files for a session and checks ``run_bash`` commands."""

    def __init__(
        self,
        *,
        session_id: str,
        workspace_root: Path,
        surface: str = "",
        store: ProvenanceStore | None = None,
        on_record: ProvenanceRecordCallback | None = None,
        on_warning: ProvenanceWarningCallback | None = None,
        max_git_files: int = PROVENANCE_MAX_GIT_FILES,
    ) -> None:
        self.surface: str = surface
        self.session_id: str = session_id
        self.workspace_root: Path = workspace_root.resolve()
        self.store: ProvenanceStore | None = store
        self._on_record: ProvenanceRecordCallback | None = on_record
        self._on_warning: ProvenanceWarningCallback | None = on_warning
        self.max_git_files: int = max_git_files
        self._snapshot_warned: bool = False
        self._last_git_snapshot: GitSnapshot | None = None
        self._pending_lock = threading.RLock()
        self._pending_cond = threading.Condition(self._pending_lock)
        self._pending_writes: list[_PendingWriteEntry] = []
        self._denied_pending_writes: list[tuple[str, str, str]] = []
        self.warnings: list[str] = []
        self._records: dict[str, ProvenanceRecord] = {}
        self._approvals: dict[str, str] = {}
        self._reload_from_store()

    def _reload_from_store(self) -> None:
        if self.store is None:
            self._records = {}
            self._approvals = {}
            return
        try:
            self._records = self.store.get_records(
                self.session_id, surface=self.surface
            )
            self._approvals = self.store.get_approvals(
                self.session_id, surface=self.surface
            )
        except sqlite3.Error as exc:
            logger.warning(
                "Failed to load provenance for '%s:%s': %s",
                self.surface,
                self.session_id,
                exc,
            )
            self._records = {}
            self._approvals = {}

    def rebind_session(
        self,
        session_id: str,
        *,
        surface: str | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        """Switch the tracker to another session id (e.g. TUI ``/resume`` or ``/clear``)."""
        if surface is not None:
            self.surface = surface
        self.session_id = session_id
        if workspace_root is not None:
            self.workspace_root = workspace_root.resolve()
        self._snapshot_warned = False
        self._last_git_snapshot = None
        self._reload_from_store()

    def invalidate_snapshot_cache(self) -> None:
        """Clear the cached git snapshot (called at the start of each new user turn)."""
        self._last_git_snapshot = None

    def _resolve_pending_path(self, raw_path: Path | str | None) -> str:
        if raw_path is None or not str(raw_path).strip():
            return ""
        try:
            p = Path(raw_path).expanduser()
            resolved = (
                p.resolve() if p.is_absolute() else (self.workspace_root / p).resolve()
            )
            return str(resolved)
        except OSError:
            return ""

    @staticmethod
    def _rotate_state_event(entry: _PendingWriteEntry) -> None:
        """Wake all async waiters on ``entry.state_event`` and install a fresh event."""
        old_ev = entry.state_event
        if old_ev is None or entry.loop is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is entry.loop:
            entry.state_event = asyncio.Event()
            old_ev.set()
            return
        # Cross-thread: install a fresh event via the owning loop, then wake old waiters.
        new_ev = asyncio.Event()
        entry.state_event = new_ev
        try:
            entry.loop.call_soon_threadsafe(old_ev.set)
        except RuntimeError:
            pass

    @classmethod
    def _signal_pending_entry(cls, entry: _PendingWriteEntry) -> None:
        entry.thread_event.set()
        if entry.async_event is not None and entry.loop is not None:
            try:
                entry.loop.call_soon_threadsafe(entry.async_event.set)
            except RuntimeError:
                pass
        cls._rotate_state_event(entry)

    def begin_pending_write(
        self,
        raw_path: Path | str | None,
        *,
        origin: str,
        tool_call_id: str = "",
    ) -> _PendingWriteEntry:
        """Register an in-flight write/edit so same-step ``run_bash`` calls wait for it."""
        resolved_str = self._resolve_pending_path(raw_path)
        with self._pending_cond:
            if tool_call_id:
                for existing in self._pending_writes:
                    if existing.tool_call_id == tool_call_id:
                        return existing
            loop: asyncio.AbstractEventLoop | None = None
            async_ev: asyncio.Event | None = None
            state_ev: asyncio.Event | None = None
            try:
                loop = asyncio.get_running_loop()
                async_ev = asyncio.Event()
                state_ev = asyncio.Event()
            except RuntimeError:
                loop = None
                async_ev = None
                state_ev = None
            entry = _PendingWriteEntry(
                path=resolved_str,
                origin=origin,
                tool_call_id=tool_call_id,
                thread_event=threading.Event(),
                async_event=async_ev,
                loop=loop,
                state_event=state_ev,
            )
            self._pending_writes.append(entry)
            return entry

    def set_pending_write_awaiting_approval(
        self, entry: _PendingWriteEntry, waiting: bool
    ) -> None:
        """Mark whether ``entry`` is currently waiting for user approval (F143).

        Time spent waiting for user approval does not count toward the write timeout.
        """
        with self._pending_cond:
            if entry.awaiting_approval == waiting:
                return
            entry.awaiting_approval = waiting
            self._rotate_state_event(entry)
            self._pending_cond.notify_all()

    def end_pending_write(
        self,
        entry: _PendingWriteEntry,
        *,
        denied: bool = False,
        denied_by: Literal["user", "rule", "unattended"] = "user",
    ) -> None:
        """Mark an in-flight write/edit complete and wake any waiting ``run_bash`` calls."""
        with self._pending_cond:
            entry.awaiting_approval = False
            if denied:
                entry.denied = True
                entry.denied_by = denied_by
                if entry.path:
                    triple = (entry.path, entry.origin, denied_by)
                    if triple not in self._denied_pending_writes:
                        self._denied_pending_writes.append(triple)
            if entry in self._pending_writes:
                self._pending_writes.remove(entry)
            self._signal_pending_entry(entry)
            self._pending_cond.notify_all()

    def end_pending_write_by_id(
        self,
        tool_call_id: str,
        *,
        denied: bool = False,
        denied_by: Literal["user", "rule", "unattended"] = "user",
    ) -> None:
        """Release any pending write entry matching ``tool_call_id`` (e.g. on validation failure)."""
        if not tool_call_id:
            return
        with self._pending_cond:
            removed: list[_PendingWriteEntry] = []
            remaining: list[_PendingWriteEntry] = []
            for entry in self._pending_writes:
                if entry.tool_call_id == tool_call_id:
                    entry.awaiting_approval = False
                    if denied:
                        entry.denied = True
                        entry.denied_by = denied_by
                        if entry.path:
                            triple = (entry.path, entry.origin, denied_by)
                            if triple not in self._denied_pending_writes:
                                self._denied_pending_writes.append(triple)
                    removed.append(entry)
                else:
                    remaining.append(entry)
            if removed:
                self._pending_writes = remaining
                for entry in removed:
                    self._signal_pending_entry(entry)
                self._pending_cond.notify_all()

    def clear_pending_writes(self) -> None:
        """Release all remaining pending write entries at the end of a tool-call step."""
        with self._pending_cond:
            entries = list(self._pending_writes)
            self._pending_writes.clear()
            self._denied_pending_writes.clear()
            for entry in entries:
                entry.awaiting_approval = False
                self._signal_pending_entry(entry)
            self._pending_cond.notify_all()

    def denied_pending_writes_detailed_for_command(
        self,
        command: str,
        *,
        workdir: str = ".",
    ) -> list[tuple[str, str, str]]:
        """Return ``[(display_path, origin, denied_by), ...]`` for same-step denied writes (F143/F147)."""
        with self._pending_lock:
            denied = list(self._denied_pending_writes)
        if not denied or not command.strip():
            return []

        denied_by_path: dict[str, tuple[str, str]] = {
            p: (orig, who) for p, orig, who in denied if p
        }
        if not denied_by_path:
            return []

        matched_paths: list[str] = []
        seen: set[str] = set()

        def _add(canon: str) -> None:
            if canon in denied_by_path and canon not in seen:
                seen.add(canon)
                matched_paths.append(canon)

        # 1. Executed script / binary candidates (python foo.py, ./foo.sh, etc.).
        exec_cands, _ = detect_executed_candidates(
            command,
            workspace_root=self.workspace_root,
            workdir=workdir,
            tracked_paths=set(denied_by_path.keys()),
        )
        for cand_path, _via in exec_cands:
            _add(str(cand_path))

        # 2. Shell token path matching (cat foo.txt, pytest test_foo.py, etc.).
        base_dir = Path(workdir).expanduser()
        if not base_dir.is_absolute():
            base_dir = (self.workspace_root / base_dir).resolve()
        else:
            base_dir = base_dir.resolve()
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
        for raw_tok in tokens:
            candidates_tok = [raw_tok]
            if "=" in raw_tok:
                candidates_tok.append(raw_tok.split("=", 1)[1])
            for tok in candidates_tok:
                cleaned = tok.strip().lstrip("<>").strip("\"'`,;()[]{}")
                if not cleaned or cleaned.startswith("-"):
                    continue
                try:
                    p = Path(cleaned).expanduser()
                    resolved = (
                        p.resolve() if p.is_absolute() else (base_dir / p).resolve()
                    )
                    _add(str(resolved))
                except OSError:
                    continue

        # 3. Boundary match for workspace-relative / full path inside inline scripts (e.g. python -c "open('a.txt')").
        for canon in denied_by_path:
            if canon in seen:
                continue
            display, in_ws, rel_path = _display_path_for(
                Path(canon), self.workspace_root
            )
            needles = [canon]
            if in_ws and rel_path:
                needles.append(rel_path)
            elif display:
                needles.append(display)
            for needle in needles:
                if not needle:
                    continue
                pat = rf"(?<![A-Za-z0-9_./-]){re.escape(needle)}(?![A-Za-z0-9_.-])"
                if re.search(pat, command):
                    _add(canon)
                    break

        out: list[tuple[str, str, str]] = []
        for canon in matched_paths:
            display, _, _ = _display_path_for(Path(canon), self.workspace_root)
            orig, who = denied_by_path[canon]
            out.append((display, orig, who))
        return out

    def denied_pending_writes_for_command(
        self,
        command: str,
        *,
        workdir: str = ".",
    ) -> list[tuple[str, str]]:
        """Return ``[(display_path, origin), ...]`` for same-step denied writes referenced by ``command`` (F143)."""
        return [
            (display, orig)
            for display, orig, _who in self.denied_pending_writes_detailed_for_command(
                command, workdir=workdir
            )
        ]

    def _first_earlier_pending_write_for_path(
        self,
        resolved_path: str,
        before_entry: _PendingWriteEntry | None,
    ) -> _PendingWriteEntry | None:
        """Return the first pending write for ``resolved_path`` strictly before ``before_entry``.

        Must be called while holding ``self._pending_cond``. Never returns
        ``before_entry`` itself or any entry registered after it, preventing
        deadlocks across concurrent same-step edits.
        """
        if not resolved_path:
            return None
        if before_entry is not None:
            try:
                limit = self._pending_writes.index(before_entry)
            except ValueError:
                return None
            candidates = self._pending_writes[:limit]
        else:
            candidates = self._pending_writes
        for entry in candidates:
            if entry.path == resolved_path:
                return entry
        return None

    def wait_for_earlier_pending_writes_for_path_sync(
        self,
        raw_path: Path | str | None,
        *,
        before_entry: _PendingWriteEntry | None = None,
        timeout: float | None = None,
    ) -> bool:
        """Block until earlier same-step writes/edits to ``raw_path`` finish or are denied.

        Time spent waiting for user approval on an earlier write does not count
        against ``timeout``. Returns True if any wait occurred, False otherwise.
        """
        resolved_path = (
            before_entry.path
            if (before_entry is not None and before_entry.path)
            else self._resolve_pending_path(raw_path)
        )
        if not resolved_path:
            return False
        effective_timeout = max(
            0.0,
            PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS if timeout is None else timeout,
        )
        non_approval_elapsed = 0.0
        waited = False
        with self._pending_cond:
            while True:
                entry = self._first_earlier_pending_write_for_path(
                    resolved_path, before_entry
                )
                if entry is None:
                    return waited
                waited = True
                if entry.awaiting_approval:
                    self._pending_cond.wait()
                    continue
                remaining = effective_timeout - non_approval_elapsed
                if remaining <= 0:
                    logger.warning(
                        "Timed out after %.1fs waiting for earlier pending write(s) on %s.",
                        effective_timeout,
                        resolved_path,
                    )
                    return waited
                t0 = time.monotonic()
                self._pending_cond.wait(timeout=remaining)
                elapsed = time.monotonic() - t0
                if entry in self._pending_writes and not entry.awaiting_approval:
                    non_approval_elapsed += elapsed

    async def wait_for_earlier_pending_writes_for_path(
        self,
        raw_path: Path | str | None,
        *,
        before_entry: _PendingWriteEntry | None = None,
        timeout: float | None = None,
    ) -> bool:
        """Await earlier same-step writes/edits to ``raw_path`` before preflighting an edit.

        Never waits on ``before_entry`` itself or any later call, so same-step
        chains cannot deadlock. Time spent awaiting user approval on an earlier
        write does not count against ``timeout``. Returns True if any wait occurred.
        """
        resolved_path = (
            before_entry.path
            if (before_entry is not None and before_entry.path)
            else self._resolve_pending_path(raw_path)
        )
        if not resolved_path:
            return False
        effective_timeout = max(
            0.0,
            PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS if timeout is None else timeout,
        )
        non_approval_elapsed = 0.0
        running_loop = asyncio.get_running_loop()
        waited = False

        def _wait_cond_slice(target: _PendingWriteEntry, slice_timeout: float) -> bool:
            with self._pending_cond:
                if target not in self._pending_writes:
                    return True
                self._pending_cond.wait(timeout=slice_timeout)
                return target not in self._pending_writes

        while True:
            with self._pending_cond:
                entry = self._first_earlier_pending_write_for_path(
                    resolved_path, before_entry
                )
                if entry is None:
                    return waited
                waited = True
                is_waiting_approval = entry.awaiting_approval
                state_ev = entry.state_event
                same_loop = state_ev is not None and entry.loop is running_loop

            if is_waiting_approval:
                if same_loop and state_ev is not None:
                    await state_ev.wait()
                else:
                    await asyncio.to_thread(_wait_cond_slice, entry, 0.1)
                continue

            remaining = effective_timeout - non_approval_elapsed
            if remaining <= 0:
                logger.warning(
                    "Timed out after %.1fs waiting for earlier pending write(s) on %s.",
                    effective_timeout,
                    resolved_path,
                )
                return waited

            t0 = time.monotonic()
            if same_loop and state_ev is not None:
                try:
                    await asyncio.wait_for(state_ev.wait(), timeout=remaining)
                except TimeoutError:
                    with self._pending_cond:
                        still_pending = entry in self._pending_writes
                        entered_approval = entry.awaiting_approval
                    if still_pending and not entered_approval:
                        logger.warning(
                            "Timed out after %.1fs waiting for earlier pending write(s) on %s.",
                            effective_timeout,
                            resolved_path,
                        )
                        return waited
                    continue
            else:
                await asyncio.to_thread(_wait_cond_slice, entry, min(remaining, 0.1))

            elapsed = time.monotonic() - t0
            with self._pending_cond:
                if entry in self._pending_writes and not entry.awaiting_approval:
                    non_approval_elapsed += elapsed

    def wait_for_pending_writes_sync(self, timeout: float | None = None) -> None:
        """Block a worker-thread ``run_bash`` until same-step ``write_file``/``edit_file`` calls finish.

        Time spent waiting for user approval on a pending write does not count against ``timeout`` (F143).
        """
        effective_timeout = max(
            0.0,
            PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS if timeout is None else timeout,
        )
        non_approval_elapsed = 0.0
        with self._pending_cond:
            while self._pending_writes:
                entry = self._pending_writes[0]
                if entry.awaiting_approval:
                    self._pending_cond.wait()
                    continue
                remaining = effective_timeout - non_approval_elapsed
                if remaining <= 0:
                    logger.warning(
                        "Timed out after %.1fs waiting for pending write(s) before provenance check.",
                        effective_timeout,
                    )
                    return
                t0 = time.monotonic()
                self._pending_cond.wait(timeout=remaining)
                elapsed = time.monotonic() - t0
                if entry in self._pending_writes and not entry.awaiting_approval:
                    non_approval_elapsed += elapsed

    async def wait_for_pending_writes(self, timeout: float | None = None) -> None:
        """Await any in-flight same-step ``write_file``/``edit_file`` calls before checking ``run_bash``.

        Time spent waiting for user approval on a pending write does not count against ``timeout`` (F143).
        """
        effective_timeout = max(
            0.0,
            PROVENANCE_PENDING_WRITE_TIMEOUT_SECONDS if timeout is None else timeout,
        )
        non_approval_elapsed = 0.0
        running_loop = asyncio.get_running_loop()

        def _wait_cond_slice(target: _PendingWriteEntry, slice_timeout: float) -> bool:
            with self._pending_cond:
                if target not in self._pending_writes:
                    return True
                self._pending_cond.wait(timeout=slice_timeout)
                return target not in self._pending_writes

        while True:
            with self._pending_cond:
                if not self._pending_writes:
                    return
                entry = self._pending_writes[0]
                is_waiting_approval = entry.awaiting_approval
                state_ev = entry.state_event
                same_loop = state_ev is not None and entry.loop is running_loop

            if is_waiting_approval:
                if same_loop and state_ev is not None:
                    await state_ev.wait()
                else:
                    await asyncio.to_thread(_wait_cond_slice, entry, 0.1)
                continue

            remaining = effective_timeout - non_approval_elapsed
            if remaining <= 0:
                logger.warning(
                    "Timed out after %.1fs waiting for pending write(s) before provenance check.",
                    effective_timeout,
                )
                return

            t0 = time.monotonic()
            if same_loop and state_ev is not None:
                try:
                    await asyncio.wait_for(state_ev.wait(), timeout=remaining)
                except TimeoutError:
                    with self._pending_cond:
                        still_pending = entry in self._pending_writes
                        entered_approval = entry.awaiting_approval
                    if still_pending and not entered_approval:
                        logger.warning(
                            "Timed out after %.1fs waiting for pending write(s) before provenance check.",
                            effective_timeout,
                        )
                        return
                    continue
            else:
                await asyncio.to_thread(_wait_cond_slice, entry, min(remaining, 0.1))

            elapsed = time.monotonic() - t0
            with self._pending_cond:
                if entry in self._pending_writes and not entry.awaiting_approval:
                    non_approval_elapsed += elapsed

    def set_on_record(self, callback: ProvenanceRecordCallback | None) -> None:
        """Attach or update the trace callback invoked whenever a file is recorded."""
        self._on_record = callback

    @property
    def records(self) -> dict[str, ProvenanceRecord]:
        """Shallow copy of tracked file records keyed by canonical path."""
        return dict(self._records)

    @property
    def approvals(self) -> dict[str, str]:
        """Shallow copy of hash-scoped approvals keyed by canonical path."""
        return dict(self._approvals)

    def _update_cached_snapshot_for_path(self, resolved: Path) -> None:
        """Keep ``_last_git_snapshot`` synchronized after a single write/edit (~1 lstat)."""
        if self._last_git_snapshot is None:
            return
        try:
            if not resolved.is_relative_to(self.workspace_root):
                return
            rel = resolved.relative_to(self.workspace_root).as_posix()
            st = resolved.lstat()
            if stat.S_ISREG(st.st_mode):
                self._last_git_snapshot.files[rel] = (st.st_mtime_ns, st.st_size)
        except OSError:
            pass

    def record_path(
        self,
        path: Path | str,
        *,
        origin: str,
        tool_call_id: str = "",
        agent_name: str = "",
    ) -> ProvenanceRecord | None:
        """Hash ``path`` on disk and record it as agent-made for this session."""
        try:
            p = Path(path).expanduser()
            resolved = (
                p.resolve() if p.is_absolute() else (self.workspace_root / p).resolve()
            )
        except OSError:
            return None
        hashed = hash_file_sha256(resolved)
        if hashed is None:
            return None
        digest, size_bytes = hashed
        display, _in_ws, _rel = _display_path_for(resolved, self.workspace_root)
        record = ProvenanceRecord(
            surface=self.surface,
            session_id=self.session_id,
            path=str(resolved),
            display_path=display,
            sha256=digest,
            origin=origin,
            tool_call_id=tool_call_id,
            agent_name=agent_name,
            size_bytes=size_bytes,
            created_at=_utc_now(),
        )
        self._records[record.path] = record
        self._approvals.pop(record.path, None)
        self._update_cached_snapshot_for_path(resolved)
        if self.store is not None:
            try:
                self.store.record_file(record)
            except sqlite3.Error as exc:
                logger.warning("Failed to persist provenance record: %s", exc)
        if self._on_record is not None:
            try:
                self._on_record(record)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Provenance on_record callback failed: %s", exc)
        return record

    def _record_directory_files(
        self,
        directory: Path,
        *,
        origin: str,
        tool_call_id: str = "",
        agent_name: str = "",
    ) -> list[ProvenanceRecord]:
        """Walk a newly cloned directory (skipping ``.git``) and record its regular files."""
        recorded: list[ProvenanceRecord] = []
        if not directory.is_dir():
            return recorded
        count = 0
        try:
            for dirpath, dirnames, filenames in os.walk(directory):
                dirnames[:] = [d for d in dirnames if d != ".git"]
                for fname in filenames:
                    count += 1
                    if count > PROVENANCE_MAX_CLONE_WALK_FILES:
                        return recorded
                    rec = self.record_path(
                        Path(dirpath) / fname,
                        origin=origin,
                        tool_call_id=tool_call_id,
                        agent_name=agent_name,
                    )
                    if rec is not None:
                        recorded.append(rec)
        except OSError:
            pass
        return recorded

    def _capture_git_snapshot(self) -> GitSnapshot | None:
        snap, warning = snapshot_git_workspace(
            self.workspace_root, max_files=self.max_git_files
        )
        if warning is not None and not self._snapshot_warned:
            self._snapshot_warned = True
            self.warnings.append(warning)
            logger.warning("%s", warning)
            if self._on_warning is not None:
                try:
                    self._on_warning(warning)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Provenance on_warning callback failed: %s", exc)
        return snap

    def snapshot_for_bash(self) -> GitSnapshot | None:
        """Return the pre-command git snapshot, reusing the previous post-command snapshot when cached."""
        if self._last_git_snapshot is not None:
            return self._last_git_snapshot
        snap = self._capture_git_snapshot()
        self._last_git_snapshot = snap
        return snap

    def record_bash_effects(
        self,
        command: str,
        *,
        workdir: str = ".",
        pre_snapshot: GitSnapshot | None = None,
        tool_call_id: str = "",
        agent_name: str = "",
    ) -> list[ProvenanceRecord]:
        """Record files created/modified by ``run_bash`` via git snapshot diff and command parsing."""
        recorded: list[ProvenanceRecord] = []
        recorded_paths: set[str] = set()

        def _rec(p: Path, origin: str) -> None:
            rec = self.record_path(
                p, origin=origin, tool_call_id=tool_call_id, agent_name=agent_name
            )
            if rec is not None and rec.path not in recorded_paths:
                recorded_paths.add(rec.path)
                recorded.append(rec)

        # 1. Best-effort command output paths (works in non-git repos & outside workspace too)
        cmd_files, cloned_dirs = extract_bash_output_paths(
            command, workspace_root=self.workspace_root, workdir=workdir
        )
        for target_path, origin in cmd_files:
            if target_path.is_file():
                _rec(target_path, origin)
        for cdir in cloned_dirs:
            if cdir.is_dir():
                for rec in self._record_directory_files(
                    cdir,
                    origin="bash_download",
                    tool_call_id=tool_call_id,
                    agent_name=agent_name,
                ):
                    if rec.path not in recorded_paths:
                        recorded_paths.add(rec.path)
                        recorded.append(rec)

        # 2. Git snapshot diff (git repos only); cache post_snapshot for the next run_bash call
        if pre_snapshot is not None:
            post_snapshot = self._capture_git_snapshot()
            self._last_git_snapshot = post_snapshot
            if post_snapshot is not None:
                for rel, stat_pair in post_snapshot.files.items():
                    if pre_snapshot.files.get(rel) != stat_pair:
                        full = (self.workspace_root / rel).resolve()
                        if str(full) not in recorded_paths and full.is_file():
                            _rec(full, "bash_snapshot")
                # New nested git repo directories (e.g. `git clone`)
                for rel_dir in (
                    post_snapshot.untracked_dirs - pre_snapshot.untracked_dirs
                ):
                    full_dir = (self.workspace_root / rel_dir).resolve()
                    for rec in self._record_directory_files(
                        full_dir,
                        origin="bash_snapshot",
                        tool_call_id=tool_call_id,
                        agent_name=agent_name,
                    ):
                        if rec.path not in recorded_paths:
                            recorded_paths.add(rec.path)
                            recorded.append(rec)

        return recorded

    def approve_matches(self, matches: Sequence[ProvenanceMatch]) -> None:
        """Persist 'allow until it changes' approvals for every matched file's current hash."""
        for m in matches:
            self._approvals[m.record.path] = m.current_sha256
            if self.store is not None:
                try:
                    self.store.approve_file(
                        self.session_id,
                        m.record.path,
                        m.current_sha256,
                        surface=self.surface,
                    )
                except sqlite3.Error as exc:
                    logger.warning("Failed to persist provenance approval: %s", exc)

    def check_bash_command(
        self,
        command: str,
        *,
        workdir: str = ".",
        now: datetime | None = None,
    ) -> tuple[list[ProvenanceMatch], list[str], bool]:
        """Inspect ``command`` for executions of tracked agent-made files.

        Returns ``(unreviewed_matches, approved_display_paths, is_single_simple_command)``.
        Files whose contents changed since the agent wrote them count as user-edited
        and are neither flagged nor blocked.
        """
        pending_by_path: dict[str, _PendingWriteEntry] = {
            e.path: e for e in self._pending_writes if e.path
        }
        if not self._records and not pending_by_path:
            return [], [], False

        all_tracked_keys = set(self._records.keys()) | set(pending_by_path.keys())
        candidates, is_single_simple = detect_executed_candidates(
            command,
            workspace_root=self.workspace_root,
            workdir=workdir,
            tracked_paths=all_tracked_keys,
        )
        if not candidates:
            return [], [], is_single_simple

        unreviewed: list[ProvenanceMatch] = []
        approved_names: list[str] = []
        for cand_path, via_tool in candidates:
            key = str(cand_path)
            pending = pending_by_path.get(key)
            record = self._records.get(key)
            if record is None and pending is None:
                continue
            if pending is not None and record is None:
                display, in_ws, rel_path = _display_path_for(
                    cand_path, self.workspace_root
                )
                now_iso = (now or datetime.now(UTC)).isoformat()
                pend_rec = ProvenanceRecord(
                    surface=self.surface,
                    session_id=self.session_id,
                    path=key,
                    display_path=display,
                    sha256="",
                    origin=pending.origin,
                    created_at=now_iso,
                )
                note = format_provenance_note(
                    display, pending.origin, now_iso, via_tool=via_tool, now=now
                )
                unreviewed.append(
                    ProvenanceMatch(
                        record=pend_rec,
                        current_sha256="",
                        size_bytes=0,
                        is_binary=False,
                        preview_lines=(),
                        total_lines=0,
                        truncated=False,
                        reason_note=note,
                        in_workspace=in_ws,
                        rel_path=rel_path,
                        via_tool=via_tool,
                    )
                )
                continue
            assert record is not None
            hashed = hash_file_sha256(cand_path)
            if hashed is None:
                continue
            current_sha, size_bytes = hashed
            # Decision 4: if the user edited the file since the agent did, it counts as theirs.
            if current_sha != record.sha256:
                continue
            # Decision 6: 'allow until it changes' approval for this exact hash.
            if self._approvals.get(key) == current_sha:
                approved_names.append(record.display_path)
                continue
            p_size, is_binary, preview_lines, total_lines, truncated = (
                build_file_preview(cand_path)
            )
            display, in_ws, rel_path = _display_path_for(cand_path, self.workspace_root)
            note = format_provenance_note(
                display,
                record.origin,
                record.created_at,
                via_tool=via_tool,
                now=now,
            )
            unreviewed.append(
                ProvenanceMatch(
                    record=record,
                    current_sha256=current_sha,
                    size_bytes=p_size or size_bytes,
                    is_binary=is_binary,
                    preview_lines=preview_lines,
                    total_lines=total_lines,
                    truncated=truncated,
                    reason_note=note,
                    in_workspace=in_ws,
                    rel_path=rel_path,
                    via_tool=via_tool,
                )
            )
        return unreviewed, approved_names, is_single_simple

    def check_bash_command_project_wide(
        self,
        command: str,
        *,
        workdir: str = ".",
        project_root: Path | None = None,
        now: datetime | None = None,
    ) -> list[ProvenanceMatch]:
        """Check whether ``command`` runs an unreviewed agent-written file from ANY chat in the project (M49).

        - Inspects provenance records across ALL sessions in the project without letting
          an older in-memory record from the current chat hide a newer write from another chat.
        - Also matches Python test/source files for ``pytest`` / ``python -m unittest`` (incl. ``uv run``)
          and JS/TS test/source files for ``vitest`` / ``jest`` / ``npm test`` / ``npm run test…``
          so changing a test in chat B triggers a prompt when an allowed test command runs in chat A.
        - Files edited by the user (disk SHA-256 matches no agent record from any chat) are skipped.
        - An approval of the exact SHA-256 in any chat counts across all chats in the project.
        """
        eff_root = (project_root or self.workspace_root).expanduser().resolve()
        records_by_path: dict[str, list[ProvenanceRecord]] = {}

        def _add_records(mapping: dict[str, list[ProvenanceRecord]]) -> None:
            for p_key, recs in mapping.items():
                bucket = records_by_path.setdefault(p_key, [])
                for rec in recs:
                    if not any(
                        r.sha256 == rec.sha256
                        and r.session_id == rec.session_id
                        and r.surface == rec.surface
                        for r in bucket
                    ):
                        bucket.append(rec)

        if self.store is not None:
            try:
                _add_records(self.store.get_all_project_records(eff_root))
                if self.workspace_root != eff_root:
                    _add_records(
                        self.store.get_all_project_records(self.workspace_root)
                    )
            except sqlite3.Error as exc:
                logger.warning("Failed to query project-wide provenance: %s", exc)
        # Include current session's in-memory records (covers in-memory trackers without SQLite)
        # without ever replacing records from other chats!
        for p_key, rec in self._records.items():
            bucket = records_by_path.setdefault(p_key, [])
            if not any(
                r.sha256 == rec.sha256
                and r.session_id == rec.session_id
                and r.surface == rec.surface
                for r in bucket
            ):
                bucket.append(rec)

        pending_by_path: dict[str, _PendingWriteEntry] = {
            e.path: e for e in self._pending_writes if e.path
        }
        if not records_by_path and not pending_by_path:
            return []

        all_tracked_keys = set(records_by_path.keys()) | set(pending_by_path.keys())
        candidates, _ = detect_executed_candidates(
            command,
            workspace_root=self.workspace_root,
            workdir=workdir,
            tracked_paths=all_tracked_keys,
        )
        seen_cands: set[Path] = {p for p, _ in candidates}

        # For test runners (pytest / python -m unittest / vitest / jest / npm [run] test / go test / cargo test),
        # also include tracked code/test files inside the target folder/workspace (F168).
        runner_suffixes: tuple[str, ...] = ()
        runner_tool = ""
        low_cmd = command.strip().lower()
        if re.search(r"(?:^|[\s/;|&])(?:py\.?test)\b", low_cmd):
            runner_suffixes = (".py",)
            runner_tool = "pytest"
        elif re.search(
            r"(?:^|[\s/;|&])(?:(?:uv|poetry|pipenv)\s+run\s+(?:[^\s;|&]+\s+)*)?(?:python(?:\d+(?:\.\d+)*)?\s+(?:-[A-Za-z]+\s+)*-m\s+unittest|-m\s+unittest)\b",
            low_cmd,
        ):
            runner_suffixes = (".py",)
            runner_tool = "unittest"
        elif re.search(
            r"(?:^|[\s/;|&])(?:vitest|jest)\b"
            r"|\b(?:npm|pnpm|yarn|bun)\s+(?:test\b|run\s+(?:--[^\s]+\s+)*test(?:[:_-][^\s;|&]*)?\b)",
            low_cmd,
        ):
            runner_suffixes = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
            runner_tool = "test"
        elif re.search(r"\bgo\s+test\b", low_cmd):
            runner_suffixes = (".go",)
            runner_tool = "go test"
        elif re.search(r"\bcargo\s+test\b", low_cmd):
            runner_suffixes = (".rs",)
            runner_tool = "cargo test"
        elif re.search(
            r"(?:^|[\s/;|&])(?:g?make)\b(?:[^;|&]*\s)?(?:test|check)[^\s;|&]*\b",
            low_cmd,
        ):
            # F171: `make test`, `make test-unit`, `make check`, etc. notice changed code/test files.
            runner_suffixes = (
                ".py",
                ".ts",
                ".tsx",
                ".js",
                ".jsx",
                ".mjs",
                ".cjs",
                ".go",
                ".rs",
                ".sh",
                ".rb",
                ".c",
                ".cc",
                ".cpp",
                ".h",
                ".hpp",
                ".java",
            )
            runner_tool = "make"

        if runner_suffixes:
            base_dir = Path(workdir).expanduser()
            if not base_dir.is_absolute():
                base_dir = (self.workspace_root / base_dir).resolve()
            else:
                base_dir = base_dir.resolve()
            for raw_key in sorted(all_tracked_keys):
                p = Path(raw_key)
                if p in seen_cands:
                    continue
                if p.suffix.lower() not in runner_suffixes:
                    continue
                try:
                    if (
                        p.is_relative_to(base_dir)
                        or p.is_relative_to(self.workspace_root)
                        or p.is_relative_to(eff_root)
                    ):
                        seen_cands.add(p)
                        candidates.append((p, runner_tool))
                except ValueError:
                    continue

        if not candidates:
            return []

        unreviewed: list[ProvenanceMatch] = []
        for cand_path, via_tool in candidates:
            key = str(cand_path)
            pending = pending_by_path.get(key)
            cand_records = records_by_path.get(key, [])
            if not cand_records and pending is None:
                continue
            if pending is not None and not cand_records:
                display, in_ws, rel_path = _display_path_for(
                    cand_path, self.workspace_root
                )
                now_iso = (now or datetime.now(UTC)).isoformat()
                pend_rec = ProvenanceRecord(
                    surface=self.surface,
                    session_id=self.session_id,
                    path=key,
                    display_path=display,
                    sha256="",
                    origin=pending.origin,
                    created_at=now_iso,
                )
                note = format_provenance_note(
                    display, pending.origin, now_iso, via_tool=via_tool, now=now
                )
                unreviewed.append(
                    ProvenanceMatch(
                        record=pend_rec,
                        current_sha256="",
                        size_bytes=0,
                        is_binary=False,
                        preview_lines=(),
                        total_lines=0,
                        truncated=False,
                        reason_note=note,
                        in_workspace=in_ws,
                        rel_path=rel_path,
                        via_tool=via_tool,
                    )
                )
                continue
            hashed = hash_file_sha256(cand_path)
            if hashed is None:
                continue
            current_sha, size_bytes = hashed
            # Match current disk hash against records from ANY chat in the project.
            # If no chat recorded this exact hash, the user edited the file themselves -> skip.
            matching_record = next(
                (r for r in cand_records if r.sha256 == current_sha), None
            )
            if matching_record is None:
                continue
            # Approval of this exact version in ANY chat counts.
            if self._approvals.get(key) == current_sha:
                continue
            if self.store is not None:
                try:
                    if self.store.is_approved_anywhere(key, current_sha):
                        continue
                except sqlite3.Error:
                    pass
            p_size, is_binary, preview_lines, total_lines, truncated = (
                build_file_preview(cand_path)
            )
            display, in_ws, rel_path = _display_path_for(cand_path, self.workspace_root)
            note = format_provenance_note(
                display,
                matching_record.origin,
                matching_record.created_at,
                via_tool=via_tool,
                now=now,
            )
            unreviewed.append(
                ProvenanceMatch(
                    record=matching_record,
                    current_sha256=current_sha,
                    size_bytes=p_size or size_bytes,
                    is_binary=is_binary,
                    preview_lines=preview_lines,
                    total_lines=total_lines,
                    truncated=truncated,
                    reason_note=note,
                    in_workspace=in_ws,
                    rel_path=rel_path,
                    via_tool=via_tool,
                )
            )
        return unreviewed
