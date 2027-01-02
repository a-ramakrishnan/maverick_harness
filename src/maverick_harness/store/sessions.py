"""SQLite-backed session persistence for Mel Harness.

Stores session metadata, UI event logs, and exact pydantic-ai conversation
histories (serialized with ``ModelMessagesTypeAdapter`` so ``ThinkingPart``
and provider metadata round-trip losslessly) in ``~/.maverick/sessions.db``
with ``0700`` directory permissions and ``0600`` database file permissions.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self, cast

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

from maverick_harness.permissions.policy import (
    VALID_PERMISSION_MODES,
    PermissionMode,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 9
DEFAULT_MAX_STORED_EVENTS = 500
MAX_SESSION_TITLE_LEN = 120


_TITLE_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")


def normalize_session_title(
    raw: str | None, *, max_len: int = MAX_SESSION_TITLE_LEN
) -> str | None:
    """Normalize a user or auto-generated session title, or return None if blank."""
    if raw is None:
        return None
    cleaned = _TITLE_CONTROL_WS_RE.sub(" ", raw).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].strip()
    return cleaned or None


class DatabaseLockedError(RuntimeError):
    """Raised when another Mel server already holds the exclusive lock on sessions.db."""


class NewerSchemaError(RuntimeError):
    """Raised when sessions.db was created by a newer version of Mel (F145)."""


class SessionLockedError(RuntimeError):
    """Raised when a session is already open in another Mel window/server."""


_SAFE_SESSION_LOCK_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def session_locks_dir_for_db(db_path: Path) -> Path:
    """Return the per-session lock directory next to ``db_path``."""
    return db_path.expanduser().resolve().parent / "session_locks"


class SessionLock:
    """Exclusive non-blocking per-session advisory file lock (M38)."""

    def __init__(self, session_id: str, lock_path: Path, fd: int | None) -> None:
        self.session_id = session_id
        self.lock_path = lock_path
        self._fd = fd

    @property
    def active(self) -> bool:
        return self._fd is not None

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            if _fcntl is not None:
                with suppress(OSError):
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
            with suppress(OSError):
                os.close(fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def __del__(self) -> None:
        with suppress(OSError, AttributeError):
            self.release()


class SessionLockManager:
    """Per-session non-blocking advisory lock manager for shared ``sessions.db`` (M38)."""

    def __init__(self, locks_dir: Path) -> None:
        self.locks_dir = locks_dir.expanduser().resolve()

    def _lock_path(self, session_id: str) -> Path:
        safe = _SAFE_SESSION_LOCK_ID_RE.sub("_", session_id).strip("._") or "session"
        return self.locks_dir / f"{safe}.lock"

    def _ensure_dir(self) -> None:
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(self.locks_dir, 0o700)

    def acquire(self, session_id: str) -> SessionLock:
        """Acquire an exclusive lock for ``session_id`` or raise ``SessionLockedError``."""
        self._ensure_dir()
        lock_path = self._lock_path(session_id)
        if _fcntl is None:  # pragma: no cover - Windows
            return SessionLock(session_id, lock_path, None)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(lock_path, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                raise SessionLockedError(
                    f"Session '{session_id}' is already open in another window."
                ) from exc
            raise
        with suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        return SessionLock(session_id, lock_path, fd)

    def is_locked(self, session_id: str) -> bool:
        """Return True if an exclusive lock is currently held for ``session_id``."""
        if _fcntl is None:  # pragma: no cover - Windows
            return False
        lock_path = self._lock_path(session_id)
        if not lock_path.exists():
            return False
        try:
            fd = os.open(lock_path, os.O_RDWR)
        except OSError:
            return False
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            return exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}
        else:
            with suppress(OSError):
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            return False
        finally:
            with suppress(OSError):
                os.close(fd)

    def unlink_if_unused(self, session_id: str) -> None:
        """Remove a lock file once no process holds it."""
        lock_path = self._lock_path(session_id)
        with suppress(OSError):
            if lock_path.exists() and not self.is_locked(session_id):
                lock_path.unlink()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def default_sessions_db_path() -> Path:
    """Return the default per-user SQLite session database path (~/.maverick/sessions.db)."""
    return Path.home() / ".maverick" / "sessions.db"


def serialize_messages(messages: list[ModelMessage]) -> str:
    """Serialize pydantic-ai ModelMessage history to JSON preserving thinking parts."""
    if not messages:
        return "[]"
    return ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8")


def deserialize_messages(raw: str) -> list[ModelMessage]:
    """Restore pydantic-ai ModelMessage history from JSON."""
    if not raw or raw.strip() in {"", "[]"}:
        return []
    return list(ModelMessagesTypeAdapter.validate_json(raw))


@dataclass
class StoredSession:
    """Persisted snapshot of a Mel Harness server session."""

    session_id: str
    title: str
    agent_name: str
    model_spec: str
    sandbox_type: Literal["local", "docker"]
    workspace_root: str
    has_workspace: bool = True
    title_user_set: bool = False
    worktree_path: str = ""
    worktree_repo_root: str = ""
    worktree_branch: str = ""
    permission_mode: PermissionMode = "supervised"
    auto_approve: bool = False
    plan_mode: bool = False
    pre_plan_mode: str = ""
    approved_plan: str = ""
    max_steps: int | None = None
    context_window: int | None = None
    max_context_tokens: int | None = None
    compaction_target_tokens: int | None = None
    trace_summaries: bool = False
    trace_path: str = ""
    system_prompt: str = ""
    cache_ttl: str = ""
    last_request_at: str = ""
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    compactions: int = 0
    context_tokens: int = 0
    status: Literal[
        "idle", "running", "awaiting_approval", "awaiting_input", "error"
    ] = "idle"
    conversation_json: str = "[]"
    created_at: str = ""
    updated_at: str = ""


@dataclass
class StoredCheckpoint:
    """Persisted checkpoint metadata & conversation snapshot for a session turn."""

    session_id: str
    turn: int
    commit_sha: str
    event_count: int
    conversation_json: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    compactions: int = 0
    created_at: str = ""


@dataclass
class StoredThinking:
    """Persisted per-request assistant thinking stored separately from session_events (M50 PR 1B)."""

    id: int
    session_id: str
    turn_index: int
    after_seq: int
    request_index: int
    text: str
    duration_ms: int = 0
    partial: bool = False
    ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "after_seq": self.after_seq,
            "request_index": self.request_index,
            "text": self.text,
            "duration_ms": self.duration_ms,
            "partial": self.partial,
            "ts": self.ts,
        }


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            model_spec TEXT NOT NULL,
            sandbox_type TEXT NOT NULL DEFAULT 'local',
            workspace_root TEXT NOT NULL,
            permission_mode TEXT NOT NULL DEFAULT 'supervised',
            auto_approve INTEGER NOT NULL DEFAULT 0,
            max_steps INTEGER,
            context_window INTEGER,
            max_context_tokens INTEGER,
            compaction_target_tokens INTEGER,
            trace_summaries INTEGER NOT NULL DEFAULT 0,
            turns INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            context_tokens INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'idle',
            conversation_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS session_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            event_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_session_events_session_seq
            ON session_events(session_id, seq);
        """
    )


def _migrate_v2(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS session_checkpoints (
            session_id TEXT NOT NULL,
            turn INTEGER NOT NULL,
            commit_sha TEXT NOT NULL,
            event_count INTEGER NOT NULL,
            conversation_json TEXT NOT NULL DEFAULT '[]',
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            requests INTEGER NOT NULL DEFAULT 0,
            compactions INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            PRIMARY KEY (session_id, turn),
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );
        """
    )


def _migrate_v3(conn: sqlite3.Connection) -> None:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "worktree_path" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN worktree_path TEXT NOT NULL DEFAULT ''"
        )
    if "worktree_repo_root" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN worktree_repo_root TEXT NOT NULL DEFAULT ''"
        )
    if "worktree_branch" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN worktree_branch TEXT NOT NULL DEFAULT ''"
        )


def _migrate_v4(conn: sqlite3.Connection) -> None:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "trace_path" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN trace_path TEXT NOT NULL DEFAULT ''"
        )


def _migrate_v5(conn: sqlite3.Connection) -> None:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "system_prompt" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN system_prompt TEXT NOT NULL DEFAULT ''"
        )
    if "cache_ttl" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN cache_ttl TEXT NOT NULL DEFAULT ''"
        )
    if "last_request_at" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN last_request_at TEXT NOT NULL DEFAULT ''"
        )


def _migrate_v6(conn: sqlite3.Connection) -> None:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "plan_mode" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN plan_mode INTEGER NOT NULL DEFAULT 0"
        )
    if "pre_plan_mode" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN pre_plan_mode TEXT NOT NULL DEFAULT ''"
        )
    if "approved_plan" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN approved_plan TEXT NOT NULL DEFAULT ''"
        )


def _migrate_v7(conn: sqlite3.Connection) -> None:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "title_user_set" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN title_user_set INTEGER NOT NULL DEFAULT 0"
        )


def _migrate_v8(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS session_thinking (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            turn_index INTEGER NOT NULL DEFAULT 0,
            after_seq INTEGER NOT NULL DEFAULT 0,
            request_index INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL,
            duration_ms INTEGER NOT NULL DEFAULT 0,
            partial INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_session_thinking_session_order
            ON session_thinking(session_id, after_seq, id);
        """
    )


def _migrate_v9(conn: sqlite3.Connection) -> None:
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "has_workspace" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN has_workspace INTEGER NOT NULL DEFAULT 1"
        )


_MIGRATIONS: list[tuple[int, Callable[[sqlite3.Connection], None]]] = [
    (1, _migrate_v1),
    (2, _migrate_v2),
    (3, _migrate_v3),
    (4, _migrate_v4),
    (5, _migrate_v5),
    (6, _migrate_v6),
    (7, _migrate_v7),
    (8, _migrate_v8),
    (9, _migrate_v9),
]


def _ensure_secure_db_file(db_path: Path) -> None:
    """Create parent dir (0700) and DB file (0600) securely on POSIX systems."""
    parent = db_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(parent, 0o700)
        if not db_path.exists():
            fd = os.open(db_path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
        os.chmod(db_path, 0o600)


class SessionStore:
    """Thread-safe SQLite store for Mel Harness sessions, UI events, and transcripts."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        exclusive_lock: bool = False,
        shared_lock: bool = False,
    ) -> None:
        if exclusive_lock and shared_lock:
            raise ValueError("Cannot acquire both exclusive_lock and shared_lock.")
        self.db_path = (db_path or default_sessions_db_path()).expanduser().resolve()
        self._exclusive_lock = exclusive_lock
        self._shared_lock = shared_lock
        self._lock = threading.Lock()
        self._lock_fd: int | None = None
        _ensure_secure_db_file(self.db_path)
        if exclusive_lock:
            self.acquire_lock(shared=False)
        elif shared_lock:
            self.acquire_lock(shared=True)
        try:
            self._init_schema()
        except Exception:
            self.close()
            raise

    @property
    def lock_path(self) -> Path:
        return Path(f"{self.db_path}.lock")

    def acquire_lock(self, *, shared: bool = False) -> None:
        """Acquire a non-blocking process lock on <db_path>.lock (exclusive or shared)."""
        if self._lock_fd is not None:
            return
        if _fcntl is None:  # pragma: no cover - Windows
            logger.warning(
                "File locking is not supported on this platform; skipping %s.",
                self.lock_path,
            )
            return
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        mode = _fcntl.LOCK_SH if shared else _fcntl.LOCK_EX
        try:
            _fcntl.flock(fd, mode | _fcntl.LOCK_NB)
        except OSError as e:
            os.close(fd)
            if e.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                raise DatabaseLockedError(
                    f"Another Mel server is already using {self.db_path}. "
                    "Stop it, or start this one with a different HOME."
                ) from e
            raise
        self._lock_fd = fd

    def close(self) -> None:
        """Release the exclusive database lock if held."""
        fd = self._lock_fd
        self._lock_fd = None
        if fd is not None:
            try:
                if _fcntl is not None:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self) -> None:
        with suppress(OSError, AttributeError):
            self.close()

    @contextmanager
    def _init_lock(self) -> Iterator[None]:
        """Serialize cross-process first-time DB creation and migrations (F83)."""
        if _fcntl is None:
            yield
            return
        init_lock_path = Path(f"{self.db_path}.init.lock")
        init_lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(init_lock_path), flags, 0o600)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(init_lock_path, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                with suppress(OSError):
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            with suppress(OSError):
                os.close(fd)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 10000")
            desired_mode = "DELETE" if self._exclusive_lock else "WAL"
            for attempt in range(5):
                try:
                    current_mode = str(
                        conn.execute("PRAGMA journal_mode").fetchone()[0]
                    ).upper()
                    if current_mode != desired_mode:
                        conn.execute(f"PRAGMA journal_mode = {desired_mode}")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() and attempt < 4:
                        time.sleep(0.05 * (attempt + 1))
                        continue
                    raise
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
            if os.name == "posix" and not self._exclusive_lock:
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(f"{self.db_path}{suffix}")
                    if sidecar.exists():
                        with suppress(OSError):
                            os.chmod(sidecar, 0o600)

    def _init_schema(self) -> None:
        with self._lock, self._init_lock(), self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_version"
            ).fetchone()
            current = int(row["v"]) if row is not None else 0
            if current > SCHEMA_VERSION:
                raise NewerSchemaError(
                    f"Update Mel: {self.db_path} was created by a newer Mel "
                    f"(schema {current}, this Mel supports up to {SCHEMA_VERSION})."
                )
            for version, migrate_fn in _MIGRATIONS:
                if version > current:
                    migrate_fn(conn)
                    conn.execute(
                        "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                        (version, _utc_now()),
                    )
        if os.name == "posix" and self.db_path.exists():
            os.chmod(self.db_path, 0o600)

    def schema_version(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_version"
            ).fetchone()
            return int(row["v"]) if row is not None else 0

    @staticmethod
    def _row_to_stored(row: sqlite3.Row) -> StoredSession:
        raw_sandbox = str(row["sandbox_type"])
        sandbox: Literal["local", "docker"] = (
            "docker" if raw_sandbox == "docker" else "local"
        )
        raw_status = str(row["status"])
        status: Literal[
            "idle", "running", "awaiting_approval", "awaiting_input", "error"
        ] = (
            cast(
                Literal[
                    "idle", "running", "awaiting_approval", "awaiting_input", "error"
                ],
                raw_status,
            )
            if raw_status
            in {"idle", "running", "awaiting_approval", "awaiting_input", "error"}
            else "idle"
        )
        raw_mode = str(row["permission_mode"])
        perm_mode: PermissionMode = (
            cast(PermissionMode, raw_mode)
            if raw_mode in VALID_PERMISSION_MODES
            else ("full_access" if bool(row["auto_approve"]) else "supervised")
        )
        col_names = set(row.keys())
        return StoredSession(
            session_id=str(row["session_id"]),
            title=str(row["title"]),
            title_user_set=(
                bool(row["title_user_set"]) if "title_user_set" in col_names else False
            ),
            agent_name=str(row["agent_name"]),
            model_spec=str(row["model_spec"]),
            sandbox_type=sandbox,
            workspace_root=str(row["workspace_root"]),
            has_workspace=(
                bool(row["has_workspace"]) if "has_workspace" in col_names else True
            ),
            worktree_path=str(row["worktree_path"]),
            worktree_repo_root=str(row["worktree_repo_root"]),
            worktree_branch=str(row["worktree_branch"]),
            permission_mode=perm_mode,
            auto_approve=perm_mode == "full_access",
            plan_mode=bool(row["plan_mode"]) if "plan_mode" in col_names else False,
            pre_plan_mode=str(row["pre_plan_mode"])
            if "pre_plan_mode" in col_names
            else "",
            approved_plan=str(row["approved_plan"])
            if "approved_plan" in col_names
            else "",
            max_steps=row["max_steps"],
            context_window=row["context_window"],
            max_context_tokens=row["max_context_tokens"],
            compaction_target_tokens=row["compaction_target_tokens"],
            trace_summaries=bool(row["trace_summaries"]),
            trace_path=str(row["trace_path"]),
            system_prompt=str(row["system_prompt"])
            if "system_prompt" in col_names
            else "",
            cache_ttl=str(row["cache_ttl"]) if "cache_ttl" in col_names else "",
            last_request_at=str(row["last_request_at"])
            if "last_request_at" in col_names
            else "",
            turns=int(row["turns"]),
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            cache_read_tokens=int(row["cache_read_tokens"]),
            requests=int(row["requests"]),
            compactions=int(row["compactions"]),
            context_tokens=int(row["context_tokens"]),
            status=status,
            conversation_json=str(row["conversation_json"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def save_session(self, record: StoredSession) -> None:
        now = _utc_now()
        created = record.created_at or now
        updated = record.updated_at or now
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, title, title_user_set, agent_name, model_spec, sandbox_type,
                    workspace_root, has_workspace, worktree_path, worktree_repo_root, worktree_branch,
                    permission_mode, auto_approve, plan_mode, pre_plan_mode,
                    approved_plan, max_steps,
                    context_window, max_context_tokens, compaction_target_tokens,
                    trace_summaries, trace_path, system_prompt, cache_ttl,
                    last_request_at, turns, input_tokens, output_tokens,
                    cache_read_tokens, requests, compactions, context_tokens,
                    status, conversation_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(session_id) DO UPDATE SET
                    title = excluded.title,
                    title_user_set = excluded.title_user_set,
                    agent_name = excluded.agent_name,
                    model_spec = excluded.model_spec,
                    sandbox_type = excluded.sandbox_type,
                    workspace_root = excluded.workspace_root,
                    has_workspace = excluded.has_workspace,
                    worktree_path = excluded.worktree_path,
                    worktree_repo_root = excluded.worktree_repo_root,
                    worktree_branch = excluded.worktree_branch,
                    permission_mode = excluded.permission_mode,
                    auto_approve = excluded.auto_approve,
                    plan_mode = excluded.plan_mode,
                    pre_plan_mode = excluded.pre_plan_mode,
                    approved_plan = excluded.approved_plan,
                    max_steps = excluded.max_steps,
                    context_window = excluded.context_window,
                    max_context_tokens = excluded.max_context_tokens,
                    compaction_target_tokens = excluded.compaction_target_tokens,
                    trace_summaries = excluded.trace_summaries,
                    trace_path = excluded.trace_path,
                    system_prompt = excluded.system_prompt,
                    cache_ttl = excluded.cache_ttl,
                    last_request_at = excluded.last_request_at,
                    turns = excluded.turns,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    requests = excluded.requests,
                    compactions = excluded.compactions,
                    context_tokens = excluded.context_tokens,
                    status = excluded.status,
                    conversation_json = excluded.conversation_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.session_id,
                    record.title,
                    int(record.title_user_set),
                    record.agent_name,
                    record.model_spec,
                    record.sandbox_type,
                    record.workspace_root,
                    int(record.has_workspace),
                    record.worktree_path,
                    record.worktree_repo_root,
                    record.worktree_branch,
                    record.permission_mode,
                    int(record.auto_approve),
                    int(record.plan_mode),
                    record.pre_plan_mode,
                    record.approved_plan,
                    record.max_steps,
                    record.context_window,
                    record.max_context_tokens,
                    record.compaction_target_tokens,
                    int(record.trace_summaries),
                    record.trace_path,
                    record.system_prompt,
                    record.cache_ttl,
                    record.last_request_at,
                    record.turns,
                    record.input_tokens,
                    record.output_tokens,
                    record.cache_read_tokens,
                    record.requests,
                    record.compactions,
                    record.context_tokens,
                    record.status,
                    record.conversation_json,
                    created,
                    updated,
                ),
            )

    def get_session(self, session_id: str) -> StoredSession | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return self._row_to_stored(row) if row is not None else None

    def list_sessions(self) -> list[StoredSession]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, created_at DESC, rowid DESC"
            ).fetchall()
            return [self._row_to_stored(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount > 0

    def append_event(
        self,
        session_id: str,
        event: dict[str, Any],
        *,
        max_events: int = DEFAULT_MAX_STORED_EVENTS,
    ) -> None:
        payload = json.dumps(event, ensure_ascii=False)
        now = _utc_now()
        raw_seq = event.get("seq")
        explicit_seq = (
            raw_seq
            if isinstance(raw_seq, int) and not isinstance(raw_seq, bool)
            else None
        )
        with self._lock, self._connect() as conn:
            if explicit_seq is not None:
                next_seq = explicit_seq
            else:
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS s FROM session_events WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                next_seq = (int(row["s"]) if row is not None else 0) + 1
            conn.execute(
                """
                INSERT INTO session_events (session_id, seq, event_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, next_seq, payload, now),
            )
            if max_events > 0:
                conn.execute(
                    """
                    DELETE FROM session_events
                    WHERE session_id = ?
                      AND id NOT IN (
                          SELECT id FROM session_events
                          WHERE session_id = ?
                          ORDER BY seq DESC, id DESC
                          LIMIT ?
                      )
                    """,
                    (session_id, session_id, max_events),
                )

    def max_event_seq(self, session_id: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS s FROM session_events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["s"]) if row is not None else 0

    def load_events(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq, event_json FROM session_events
                WHERE session_id = ?
                ORDER BY seq ASC, id ASC
                """,
                (session_id,),
            ).fetchall()
            result: list[dict[str, Any]] = []
            for r in rows:
                try:
                    parsed = json.loads(str(r["event_json"]))
                    if isinstance(parsed, dict):
                        parsed.setdefault("seq", int(r["seq"]))
                        result.append(parsed)
                except json.JSONDecodeError:
                    continue
            return result

    def clear_events(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM session_events WHERE session_id = ?", (session_id,)
            )

    def replace_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM session_events WHERE session_id = ?", (session_id,)
            )
            conn.executemany(
                """
                INSERT INTO session_events (session_id, seq, event_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        int(ev["seq"])
                        if isinstance(ev.get("seq"), int)
                        and not isinstance(ev.get("seq"), bool)
                        else idx,
                        json.dumps(ev, ensure_ascii=False),
                        now,
                    )
                    for idx, ev in enumerate(events, start=1)
                ],
            )

    def save_conversation(self, session_id: str, messages: list[ModelMessage]) -> None:
        raw = serialize_messages(messages)
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET conversation_json = ?, updated_at = ? WHERE session_id = ?",
                (raw, _utc_now(), session_id),
            )

    def load_conversation(self, session_id: str) -> list[ModelMessage]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT conversation_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return []
            return deserialize_messages(str(row["conversation_json"]))

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> StoredCheckpoint:
        return StoredCheckpoint(
            session_id=str(row["session_id"]),
            turn=int(row["turn"]),
            commit_sha=str(row["commit_sha"]),
            event_count=int(row["event_count"]),
            conversation_json=str(row["conversation_json"]),
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            cache_read_tokens=int(row["cache_read_tokens"]),
            requests=int(row["requests"]),
            compactions=int(row["compactions"]),
            created_at=str(row["created_at"]),
        )

    def save_checkpoint(self, cp: StoredCheckpoint) -> None:
        now = _utc_now()
        created = cp.created_at or now
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_checkpoints (
                    session_id, turn, commit_sha, event_count, conversation_json,
                    input_tokens, output_tokens, cache_read_tokens, requests,
                    compactions, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, turn) DO UPDATE SET
                    commit_sha = excluded.commit_sha,
                    event_count = excluded.event_count,
                    conversation_json = excluded.conversation_json,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    requests = excluded.requests,
                    compactions = excluded.compactions,
                    created_at = excluded.created_at
                """,
                (
                    cp.session_id,
                    cp.turn,
                    cp.commit_sha,
                    cp.event_count,
                    cp.conversation_json,
                    cp.input_tokens,
                    cp.output_tokens,
                    cp.cache_read_tokens,
                    cp.requests,
                    cp.compactions,
                    created,
                ),
            )

    def get_checkpoint(self, session_id: str, turn: int) -> StoredCheckpoint | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM session_checkpoints WHERE session_id = ? AND turn = ?",
                (session_id, turn),
            ).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self, session_id: str) -> list[StoredCheckpoint]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM session_checkpoints
                WHERE session_id = ?
                ORDER BY turn ASC
                """,
                (session_id,),
            ).fetchall()
            return [self._row_to_checkpoint(r) for r in rows]

    def delete_checkpoints_after(self, session_id: str, turn: int) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM session_checkpoints WHERE session_id = ? AND turn > ?",
                (session_id, turn),
            )
            return cur.rowcount

    def clear_checkpoints(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM session_checkpoints WHERE session_id = ?",
                (session_id,),
            )

    @staticmethod
    def _row_to_thinking(row: sqlite3.Row) -> StoredThinking:
        return StoredThinking(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            turn_index=int(row["turn_index"]),
            after_seq=int(row["after_seq"]),
            request_index=int(row["request_index"]),
            text=str(row["text"]),
            duration_ms=int(row["duration_ms"]),
            partial=bool(row["partial"]),
            ts=str(row["created_at"]),
        )

    def append_thinking(
        self,
        session_id: str,
        *,
        turn_index: int,
        after_seq: int,
        request_index: int,
        text: str,
        duration_ms: int = 0,
        partial: bool = False,
        ts: str | None = None,
    ) -> StoredThinking:
        """Persist one per-request thinking block outside the 500-event cap (M50 PR 1B)."""
        created = ts or _utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO session_thinking (
                    session_id, turn_index, after_seq, request_index,
                    text, duration_ms, partial, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    int(turn_index),
                    int(after_seq),
                    int(request_index),
                    text,
                    max(0, int(duration_ms)),
                    int(bool(partial)),
                    created,
                ),
            )
            row_id = int(cur.lastrowid or 0)
        return StoredThinking(
            id=row_id,
            session_id=session_id,
            turn_index=int(turn_index),
            after_seq=int(after_seq),
            request_index=int(request_index),
            text=text,
            duration_ms=max(0, int(duration_ms)),
            partial=bool(partial),
            ts=created,
        )

    def load_thinking(self, session_id: str) -> list[StoredThinking]:
        """Return all persisted thinking blocks for ``session_id`` in display order."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM session_thinking
                WHERE session_id = ?
                ORDER BY after_seq ASC, id ASC
                """,
                (session_id,),
            ).fetchall()
            return [self._row_to_thinking(r) for r in rows]

    def delete_thinking_after(
        self,
        session_id: str,
        *,
        turn: int,
        after_seq: int | None = None,
    ) -> int:
        """Remove saved thinking belonging to turns after ``turn`` (or events after ``after_seq``)."""
        with self._lock, self._connect() as conn:
            if after_seq is not None:
                cur = conn.execute(
                    """
                    DELETE FROM session_thinking
                    WHERE session_id = ? AND (turn_index > ? OR after_seq > ?)
                    """,
                    (session_id, int(turn), int(after_seq)),
                )
            else:
                cur = conn.execute(
                    """
                    DELETE FROM session_thinking
                    WHERE session_id = ? AND turn_index > ?
                    """,
                    (session_id, int(turn)),
                )
            return cur.rowcount

    def clear_thinking(self, session_id: str) -> int:
        """Remove all saved thinking blocks for ``session_id``."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM session_thinking WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount
