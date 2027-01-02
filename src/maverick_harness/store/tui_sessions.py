"""Persistent terminal session storage, per-session locks, and safe restore helpers (M35).

Terminal sessions are stored in ``~/.maverick/tui_sessions.db`` (mode ``0600``,
parent ``0700``) using the same ``SessionStore`` SQLite schema as Web UI and ACP
sessions. Because multiple terminals may work on different sessions concurrently,
the database itself is not globally locked; instead, each active terminal session
holds a non-blocking ``fcntl.flock`` lock on ``~/.maverick/tui_locks/<id>.lock``.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from maverick_harness.agent.loop import CodingAgent
from maverick_harness.agent.pydantic_adapter import (
    from_pydantic_messages,
    to_pydantic_messages,
)
from maverick_harness.context.compaction import (
    estimate_tokens,
    is_date_note,
    is_mel_note,
    maybe_compact_with_report,
    redact_secrets,
)
from maverick_harness.context.portable import sanitize_history_for_model_switch
from maverick_harness.permissions.policy import PermissionMode
from maverick_harness.store.sessions import (
    SessionStore,
    StoredSession,
    deserialize_messages,
    serialize_messages,
)

logger = logging.getLogger(__name__)

_SAFE_LOCK_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class SessionInUseError(RuntimeError):
    """Raised when a terminal session is currently locked by another process."""


class DamagedSessionError(ValueError):
    """Raised when a saved terminal session's serialized history cannot be decoded."""


class SessionLookupError(LookupError):
    """Raised when a session reference matches zero or multiple saved sessions."""

    def __init__(
        self, message: str, *, kind: Literal["not_found", "ambiguous"]
    ) -> None:
        super().__init__(message)
        self.kind = kind


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def default_tui_sessions_db_path() -> Path:
    """Return the default per-user SQLite database path for terminal sessions."""
    return Path.home() / ".maverick" / "tui_sessions.db"


def _locks_dir_for_db(db_path: Path) -> Path:
    return db_path.expanduser().resolve().parent / "tui_locks"


def _lock_file_path(locks_dir: Path, session_id: str) -> Path:
    safe_id = _SAFE_LOCK_ID_RE.sub("_", session_id).strip("._") or "session"
    return locks_dir / f"{safe_id}.lock"


def _ensure_secure_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        with suppress(OSError):
            os.chmod(directory, 0o700)


def redact_session_title(prompt: str, *, max_len: int = 80) -> str:
    """Build a concise, secret-redacted single-line title from a user prompt."""
    redacted = redact_secrets(prompt or "")
    collapsed = " ".join(redacted.split()).strip()
    if not collapsed:
        return "Untitled session"
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max(1, max_len - 1)].rstrip() + "…"


def derive_title_from_history(
    history: list[ModelMessage], fallback: str = "Untitled session"
) -> str:
    """Extract and redact a session title from the first user prompt in history."""
    for msg in history:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and part.content.strip()
                    and not is_mel_note(part.content)
                    and not is_date_note(part.content)
                ):
                    return redact_session_title(part.content)
    return fallback


def safe_restore_mode(
    stored_mode: PermissionMode,
    explicit_mode: PermissionMode | None,
) -> PermissionMode:
    """Apply M35 safe-restore permission rules.

    ``full_access`` is never restored automatically unless the user explicitly
    passes it again. ``auto_edits`` and ``supervised`` are preserved when no
    explicit mode is passed.
    """
    if explicit_mode is not None:
        return explicit_mode
    if stored_mode == "full_access":
        return "supervised"
    return stored_mode


def load_session_history(stored: StoredSession) -> list[ModelMessage]:
    """Decode ``stored.conversation_json`` or raise a clear ``DamagedSessionError``."""
    try:
        return deserialize_messages(stored.conversation_json)
    except Exception as exc:
        raise DamagedSessionError(
            f"Saved session {stored.session_id} is damaged; "
            f"delete it with mel sessions delete {stored.session_id}."
        ) from exc


def restore_history_onto_agent(agent: CodingAgent, stored: StoredSession) -> int:
    """Restore saved conversation history onto ``agent`` with safe model-switch cleanup.

    Always clears ``agent.policy.allowed_tools`` so session-level allow lists are
    never restored. When resuming with a different model than the one recorded on
    the session, runs the same provider-metadata sanitizer (and context compaction
    if needed) as ``CodingAgent.switch_model``.

    Returns the number of stripped provider-specific parts.
    """
    history = load_session_history(stored)
    stripped = 0
    if history and stored.model_spec and stored.model_spec != agent.model_spec:
        transcript = from_pydantic_messages(history)
        sanitized, stripped = sanitize_history_for_model_switch(transcript)
        overhead = agent.measured_overhead_tokens()
        compacted, report = maybe_compact_with_report(
            sanitized,
            max_tokens=agent.effective_max_context_tokens(agent.model_spec),
            target_tokens=agent.effective_compaction_target_tokens(agent.model_spec),
            overhead_tokens=overhead,
            store=agent.output_store,
            git_changed_files=agent.detect_git_changed_files,
            summarizer=agent.summarizer,
            include_summary_text=agent.trace_summaries,
        )
        final_transcript = compacted if report.did_compact else sanitized
        agent.message_history = to_pydantic_messages(final_transcript)
    else:
        agent.message_history = history

    # Session allow-always lists are never restored.
    agent.policy.allowed_tools.clear()
    # F87: restore target session's plan mode lock and approved plan verbatim.
    agent.policy.plan_mode = bool(stored.plan_mode)
    agent.policy.pre_plan_mode = None
    agent.approved_plan = stored.approved_plan or ""
    return stripped


def build_ui_events_from_history(
    history: list[ModelMessage],
    *,
    agent_name: str,
    model_spec: str,
) -> list[dict[str, Any]]:
    """Convert pydantic-ai ``ModelMessage`` history into Web UI timeline events."""
    events: list[dict[str, Any]] = []
    seq = 0
    tool_names_by_id: dict[str, str] = {}

    def _emit(payload: dict[str, Any]) -> None:
        nonlocal seq
        seq += 1
        events.append({"ts": _utc_now(), "seq": seq, **payload})

    for msg in history:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if (
                    isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and part.content
                ):
                    if is_date_note(part.content):
                        continue
                    if is_mel_note(part.content):
                        _emit(
                            {
                                "event_type": "MelNote",
                                "message": part.content.strip(),
                            }
                        )
                    else:
                        _emit(
                            {
                                "event_type": "TurnStarted",
                                "prompt": part.content,
                                "agent_name": agent_name,
                                "model_spec": model_spec,
                            }
                        )
                elif isinstance(part, (ToolReturnPart, RetryPromptPart)):
                    tool_name = (
                        getattr(part, "tool_name", None)
                        or tool_names_by_id.get(part.tool_call_id or "", "tool")
                        or "tool"
                    )
                    content_text = (
                        part.content
                        if isinstance(part.content, str)
                        else str(part.content)
                    )
                    preview = content_text[:400]
                    _emit(
                        {
                            "event_type": "ToolCallFinished",
                            "tool_name": str(tool_name),
                            "output_preview": preview,
                            "full_output": content_text
                            if len(content_text) <= 8000
                            else None,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cache_read_tokens": 0,
                            "requests": 0,
                        }
                    )
        elif isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart):
                    if part.tool_call_id:
                        tool_names_by_id[part.tool_call_id] = part.tool_name
                    args_str = (
                        part.args
                        if isinstance(part.args, str)
                        else json.dumps(part.args or {}, ensure_ascii=False)
                    )
                    _emit(
                        {
                            "event_type": "ToolCallStarted",
                            "tool_name": part.tool_name,
                            "args": args_str,
                        }
                    )
                elif isinstance(part, TextPart) and part.content:
                    _emit(
                        {
                            "event_type": "AssistantReply",
                            "text": part.content,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cache_read_tokens": 0,
                            "requests": 1,
                            "model_spec": model_spec,
                        }
                    )
    return events


class TuiSessionLock:
    """Exclusive non-blocking per-session advisory file lock."""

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


def _resolve_ws(path: Path | str) -> Path | None:
    try:
        return Path(path).expanduser().resolve()
    except OSError:
        return None


class TuiSessionManager:
    """High-level manager for terminal sessions in ``~/.maverick/tui_sessions.db``."""

    def __init__(self, db_path: Path | None = None) -> None:
        resolved_db = (db_path or default_tui_sessions_db_path()).expanduser().resolve()
        self.store = SessionStore(db_path=resolved_db, exclusive_lock=False)
        self.locks_dir = _locks_dir_for_db(resolved_db)

    @property
    def db_path(self) -> Path:
        return self.store.db_path

    @staticmethod
    def generate_session_id() -> str:
        return f"tui-{uuid.uuid4().hex[:8]}"

    def close(self) -> None:
        self.store.close()

    def save_session(self, record: StoredSession) -> None:
        self.store.save_session(record)

    def get_session(self, session_id: str) -> StoredSession | None:
        return self.store.get_session(session_id)

    def list_all(self) -> list[StoredSession]:
        sessions = self.store.list_sessions()
        sessions.sort(key=lambda s: s.updated_at or s.created_at, reverse=True)
        return sessions

    def list_for_workspace(self, workspace_root: Path) -> list[StoredSession]:
        target = _resolve_ws(workspace_root)
        if target is None:
            return []
        matched: list[StoredSession] = []
        for s in self.list_all():
            ws = _resolve_ws(s.workspace_root)
            if ws is not None and ws == target:
                matched.append(s)
        return matched

    def latest_for_workspace(self, workspace_root: Path) -> StoredSession | None:
        items = self.list_for_workspace(workspace_root)
        return items[0] if items else None

    def resolve_session(
        self,
        ref: str,
        *,
        workspace_root: Path | None = None,
    ) -> StoredSession:
        cleaned = (ref or "").strip()
        if not cleaned:
            raise SessionLookupError("Session id cannot be empty.", kind="not_found")
        candidates = (
            self.list_for_workspace(workspace_root)
            if workspace_root is not None
            else self.list_all()
        )
        for s in candidates:
            if s.session_id == cleaned:
                return s
        lower = cleaned.lower()
        matches = [s for s in candidates if s.session_id.lower().startswith(lower)]
        if not matches:
            scope = (
                f" in {workspace_root.resolve()}" if workspace_root is not None else ""
            )
            raise SessionLookupError(
                f"No saved terminal session matching '{cleaned}'{scope}.",
                kind="not_found",
            )
        if len(matches) > 1:
            preview = ", ".join(m.session_id for m in matches[:5])
            raise SessionLookupError(
                f"Ambiguous session id '{cleaned}': matches {preview}.",
                kind="ambiguous",
            )
        return matches[0]

    def acquire_lock(self, session_id: str) -> TuiSessionLock:
        """Acquire a non-blocking per-session lock, or raise ``SessionInUseError``."""
        _ensure_secure_dir(self.locks_dir)
        lock_path = _lock_file_path(self.locks_dir, session_id)
        if _fcntl is None:  # pragma: no cover - Windows
            return TuiSessionLock(session_id, lock_path, None)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(lock_path, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                raise SessionInUseError(
                    f"Session '{session_id}' is currently open in another terminal. "
                    "Close the other terminal first, or start a new session."
                ) from exc
            raise
        with suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        return TuiSessionLock(session_id, lock_path, fd)

    def is_in_use(self, session_id: str) -> bool:
        """Return True if another terminal currently holds the lock for ``session_id``."""
        if _fcntl is None:  # pragma: no cover - Windows
            return False
        lock_path = _lock_file_path(self.locks_dir, session_id)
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

    def delete_session(self, session_id: str) -> bool:
        """Delete a saved terminal session unless it is currently in use."""
        if self.is_in_use(session_id):
            raise SessionInUseError(
                f"Session '{session_id}' is currently in use and cannot be deleted."
            )
        deleted = self.store.delete_session(session_id)
        if deleted:
            lock_path = _lock_file_path(self.locks_dir, session_id)
            with suppress(OSError):
                if lock_path.exists() and not self.is_in_use(session_id):
                    lock_path.unlink()
        return deleted


def snapshot_agent_session(
    agent: CodingAgent,
    *,
    session_id: str,
    title: str,
    created_at: str,
    turns: int,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    requests: int,
    compactions: int,
    max_steps: int | None = None,
    last_request_at: str = "",
) -> StoredSession:
    """Build a ``StoredSession`` snapshot from a live ``CodingAgent``."""
    history = list(agent.message_history)
    effective_title = (
        redact_session_title(title)
        if title and title.strip()
        else derive_title_from_history(history)
    )
    transcript = from_pydantic_messages(history)
    context_tokens = (
        estimate_tokens(transcript, overhead_tokens=agent.measured_overhead_tokens())
        if transcript
        else 0
    )
    sandbox_type: Literal["local", "docker"] = (
        "docker" if agent.sandbox.name == "docker" else "local"
    )
    return StoredSession(
        session_id=session_id,
        title=effective_title,
        agent_name=agent.agent_name,
        model_spec=agent.model_spec,
        sandbox_type=sandbox_type,
        workspace_root=(
            str(agent.workspace_root.resolve())
            if agent.workspace_root is not None
            else ""
        ),
        has_workspace=agent.workspace_root is not None,
        permission_mode=agent.policy.mode,
        auto_approve=agent.policy.mode == "full_access",
        plan_mode=agent.policy.plan_mode,
        approved_plan=agent.approved_plan,
        max_steps=max_steps,
        context_window=agent.context_window,
        max_context_tokens=agent.max_context_tokens,
        compaction_target_tokens=agent.compaction_target_tokens,
        trace_summaries=agent.trace_summaries,
        system_prompt=getattr(agent, "_instructions", "") or "",
        cache_ttl=getattr(agent, "cache_ttl", "") or "",
        last_request_at=last_request_at or _utc_now(),
        turns=turns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        requests=requests,
        compactions=compactions,
        context_tokens=context_tokens,
        status="idle",
        conversation_json=serialize_messages(history),
        created_at=created_at or _utc_now(),
        updated_at=_utc_now(),
    )
