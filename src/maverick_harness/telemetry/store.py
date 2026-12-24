"""Local SQLite telemetry index, incremental trace indexer, reports, and read-only SQL query (M32)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import sqlite3
import stat
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from maverick_harness.agent.factory import default_traces_dir, estimate_cost_usd
from maverick_harness.context.compaction import redact_secrets

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 8
DEFAULT_BUSY_TIMEOUT_MS = 10_000
VALID_TELEMETRY_SURFACES: tuple[str, ...] = (
    "tui",
    "cli",
    "web",
    "zed",
    "eval",
    "other",
)

# Multi-command CLIs where `<cmd> <subcmd>` is the meaningful grouping key
_SUBCOMMAND_BINARIES: frozenset[str] = frozenset(
    {
        "git",
        "gh",
        "uv",
        "npm",
        "npx",
        "yarn",
        "pnpm",
        "docker",
        "kubectl",
        "cargo",
        "go",
        "mel",
        "pip",
        "pip3",
        "poetry",
        "ruff",
        "brew",
        "systemctl",
        "terraform",
        "aws",
        "gcloud",
        "az",
        "make",
        "pytest",
    }
)
_SHELL_WRAPPERS: frozenset[str] = frozenset({"sudo", "env", "time", "nohup", "command"})
_ENV_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SESSION_FILENAME_RE = re.compile(r"^\d{8}-\d{6}-[^-]+-(.+)$")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL UNIQUE,
    rel_path TEXT NOT NULL,
    source_root TEXT NOT NULL,
    surface TEXT NOT NULL,
    session_id TEXT NOT NULL,
    workspace TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT '',
    model_spec TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL DEFAULT '',
    ended_at TEXT NOT NULL DEFAULT '',
    file_size INTEGER NOT NULL DEFAULT 0,
    file_mtime REAL NOT NULL DEFAULT 0.0,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    first_line_sha256 TEXT NOT NULL DEFAULT '',
    line_count INTEGER NOT NULL DEFAULT 0,
    broken_lines INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    ts_start TEXT NOT NULL DEFAULT '',
    ts_end TEXT NOT NULL DEFAULT '',
    surface TEXT NOT NULL,
    session_id TEXT NOT NULL,
    workspace TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT '',
    model_spec TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'in_progress',
    verify_status TEXT NOT NULL DEFAULT '',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_1h_tokens INTEGER NOT NULL DEFAULT 0,
    cache_ttl TEXT NOT NULL DEFAULT '',
    requests INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    tool_calls_count INTEGER NOT NULL DEFAULT 0,
    todos_total INTEGER NOT NULL DEFAULT 0,
    todos_completed INTEGER NOT NULL DEFAULT 0,
    todos_open INTEGER NOT NULL DEFAULT 0,
    UNIQUE(trace_id, turn_index)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts_start TEXT NOT NULL DEFAULT '',
    ts_end TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER,
    tool_name TEXT NOT NULL,
    tool_call_id TEXT NOT NULL DEFAULT '',
    args TEXT NOT NULL DEFAULT '',
    shell_command TEXT NOT NULL DEFAULT '',
    shell_key TEXT NOT NULL DEFAULT '',
    output_preview TEXT NOT NULL DEFAULT '',
    output_ref_path TEXT NOT NULL DEFAULT '',
    output_size_bytes INTEGER NOT NULL DEFAULT 0,
    output_line_count INTEGER NOT NULL DEFAULT 0,
    is_error INTEGER NOT NULL DEFAULT 0,
    is_recall_miss INTEGER NOT NULL DEFAULT 0,
    agent_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS permission_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    tool_call_id TEXT NOT NULL DEFAULT '',
    args_json TEXT NOT NULL DEFAULT '{}',
    risk_class TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    decided_by TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_1h_tokens INTEGER NOT NULL DEFAULT 0,
    cache_ttl TEXT NOT NULL DEFAULT '',
    requests INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS compactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    before_messages INTEGER NOT NULL DEFAULT 0,
    after_messages INTEGER NOT NULL DEFAULT 0,
    tokens_before INTEGER NOT NULL DEFAULT 0,
    tokens_after INTEGER NOT NULL DEFAULT 0,
    decision_tokens INTEGER NOT NULL DEFAULT 0,
    decision_source TEXT NOT NULL DEFAULT '',
    summary_chars INTEGER NOT NULL DEFAULT 0,
    still_over_budget INTEGER NOT NULL DEFAULT 0,
    agent_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS verify_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    command TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    exit_code INTEGER,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    attempt INTEGER NOT NULL DEFAULT 1,
    output_preview TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS repeated_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    args_preview TEXT NOT NULL DEFAULT '',
    count INTEGER NOT NULL DEFAULT 0,
    action TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS shell_commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    tool_call_row_id INTEGER NOT NULL REFERENCES tool_calls(id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    part_index INTEGER NOT NULL DEFAULT 0,
    command_key TEXT NOT NULL,
    raw_part TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    check_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    evidence_json TEXT NOT NULL DEFAULT '{}',
    source TEXT NOT NULL DEFAULT 'builtin',
    detected_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS budget_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT '',
    dimension TEXT NOT NULL DEFAULT '',
    spent REAL NOT NULL DEFAULT 0.0,
    limit_val REAL NOT NULL DEFAULT 0.0,
    percent REAL NOT NULL DEFAULT 0.0,
    message TEXT NOT NULL DEFAULT '',
    model_spec TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS model_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    request_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    model_spec TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT '',
    prefix_hash TEXT NOT NULL DEFAULT '',
    prompt_hash TEXT NOT NULL DEFAULT '',
    tools_hash TEXT NOT NULL DEFAULT '',
    cache_ttl TEXT NOT NULL DEFAULT '',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_1h_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL
);

CREATE TABLE IF NOT EXISTS cache_breaks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    request_index INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT 'unknown',
    model_spec TEXT NOT NULL DEFAULT '',
    agent_name TEXT NOT NULL DEFAULT '',
    cache_ttl TEXT NOT NULL DEFAULT '',
    prev_prefix_hash TEXT NOT NULL DEFAULT '',
    prefix_hash TEXT NOT NULL DEFAULT '',
    prev_cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    elapsed_seconds REAL,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    ts_asked TEXT NOT NULL DEFAULT '',
    ts_answered TEXT NOT NULL DEFAULT '',
    request_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'question',
    question TEXT NOT NULL DEFAULT '',
    answer TEXT NOT NULL DEFAULT '',
    selected_option TEXT NOT NULL DEFAULT '',
    plan_decision TEXT NOT NULL DEFAULT '',
    answered_by TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'asked',
    cancelled INTEGER NOT NULL DEFAULT 0,
    agent_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS steers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id INTEGER NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL DEFAULT 0,
    steer_id TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    ts_queued TEXT NOT NULL DEFAULT '',
    ts_delivered TEXT NOT NULL DEFAULT '',
    wait_ms INTEGER,
    outcome TEXT NOT NULL DEFAULT 'pending',
    reason TEXT NOT NULL DEFAULT '',
    explicit_return INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_traces_surface ON traces(surface);
CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at);
CREATE INDEX IF NOT EXISTS idx_traces_workspace ON traces(workspace);
CREATE INDEX IF NOT EXISTS idx_turns_trace ON turns(trace_id);
CREATE INDEX IF NOT EXISTS idx_turns_ts ON turns(ts_start);
CREATE INDEX IF NOT EXISTS idx_turns_surface_model ON turns(surface, model_spec);
CREATE INDEX IF NOT EXISTS idx_turns_surface_session ON turns(surface, session_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_trace ON tool_calls(trace_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_name ON tool_calls(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_calls_shell_key ON tool_calls(shell_key);
CREATE INDEX IF NOT EXISTS idx_tool_calls_ts ON tool_calls(ts_start);
CREATE INDEX IF NOT EXISTS idx_shell_commands_trace ON shell_commands(trace_id);
CREATE INDEX IF NOT EXISTS idx_shell_commands_key ON shell_commands(command_key);
CREATE INDEX IF NOT EXISTS idx_shell_commands_tc ON shell_commands(tool_call_row_id);
CREATE INDEX IF NOT EXISTS idx_decisions_trace ON permission_decisions(trace_id);
CREATE INDEX IF NOT EXISTS idx_decisions_tool_risk ON permission_decisions(tool_name, risk_class);
CREATE INDEX IF NOT EXISTS idx_errors_trace ON errors(trace_id);
CREATE INDEX IF NOT EXISTS idx_errors_kind ON errors(kind);
CREATE INDEX IF NOT EXISTS idx_compactions_trace ON compactions(trace_id);
CREATE INDEX IF NOT EXISTS idx_verify_trace ON verify_runs(trace_id);
CREATE INDEX IF NOT EXISTS idx_repeated_trace ON repeated_calls(trace_id);
CREATE INDEX IF NOT EXISTS idx_issues_trace ON issues(trace_id);
CREATE INDEX IF NOT EXISTS idx_issues_check ON issues(check_id);
CREATE INDEX IF NOT EXISTS idx_issues_severity ON issues(severity);
CREATE INDEX IF NOT EXISTS idx_issues_trace_turn ON issues(trace_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_budget_events_trace ON budget_events(trace_id);
CREATE INDEX IF NOT EXISTS idx_budget_events_kind ON budget_events(kind);
CREATE INDEX IF NOT EXISTS idx_model_requests_trace ON model_requests(trace_id);
CREATE INDEX IF NOT EXISTS idx_cache_breaks_trace ON cache_breaks(trace_id);
CREATE INDEX IF NOT EXISTS idx_cache_breaks_reason ON cache_breaks(reason);
CREATE INDEX IF NOT EXISTS idx_interactions_trace ON interactions(trace_id);
CREATE INDEX IF NOT EXISTS idx_interactions_kind ON interactions(kind);
CREATE INDEX IF NOT EXISTS idx_interactions_answered_by ON interactions(answered_by);
CREATE INDEX IF NOT EXISTS idx_steers_trace ON steers(trace_id);
CREATE INDEX IF NOT EXISTS idx_steers_outcome ON steers(outcome);
"""

_SCHEMA_STATEMENTS: tuple[str, ...] = tuple(
    stmt.strip() for stmt in _SCHEMA_SQL.split(";") if stmt.strip()
)

_ALL_TABLES: tuple[str, ...] = (
    "steers",
    "interactions",
    "cache_breaks",
    "model_requests",
    "budget_events",
    "issues",
    "shell_commands",
    "repeated_calls",
    "verify_runs",
    "compactions",
    "errors",
    "permission_decisions",
    "tool_calls",
    "turns",
    "traces",
    "meta",
)


@dataclass(frozen=True)
class IndexStats:
    """Summary of an indexing or refresh pass."""

    db_path: Path
    files_scanned: int
    files_indexed: int
    files_skipped: int
    files_reindexed: int
    files_deleted: int
    lines_indexed: int
    broken_lines: int
    schema_rebuilt: bool = False
    indexed_trace_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class TelemetryStatus:
    """Status snapshot for `mel doctor` and UI diagnostics."""

    db_path: Path
    exists: bool
    size_bytes: int
    last_updated_at: str
    trace_count: int
    turn_count: int
    tool_call_count: int
    broken_lines: int


def default_telemetry_db_path() -> Path:
    """Return the default SQLite telemetry index path (~/.maverick/telemetry.db)."""
    return Path.home() / ".maverick" / "telemetry.db"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso_ts(ts: str) -> datetime | None:
    raw = (ts or "").strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt
    except ValueError:
        return None


def _duration_between_ms(ts_start: str, ts_end: str) -> int | None:
    t0 = _parse_iso_ts(ts_start)
    t1 = _parse_iso_ts(ts_end)
    if t0 is None or t1 is None:
        return None
    delta = int((t1 - t0).total_seconds() * 1000)
    return max(0, delta)


def _restrict_file_mode(path: Path) -> None:
    if os.name != "posix":
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent.resolve() == (Path.home() / ".maverick").resolve():
            path.parent.chmod(stat.S_IRWXU)
        if path.exists():
            path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        for suffix in ("-wal", "-shm"):
            side = Path(f"{path}{suffix}")
            if side.exists():
                side.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def _open_write_conn(db_path: Path) -> tuple[sqlite3.Connection, bool]:
    """Open telemetry SQLite DB for writing with 0600 permissions, WAL mode, and schema check."""
    resolved = db_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and not resolved.exists():
        # Create atomically with 0600 so the file is never world-readable
        try:
            fd = os.open(
                resolved,
                os.O_RDWR | os.O_CREAT | os.O_EXCL,
                stat.S_IRUSR | stat.S_IWUSR,
            )
            os.close(fd)
        except FileExistsError:
            pass
    conn = sqlite3.connect(
        str(resolved),
        timeout=DEFAULT_BUSY_TIMEOUT_MS / 1000.0,
        isolation_level=None,  # explicit transactions
    )
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS}")

    def _init_db() -> bool:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return bool(_ensure_schema(conn))

    rebuilt = _run_with_lock_retry(_init_db)
    _restrict_file_mode(resolved)
    return conn, rebuilt


def _ensure_schema(conn: sqlite3.Connection) -> bool:
    """Create tables or rebuild automatically on schema version mismatch under a write lock.

    Holding ``BEGIN IMMEDIATE`` across the version check and DDL prevents a second
    concurrent writer from seeing freshly created tables before ``schema_version`` is
    recorded and dropping them mid-flight (F58).
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        if not existing_tables:
            for stmt in _SCHEMA_STATEMENTS:
                conn.execute(stmt)
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.execute("COMMIT")
            return False

        current_version: str | None = None
        if "meta" in existing_tables:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                current_version = str(row[0])

        if current_version == str(SCHEMA_VERSION):
            # Ensure any missing index/table is present without dropping data
            for stmt in _SCHEMA_STATEMENTS:
                conn.execute(stmt)
            conn.execute("COMMIT")
            return False

        # Schema changed or corrupt -> rebuild cleanly in reverse-FK order under the write lock
        for tbl in _ALL_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {tbl}")
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        conn.execute("COMMIT")
        return True
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _run_with_lock_retry(fn: Any, *, retries: int = 8) -> Any:
    """Execute a SQLite write callable with small exponential backoff on transient busy/locked."""
    delay = 0.02
    for attempt in range(retries):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < retries - 1:
                time.sleep(delay)
                delay = min(0.5, delay * 1.8)
                continue
            raise


def infer_surface_and_session(
    trace_path: Path,
    source_root: Path | None = None,
) -> tuple[str, str, str]:
    """Infer `(surface, session_id, rel_path)` from a trace file's path."""
    resolved = trace_path.expanduser().resolve()
    rel_path = resolved.name
    if source_root is not None:
        root_resolved = source_root.expanduser().resolve()
        try:
            rel_path = resolved.relative_to(root_resolved).as_posix()
        except ValueError:
            rel_path = resolved.name

    parts = rel_path.split("/")
    stem = resolved.stem

    if parts[0] == "evals" or "evals" in parts[:-1]:
        session_id = f"{parts[1]}/{stem}" if len(parts) >= 3 else stem
        return "eval", session_id, rel_path

    if parts[0] in ("web", "zed"):
        m = _SESSION_FILENAME_RE.match(stem)
        session_id = m.group(1) if m else stem
        return parts[0], session_id, rel_path

    # Root traces (~/.maverick/traces/<ts>-<agent>.jsonl or explicit --path)
    return "tui", stem, rel_path


def extract_shell_command(args_str: str) -> str:
    """Extract the `command` string from a `run_bash` ToolCallStarted args JSON string."""
    raw = (args_str or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            cmd = parsed.get("command")
            if isinstance(cmd, str):
                return redact_secrets(cmd.strip())
    except (ValueError, TypeError):
        pass
    return redact_secrets(raw)


def _split_shell_segments(raw: str) -> list[str]:
    """Split a shell command on top-level &&, ||, ;, |, or newlines (respecting quotes, $(...), and backticks)."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    in_backtick = False
    paren_depth = 0
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and not in_single and i + 1 < n:
            buf.append(ch)
            buf.append(raw[i + 1])
            i += 2
            continue
        if ch == "'" and not in_double and not in_backtick and paren_depth == 0:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single and not in_backtick and paren_depth == 0:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if ch == "`" and not in_single:
            in_backtick = not in_backtick
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_backtick:
            if raw[i : i + 2] == "$(":
                paren_depth += 1
                buf.append("$(")
                i += 2
                continue
            if paren_depth > 0:
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    paren_depth -= 1
                buf.append(ch)
                i += 1
                continue
        if not in_single and not in_double and not in_backtick and paren_depth == 0:
            if raw[i : i + 2] in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 2
                continue
            if ch in (";", "|", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _extract_segment_command_key(segment: str) -> str:
    """Extract normalized `<cmd>` or `<cmd> <subcmd>` from one shell segment."""
    chosen = (segment or "").strip()
    if not chosen:
        return ""
    try:
        tokens = shlex.split(chosen)
    except ValueError:
        tokens = chosen.split()

    # Strip leading env assignments and wrapper commands
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_TOKEN_RE.match(tok):
            idx += 1
            continue
        base = os.path.basename(tok).lower()
        if base in _SHELL_WRAPPERS:
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                idx += 1
            continue
        break

    if idx >= len(tokens):
        return ""

    bin_name = os.path.basename(tokens[idx]).lower()
    if not bin_name:
        return ""
    rest = tokens[idx + 1 :]

    # Normalize python / python3 -m <module>
    if bin_name in ("python", "python3") or bin_name.startswith("python3."):
        if len(rest) >= 2 and rest[0] == "-m" and not rest[1].startswith("-"):
            return f"python -m {rest[1].lower()}"
        return "python"

    # `uv run <tool> [subcmd]` -> `uv run <tool>`
    if bin_name == "uv" and rest and rest[0].lower() == "run":
        for tok in rest[1:]:
            if tok.startswith("-"):
                continue
            return f"uv run {os.path.basename(tok).lower()}"
        return "uv run"

    if bin_name in _SUBCOMMAND_BINARIES:
        # Find first non-flag subcommand token (skipping common `-C <dir>` style pairs)
        j = 0
        while j < len(rest):
            tok = rest[j]
            if tok in ("-C", "-f", "--file", "-n", "--namespace", "-p", "--project"):
                j += 2
                continue
            if tok.startswith("-"):
                j += 1
                continue
            if "/" in tok or "." in tok or "=" in tok:
                # Looks like a file path or assignment, not a subcommand
                return bin_name
            return f"{bin_name} {tok.lower()}"
        return bin_name

    return bin_name


def extract_shell_command_parts(command: str) -> list[tuple[str, str]]:
    """Return `(command_key, raw_segment)` for every meaningful part of a compound command.

    Skips pure shell navigation/env setup segments (`cd`, `export`) so standalone
    `cd foo` calls are never reported as tool candidates (F53).
    """
    raw = (command or "").strip()
    if not raw:
        return []
    segments = _split_shell_segments(raw)
    parts: list[tuple[str, str]] = []
    for seg in segments:
        if seg == "cd" or seg.startswith(("cd ", "export ")):
            continue
        key = _extract_segment_command_key(seg)
        if key:
            parts.append((key, seg))
    return parts


def extract_shell_command_key(command: str) -> str:
    """Normalize a shell command to its primary `<command>` or `<command> <subcommand>` key."""
    parts = extract_shell_command_parts(command)
    return parts[0][0] if parts else ""


def _classify_run_error_kind(message: str, raw_kind: str) -> str:
    """Normalize a RunError kind (preferring explicit M4+ kind, else classifying message)."""
    k = (raw_kind or "").strip().lower()
    mapping = {
        "doom_loop": "doom_loop",
        "budget_exceeded": "budget_exceeded",
        "max_steps": "max_steps_exceeded",
        "max_steps_exceeded": "max_steps_exceeded",
        "refusal": "policy_refusal",
        "policy_refusal": "policy_refusal",
        "max_tokens": "max_tokens",
        "model_unreachable": "model_unreachable",
        "runtime_error": "runtime_error",
    }
    if k in mapping:
        return mapping[k]
    lower = (message or "").lower()
    if "doom-loop" in lower or "doom loop" in lower or "doom_loop" in lower:
        return "doom_loop"
    if "max_steps" in lower or "max steps" in lower or "step limit" in lower:
        return "max_steps_exceeded"
    if "policy" in lower or "denied" in lower or "refus" in lower:
        return "policy_refusal"
    if (
        "connection refused" in lower
        or "connection error" in lower
        or "not allowed for http" in lower
        or ("model requires" in lower and "available" in lower)
    ):
        return "model_unreachable"
    return "runtime_error"


def _is_recall_miss(tool_name: str, preview: str) -> bool:
    return (
        tool_name == "recall_output"
        and "no longer available" in (preview or "").lower()
    )


def _complete_lines_slice(chunk: bytes) -> tuple[list[bytes], int]:
    """Return `(lines, consumed_bytes)` up to the last `\\n`, leaving any half-written tail."""
    last_nl = chunk.rfind(b"\n")
    if last_nl < 0:
        return [], 0
    complete = chunk[: last_nl + 1]
    return complete.splitlines(keepends=True), last_nl + 1


def _parse_args_dict(args: Any) -> str:
    if isinstance(args, str):
        return redact_secrets(args)
    try:
        return redact_secrets(json.dumps(args, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError):
        return redact_secrets(str(args))


def _normalize_workspace_str(raw: str | Path | None) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve())
    except OSError:
        return text


def _index_interaction_event(
    conn: sqlite3.Connection,
    *,
    trace_id: int,
    turn_index: int,
    ts_val: str,
    event_type: str,
    ev: dict[str, Any],
    agent_name: str,
    open_interactions_by_id: dict[str, int],
) -> None:
    """Index one QuestionAsked, QuestionAnswered, or QuestionExpired event."""
    req_id = str(ev.get("request_id") or "")
    if event_type == "QuestionAsked":
        kind_val = str(ev.get("kind") or "question")
        q_text = redact_secrets(str(ev.get("question") or ""))
        cur = conn.execute(
            """
            INSERT INTO interactions (
                trace_id, turn_index, ts_asked, request_id, kind,
                question, status, agent_name
            ) VALUES (?, ?, ?, ?, ?, ?, 'asked', ?)
            """,
            (
                trace_id,
                turn_index,
                ts_val,
                req_id,
                kind_val,
                q_text,
                str(ev.get("agent_name") or agent_name),
            ),
        )
        if req_id and cur.lastrowid is not None:
            open_interactions_by_id[req_id] = int(cur.lastrowid)
        return

    if event_type == "QuestionAnswered":
        kind_val = str(ev.get("kind") or "question")
        ans_text = redact_secrets(str(ev.get("answer") or ""))
        sel_opt = redact_secrets(str(ev.get("selected_option") or ""))
        plan_dec = str(ev.get("plan_decision") or "")
        ans_by = str(ev.get("answered_by") or "")
        is_cancelled = 1 if bool(ev.get("cancelled")) else 0
        i_status = "cancelled" if is_cancelled else "answered"
        matched_row = open_interactions_by_id.pop(req_id, None) if req_id else None
        if matched_row is not None:
            conn.execute(
                """
                UPDATE interactions
                SET ts_answered = ?, answer = ?, selected_option = ?,
                    plan_decision = ?, answered_by = ?, status = ?,
                    cancelled = ?
                WHERE id = ?
                """,
                (
                    ts_val,
                    ans_text,
                    sel_opt,
                    plan_dec,
                    ans_by,
                    i_status,
                    is_cancelled,
                    matched_row,
                ),
            )
            return
        conn.execute(
            """
            INSERT INTO interactions (
                trace_id, turn_index, ts_asked, ts_answered, request_id,
                kind, answer, selected_option, plan_decision,
                answered_by, status, cancelled, agent_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                turn_index,
                ts_val,
                ts_val,
                req_id,
                kind_val,
                ans_text,
                sel_opt,
                plan_dec,
                ans_by,
                i_status,
                is_cancelled,
                str(ev.get("agent_name") or agent_name),
            ),
        )
        return

    if event_type == "QuestionExpired":
        matched_row = open_interactions_by_id.pop(req_id, None) if req_id else None
        if matched_row is not None:
            conn.execute(
                """
                UPDATE interactions
                SET ts_answered = ?, status = 'expired'
                WHERE id = ?
                """,
                (ts_val, matched_row),
            )


def _mark_turn_steers_returned(
    conn: sqlite3.Connection,
    *,
    trace_id: int,
    turn_index: int,
    ts_val: str,
    reason: str,
    raw_returned: Any,
    open_steers_by_id: dict[str, tuple[int, str]],
) -> None:
    """Mark still-pending (or explicitly returned unconfirmed) steers in a turn as returned."""
    for prow in conn.execute(
        """
        SELECT id, steer_id, ts_queued
        FROM steers
        WHERE trace_id = ? AND turn_index = ? AND outcome = 'pending'
        """,
        (trace_id, turn_index),
    ).fetchall():
        pid = int(prow["id"])
        psid = str(prow["steer_id"])
        if psid:
            open_steers_by_id.pop(psid, None)
        wait_ms = _duration_between_ms(str(prow["ts_queued"]), ts_val)
        conn.execute(
            """
            UPDATE steers
            SET wait_ms = COALESCE(wait_ms, ?),
                outcome = 'returned',
                reason = ?
            WHERE id = ?
            """,
            (wait_ms, reason, pid),
        )
    if isinstance(raw_returned, list):
        for raw_msg in raw_returned:
            if not isinstance(raw_msg, str) or not raw_msg.strip():
                continue
            red_msg = redact_secrets(raw_msg.strip())
            drow = conn.execute(
                """
                SELECT id, ts_queued
                FROM steers
                WHERE trace_id = ? AND turn_index = ?
                  AND outcome = 'delivered' AND text = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (trace_id, turn_index, red_msg),
            ).fetchone()
            if drow is not None:
                wait_ms = _duration_between_ms(str(drow["ts_queued"]), ts_val)
                conn.execute(
                    """
                    UPDATE steers
                    SET wait_ms = COALESCE(wait_ms, ?),
                        outcome = 'returned',
                        reason = ?
                    WHERE id = ?
                    """,
                    (wait_ms, reason, int(drow["id"])),
                )


def _index_steer_event(
    conn: sqlite3.Connection,
    *,
    trace_id: int,
    turn_index: int,
    ts_val: str,
    event_type: str,
    ev: dict[str, Any],
    open_steers_by_id: dict[str, tuple[int, str]],
) -> None:
    """Index SteerQueued, SteerDelivered, SteerReturned, and TurnStopped into `steers`."""
    if event_type == "TurnStopped":
        _mark_turn_steers_returned(
            conn,
            trace_id=trace_id,
            turn_index=turn_index,
            ts_val=ts_val,
            reason=str(ev.get("reason") or "cancelled"),
            raw_returned=ev.get("returned_messages"),
            open_steers_by_id=open_steers_by_id,
        )
        return

    sid_val = str(ev.get("steer_id") or "")
    stext = redact_secrets(str(ev.get("text") or ""))

    if event_type == "SteerQueued":
        cur = conn.execute(
            """
            INSERT INTO steers (
                trace_id, turn_index, steer_id, text, ts_queued, outcome
            ) VALUES (?, ?, ?, ?, ?, 'pending')
            """,
            (trace_id, turn_index, sid_val, stext, ts_val),
        )
        assert cur.lastrowid is not None
        if sid_val:
            open_steers_by_id[sid_val] = (int(cur.lastrowid), ts_val)
        return

    if event_type == "SteerDelivered":
        matched_steer = open_steers_by_id.pop(sid_val, None) if sid_val else None
        if matched_steer is not None:
            s_row_id, s_ts_q = matched_steer
            wait_ms = _duration_between_ms(s_ts_q, ts_val)
            conn.execute(
                """
                UPDATE steers
                SET ts_delivered = ?, wait_ms = ?, outcome = 'delivered'
                WHERE id = ?
                """,
                (ts_val, wait_ms, s_row_id),
            )
            return
        conn.execute(
            """
            INSERT INTO steers (
                trace_id, turn_index, steer_id, text, ts_queued,
                ts_delivered, wait_ms, outcome
            ) VALUES (?, ?, ?, ?, ?, ?, 0, 'delivered')
            """,
            (trace_id, turn_index, sid_val, stext, ts_val, ts_val),
        )
        return

    if event_type == "SteerReturned":
        sreason = str(ev.get("reason") or "returned")
        matched_steer = open_steers_by_id.pop(sid_val, None) if sid_val else None
        if matched_steer is not None:
            s_row_id, s_ts_q = matched_steer
            wait_ms = _duration_between_ms(s_ts_q, ts_val)
            conn.execute(
                """
                UPDATE steers
                SET wait_ms = COALESCE(wait_ms, ?),
                    outcome = 'returned',
                    reason = ?,
                    explicit_return = 1
                WHERE id = ?
                """,
                (wait_ms, sreason, s_row_id),
            )
            return
        # Match one-for-one against an unmatched row in this turn: pending first, then
        # unconfirmed delivered, then rows auto-marked returned by RunError/TurnStopped
        # (explicit_return = 0) so SteerReturned reuses that row instead of double-counting.
        existing_srow = conn.execute(
            """
            SELECT id, steer_id, ts_queued
            FROM steers
            WHERE trace_id = ? AND turn_index = ?
              AND (
                  outcome IN ('pending', 'delivered')
                  OR (outcome = 'returned' AND explicit_return = 0)
              )
              AND (
                  (? != '' AND steer_id = ?)
                  OR (? != '' AND text = ?)
              )
            ORDER BY CASE outcome WHEN 'pending' THEN 0 WHEN 'delivered' THEN 1 ELSE 2 END,
                     id ASC
            LIMIT 1
            """,
            (trace_id, turn_index, sid_val, sid_val, stext, stext),
        ).fetchone()
        if existing_srow is not None:
            ex_id = int(existing_srow["id"])
            ex_sid = str(existing_srow["steer_id"])
            if ex_sid:
                open_steers_by_id.pop(ex_sid, None)
            wait_ms = _duration_between_ms(str(existing_srow["ts_queued"]), ts_val)
            conn.execute(
                """
                UPDATE steers
                SET wait_ms = COALESCE(wait_ms, ?),
                    outcome = 'returned',
                    reason = ?,
                    explicit_return = 1
                WHERE id = ?
                """,
                (wait_ms, sreason, ex_id),
            )
            return
        conn.execute(
            """
            INSERT INTO steers (
                trace_id, turn_index, steer_id, text, ts_queued,
                wait_ms, outcome, reason, explicit_return
            ) VALUES (?, ?, ?, ?, ?, 0, 'returned', ?, 1)
            """,
            (trace_id, turn_index, sid_val, stext, ts_val, sreason),
        )


def _index_single_file_conn(
    conn: sqlite3.Connection,
    trace_path: Path,
    source_root: Path | None = None,
    *,
    force_rebuild: bool = False,
    default_workspace: Path | None = None,
) -> tuple[bool, bool, int, int, int | None]:
    """Incrementally index one JSONL file inside an active connection.

    Returns `(was_indexed, was_reindexed, lines_added, broken_added, trace_id)`.
    """
    resolved = trace_path.expanduser().resolve()
    if not resolved.is_file():
        return False, False, 0, 0, None

    root = (
        source_root.expanduser().resolve()
        if source_root is not None
        else default_traces_dir().expanduser().resolve()
    )
    inferred_surface, inferred_session, rel_path = infer_surface_and_session(
        resolved, root
    )

    try:
        with resolved.open("rb") as f:
            st = os.fstat(f.fileno())
            file_size = st.st_size
            file_mtime = st.st_mtime
            first_line = f.readline()
            first_line_sha = (
                hashlib.sha256(first_line).hexdigest() if first_line else ""
            )

            existing = conn.execute(
                """
                SELECT trace_id, byte_offset, file_size, file_mtime, first_line_sha256,
                       surface, session_id, workspace, agent_name, model_spec, started_at, ended_at,
                       line_count, broken_lines
                FROM traces
                WHERE file_path = ?
                """,
                (str(resolved),),
            ).fetchone()

            if (
                not force_rebuild
                and existing is not None
                and existing["byte_offset"] == file_size
                and existing["file_size"] == file_size
                and existing["first_line_sha256"] == first_line_sha
                and abs(float(existing["file_mtime"]) - file_mtime) < 1e-6
            ):
                return False, False, 0, 0, int(existing["trace_id"])

            reindexed = False
            start_offset = 0

            if existing is not None:
                truncated_or_rewritten = (
                    force_rebuild
                    or file_size < int(existing["byte_offset"])
                    or (
                        bool(existing["first_line_sha256"])
                        and first_line_sha != str(existing["first_line_sha256"])
                    )
                )
                if truncated_or_rewritten:
                    reindexed = True
                    start_offset = 0
                else:
                    start_offset = int(existing["byte_offset"])

            f.seek(start_offset)
            chunk = f.read()
    except OSError as exc:
        logger.warning("Telemetry indexer could not read %s: %s", resolved, exc)
        return False, False, 0, 0, None

    if not first_line.endswith(b"\n") and existing is None:
        return False, False, 0, 0, None

    raw_lines, consumed = _complete_lines_slice(chunk)
    new_offset = start_offset + consumed
    if not reindexed and not raw_lines and existing is not None:
        return False, False, 0, 0, int(existing["trace_id"])

    def _apply() -> tuple[bool, bool, int, int, int | None]:
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-read existing row under the write lock so concurrent indexers never collide
            cur_existing = conn.execute(
                """
                SELECT trace_id, byte_offset, file_size, file_mtime, first_line_sha256,
                       surface, session_id, workspace, agent_name, model_spec, started_at, ended_at,
                       line_count, broken_lines
                FROM traces
                WHERE file_path = ?
                """,
                (str(resolved),),
            ).fetchone()

            if (
                not force_rebuild
                and cur_existing is not None
                and int(cur_existing["byte_offset"]) >= new_offset
                and str(cur_existing["first_line_sha256"]) == first_line_sha
                and int(cur_existing["file_size"]) == file_size
            ):
                conn.execute("COMMIT")
                return False, False, 0, 0, int(cur_existing["trace_id"])

            # If another writer advanced offset while we read, re-read the exact remaining slice
            local_reindexed = reindexed
            local_raw_lines = raw_lines
            local_new_offset = new_offset
            local_trace_id: int | None = None

            if cur_existing is not None:
                cur_offset = int(cur_existing["byte_offset"])
                cur_sha = str(cur_existing["first_line_sha256"])
                cur_trunc = (
                    force_rebuild
                    or file_size < cur_offset
                    or (bool(cur_sha) and first_line_sha != cur_sha)
                )
                if cur_trunc:
                    local_reindexed = True
                    if start_offset != 0:
                        with resolved.open("rb") as rf:
                            full_chunk = rf.read()
                        local_raw_lines, consumed_full = _complete_lines_slice(
                            full_chunk
                        )
                        local_new_offset = consumed_full
                    conn.execute(
                        "DELETE FROM traces WHERE trace_id = ?",
                        (int(cur_existing["trace_id"]),),
                    )
                    local_trace_id = None
                else:
                    local_reindexed = False
                    local_trace_id = int(cur_existing["trace_id"])
                    if cur_offset != start_offset:
                        with resolved.open("rb") as rf:
                            rf.seek(cur_offset)
                            delta_chunk = rf.read()
                        local_raw_lines, consumed_delta = _complete_lines_slice(
                            delta_chunk
                        )
                        local_new_offset = cur_offset + consumed_delta
            elif start_offset != 0:
                with resolved.open("rb") as rf:
                    full_chunk = rf.read()
                local_raw_lines, consumed_full = _complete_lines_slice(full_chunk)
                local_new_offset = consumed_full

            if local_trace_id is None:
                cur = conn.execute(
                    """
                    INSERT INTO traces (
                        file_path, rel_path, source_root, surface, session_id,
                        file_size, file_mtime, byte_offset, first_line_sha256,
                        line_count, broken_lines, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                    """,
                    (
                        str(resolved),
                        rel_path,
                        str(root),
                        inferred_surface,
                        inferred_session,
                        file_size,
                        file_mtime,
                        0,
                        first_line_sha,
                        _utc_now(),
                    ),
                )
                assert cur.lastrowid is not None
                local_trace_id = int(cur.lastrowid)
                surface = inferred_surface
                session_id = inferred_session
                workspace = _normalize_workspace_str(default_workspace)
                agent_name = ""
                model_spec = ""
                started_at = ""
                ended_at = ""
                line_count = 0
                broken_lines = 0
                current_turn_index = 0
                open_calls_by_id: dict[str, tuple[int, str]] = {}
                open_calls_by_name: dict[str, list[tuple[int, str]]] = {}
                open_interactions_by_id: dict[str, int] = {}
                open_steers_by_id: dict[str, tuple[int, str]] = {}
            else:
                assert cur_existing is not None
                surface = str(cur_existing["surface"])
                session_id = str(cur_existing["session_id"])
                workspace = str(
                    cur_existing["workspace"] or ""
                ) or _normalize_workspace_str(default_workspace)
                agent_name = str(cur_existing["agent_name"])
                model_spec = str(cur_existing["model_spec"])
                started_at = str(cur_existing["started_at"])
                ended_at = str(cur_existing["ended_at"])
                line_count = int(cur_existing["line_count"])
                broken_lines = int(cur_existing["broken_lines"])
                trow = conn.execute(
                    "SELECT COALESCE(MAX(turn_index), 0) AS mx FROM turns WHERE trace_id = ?",
                    (local_trace_id,),
                ).fetchone()
                current_turn_index = int(trow["mx"]) if trow is not None else 0
                open_calls_by_id = {}
                open_calls_by_name = {}
                for crow in conn.execute(
                    """
                    SELECT id, tool_name, tool_call_id, ts_start
                    FROM tool_calls
                    WHERE trace_id = ? AND ts_end = ''
                    ORDER BY id ASC
                    """,
                    (local_trace_id,),
                ).fetchall():
                    pair = (int(crow["id"]), str(crow["ts_start"]))
                    cid = str(crow["tool_call_id"])
                    if cid:
                        open_calls_by_id[cid] = pair
                    open_calls_by_name.setdefault(str(crow["tool_name"]), []).append(
                        pair
                    )
                open_interactions_by_id = {}
                for irow in conn.execute(
                    """
                    SELECT id, request_id
                    FROM interactions
                    WHERE trace_id = ? AND status = 'asked' AND request_id != ''
                    ORDER BY id ASC
                    """,
                    (local_trace_id,),
                ).fetchall():
                    open_interactions_by_id[str(irow["request_id"])] = int(irow["id"])
                open_steers_by_id = {}
                for srow in conn.execute(
                    """
                    SELECT id, steer_id, ts_queued
                    FROM steers
                    WHERE trace_id = ? AND outcome = 'pending' AND steer_id != ''
                    ORDER BY id ASC
                    """,
                    (local_trace_id,),
                ).fetchall():
                    open_steers_by_id[str(srow["steer_id"])] = (
                        int(srow["id"]),
                        str(srow["ts_queued"]),
                    )

            trace_id = local_trace_id

            def _ensure_turn(ts_val: str) -> int:
                nonlocal current_turn_index
                if current_turn_index > 0:
                    return current_turn_index
                current_turn_index = 1
                conn.execute(
                    """
                    INSERT OR IGNORE INTO turns (
                        trace_id, turn_index, ts_start, surface, session_id,
                        agent_name, model_spec, prompt, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, '', 'in_progress')
                    """,
                    (
                        trace_id,
                        current_turn_index,
                        ts_val,
                        surface,
                        session_id,
                        agent_name,
                        model_spec,
                    ),
                )
                return current_turn_index

            lines_added = 0
            broken_added = 0

            for raw_line in local_raw_lines:
                decoded = raw_line.decode("utf-8", errors="replace").strip()
                if not decoded:
                    continue
                try:
                    ev = json.loads(decoded)
                except ValueError:
                    broken_lines += 1
                    broken_added += 1
                    continue
                if not isinstance(ev, dict):
                    broken_lines += 1
                    broken_added += 1
                    continue

                line_count += 1
                lines_added += 1
                et = str(ev.get("event_type") or "")
                ts_val = str(ev.get("ts") or "")
                if ts_val:
                    if not started_at:
                        started_at = ts_val
                    ended_at = ts_val

                if et == "TurnStarted":
                    ev_surface = str(ev.get("surface") or "").strip().lower()
                    ev_session = str(ev.get("session_id") or "").strip()
                    ev_workspace = _normalize_workspace_str(ev.get("workspace"))
                    ev_agent = str(ev.get("agent_name") or "").strip()
                    ev_model = str(ev.get("model_spec") or "").strip()
                    # Eval folder always keeps surface="eval"
                    if inferred_surface == "eval":
                        turn_surface = "eval"
                    elif ev_surface in VALID_TELEMETRY_SURFACES:
                        turn_surface = ev_surface
                        surface = ev_surface
                    else:
                        turn_surface = surface
                    if ev_session:
                        session_id = ev_session
                    if ev_workspace:
                        workspace = ev_workspace
                    if ev_agent:
                        agent_name = ev_agent
                    if ev_model:
                        model_spec = ev_model

                    current_turn_index += 1
                    prompt_text = redact_secrets(str(ev.get("prompt") or ""))
                    turn_cache_ttl = str(ev.get("cache_ttl") or "")
                    conn.execute(
                        """
                        INSERT INTO turns (
                            trace_id, turn_index, ts_start, surface, session_id,
                            agent_name, model_spec, prompt, cache_ttl, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'in_progress')
                        """,
                        (
                            trace_id,
                            current_turn_index,
                            ts_val,
                            turn_surface,
                            session_id,
                            ev_agent or agent_name,
                            ev_model or model_spec,
                            prompt_text,
                            turn_cache_ttl,
                        ),
                    )

                elif et == "ToolCallStarted":
                    t_idx = _ensure_turn(ts_val)
                    tname = str(ev.get("tool_name") or "")
                    cid = str(ev.get("tool_call_id") or "")
                    args_str = redact_secrets(str(ev.get("args") or ""))
                    shell_cmd = (
                        extract_shell_command(args_str) if tname == "run_bash" else ""
                    )
                    shell_parts = (
                        extract_shell_command_parts(shell_cmd) if shell_cmd else []
                    )
                    shell_key = shell_parts[0][0] if shell_parts else ""
                    cur = conn.execute(
                        """
                        INSERT INTO tool_calls (
                            trace_id, turn_index, ts_start, tool_name, tool_call_id,
                            args, shell_command, shell_key, agent_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            tname,
                            cid,
                            args_str,
                            shell_cmd,
                            shell_key,
                            agent_name,
                        ),
                    )
                    assert cur.lastrowid is not None
                    row_id = int(cur.lastrowid)
                    for part_idx, (part_key, raw_part) in enumerate(shell_parts):
                        conn.execute(
                            """
                            INSERT INTO shell_commands (
                                trace_id, tool_call_row_id, turn_index,
                                part_index, command_key, raw_part
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                trace_id,
                                row_id,
                                t_idx,
                                part_idx,
                                part_key,
                                raw_part,
                            ),
                        )
                    if cid:
                        open_calls_by_id[cid] = (row_id, ts_val)
                    open_calls_by_name.setdefault(tname, []).append((row_id, ts_val))
                    conn.execute(
                        """
                        UPDATE turns
                        SET tool_calls_count = tool_calls_count + 1
                        WHERE trace_id = ? AND turn_index = ?
                        """,
                        (trace_id, t_idx),
                    )

                elif et == "ToolCallFinished":
                    t_idx = _ensure_turn(ts_val)
                    tname = str(ev.get("tool_name") or "")
                    cid = str(ev.get("tool_call_id") or "")
                    preview = redact_secrets(str(ev.get("output_preview") or ""))
                    is_err = 1 if bool(ev.get("is_error")) else 0
                    miss = 1 if _is_recall_miss(tname, preview) else 0
                    ref = ev.get("output_ref")
                    ref_path = ""
                    out_size = len(preview.encode("utf-8"))
                    out_lines = len(preview.splitlines())
                    if isinstance(ref, dict):
                        ref_path = str(ref.get("path") or "")
                        if isinstance(ref.get("size_bytes"), int):
                            out_size = int(ref["size_bytes"])
                        if isinstance(ref.get("line_count"), int):
                            out_lines = int(ref["line_count"])

                    matched: tuple[int, str] | None = None
                    if cid and cid in open_calls_by_id:
                        matched = open_calls_by_id.pop(cid)
                        q = open_calls_by_name.get(tname)
                        if q:
                            for qi, item in enumerate(q):
                                if item[0] == matched[0]:
                                    q.pop(qi)
                                    break
                    elif open_calls_by_name.get(tname):
                        matched = open_calls_by_name[tname].pop(0)

                    if matched is not None:
                        row_id, t_start = matched
                        dur_ms = _duration_between_ms(t_start, ts_val)
                        conn.execute(
                            """
                            UPDATE tool_calls
                            SET ts_end = ?, duration_ms = ?, output_preview = ?,
                                output_ref_path = ?, output_size_bytes = ?,
                                output_line_count = ?, is_error = ?, is_recall_miss = ?
                            WHERE id = ?
                            """,
                            (
                                ts_val,
                                dur_ms,
                                preview,
                                ref_path,
                                out_size,
                                out_lines,
                                is_err,
                                miss,
                                row_id,
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO tool_calls (
                                trace_id, turn_index, ts_start, ts_end, duration_ms,
                                tool_name, tool_call_id, output_preview, output_ref_path,
                                output_size_bytes, output_line_count, is_error,
                                is_recall_miss, agent_name
                            ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                trace_id,
                                t_idx,
                                ts_val,
                                ts_val,
                                tname,
                                cid,
                                preview,
                                ref_path,
                                out_size,
                                out_lines,
                                is_err,
                                miss,
                                agent_name,
                            ),
                        )
                        conn.execute(
                            """
                            UPDATE turns
                            SET tool_calls_count = tool_calls_count + 1
                            WHERE trace_id = ? AND turn_index = ?
                            """,
                            (trace_id, t_idx),
                        )

                elif et == "PermissionDecision":
                    t_idx = _ensure_turn(ts_val)
                    conn.execute(
                        """
                        INSERT INTO permission_decisions (
                            trace_id, turn_index, ts, tool_name, tool_call_id,
                            args_json, risk_class, outcome, source, reason,
                            decided_by, agent_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            str(ev.get("tool_name") or ""),
                            str(ev.get("tool_call_id") or ""),
                            _parse_args_dict(ev.get("args") or {}),
                            str(ev.get("risk_class") or ""),
                            str(ev.get("outcome") or ""),
                            str(ev.get("source") or ""),
                            redact_secrets(str(ev.get("reason") or "")),
                            str(ev.get("decided_by") or ""),
                            str(ev.get("agent_name") or agent_name),
                        ),
                    )

                elif et in {"QuestionAsked", "QuestionAnswered", "QuestionExpired"}:
                    t_idx = _ensure_turn(ts_val) if et != "QuestionExpired" else 0
                    _index_interaction_event(
                        conn,
                        trace_id=trace_id,
                        turn_index=t_idx,
                        ts_val=ts_val,
                        event_type=et,
                        ev=ev,
                        agent_name=agent_name,
                        open_interactions_by_id=open_interactions_by_id,
                    )

                elif et == "ContextCompacted":
                    t_idx = _ensure_turn(ts_val)
                    conn.execute(
                        """
                        INSERT INTO compactions (
                            trace_id, turn_index, ts, before_messages, after_messages,
                            tokens_before, tokens_after, decision_tokens,
                            decision_source, summary_chars, still_over_budget, agent_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            int(ev.get("before_messages") or 0),
                            int(ev.get("after_messages") or 0),
                            int(ev.get("tokens_before") or 0),
                            int(ev.get("tokens_after") or 0),
                            int(ev.get("decision_tokens") or 0),
                            str(ev.get("decision_source") or ""),
                            int(ev.get("summary_chars") or 0),
                            1 if bool(ev.get("still_over_budget")) else 0,
                            str(ev.get("agent_name") or agent_name),
                        ),
                    )

                elif et == "VerifyFinished":
                    t_idx = _ensure_turn(ts_val)
                    raw_exit = ev.get("exit_code")
                    exit_code = int(raw_exit) if isinstance(raw_exit, int) else None
                    conn.execute(
                        """
                        INSERT INTO verify_runs (
                            trace_id, turn_index, ts, command, status, exit_code,
                            duration_ms, attempt, output_preview
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            redact_secrets(str(ev.get("command") or "")),
                            str(ev.get("status") or ""),
                            exit_code,
                            int(ev.get("duration_ms") or 0),
                            int(ev.get("attempt") or 1),
                            redact_secrets(str(ev.get("output_preview") or "")),
                        ),
                    )

                elif et == "RepeatedCall":
                    t_idx = _ensure_turn(ts_val)
                    conn.execute(
                        """
                        INSERT INTO repeated_calls (
                            trace_id, turn_index, ts, tool_name, args_preview,
                            count, action, agent_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            str(ev.get("tool_name") or ""),
                            redact_secrets(str(ev.get("args_preview") or "")),
                            int(ev.get("count") or 0),
                            str(ev.get("action") or ""),
                            str(ev.get("agent_name") or agent_name),
                        ),
                    )

                elif et == "TodoUpdated":
                    t_idx = _ensure_turn(ts_val)
                    raw_items = ev.get("items")
                    if isinstance(raw_items, list):
                        todos_total = len(raw_items)
                        todos_completed = sum(
                            1
                            for item in raw_items
                            if isinstance(item, dict)
                            and str(item.get("status") or "").strip().lower()
                            == "completed"
                        )
                        todos_open = max(0, todos_total - todos_completed)
                        conn.execute(
                            """
                            UPDATE turns
                            SET todos_total = ?, todos_completed = ?, todos_open = ?
                            WHERE trace_id = ? AND turn_index = ?
                            """,
                            (
                                todos_total,
                                todos_completed,
                                todos_open,
                                trace_id,
                                t_idx,
                            ),
                        )

                elif et == "BudgetWarning":
                    t_idx = _ensure_turn(ts_val)
                    scope = str(ev.get("scope") or "")
                    dim = str(ev.get("dimension") or "")
                    b_kind = (
                        "unpriced_model"
                        if dim == "unpriced"
                        else (
                            "telemetry_fallback" if dim == "telemetry" else "warning_80"
                        )
                    )
                    conn.execute(
                        """
                        INSERT INTO budget_events (
                            trace_id, turn_index, ts, kind, scope, dimension,
                            spent, limit_val, percent, message, model_spec
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            b_kind,
                            scope,
                            dim,
                            float(ev.get("spent") or 0.0),
                            float(ev.get("limit") or 0.0),
                            float(ev.get("percent") or 0.0),
                            redact_secrets(str(ev.get("message") or "")),
                            str(ev.get("model_spec") or model_spec or ""),
                        ),
                    )

                elif et == "ModelRequestStats":
                    t_idx = _ensure_turn(ts_val)
                    req_model = str(ev.get("model_spec") or model_spec or "")
                    r_in = int(ev.get("input_tokens") or 0)
                    r_out = int(ev.get("output_tokens") or 0)
                    r_cr = int(ev.get("cache_read_tokens") or 0)
                    r_cw = int(ev.get("cache_write_tokens") or 0)
                    r_cw1h = int(ev.get("cache_write_1h_tokens") or 0)
                    r_cost_raw = ev.get("cost_usd")
                    if isinstance(r_cost_raw, (int, float)) and not isinstance(
                        r_cost_raw, bool
                    ):
                        r_cost: float | None = float(r_cost_raw)
                    else:
                        r_cost = (
                            estimate_cost_usd(
                                req_model,
                                r_in,
                                r_out,
                                r_cr,
                                cache_write_tokens=r_cw,
                                cache_write_1h_tokens=r_cw1h,
                                prompt_tokens=r_in,
                            )
                            if req_model
                            else None
                        )
                    conn.execute(
                        """
                        INSERT INTO model_requests (
                            trace_id, turn_index, request_index, ts, model_spec,
                            agent_name, prefix_hash, prompt_hash, tools_hash,
                            cache_ttl, input_tokens, output_tokens,
                            cache_read_tokens, cache_write_tokens,
                            cache_write_1h_tokens, cost_usd
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            int(ev.get("request_index") or 0),
                            ts_val,
                            req_model,
                            str(ev.get("agent_name") or agent_name or ""),
                            str(ev.get("prefix_hash") or ""),
                            str(ev.get("prompt_hash") or ""),
                            str(ev.get("tools_hash") or ""),
                            str(ev.get("cache_ttl") or ""),
                            r_in,
                            r_out,
                            r_cr,
                            r_cw,
                            r_cw1h,
                            r_cost,
                        ),
                    )

                elif et == "CacheBreak":
                    t_idx = _ensure_turn(ts_val)
                    el_raw = ev.get("elapsed_seconds")
                    el_val = (
                        float(el_raw)
                        if isinstance(el_raw, (int, float))
                        and not isinstance(el_raw, bool)
                        else None
                    )
                    conn.execute(
                        """
                        INSERT INTO cache_breaks (
                            trace_id, turn_index, request_index, ts, reason,
                            model_spec, agent_name, cache_ttl, prev_prefix_hash,
                            prefix_hash, prev_cache_read_tokens, cache_read_tokens,
                            cache_write_tokens, input_tokens, elapsed_seconds, detail
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            int(ev.get("request_index") or 0),
                            ts_val,
                            str(ev.get("reason") or "unknown"),
                            str(ev.get("model_spec") or model_spec or ""),
                            str(ev.get("agent_name") or agent_name or ""),
                            str(ev.get("cache_ttl") or ""),
                            str(ev.get("prev_prefix_hash") or ""),
                            str(ev.get("prefix_hash") or ""),
                            int(ev.get("prev_cache_read_tokens") or 0),
                            int(ev.get("cache_read_tokens") or 0),
                            int(ev.get("cache_write_tokens") or 0),
                            int(ev.get("input_tokens") or 0),
                            el_val,
                            redact_secrets(str(ev.get("detail") or "")),
                        ),
                    )

                elif et in {
                    "SteerQueued",
                    "SteerDelivered",
                    "SteerReturned",
                    "TurnStopped",
                }:
                    t_idx = _ensure_turn(ts_val)
                    _index_steer_event(
                        conn,
                        trace_id=trace_id,
                        turn_index=t_idx,
                        ts_val=ts_val,
                        event_type=et,
                        ev=ev,
                        open_steers_by_id=open_steers_by_id,
                    )

                elif et == "AssistantReply":
                    t_idx = _ensure_turn(ts_val)
                    ev_model = str(ev.get("model_spec") or "").strip()
                    active_model = ev_model or model_spec
                    if ev_model:
                        model_spec = ev_model
                    in_t = int(ev.get("input_tokens") or 0)
                    out_t = int(ev.get("output_tokens") or 0)
                    cache_t = int(ev.get("cache_read_tokens") or 0)
                    cw_t = int(ev.get("cache_write_tokens") or 0)
                    cw_1h_t = int(ev.get("cache_write_1h_tokens") or 0)
                    ev_ttl = str(ev.get("cache_ttl") or "")
                    reqs = int(ev.get("requests") or 0)
                    dur_ms = int(ev.get("duration_ms") or 0)
                    v_status = str(ev.get("verify_status") or "")
                    ev_cost = ev.get("cost_usd")
                    if isinstance(ev_cost, (int, float)) and not isinstance(
                        ev_cost, bool
                    ):
                        cost: float | None = float(ev_cost)
                    else:
                        cost = (
                            estimate_cost_usd(
                                active_model,
                                in_t,
                                out_t,
                                cache_t,
                                cache_write_tokens=cw_t,
                                cache_write_1h_tokens=cw_1h_t,
                            )
                            if active_model
                            else None
                        )
                    conn.execute(
                        """
                        UPDATE turns
                        SET ts_end = ?, model_spec = ?, status = 'ok',
                            verify_status = ?, input_tokens = ?, output_tokens = ?,
                            cache_read_tokens = ?, cache_write_tokens = ?,
                            cache_write_1h_tokens = ?,
                            cache_ttl = CASE WHEN ? != '' THEN ? ELSE cache_ttl END,
                            requests = ?, duration_ms = ?, cost_usd = ?
                        WHERE trace_id = ? AND turn_index = ?
                        """,
                        (
                            ts_val,
                            active_model,
                            v_status,
                            in_t,
                            out_t,
                            cache_t,
                            cw_t,
                            cw_1h_t,
                            ev_ttl,
                            ev_ttl,
                            reqs,
                            dur_ms,
                            cost,
                            trace_id,
                            t_idx,
                        ),
                    )

                elif et == "RunError":
                    t_idx = _ensure_turn(ts_val)
                    msg = redact_secrets(str(ev.get("message") or ""))
                    raw_kind = str(ev.get("kind") or "").strip()
                    norm_kind = _classify_run_error_kind(msg, raw_kind)
                    in_t = int(ev.get("input_tokens") or 0)
                    out_t = int(ev.get("output_tokens") or 0)
                    cache_t = int(ev.get("cache_read_tokens") or 0)
                    cw_t = int(ev.get("cache_write_tokens") or 0)
                    cw_1h_t = int(ev.get("cache_write_1h_tokens") or 0)
                    ev_ttl = str(ev.get("cache_ttl") or "")
                    reqs = int(ev.get("requests") or 0)
                    dur_ms = int(ev.get("duration_ms") or 0)
                    conn.execute(
                        """
                        INSERT INTO errors (
                            trace_id, turn_index, ts, kind, message,
                            input_tokens, output_tokens, cache_read_tokens,
                            requests, duration_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            trace_id,
                            t_idx,
                            ts_val,
                            norm_kind,
                            msg,
                            in_t,
                            out_t,
                            cache_t,
                            reqs,
                            dur_ms,
                        ),
                    )
                    ev_cost = ev.get("cost_usd")
                    if isinstance(ev_cost, (int, float)) and not isinstance(
                        ev_cost, bool
                    ):
                        cost = float(ev_cost)
                    else:
                        cost = (
                            estimate_cost_usd(
                                model_spec,
                                in_t,
                                out_t,
                                cache_t,
                                cache_write_tokens=cw_t,
                                cache_write_1h_tokens=cw_1h_t,
                            )
                            if model_spec and (in_t or out_t)
                            else None
                        )
                    if norm_kind == "budget_exceeded":
                        conn.execute(
                            """
                            INSERT INTO budget_events (
                                trace_id, turn_index, ts, kind, scope, dimension,
                                spent, limit_val, percent, message, model_spec
                            ) VALUES (?, ?, ?, 'exceeded', '', '', ?, 0.0, 100.0, ?, ?)
                            """,
                            (
                                trace_id,
                                t_idx,
                                ts_val,
                                float(cost or 0.0),
                                msg,
                                model_spec,
                            ),
                        )
                    conn.execute(
                        """
                        UPDATE turns
                        SET ts_end = ?, status = 'error',
                            input_tokens = CASE WHEN ? > 0 THEN ? ELSE input_tokens END,
                            output_tokens = CASE WHEN ? > 0 THEN ? ELSE output_tokens END,
                            cache_read_tokens = CASE WHEN ? > 0 THEN ? ELSE cache_read_tokens END,
                            cache_write_tokens = CASE WHEN ? > 0 THEN ? ELSE cache_write_tokens END,
                            cache_write_1h_tokens = CASE WHEN ? > 0 THEN ? ELSE cache_write_1h_tokens END,
                            cache_ttl = CASE WHEN ? != '' THEN ? ELSE cache_ttl END,
                            requests = CASE WHEN ? > 0 THEN ? ELSE requests END,
                            duration_ms = CASE WHEN ? > 0 THEN ? ELSE duration_ms END,
                            cost_usd = COALESCE(?, cost_usd)
                        WHERE trace_id = ? AND turn_index = ?
                        """,
                        (
                            ts_val,
                            in_t,
                            in_t,
                            out_t,
                            out_t,
                            cache_t,
                            cache_t,
                            cw_t,
                            cw_t,
                            cw_1h_t,
                            cw_1h_t,
                            ev_ttl,
                            ev_ttl,
                            reqs,
                            reqs,
                            dur_ms,
                            dur_ms,
                            cost,
                            trace_id,
                            t_idx,
                        ),
                    )
                    _mark_turn_steers_returned(
                        conn,
                        trace_id=trace_id,
                        turn_index=t_idx,
                        ts_val=ts_val,
                        reason="error",
                        raw_returned=ev.get("returned_messages"),
                        open_steers_by_id=open_steers_by_id,
                    )

            now_iso = _utc_now()
            conn.execute(
                """
                UPDATE traces
                SET rel_path = ?, surface = ?, session_id = ?, workspace = ?,
                    agent_name = ?, model_spec = ?,
                    started_at = ?, ended_at = ?,
                    file_size = ?, file_mtime = ?, byte_offset = ?,
                    first_line_sha256 = ?, line_count = ?, broken_lines = ?,
                    indexed_at = ?
                WHERE trace_id = ?
                """,
                (
                    rel_path,
                    surface,
                    session_id,
                    workspace,
                    agent_name,
                    model_spec,
                    started_at,
                    ended_at,
                    file_size,
                    file_mtime,
                    local_new_offset,
                    first_line_sha,
                    line_count,
                    broken_lines,
                    now_iso,
                    trace_id,
                ),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_updated_at', ?)",
                (now_iso,),
            )
            conn.execute("COMMIT")
            return True, local_reindexed, lines_added, broken_added, trace_id
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    return _run_with_lock_retry(_apply)


def _discover_trace_files(roots: list[Path]) -> list[tuple[Path, Path]]:
    """Return `(resolved_file, resolved_root)` pairs for all non-symlink `.jsonl` files."""
    seen: set[Path] = set()
    found: list[tuple[Path, Path]] = []
    for raw_root in roots:
        root = raw_root.expanduser().resolve()
        if not root.is_dir() or root.is_symlink():
            continue
        for p in sorted(root.rglob("*.jsonl")):
            if p.is_symlink():
                continue
            try:
                resolved = p.resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                continue
            if not resolved.is_file() or resolved in seen:
                continue
            seen.add(resolved)
            found.append((resolved, root))
    return found


def index_trace_file(
    trace_path: Path,
    *,
    db_path: Path | None = None,
    traces_root: Path | None = None,
    workspace_root: Path | None = None,
    run_checks: bool = True,
    default_workspace: Path | None = None,
) -> IndexStats:
    """Incrementally index a single trace file into the telemetry SQLite database."""
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    conn, rebuilt = _open_write_conn(target_db)
    try:
        was_idx, was_reidx, lines, broken, trace_id = _index_single_file_conn(
            conn,
            trace_path,
            source_root=traces_root,
            default_workspace=default_workspace,
        )
        _restrict_file_mode(target_db)
        indexed_ids = (trace_id,) if (was_idx and trace_id is not None) else ()
    finally:
        conn.close()

    if run_checks and indexed_ids:
        try:
            from maverick_harness.telemetry.checks import ensure_issues_current

            ensure_issues_current(
                target_db,
                workspace_root=workspace_root,
                force_all=rebuilt,
                trace_ids=indexed_ids,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Trace checks skipped for %s: %s", trace_path, exc)

    return IndexStats(
        db_path=target_db,
        files_scanned=1,
        files_indexed=1 if was_idx else 0,
        files_skipped=0 if was_idx else 1,
        files_reindexed=1 if was_reidx else 0,
        files_deleted=0,
        lines_indexed=lines,
        broken_lines=broken,
        schema_rebuilt=rebuilt,
        indexed_trace_ids=indexed_ids,
    )


def index_trace_file_safe(
    trace_path: Path | None,
    *,
    db_path: Path | None = None,
    traces_root: Path | None = None,
    workspace_root: Path | None = None,
) -> None:
    """Non-fatal wrapper for turn-end automatic indexing; logs errors and never raises."""
    if trace_path is None:
        return
    try:
        index_trace_file(
            trace_path,
            db_path=db_path,
            traces_root=traces_root,
            workspace_root=workspace_root,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Telemetry indexing skipped for %s: %s", trace_path, exc)


def refresh_index(
    *,
    db_path: Path | None = None,
    traces_dir: Path | None = None,
    extra_paths: list[Path] | None = None,
    force_rebuild: bool = False,
    workspace_root: Path | None = None,
    run_checks: bool = True,
) -> IndexStats:
    """Incrementally refresh the telemetry DB across traces_dir (and optional extra_paths).

    Prunes rows for deleted trace files under the scanned roots.
    """
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    roots: list[Path] = []
    primary = (traces_dir or default_traces_dir()).expanduser().resolve()
    roots.append(primary)
    for ep in extra_paths or []:
        ep_resolved = ep.expanduser().resolve()
        if ep_resolved not in roots:
            roots.append(ep_resolved)

    conn, rebuilt = _open_write_conn(target_db)
    indexed_ids: list[int] = []
    try:
        root_strs = {str(r) for r in roots}
        files_deleted = 0

        if force_rebuild:

            def _wipe() -> None:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute("DELETE FROM traces")
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_updated_at', ?)",
                        (_utc_now(),),
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

            _run_with_lock_retry(_wipe)
        else:
            # Prune deleted files under the scanned roots
            existing_rows = conn.execute(
                "SELECT trace_id, file_path, source_root FROM traces"
            ).fetchall()
            to_delete: list[int] = []
            for row in existing_rows:
                fpath = Path(str(row["file_path"]))
                sroot = str(row["source_root"])
                if sroot in root_strs and not fpath.is_file():
                    to_delete.append(int(row["trace_id"]))
            if to_delete:

                def _prune() -> None:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        conn.executemany(
                            "DELETE FROM traces WHERE trace_id = ?",
                            [(tid,) for tid in to_delete],
                        )
                        conn.execute(
                            "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_updated_at', ?)",
                            (_utc_now(),),
                        )
                        conn.execute("COMMIT")
                    except BaseException:
                        conn.execute("ROLLBACK")
                        raise

                _run_with_lock_retry(_prune)
                files_deleted = len(to_delete)

        discovered = _discover_trace_files(roots)
        files_indexed = 0
        files_skipped = 0
        files_reindexed = 0
        lines_indexed = 0
        broken_lines = 0

        for fpath, root in discovered:
            was_idx, was_reidx, lines, broken, tid = _index_single_file_conn(
                conn, fpath, source_root=root, force_rebuild=force_rebuild
            )
            if was_idx:
                files_indexed += 1
                if tid is not None:
                    indexed_ids.append(tid)
            else:
                files_skipped += 1
            if was_reidx:
                files_reindexed += 1
            lines_indexed += lines
            broken_lines += broken

        _restrict_file_mode(target_db)
    finally:
        conn.close()

    if run_checks:
        try:
            from maverick_harness.telemetry.checks import ensure_issues_current

            ensure_issues_current(
                target_db,
                workspace_root=workspace_root,
                force_all=force_rebuild or rebuilt,
                trace_ids=indexed_ids,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Trace checks skipped during refresh: %s", exc)

    return IndexStats(
        db_path=target_db,
        files_scanned=len(discovered),
        files_indexed=files_indexed,
        files_skipped=files_skipped,
        files_reindexed=files_reindexed,
        files_deleted=files_deleted,
        lines_indexed=lines_indexed,
        broken_lines=broken_lines,
        schema_rebuilt=rebuilt,
        indexed_trace_ids=tuple(indexed_ids),
    )


def rebuild_index(
    *,
    db_path: Path | None = None,
    traces_dir: Path | None = None,
    extra_paths: list[Path] | None = None,
    workspace_root: Path | None = None,
    run_checks: bool = True,
) -> IndexStats:
    """Drop all indexed rows and re-index every trace file from scratch."""
    return refresh_index(
        db_path=db_path,
        traces_dir=traces_dir,
        extra_paths=extra_paths,
        force_rebuild=True,
        workspace_root=workspace_root,
        run_checks=run_checks,
    )


def get_telemetry_status(db_path: Path | None = None) -> TelemetryStatus:
    """Return index path, size, last update timestamp, and trace/turn/tool counts."""
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if not target_db.is_file():
        return TelemetryStatus(
            db_path=target_db,
            exists=False,
            size_bytes=0,
            last_updated_at="",
            trace_count=0,
            turn_count=0,
            tool_call_count=0,
            broken_lines=0,
        )
    size_bytes = target_db.stat().st_size
    try:
        conn = sqlite3.connect(
            f"file:{quote(str(target_db))}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        conn.row_factory = sqlite3.Row
        try:
            meta_row = conn.execute(
                "SELECT value FROM meta WHERE key = 'last_updated_at'"
            ).fetchone()
            last_updated = str(meta_row["value"]) if meta_row is not None else ""
            tr_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(broken_lines), 0) AS broken FROM traces"
            ).fetchone()
            tu_row = conn.execute("SELECT COUNT(*) AS cnt FROM turns").fetchone()
            tc_row = conn.execute("SELECT COUNT(*) AS cnt FROM tool_calls").fetchone()
            return TelemetryStatus(
                db_path=target_db,
                exists=True,
                size_bytes=size_bytes,
                last_updated_at=last_updated,
                trace_count=int(tr_row["cnt"]) if tr_row else 0,
                turn_count=int(tu_row["cnt"]) if tu_row else 0,
                tool_call_count=int(tc_row["cnt"]) if tc_row else 0,
                broken_lines=int(tr_row["broken"]) if tr_row else 0,
            )
        finally:
            conn.close()
    except sqlite3.Error:
        return TelemetryStatus(
            db_path=target_db,
            exists=True,
            size_bytes=size_bytes,
            last_updated_at="",
            trace_count=0,
            turn_count=0,
            tool_call_count=0,
            broken_lines=0,
        )


def get_session_usage_totals(
    surface: str,
    session_id: str,
    *,
    db_path: Path | None = None,
    traces_dir: Path | None = None,
    refresh: bool = False,
) -> tuple[float, int, bool, str | None]:
    """Query cumulative ``(cost_usd, billable_tokens, has_priced, warning)`` for a session.

    Reads from the M32 telemetry index so session totals survive resume across
    TUI, Web UI, and Zed without introducing a separate database. If the index
    is missing, returns zeros cleanly; if the index is corrupt or unreadable,
    returns zeros plus a warning so the caller falls back to its running total.
    """
    if not session_id:
        return 0.0, 0, False, None
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if refresh:
        try:
            refresh_index(db_path=target_db, traces_dir=traces_dir, run_checks=False)
        except (sqlite3.Error, OSError) as exc:
            return (
                0.0,
                0,
                False,
                f"Telemetry index unreadable ({exc}); falling back to in-process session totals.",
            )
    if not target_db.is_file():
        return 0.0, 0, False, None
    try:
        conn = sqlite3.connect(
            f"file:{quote(str(target_db))}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        conn.row_factory = sqlite3.Row
        try:
            if surface:
                row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN cost_usd IS NOT NULL THEN cost_usd ELSE 0.0 END), 0.0) AS total_cost,
                        COALESCE(SUM(
                            (CASE WHEN input_tokens > cache_read_tokens THEN input_tokens - cache_read_tokens ELSE 0 END)
                            + output_tokens
                        ), 0) AS total_tokens,
                        SUM(CASE WHEN cost_usd IS NOT NULL THEN 1 ELSE 0 END) AS priced_turns
                    FROM turns
                    WHERE surface = ? AND session_id = ?
                    """,
                    (surface, session_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN cost_usd IS NOT NULL THEN cost_usd ELSE 0.0 END), 0.0) AS total_cost,
                        COALESCE(SUM(
                            (CASE WHEN input_tokens > cache_read_tokens THEN input_tokens - cache_read_tokens ELSE 0 END)
                            + output_tokens
                        ), 0) AS total_tokens,
                        SUM(CASE WHEN cost_usd IS NOT NULL THEN 1 ELSE 0 END) AS priced_turns
                    FROM turns
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
            if row is None:
                return 0.0, 0, False, None
            total_cost = float(row["total_cost"] or 0.0)
            total_tokens = int(row["total_tokens"] or 0)
            has_priced = int(row["priced_turns"] or 0) > 0
            return total_cost, total_tokens, has_priced, None
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        return (
            0.0,
            0,
            False,
            f"Telemetry index unreadable ({exc}); falling back to in-process session totals.",
        )


def list_unpriced_models_seen(db_path: Path | None = None) -> list[str]:
    """Return distinct non-local model specs seen in telemetry with no price entry."""
    from maverick_harness.agent.pricing import is_local_model, load_price_table

    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if not target_db.is_file():
        return []
    table = load_price_table()
    try:
        conn = sqlite3.connect(
            f"file:{quote(str(target_db))}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        try:
            rows = conn.execute(
                "SELECT DISTINCT model_spec FROM turns WHERE model_spec != '' ORDER BY model_spec"
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return []
    unpriced: list[str] = []
    for (spec,) in rows:
        s = str(spec or "").strip()
        if not s or is_local_model(s):
            continue
        if table.lookup(s) is None:
            unpriced.append(s)
    return unpriced
