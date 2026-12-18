"""Read-only SQL query execution and schema inspection for telemetry.db (M32 Phase 1)."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from maverick_harness.telemetry.store import default_telemetry_db_path

MAX_QUERY_ROWS = 1_000
MAX_QUERY_VALUE_BYTES = 10_000_000
DEFAULT_QUERY_TIMEOUT_SECONDS = 10.0

# Strict allowlist of read-only SQLite scalar/aggregate/JSON/date functions
_ALLOWED_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Aggregates
        "count",
        "sum",
        "total",
        "avg",
        "min",
        "max",
        "group_concat",
        # Core scalar & math
        "abs",
        "round",
        "coalesce",
        "ifnull",
        "nullif",
        "iif",
        "typeof",
        "length",
        "octet_length",
        "char",
        "unicode",
        "lower",
        "upper",
        "trim",
        "ltrim",
        "rtrim",
        "substr",
        "substring",
        "instr",
        "replace",
        "printf",
        "format",
        "hex",
        "quote",
        "sign",
        "like",
        "glob",
        "likelihood",
        "likely",
        "unlikely",
        "ceil",
        "ceiling",
        "floor",
        "trunc",
        "mod",
        "pow",
        "power",
        "sqrt",
        "log",
        "log10",
        "log2",
        "exp",
        # Date & time
        "date",
        "time",
        "datetime",
        "julianday",
        "unixepoch",
        "strftime",
        "timediff",
        # JSON read functions
        "json",
        "json_array_length",
        "json_error_position",
        "json_extract",
        "json_type",
        "json_valid",
        "json_quote",
        "json_group_array",
        "json_group_object",
        "json_each",
        "json_tree",
    }
)

_LEADING_COMMENT_RE = re.compile(r"^(?:\s|--[^\n]*\n|/\*.*?\*/)+", re.DOTALL)


class UnsafeQueryError(ValueError):
    """Raised when a SQL statement is not a single read-only SELECT query."""


class QueryTimeoutError(TimeoutError):
    """Raised when a telemetry SQL query exceeds the time limit."""


@dataclass(frozen=True)
class QueryResult:
    """Tabular result of a read-only telemetry SQL query."""

    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    elapsed_ms: int


def _strip_leading_comments(sql: str) -> str:
    return _LEADING_COMMENT_RE.sub("", sql).strip()


def _validate_single_select(sql: str) -> str:
    cleaned = _strip_leading_comments(sql)
    if not cleaned:
        raise UnsafeQueryError("SQL query is empty.")
    # Allow at most one optional trailing semicolon
    body = cleaned.rstrip(";").strip()
    if not body:
        raise UnsafeQueryError("SQL query is empty.")

    # Reject multi-statement strings (semicolon outside quotes)
    in_single = False
    in_double = False
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < len(body) and body[i + 1] == "'":
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            if in_double and i + 1 < len(body) and body[i + 1] == '"':
                i += 2
                continue
            in_double = not in_double
        elif ch == ";" and not in_single and not in_double:
            raise UnsafeQueryError("Multiple SQL statements are not allowed.")
        i += 1

    first_word = re.split(r"\s+", body, maxsplit=1)[0].upper()
    if first_word not in {"SELECT", "WITH"}:
        raise UnsafeQueryError(
            f"Only read-only SELECT queries are allowed (got '{first_word}')."
        )
    return body


def _authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    _db_name: str | None,
    _trigger_name: str | None,
) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        # Block reading internal sqlite_master? Allow sqlite_master for schema introspection;
        # all tables in telemetry.db are safe read-only telemetry tables.
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:
        func_name = (arg2 or arg1 or "").strip().lower()
        if func_name in _ALLOWED_SQL_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if hasattr(sqlite3, "SQLITE_RECURSIVE") and action == sqlite3.SQLITE_RECURSIVE:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def validate_select_sql(sql: str) -> str:
    """Validate that `sql` is a single read-only SELECT/WITH statement."""
    return _validate_single_select(sql)


def run_readonly_query(
    sql: str,
    *,
    db_path: Path | None = None,
    params: tuple[Any, ...] = (),
    limit: int = MAX_QUERY_ROWS,
    timeout_seconds: float = DEFAULT_QUERY_TIMEOUT_SECONDS,
) -> QueryResult:
    """Execute a single read-only SELECT query with row and time limits."""
    statement = _validate_single_select(sql)
    effective_limit = min(max(1, int(limit)), MAX_QUERY_ROWS)
    effective_timeout = max(0.01, float(timeout_seconds))

    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if not target_db.is_file():
        raise FileNotFoundError(
            f"Telemetry index not found at {target_db}. Run a turn or `mel telemetry rebuild` first."
        )

    uri = f"file:{quote(str(target_db))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=min(5.0, effective_timeout))
    try:
        if hasattr(conn, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_QUERY_VALUE_BYTES)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        t0 = time.monotonic()
        deadline = t0 + effective_timeout
        timed_out = False

        def _progress() -> int:
            nonlocal timed_out
            if time.monotonic() >= deadline:
                timed_out = True
                return 1
            return 0

        conn.set_progress_handler(_progress, 1_000)
        try:
            cur = conn.execute(statement, params)
            columns = [desc[0] for desc in (cur.description or [])]
            fetched = cur.fetchmany(effective_limit + 1)
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                raise QueryTimeoutError(
                    f"Query exceeded the {effective_timeout:g}s time limit."
                ) from exc
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(
                    f"Query blocked by read-only policy: {exc}"
                ) from exc
            raise
        except sqlite3.DatabaseError as exc:
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(
                    f"Query blocked by read-only policy: {exc}"
                ) from exc
            raise

        truncated = len(fetched) > effective_limit
        rows = [list(r) for r in fetched[:effective_limit]]
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return QueryResult(
            columns=columns,
            rows=rows,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )
    finally:
        conn.close()


def describe_schema(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return the list of user tables and their columns in telemetry.db."""
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if not target_db.is_file():
        return []
    uri = f"file:{quote(str(target_db))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON")
        tables = [
            str(r["name"])
            for r in conn.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name ASC
                """
            ).fetchall()
        ]
        result: list[dict[str, Any]] = []
        for tbl in tables:
            cols = [
                {
                    "name": str(c["name"]),
                    "type": str(c["type"]),
                    "notnull": bool(c["notnull"]),
                    "pk": bool(c["pk"]),
                }
                for c in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            ]
            row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            result.append({"table": tbl, "row_count": row_count, "columns": cols})
        return result
    finally:
        conn.close()
