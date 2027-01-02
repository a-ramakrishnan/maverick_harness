"""Data-driven trace checks ("issues") loaded from TOML and evaluated over telemetry.db (M13)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import tempfile
import threading
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from maverick_harness.context.compaction import redact_secrets, redact_structure
from maverick_harness.telemetry.query import (
    MAX_QUERY_VALUE_BYTES,
    QueryTimeoutError,
    UnsafeQueryError,
    _authorizer,
    validate_select_sql,
)
from maverick_harness.telemetry.store import (
    _SCHEMA_SQL,
    _normalize_workspace_str,
    _open_write_conn,
    _restrict_file_mode,
    _run_with_lock_retry,
    default_telemetry_db_path,
    index_trace_file,
)

logger = logging.getLogger(__name__)

CheckSource = Literal["builtin", "user", "project"]
CheckSeverity = Literal["info", "warn", "error"]

VALID_SEVERITIES: tuple[CheckSeverity, ...] = ("info", "warn", "error")
SEVERITY_RANK: dict[str, int] = {"error": 0, "warn": 1, "info": 2}
REQUIRED_RESULT_COLUMNS: tuple[str, ...] = ("trace_id", "turn_index", "detail")

DEFAULT_CHECK_TIMEOUT_SECONDS = 2.0
TURN_CHECKS_BUDGET_SECONDS = 0.5
MAX_ISSUES_PER_CHECK = 10_000

_SAFE_CHECK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_REPORTED_BROKEN_WARNINGS: set[str] = set()
_TIMED_OUT_CHECKS: dict[tuple[str, str], str] = {}
_TIMED_OUT_LOCK = threading.Lock()
_SCHEMA_PROBE_LOCK = threading.Lock()
_SCHEMA_PROBE_CONN: sqlite3.Connection | None = None


class InvalidCheckQueryError(ValueError):
    """Raised when a check's SQL does not satisfy required column or read-only contracts."""


@dataclass(frozen=True)
class CheckSpec:
    """One trace check loaded from built-in, user, or project checks.toml."""

    id: str
    title: str
    severity: CheckSeverity
    description: str
    sql: str
    enabled: bool = True
    source: CheckSource = "builtin"
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "severity": self.severity,
            "description": self.description,
            "sql": self.sql,
            "enabled": self.enabled,
            "source": self.source,
            "source_path": self.source_path,
        }


@dataclass(frozen=True)
class CheckLoadError:
    """Validation or parse error for a checks.toml file or individual check entry."""

    file_path: str
    check_id: str
    source: CheckSource
    message: str

    def format(self) -> str:
        if self.check_id:
            return f"{self.file_path}: check '{self.check_id}': {self.message}"
        return f"{self.file_path}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "check_id": self.check_id,
            "source": self.source,
            "message": self.message,
            "formatted": self.format(),
        }


@dataclass(frozen=True)
class LoadedChecks:
    """Merged set of checks across built-in, user, and project layers."""

    checks: list[CheckSpec]
    active_checks: list[CheckSpec]
    errors: list[CheckLoadError]
    fingerprint: str
    shared_fingerprint: str = ""
    loaded_files: list[str] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        return [e.format() for e in self.errors]

    def get(self, check_id: str) -> CheckSpec | None:
        for c in self.checks:
            if c.id == check_id:
                return c
        return None

    def counts_by_source(self) -> dict[str, int]:
        counts = {"builtin": 0, "user": 0, "project": 0}
        for c in self.active_checks:
            counts[c.source] = counts.get(c.source, 0) + 1
        return counts


@dataclass(frozen=True)
class IssueRecord:
    """One detected issue row stored in or queried from telemetry.db."""

    check_id: str
    title: str
    severity: CheckSeverity
    trace_id: int
    turn_index: int
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)
    source: CheckSource = "builtin"
    detected_at: str = ""
    rel_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "title": self.title,
            "severity": self.severity,
            "trace_id": self.trace_id,
            "turn_index": self.turn_index,
            "detail": self.detail,
            "evidence": self.evidence,
            "source": self.source,
            "detected_at": self.detected_at,
            "rel_path": self.rel_path,
        }


@dataclass(frozen=True)
class CheckRunResult:
    """Outcome of running trace checks on one trace or the entire telemetry database."""

    issues_written: int
    traces_checked: int
    full_recompute: bool
    fingerprint: str
    checks_run: int
    checks_skipped: int
    warnings: list[str] = field(default_factory=list)
    budget_exceeded: bool = False
    issues: list[IssueRecord] = field(default_factory=list)


def default_builtin_checks_path() -> Path:
    """Return the built-in checks.toml shipped inside maverick_harness.telemetry."""
    return Path(__file__).with_name("checks.toml")


def default_user_checks_path() -> Path:
    """Return the user-level checks file path (~/.maverick/checks.toml)."""
    return Path.home() / ".maverick" / "checks.toml"


def project_checks_path(workspace_root: Path | None) -> Path | None:
    """Return `<workspace_root>/.maverick/checks.toml` when workspace_root is provided."""
    if workspace_root is None:
        return None
    return workspace_root.expanduser().resolve() / ".maverick" / "checks.toml"


def _log_warning_once(msg: str) -> None:
    if msg not in _REPORTED_BROKEN_WARNINGS:
        _REPORTED_BROKEN_WARNINGS.add(msg)
        logger.warning("%s", msg)


def _compute_checks_fingerprint(active_checks: Sequence[CheckSpec]) -> str:
    payload = [
        [c.id, c.title, c.severity, c.description, c.sql, c.source]
        for c in sorted(active_checks, key=lambda item: item.id)
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_content_sha256(path_str: str) -> str:
    if not path_str:
        return ""
    try:
        data = Path(path_str).read_bytes()
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()


def _get_schema_probe_conn() -> sqlite3.Connection:
    global _SCHEMA_PROBE_CONN
    if _SCHEMA_PROBE_CONN is None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.executescript(_SCHEMA_SQL)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        _SCHEMA_PROBE_CONN = conn
    return _SCHEMA_PROBE_CONN


def _validate_check_sql_at_load(check_id: str, sql: str) -> str:
    """Validate syntax, read-only authorizer rules (blocked functions), and required columns."""
    stmt = validate_select_sql(sql)
    with _SCHEMA_PROBE_LOCK:
        conn = _get_schema_probe_conn()
        try:
            cur = conn.execute(f"SELECT * FROM ({stmt}) AS _chk LIMIT 0")
            columns = [desc[0] for desc in (cur.description or [])]
        except sqlite3.OperationalError as exc:
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(f"blocked by read-only policy: {exc}") from exc
            raise InvalidCheckQueryError(f"SQL error: {exc}") from exc
        except sqlite3.DatabaseError as exc:
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(f"blocked by read-only policy: {exc}") from exc
            raise InvalidCheckQueryError(f"SQL error: {exc}") from exc

    col_lower = {c.lower() for c in columns}
    missing = [req for req in REQUIRED_RESULT_COLUMNS if req not in col_lower]
    if missing:
        raise InvalidCheckQueryError(
            f"missing required column(s): {', '.join(missing)} "
            f"(got columns: {', '.join(columns) or 'none'})"
        )
    return stmt


def _load_timed_out_map(db_path: Path) -> dict[tuple[str, str], str]:
    result: dict[tuple[str, str], str] = {}
    with _TIMED_OUT_LOCK:
        result.update(_TIMED_OUT_CHECKS)
    if not db_path.is_file():
        return result
    try:
        uri = f"file:{quote(str(db_path))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'timed_out_checks'"
            ).fetchone()
            if row is not None and row[0]:
                parsed = json.loads(str(row[0]))
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if isinstance(k, str) and "::" in k and isinstance(v, str):
                            src_path, cid = k.rsplit("::", 1)
                            result[(src_path, cid)] = v
        finally:
            conn.close()
    except (sqlite3.Error, ValueError):
        pass
    return result


def _save_timed_out_entries(
    db_path: Path,
    updates: dict[tuple[str, str], str],
    removals: set[tuple[str, str]],
) -> None:
    if not updates and not removals:
        return
    with _TIMED_OUT_LOCK:
        for key in removals:
            _TIMED_OUT_CHECKS.pop(key, None)
        _TIMED_OUT_CHECKS.update(updates)

    try:
        conn, _rebuilt = _open_write_conn(db_path)
        try:

            def _persist() -> None:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT value FROM meta WHERE key = 'timed_out_checks'"
                    ).fetchone()
                    existing: dict[str, str] = {}
                    if row is not None and row[0]:
                        try:
                            parsed = json.loads(str(row[0]))
                            if isinstance(parsed, dict):
                                existing = {str(k): str(v) for k, v in parsed.items()}
                        except ValueError:
                            existing = {}
                    for src_path, cid in removals:
                        existing.pop(f"{src_path}::{cid}", None)
                    for (src_path, cid), sha in updates.items():
                        existing[f"{src_path}::{cid}"] = sha
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('timed_out_checks', ?)",
                        (json.dumps(existing, sort_keys=True),),
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

            _run_with_lock_retry(_persist)
        finally:
            conn.close()
    except sqlite3.Error:
        pass


def _parse_checks_file(
    path: Path,
    source: CheckSource,
    merged: dict[str, CheckSpec],
    errors: list[CheckLoadError],
) -> None:
    file_label = str(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        err = CheckLoadError(
            file_path=file_label,
            check_id="",
            source=source,
            message=f"could not read file: {exc}",
        )
        errors.append(err)
        _log_warning_once(err.format())
        return

    try:
        doc = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        err = CheckLoadError(
            file_path=file_label,
            check_id="",
            source=source,
            message=f"invalid TOML: {exc}",
        )
        errors.append(err)
        _log_warning_once(err.format())
        return

    if not isinstance(doc, dict):
        err = CheckLoadError(
            file_path=file_label,
            check_id="",
            source=source,
            message="root TOML document must be a table.",
        )
        errors.append(err)
        _log_warning_once(err.format())
        return

    raw_checks = doc.get("checks")
    if raw_checks is None:
        return
    if not isinstance(raw_checks, list):
        err = CheckLoadError(
            file_path=file_label,
            check_id="",
            source=source,
            message="'checks' must be an array of tables ([[checks]]).",
        )
        errors.append(err)
        _log_warning_once(err.format())
        return

    seen_in_file: set[str] = set()

    for idx, entry in enumerate(raw_checks):
        if not isinstance(entry, dict):
            err = CheckLoadError(
                file_path=file_label,
                check_id=f"#{idx + 1}",
                source=source,
                message="check entry must be a TOML table.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        raw_id = entry.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            err = CheckLoadError(
                file_path=file_label,
                check_id=f"#{idx + 1}",
                source=source,
                message="missing required field 'id'.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue
        cid = raw_id.strip()
        if not _SAFE_CHECK_ID_RE.match(cid):
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="invalid check id (use 1-64 characters from [A-Za-z0-9._-]).",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        if cid in seen_in_file:
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="duplicate check id in the same file.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue
        seen_in_file.add(cid)

        raw_enabled = entry.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="field 'enabled' must be a boolean (true or false).",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        existing = merged.get(cid)
        is_disable_override = (not raw_enabled) and (existing is not None)

        title_val = entry.get("title")
        if title_val is None and is_disable_override and existing is not None:
            title = existing.title
        elif isinstance(title_val, str) and title_val.strip():
            title = title_val.strip()
        else:
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="missing required field 'title'.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        sev_val = entry.get("severity")
        if sev_val is None and is_disable_override and existing is not None:
            severity: CheckSeverity = existing.severity
        elif isinstance(sev_val, str) and sev_val.strip().lower() in VALID_SEVERITIES:
            severity = sev_val.strip().lower()  # type: ignore[assignment]
        elif sev_val is None:
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="missing required field 'severity'.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue
        else:
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message=f"invalid severity '{sev_val}' (expected one of: info, warn, error).",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        desc_val = entry.get("description")
        if desc_val is None and is_disable_override and existing is not None:
            description = existing.description
        elif isinstance(desc_val, str) and desc_val.strip():
            description = desc_val.strip()
        else:
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="missing required field 'description'.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        sql_val = entry.get("sql")
        if sql_val is None and is_disable_override and existing is not None:
            sql_stmt = existing.sql
        elif isinstance(sql_val, str) and sql_val.strip():
            try:
                sql_stmt = _validate_check_sql_at_load(cid, sql_val)
            except (UnsafeQueryError, InvalidCheckQueryError) as exc:
                err = CheckLoadError(
                    file_path=file_label,
                    check_id=cid,
                    source=source,
                    message=f"invalid SQL: {exc}",
                )
                errors.append(err)
                _log_warning_once(err.format())
                continue
        else:
            err = CheckLoadError(
                file_path=file_label,
                check_id=cid,
                source=source,
                message="missing required field 'sql'.",
            )
            errors.append(err)
            _log_warning_once(err.format())
            continue

        merged[cid] = CheckSpec(
            id=cid,
            title=title,
            severity=severity,
            description=description,
            sql=sql_stmt,
            enabled=raw_enabled,
            source=source,
            source_path=file_label,
        )


def load_checks(
    *,
    workspace_root: Path | None = None,
    builtin_path: Path | None = None,
    user_path: Path | None = None,
    project_path: Path | None = None,
    include_user: bool = True,
    include_project: bool = True,
) -> LoadedChecks:
    """Load, validate, and merge trace checks from built-in, user, and project TOML files."""
    merged: dict[str, CheckSpec] = {}
    errors: list[CheckLoadError] = []
    loaded_files: list[str] = []

    b_path = builtin_path or default_builtin_checks_path()
    if b_path.is_file():
        loaded_files.append(str(b_path))
        _parse_checks_file(b_path, "builtin", merged, errors)

    if include_user:
        u_path = user_path or default_user_checks_path()
        if u_path.is_file():
            loaded_files.append(str(u_path))
            _parse_checks_file(u_path, "user", merged, errors)

    # Shared fingerprint covers built-in + user checks ONLY (excludes project checks
    # so switching folders never triggers a full recompute across other repos).
    shared_fp = _compute_checks_fingerprint([c for c in merged.values() if c.enabled])

    if include_project:
        p_path = (
            project_path
            if project_path is not None
            else project_checks_path(workspace_root)
        )
        if p_path is not None and p_path.is_file():
            loaded_files.append(str(p_path))
            _parse_checks_file(p_path, "project", merged, errors)

    all_checks = list(merged.values())
    active = [c for c in all_checks if c.enabled]
    fp = _compute_checks_fingerprint(active)
    return LoadedChecks(
        checks=all_checks,
        active_checks=active,
        errors=errors,
        fingerprint=fp,
        shared_fingerprint=shared_fp,
        loaded_files=loaded_files,
    )


def _execute_check_sql(
    db_path: Path,
    check: CheckSpec,
    *,
    trace_id: int | None = None,
    trace_ids: Sequence[int] | None = None,
    timeout_seconds: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
    max_rows: int = MAX_ISSUES_PER_CHECK,
) -> list[IssueRecord]:
    """Run one check's read-only SELECT through the M32 query sandbox and validate columns."""
    stmt = validate_select_sql(check.sql)
    effective_timeout = max(0.005, float(timeout_seconds))
    target_db = db_path.expanduser().resolve()

    uri = f"file:{quote(str(target_db))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=min(5.0, effective_timeout))
    try:
        if hasattr(conn, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_QUERY_VALUE_BYTES)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)

        deadline = time.monotonic() + effective_timeout
        timed_out = False

        def _progress() -> int:
            nonlocal timed_out
            if time.monotonic() >= deadline:
                timed_out = True
                return 1
            return 0

        conn.set_progress_handler(_progress, 1_000)

        try:
            probe_cur = conn.execute(f"SELECT * FROM ({stmt}) AS _chk LIMIT 0")
            columns = [desc[0] for desc in (probe_cur.description or [])]
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                raise QueryTimeoutError(
                    f"check '{check.id}' exceeded the {effective_timeout:g}s time limit."
                ) from exc
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(
                    f"check '{check.id}' blocked by read-only policy: {exc}"
                ) from exc
            raise InvalidCheckQueryError(
                f"check '{check.id}' SQL error: {exc}"
            ) from exc
        except sqlite3.DatabaseError as exc:
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(
                    f"check '{check.id}' blocked by read-only policy: {exc}"
                ) from exc
            raise InvalidCheckQueryError(
                f"check '{check.id}' SQL error: {exc}"
            ) from exc

        col_lower_map = {col.lower(): idx for idx, col in enumerate(columns)}
        missing_cols = [
            req for req in REQUIRED_RESULT_COLUMNS if req not in col_lower_map
        ]
        if missing_cols:
            raise InvalidCheckQueryError(
                f"check '{check.id}' missing required column(s): {', '.join(missing_cols)} "
                f"(got columns: {', '.join(columns) or 'none'})."
            )

        trace_col_name = columns[col_lower_map["trace_id"]]
        safe_trace_col = '"' + trace_col_name.replace('"', '""') + '"'

        try:
            if trace_id is not None:
                cur = conn.execute(
                    f"SELECT * FROM ({stmt}) AS _chk WHERE _chk.{safe_trace_col} = ?",
                    (int(trace_id),),
                )
            elif trace_ids is not None:
                uniq_ids = [int(t) for t in dict.fromkeys(trace_ids)]
                if not uniq_ids:
                    return []
                placeholders = ", ".join("?" for _ in uniq_ids)
                cur = conn.execute(
                    f"SELECT * FROM ({stmt}) AS _chk WHERE _chk.{safe_trace_col} IN ({placeholders})",
                    tuple(uniq_ids),
                )
            else:
                cur = conn.execute(stmt)
            rows = cur.fetchmany(max_rows)
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                raise QueryTimeoutError(
                    f"check '{check.id}' exceeded the {effective_timeout:g}s time limit."
                ) from exc
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(
                    f"check '{check.id}' blocked by read-only policy: {exc}"
                ) from exc
            raise InvalidCheckQueryError(
                f"check '{check.id}' SQL error: {exc}"
            ) from exc
        except sqlite3.DatabaseError as exc:
            if "not authorized" in str(exc).lower():
                raise UnsafeQueryError(
                    f"check '{check.id}' blocked by read-only policy: {exc}"
                ) from exc
            raise InvalidCheckQueryError(
                f"check '{check.id}' SQL error: {exc}"
            ) from exc

        now_iso = datetime.now(UTC).isoformat()
        idx_trace = col_lower_map["trace_id"]
        idx_turn = col_lower_map["turn_index"]
        idx_detail = col_lower_map["detail"]
        core_indices = {idx_trace, idx_turn, idx_detail}

        results: list[IssueRecord] = []
        for row in rows:
            raw_tid = row[idx_trace]
            if raw_tid is None:
                continue
            try:
                row_tid = int(raw_tid)
            except (TypeError, ValueError):
                continue
            raw_turn = row[idx_turn]
            try:
                row_turn = int(raw_turn) if raw_turn is not None else 0
            except (TypeError, ValueError):
                row_turn = 0
            detail_text = redact_secrets(
                str(row[idx_detail]) if row[idx_detail] is not None else ""
            )
            evidence: dict[str, Any] = {}
            for ci, col_name in enumerate(columns):
                if ci in core_indices:
                    continue
                val = row[ci]
                if isinstance(val, (bytes, bytearray)):
                    val = val.decode("utf-8", errors="replace")
                evidence[col_name] = val
            redacted_evidence = redact_structure(evidence)
            results.append(
                IssueRecord(
                    check_id=check.id,
                    title=check.title,
                    severity=check.severity,
                    trace_id=row_tid,
                    turn_index=row_turn,
                    detail=detail_text,
                    evidence=(
                        redacted_evidence if isinstance(redacted_evidence, dict) else {}
                    ),
                    source=check.source,
                    detected_at=now_iso,
                )
            )
        return results
    finally:
        conn.close()


def _serialize_evidence(evidence: dict[str, Any]) -> str:
    try:
        return redact_secrets(json.dumps(evidence, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError):
        return "{}"


def _lookup_trace_workspace(db_path: Path, trace_id: int) -> str:
    if not db_path.is_file():
        return ""
    uri = f"file:{quote(str(db_path))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    try:
        row = conn.execute(
            "SELECT workspace FROM traces WHERE trace_id = ?", (int(trace_id),)
        ).fetchone()
        return _normalize_workspace_str(row[0]) if row and row[0] else ""
    except sqlite3.Error:
        return ""
    finally:
        conn.close()


def _project_fp_meta_key(workspace: str) -> str:
    return f"project_checks_fp:{workspace}"


def _run_bundle_for_trace_ids(
    target_db: Path,
    checks_bundle: LoadedChecks,
    target_trace_ids: Sequence[int],
    *,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
    total_budget_seconds: float | None = None,
    skip_timed_out: bool = True,
) -> tuple[list[IssueRecord], int, int, list[str], bool]:
    """Execute `checks_bundle` over `target_trace_ids` with timeouts and F54 timeout-skip cache."""
    warnings: list[str] = list(checks_bundle.warnings)
    detected: list[IssueRecord] = []
    checks_run = 0
    checks_skipped = len(checks_bundle.errors)
    budget_exceeded = False

    timed_out_map = _load_timed_out_map(target_db) if skip_timed_out else {}
    timed_out_updates: dict[tuple[str, str], str] = {}
    timed_out_removals: set[tuple[str, str]] = set()

    deadline = (
        (time.monotonic() + total_budget_seconds)
        if total_budget_seconds is not None
        else None
    )
    single_tid = target_trace_ids[0] if len(target_trace_ids) == 1 else None
    batch_tids = None if single_tid is not None else list(target_trace_ids)

    for chk in checks_bundle.active_checks:
        cache_key = (chk.source_path, chk.id)
        if skip_timed_out and chk.source_path and cache_key in timed_out_map:
            current_sha = _file_content_sha256(chk.source_path)
            if current_sha and current_sha == timed_out_map[cache_key]:
                checks_skipped += 1
                msg = (
                    f"{chk.source_path}: check '{chk.id}' previously timed out; "
                    "skipping until the checks file changes."
                )
                warnings.append(msg)
                _log_warning_once(msg)
                continue
            timed_out_removals.add(cache_key)

        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.005:
                budget_exceeded = True
                checks_skipped += 1
                msg = (
                    f"Trace check budget ({total_budget_seconds:g}s) exceeded; "
                    f"skipping remaining check '{chk.id}'."
                )
                warnings.append(msg)
                logger.warning("%s", msg)
                continue
            effective_timeout = min(per_check_timeout, remaining)
        else:
            effective_timeout = per_check_timeout

        try:
            rows = _execute_check_sql(
                target_db,
                chk,
                trace_id=single_tid,
                trace_ids=batch_tids,
                timeout_seconds=effective_timeout,
            )
            checks_run += 1
            detected.extend(rows)
        except QueryTimeoutError as exc:
            checks_skipped += 1
            msg = f"{chk.source_path or chk.source}: {exc}"
            warnings.append(msg)
            _log_warning_once(msg)
            if chk.source_path:
                cur_sha = _file_content_sha256(chk.source_path)
                if cur_sha:
                    timed_out_updates[cache_key] = cur_sha
                    timed_out_removals.discard(cache_key)
            if deadline is not None and time.monotonic() >= deadline:
                budget_exceeded = True
        except (UnsafeQueryError, InvalidCheckQueryError) as exc:
            checks_skipped += 1
            msg = f"{chk.source_path or chk.source}: {exc}"
            warnings.append(msg)
            _log_warning_once(msg)
        except Exception as exc:  # noqa: BLE001
            checks_skipped += 1
            msg = f"{chk.source_path or chk.source}: check '{chk.id}' failed: {exc}"
            warnings.append(msg)
            _log_warning_once(msg)

    _save_timed_out_entries(target_db, timed_out_updates, timed_out_removals)
    return detected, checks_run, checks_skipped, warnings, budget_exceeded


def evaluate_checks_for_trace(
    db_path: Path,
    trace_id: int,
    *,
    workspace_root: Path | None = None,
    loaded: LoadedChecks | None = None,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
    total_budget_seconds: float | None = None,
    skip_timed_out: bool = True,
) -> CheckRunResult:
    """Recompute issues strictly for a single `trace_id` using its own workspace's project checks."""
    target_db = db_path.expanduser().resolve()
    trace_ws = _lookup_trace_workspace(target_db, trace_id)
    if loaded is not None:
        checks_bundle = loaded
    elif trace_ws:
        checks_bundle = load_checks(workspace_root=Path(trace_ws), include_project=True)
    else:
        # Legacy trace without a recorded workspace: never leak another repo's project checks
        checks_bundle = load_checks(include_project=False)

    detected, checks_run, checks_skipped, warnings, budget_exceeded = (
        _run_bundle_for_trace_ids(
            target_db,
            checks_bundle,
            [int(trace_id)],
            per_check_timeout=per_check_timeout,
            total_budget_seconds=total_budget_seconds,
            skip_timed_out=skip_timed_out,
        )
    )

    # Atomically replace only this trace's issues
    conn, _rebuilt = _open_write_conn(target_db)
    try:

        def _write() -> int:
            conn.execute("BEGIN IMMEDIATE")
            try:
                exists = conn.execute(
                    "SELECT 1 FROM traces WHERE trace_id = ?", (int(trace_id),)
                ).fetchone()
                if exists is None:
                    conn.execute("COMMIT")
                    return 0
                conn.execute("DELETE FROM issues WHERE trace_id = ?", (int(trace_id),))
                for iss in detected:
                    if iss.trace_id != int(trace_id):
                        continue
                    conn.execute(
                        """
                        INSERT INTO issues (
                            trace_id, turn_index, check_id, title, severity,
                            detail, evidence_json, source, detected_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            iss.trace_id,
                            iss.turn_index,
                            iss.check_id,
                            iss.title,
                            iss.severity,
                            iss.detail,
                            _serialize_evidence(iss.evidence),
                            iss.source,
                            iss.detected_at,
                        ),
                    )
                conn.execute("COMMIT")
                return len([i for i in detected if i.trace_id == int(trace_id)])
            except BaseException:
                conn.execute("ROLLBACK")
                raise

        written = _run_with_lock_retry(_write)
        _restrict_file_mode(target_db)
    finally:
        conn.close()

    return CheckRunResult(
        issues_written=written,
        traces_checked=1,
        full_recompute=False,
        fingerprint=checks_bundle.fingerprint,
        checks_run=checks_run,
        checks_skipped=checks_skipped,
        warnings=warnings,
        budget_exceeded=budget_exceeded,
        issues=[i for i in detected if i.trace_id == int(trace_id)],
    )


def recompute_all_issues(
    db_path: Path,
    *,
    workspace_root: Path | None = None,
    loaded: LoadedChecks | None = None,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
    skip_timed_out: bool = False,
) -> CheckRunResult:
    """Recompute issues across every trace in `telemetry.db`, scoping project checks per workspace."""
    target_db = db_path.expanduser().resolve()
    shared_bundle = loaded if loaded is not None else load_checks(include_project=False)
    shared_fp = shared_bundle.shared_fingerprint or shared_bundle.fingerprint

    # Ensure schema exists and group traces by recorded workspace
    init_conn, _rebuilt = _open_write_conn(target_db)
    try:
        trace_rows = init_conn.execute(
            "SELECT trace_id, workspace FROM traces"
        ).fetchall()
    finally:
        init_conn.close()

    valid_trace_ids = {int(r["trace_id"]) for r in trace_rows}
    traces_by_ws: dict[str, list[int]] = {}
    for r in trace_rows:
        ws_str = _normalize_workspace_str(r["workspace"])
        traces_by_ws.setdefault(ws_str, []).append(int(r["trace_id"]))

    warnings: list[str] = list(shared_bundle.warnings)
    detected: list[IssueRecord] = []
    checks_run = 0
    checks_skipped = len(shared_bundle.errors)
    project_fp_updates: dict[str, str] = {}

    if loaded is not None:
        # Caller supplied an explicit bundle (e.g. isolated single-file eval or custom test bundle):
        # run it on all traces in the DB, keeping project checks scoped if workspace_root is given
        # and traces belong to distinct workspaces.
        norm_ws = _normalize_workspace_str(workspace_root)
        if (
            norm_ws
            and any(ws and ws != norm_ws for ws in traces_by_ws)
            and any(c.source == "project" for c in loaded.active_checks)
        ):
            own_ids = traces_by_ws.get(norm_ws, [])
            other_ids = [
                tid
                for ws, tids in traces_by_ws.items()
                if ws != norm_ws
                for tid in tids
            ]
            if own_ids:
                d_own, r_own, s_own, w_own, _ = _run_bundle_for_trace_ids(
                    target_db,
                    loaded,
                    own_ids,
                    per_check_timeout=per_check_timeout,
                    skip_timed_out=skip_timed_out,
                )
                detected.extend(i for i in d_own if i.trace_id in valid_trace_ids)
                checks_run += r_own
                checks_skipped = max(checks_skipped, s_own)
                for w in w_own:
                    if w not in warnings:
                        warnings.append(w)
                project_fp_updates[norm_ws] = loaded.fingerprint
            if other_ids:
                no_proj_bundle = LoadedChecks(
                    checks=[c for c in loaded.checks if c.source != "project"],
                    active_checks=[
                        c for c in loaded.active_checks if c.source != "project"
                    ],
                    errors=[],
                    fingerprint=shared_fp,
                    shared_fingerprint=shared_fp,
                )
                d_oth, r_oth, s_oth, w_oth, _ = _run_bundle_for_trace_ids(
                    target_db,
                    no_proj_bundle,
                    other_ids,
                    per_check_timeout=per_check_timeout,
                    skip_timed_out=skip_timed_out,
                )
                detected.extend(i for i in d_oth if i.trace_id in valid_trace_ids)
                checks_run += r_oth
                checks_skipped += s_oth
                for w in w_oth:
                    if w not in warnings:
                        warnings.append(w)
        elif valid_trace_ids:
            d_all, r_all, s_all, w_all, _ = _run_bundle_for_trace_ids(
                target_db,
                loaded,
                list(valid_trace_ids),
                per_check_timeout=per_check_timeout,
                skip_timed_out=skip_timed_out,
            )
            detected.extend(i for i in d_all if i.trace_id in valid_trace_ids)
            checks_run += r_all
            checks_skipped = s_all
            warnings = w_all
            if norm_ws:
                project_fp_updates[norm_ws] = loaded.fingerprint
    elif valid_trace_ids:
        # Group traces into:
        #   - traces with no workspace or a workspace without .maverick/checks.toml -> shared_bundle
        #   - each workspace with its own .maverick/checks.toml -> scoped load_checks(workspace_root=ws)
        shared_only_ids: list[int] = []
        ws_with_project_checks: dict[str, list[int]] = {}
        for ws_str, tids in traces_by_ws.items():
            if ws_str:
                pfile = project_checks_path(Path(ws_str))
                if pfile is not None and pfile.is_file():
                    ws_with_project_checks[ws_str] = tids
                    continue
            shared_only_ids.extend(tids)

        if shared_only_ids:
            d_sh, r_sh, s_sh, w_sh, _ = _run_bundle_for_trace_ids(
                target_db,
                shared_bundle,
                shared_only_ids,
                per_check_timeout=per_check_timeout,
                skip_timed_out=skip_timed_out,
            )
            detected.extend(i for i in d_sh if i.trace_id in valid_trace_ids)
            checks_run += r_sh
            checks_skipped = max(checks_skipped, s_sh)
            for w in w_sh:
                if w not in warnings:
                    warnings.append(w)

        for ws_str, tids in ws_with_project_checks.items():
            ws_bundle = load_checks(workspace_root=Path(ws_str), include_project=True)
            d_ws, r_ws, s_ws, w_ws, _ = _run_bundle_for_trace_ids(
                target_db,
                ws_bundle,
                tids,
                per_check_timeout=per_check_timeout,
                skip_timed_out=skip_timed_out,
            )
            detected.extend(i for i in d_ws if i.trace_id in valid_trace_ids)
            checks_run += r_ws
            checks_skipped += max(0, s_ws - len(shared_bundle.errors))
            for w in w_ws:
                if w not in warnings:
                    warnings.append(w)
            project_fp_updates[ws_str] = ws_bundle.fingerprint

        # Also record fingerprint for the caller's workspace_root so subsequent
        # calls from the same folder know it is already up to date.
        norm_caller_ws = _normalize_workspace_str(workspace_root)
        if norm_caller_ws and norm_caller_ws not in project_fp_updates:
            caller_bundle = load_checks(
                workspace_root=Path(norm_caller_ws), include_project=True
            )
            project_fp_updates[norm_caller_ws] = caller_bundle.fingerprint
            for w in caller_bundle.warnings:
                if w not in warnings:
                    warnings.append(w)

    conn, _rebuilt = _open_write_conn(target_db)
    try:

        def _write_all() -> tuple[int, int]:
            conn.execute("BEGIN IMMEDIATE")
            try:
                current_ids = {
                    int(r["trace_id"])
                    for r in conn.execute("SELECT trace_id FROM traces").fetchall()
                }
                conn.execute("DELETE FROM issues")
                inserted = 0
                for iss in detected:
                    if iss.trace_id not in current_ids:
                        continue
                    conn.execute(
                        """
                        INSERT INTO issues (
                            trace_id, turn_index, check_id, title, severity,
                            detail, evidence_json, source, detected_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            iss.trace_id,
                            iss.turn_index,
                            iss.check_id,
                            iss.title,
                            iss.severity,
                            iss.detail,
                            _serialize_evidence(iss.evidence),
                            iss.source,
                            iss.detected_at,
                        ),
                    )
                    inserted += 1
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('checks_fingerprint', ?)",
                    (shared_fp,),
                )
                for ws_str, p_fp in project_fp_updates.items():
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                        (_project_fp_meta_key(ws_str), p_fp),
                    )
                conn.execute("COMMIT")
                return inserted, len(current_ids)
            except BaseException:
                conn.execute("ROLLBACK")
                raise

        written, total_traces = _run_with_lock_retry(_write_all)
        _restrict_file_mode(target_db)
    finally:
        conn.close()

    return CheckRunResult(
        issues_written=written,
        traces_checked=total_traces,
        full_recompute=True,
        fingerprint=shared_fp,
        checks_run=checks_run,
        checks_skipped=checks_skipped,
        warnings=warnings,
        budget_exceeded=False,
        issues=detected,
    )


def ensure_issues_current(
    db_path: Path | None = None,
    *,
    workspace_root: Path | None = None,
    loaded: LoadedChecks | None = None,
    force_all: bool = False,
    trace_ids: Sequence[int] | None = None,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
) -> CheckRunResult:
    """Keep stored issues in sync with trace updates, shared checks, and per-repo project checks.

    - Shared fingerprint (`meta['checks_fingerprint']`) hashes ONLY built-in + user checks,
      so switching directories never triggers a full recompute or wipes another repo's issues.
    - Each repo's project checks are tracked under `meta['project_checks_fp:<workspace>']`
      and applied strictly to traces recorded from that workspace.
    """
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    shared_bundle = loaded if loaded is not None else load_checks(include_project=False)
    shared_fp = shared_bundle.shared_fingerprint or shared_bundle.fingerprint

    conn, _rebuilt = _open_write_conn(target_db)
    try:
        fp_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'checks_fingerprint'"
        ).fetchone()
        stored_shared_fp = str(fp_row["value"]) if fp_row is not None else ""
    finally:
        conn.close()

    if force_all or stored_shared_fp != shared_fp:
        return recompute_all_issues(
            target_db,
            workspace_root=workspace_root,
            loaded=loaded,
            per_check_timeout=per_check_timeout,
        )

    # Shared (builtin + user) checks are unchanged. Check if the current workspace's
    # project checks changed; if so, recompute ONLY traces belonging to that workspace.
    pending_tids: list[int] = list(dict.fromkeys(int(t) for t in (trace_ids or ())))
    all_warnings: list[str] = list(shared_bundle.warnings)
    checks_skipped = len(shared_bundle.errors)
    proj_fp_to_save: tuple[str, str] | None = None

    norm_ws = _normalize_workspace_str(workspace_root)
    if norm_ws:
        ws_bundle = (
            loaded
            if loaded is not None
            else load_checks(workspace_root=Path(norm_ws), include_project=True)
        )
        for w in ws_bundle.warnings:
            if w not in all_warnings:
                all_warnings.append(w)
        checks_skipped = max(checks_skipped, len(ws_bundle.errors))

        conn_ws, _ = _open_write_conn(target_db)
        try:
            pf_row = conn_ws.execute(
                "SELECT value FROM meta WHERE key = ?",
                (_project_fp_meta_key(norm_ws),),
            ).fetchone()
            stored_ws_fp = str(pf_row["value"]) if pf_row is not None else ""
            if stored_ws_fp != ws_bundle.fingerprint:
                ws_trace_rows = conn_ws.execute(
                    "SELECT trace_id FROM traces WHERE workspace = ?", (norm_ws,)
                ).fetchall()
                for tr in ws_trace_rows:
                    tid = int(tr["trace_id"])
                    if tid not in pending_tids:
                        pending_tids.append(tid)
                proj_fp_to_save = (_project_fp_meta_key(norm_ws), ws_bundle.fingerprint)
        finally:
            conn_ws.close()

    if not pending_tids:
        if proj_fp_to_save is not None:
            conn_m, _ = _open_write_conn(target_db)
            try:
                conn_m.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    proj_fp_to_save,
                )
                conn_m.commit()
            finally:
                conn_m.close()
        return CheckRunResult(
            issues_written=0,
            traces_checked=0,
            full_recompute=False,
            fingerprint=shared_fp,
            checks_run=0,
            checks_skipped=checks_skipped,
            warnings=all_warnings,
            budget_exceeded=False,
            issues=[],
        )

    all_issues: list[IssueRecord] = []
    total_written = 0
    checks_run = 0
    for tid in pending_tids:
        res = evaluate_checks_for_trace(
            target_db,
            tid,
            workspace_root=workspace_root,
            loaded=loaded,
            per_check_timeout=per_check_timeout,
            skip_timed_out=False,
        )
        total_written += res.issues_written
        checks_run += res.checks_run
        checks_skipped = max(checks_skipped, res.checks_skipped)
        for w in res.warnings:
            if w not in all_warnings:
                all_warnings.append(w)
        all_issues.extend(res.issues)

    if proj_fp_to_save is not None:
        conn_m, _ = _open_write_conn(target_db)
        try:
            conn_m.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                proj_fp_to_save,
            )
            conn_m.commit()
        finally:
            conn_m.close()

    return CheckRunResult(
        issues_written=total_written,
        traces_checked=len(pending_tids),
        full_recompute=False,
        fingerprint=shared_fp,
        checks_run=checks_run,
        checks_skipped=checks_skipped,
        warnings=all_warnings,
        budget_exceeded=False,
        issues=all_issues,
    )


def _lookup_trace_and_latest_turn(
    db_path: Path, trace_path: Path
) -> tuple[int | None, int]:
    resolved_db = db_path.expanduser().resolve()
    resolved_trace = trace_path.expanduser().resolve()
    if not resolved_db.is_file():
        return None, 0
    uri = f"file:{quote(str(resolved_db))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT trace_id FROM traces WHERE file_path = ?", (str(resolved_trace),)
        ).fetchone()
        if row is None:
            return None, 0
        tid = int(row["trace_id"])
        trow = conn.execute(
            "SELECT COALESCE(MAX(turn_index), 0) AS mx FROM turns WHERE trace_id = ?",
            (tid,),
        ).fetchone()
        latest_turn = int(trow["mx"]) if trow is not None else 0
        return tid, latest_turn
    finally:
        conn.close()


def index_and_check_trace_safe(
    trace_path: Path | None,
    *,
    db_path: Path | None = None,
    traces_root: Path | None = None,
    workspace_root: Path | None = None,
    budget_seconds: float = TURN_CHECKS_BUDGET_SECONDS,
) -> list[IssueRecord]:
    """Index a trace file and run checks on it within the turn-end time budget.

    Never raises. Returns issues detected for the latest turn in `trace_path`.
    """
    if trace_path is None:
        return []
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    try:
        index_trace_file(
            trace_path,
            db_path=target_db,
            traces_root=traces_root,
            run_checks=False,
            default_workspace=workspace_root,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Telemetry indexing skipped for %s: %s", trace_path, exc)
        return []

    try:
        trace_id, latest_turn = _lookup_trace_and_latest_turn(target_db, trace_path)
        if trace_id is None:
            return []
        res = evaluate_checks_for_trace(
            target_db,
            trace_id,
            workspace_root=workspace_root,
            total_budget_seconds=budget_seconds,
            skip_timed_out=True,
        )
        if latest_turn > 0:
            turn_issues = [i for i in res.issues if i.turn_index == latest_turn]
        else:
            turn_issues = list(res.issues)
        turn_issues.sort(key=lambda i: (SEVERITY_RANK.get(i.severity, 9), i.check_id))
        return turn_issues
    except Exception as exc:  # noqa: BLE001
        logger.warning("Trace checks skipped for %s: %s", trace_path, exc)
        return []


def format_turn_issues_note(issues: Sequence[IssueRecord]) -> str | None:
    """Format a compact one-line end-of-turn note for warn/error issues only (omits info)."""
    notable = [i for i in issues if i.severity in ("error", "warn")]
    if not notable:
        return None
    notable.sort(key=lambda i: (SEVERITY_RANK.get(i.severity, 9), i.check_id))
    if len(notable) == 1:
        iss = notable[0]
        detail = iss.detail.replace("\n", " ").strip()
        if len(detail) > 100:
            detail = detail[:97] + "..."
        src = " [project]" if iss.source == "project" else ""
        suffix = f" — {detail}" if detail else ""
        return f"Checks ({iss.severity}): {iss.check_id}{src}{suffix}"

    err_n = sum(1 for i in notable if i.severity == "error")
    warn_n = sum(1 for i in notable if i.severity == "warn")
    count_parts: list[str] = []
    if err_n:
        count_parts.append(f"{err_n} error" + ("s" if err_n != 1 else ""))
    if warn_n:
        count_parts.append(f"{warn_n} warn")
    unique_ids: list[str] = []
    for i in notable:
        label = f"{i.check_id} [project]" if i.source == "project" else i.check_id
        if label not in unique_ids:
            unique_ids.append(label)
    shown_ids = ", ".join(unique_ids[:4])
    if len(unique_ids) > 4:
        shown_ids += f" (+{len(unique_ids) - 4} more)"
    return f"Checks: {', '.join(count_parts)} ({shown_ids})"


def evaluate_checks_on_trace_file(
    trace_path: Path,
    *,
    workspace_root: Path | None = None,
    loaded: LoadedChecks | None = None,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
) -> list[IssueRecord]:
    """Evaluate active checks on a single JSONL trace file using an isolated temporary index."""
    resolved = trace_path.expanduser().resolve()
    if not resolved.is_file():
        return []
    checks_bundle = loaded or load_checks(workspace_root=workspace_root)
    with tempfile.TemporaryDirectory(prefix="mel_checks_") as tmp:
        tmp_db = Path(tmp) / "telemetry.db"
        index_trace_file(
            resolved,
            db_path=tmp_db,
            traces_root=resolved.parent,
            run_checks=False,
            default_workspace=workspace_root,
        )
        res = recompute_all_issues(
            tmp_db,
            workspace_root=workspace_root,
            loaded=checks_bundle,
            per_check_timeout=per_check_timeout,
        )
        issues = list(res.issues)
        issues.sort(
            key=lambda i: (SEVERITY_RANK.get(i.severity, 9), i.turn_index, i.check_id)
        )
        return issues


def evaluate_checks_on_events(
    events: Sequence[dict[str, Any]],
    *,
    trace_label: str = "trace.jsonl",
    workspace_root: Path | None = None,
    loaded: LoadedChecks | None = None,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
) -> list[IssueRecord]:
    """Evaluate active checks directly on a sequence of trace event dicts."""
    _ = trace_label  # reserved metadata; temp filename is always constant
    if not events:
        return []
    with tempfile.TemporaryDirectory(prefix="mel_checks_ev_") as tmp:
        tmp_trace = Path(tmp) / "trace.jsonl"
        lines = [json.dumps(ev, ensure_ascii=False) for ev in events]
        tmp_trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return evaluate_checks_on_trace_file(
            tmp_trace,
            workspace_root=workspace_root,
            loaded=loaded,
            per_check_timeout=per_check_timeout,
        )


def summarize_issue_counts(issues: Sequence[IssueRecord]) -> dict[str, int]:
    """Count issues by severity (`error`, `warn`, `info`)."""
    counts = {"error": 0, "warn": 0, "info": 0}
    for iss in issues:
        if iss.severity in counts:
            counts[iss.severity] += 1
    return counts


def query_trace_issue_summaries(
    db_path: Path | None = None,
) -> dict[str, dict[str, int]]:
    """Return `{file_path: {error, warn, info, total}}` and `{rel_path: ...}` from telemetry.db."""
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if not target_db.is_file():
        return {}
    try:
        uri = f"file:{quote(str(target_db))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT tr.file_path, tr.rel_path,
                       SUM(CASE WHEN i.severity = 'error' THEN 1 ELSE 0 END) AS error_cnt,
                       SUM(CASE WHEN i.severity = 'warn' THEN 1 ELSE 0 END) AS warn_cnt,
                       SUM(CASE WHEN i.severity = 'info' THEN 1 ELSE 0 END) AS info_cnt,
                       COUNT(*) AS total_cnt
                FROM issues i
                JOIN traces tr ON tr.trace_id = i.trace_id
                GROUP BY i.trace_id
                """
            ).fetchall()
            out: dict[str, dict[str, int]] = {}
            for r in rows:
                summary = {
                    "error": int(r["error_cnt"] or 0),
                    "warn": int(r["warn_cnt"] or 0),
                    "info": int(r["info_cnt"] or 0),
                    "total": int(r["total_cnt"] or 0),
                }
                out[str(r["file_path"])] = summary
                rel = str(r["rel_path"] or "")
                if rel:
                    out[rel] = summary
            return out
        finally:
            conn.close()
    except sqlite3.Error:
        return {}


def query_issues_for_trace(
    db_path: Path | None,
    trace_path: Path,
) -> list[dict[str, Any]]:
    """Return stored issue dicts for a specific trace file path from telemetry.db."""
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    if not target_db.is_file():
        return []
    resolved_trace = str(trace_path.expanduser().resolve())
    try:
        uri = f"file:{quote(str(target_db))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT i.id, i.check_id, i.title, i.severity, i.turn_index,
                       i.detail, i.evidence_json, i.source, i.detected_at,
                       tr.trace_id, tr.rel_path
                FROM issues i
                JOIN traces tr ON tr.trace_id = i.trace_id
                WHERE tr.file_path = ?
                ORDER BY
                    CASE i.severity WHEN 'error' THEN 0 WHEN 'warn' THEN 1 ELSE 2 END,
                    i.turn_index ASC,
                    i.check_id ASC
                """,
                (resolved_trace,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                try:
                    ev = json.loads(str(r["evidence_json"] or "{}"))
                except ValueError:
                    ev = {}
                out.append(
                    {
                        "id": int(r["id"]),
                        "check_id": str(r["check_id"]),
                        "title": str(r["title"]),
                        "severity": str(r["severity"]),
                        "turn_index": int(r["turn_index"]),
                        "detail": str(r["detail"]),
                        "evidence": ev if isinstance(ev, dict) else {},
                        "source": str(r["source"]),
                        "detected_at": str(r["detected_at"]),
                        "trace_id": int(r["trace_id"]),
                        "rel_path": str(r["rel_path"]),
                    }
                )
            return out
        finally:
            conn.close()
    except sqlite3.Error:
        return []
