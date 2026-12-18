"""Data-driven trace checks ("issues") loaded from TOML and evaluated over telemetry.db (M13)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import tempfile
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


def _parse_checks_file(
    path: Path,
    source: CheckSource,
    merged: dict[str, CheckSpec],
    errors: list[CheckLoadError],
) -> None:
    file_label = str(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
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

        # Validate optional/required fields depending on whether this is a shorthand disable override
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
                sql_stmt = validate_select_sql(sql_val)
            except UnsafeQueryError as exc:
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
        loaded_files=loaded_files,
    )


def _execute_check_sql(
    db_path: Path,
    check: CheckSpec,
    *,
    trace_id: int | None = None,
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
            # First inspect output columns via LIMIT 0 so missing required columns are caught
            # immediately even when a check matches 0 rows or filters by trace_id.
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


def evaluate_checks_for_trace(
    db_path: Path,
    trace_id: int,
    *,
    workspace_root: Path | None = None,
    loaded: LoadedChecks | None = None,
    per_check_timeout: float = DEFAULT_CHECK_TIMEOUT_SECONDS,
    total_budget_seconds: float | None = None,
) -> CheckRunResult:
    """Recompute issues strictly for a single `trace_id` without modifying other traces."""
    target_db = db_path.expanduser().resolve()
    checks_bundle = loaded or load_checks(workspace_root=workspace_root)
    warnings: list[str] = list(checks_bundle.warnings)
    detected: list[IssueRecord] = []
    checks_run = 0
    checks_skipped = len(checks_bundle.errors)
    budget_exceeded = False

    deadline = (
        (time.monotonic() + total_budget_seconds)
        if total_budget_seconds is not None
        else None
    )

    for chk in checks_bundle.active_checks:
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
                trace_id=trace_id,
                timeout_seconds=effective_timeout,
            )
            checks_run += 1
            detected.extend(rows)
        except (QueryTimeoutError, UnsafeQueryError, InvalidCheckQueryError) as exc:
            checks_skipped += 1
            msg = f"{chk.source_path or chk.source}: {exc}"
            warnings.append(msg)
            _log_warning_once(msg)
            if (
                isinstance(exc, QueryTimeoutError)
                and deadline is not None
                and time.monotonic() >= deadline
            ):
                budget_exceeded = True
        except Exception as exc:  # noqa: BLE001
            checks_skipped += 1
            msg = f"{chk.source_path or chk.source}: check '{chk.id}' failed: {exc}"
            warnings.append(msg)
            _log_warning_once(msg)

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
) -> CheckRunResult:
    """Recompute issues across every trace in `telemetry.db` and record the active fingerprint."""
    target_db = db_path.expanduser().resolve()
    checks_bundle = loaded or load_checks(workspace_root=workspace_root)
    warnings: list[str] = list(checks_bundle.warnings)
    detected: list[IssueRecord] = []
    checks_run = 0
    checks_skipped = len(checks_bundle.errors)

    # Ensure schema exists before querying read-only
    init_conn, _rebuilt = _open_write_conn(target_db)
    try:
        valid_trace_ids = {
            int(r["trace_id"])
            for r in init_conn.execute("SELECT trace_id FROM traces").fetchall()
        }
    finally:
        init_conn.close()

    if valid_trace_ids:
        for chk in checks_bundle.active_checks:
            try:
                rows = _execute_check_sql(
                    target_db,
                    chk,
                    trace_id=None,
                    timeout_seconds=per_check_timeout,
                )
                checks_run += 1
                detected.extend(r for r in rows if r.trace_id in valid_trace_ids)
            except (QueryTimeoutError, UnsafeQueryError, InvalidCheckQueryError) as exc:
                checks_skipped += 1
                msg = f"{chk.source_path or chk.source}: {exc}"
                warnings.append(msg)
                _log_warning_once(msg)
            except Exception as exc:  # noqa: BLE001
                checks_skipped += 1
                msg = f"{chk.source_path or chk.source}: check '{chk.id}' failed: {exc}"
                warnings.append(msg)
                _log_warning_once(msg)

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
                    (checks_bundle.fingerprint,),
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
        fingerprint=checks_bundle.fingerprint,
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
    """Keep stored issues in sync with both trace updates and check definition changes.

    - If `force_all` is True or the stored `checks_fingerprint` differs from active checks,
      recomputes every trace in the database.
    - Otherwise, if `trace_ids` are provided, recomputes only those traces.
    - Otherwise, does nothing (already up to date).
    """
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    checks_bundle = loaded or load_checks(workspace_root=workspace_root)

    conn, _rebuilt = _open_write_conn(target_db)
    try:
        fp_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'checks_fingerprint'"
        ).fetchone()
        stored_fp = str(fp_row["value"]) if fp_row is not None else ""
    finally:
        conn.close()

    if force_all or stored_fp != checks_bundle.fingerprint:
        return recompute_all_issues(
            target_db,
            workspace_root=workspace_root,
            loaded=checks_bundle,
            per_check_timeout=per_check_timeout,
        )

    if not trace_ids:
        return CheckRunResult(
            issues_written=0,
            traces_checked=0,
            full_recompute=False,
            fingerprint=checks_bundle.fingerprint,
            checks_run=0,
            checks_skipped=len(checks_bundle.errors),
            warnings=list(checks_bundle.warnings),
            budget_exceeded=False,
            issues=[],
        )

    all_issues: list[IssueRecord] = []
    total_written = 0
    all_warnings: list[str] = list(checks_bundle.warnings)
    checks_run = 0
    checks_skipped = len(checks_bundle.errors)
    for tid in dict.fromkeys(int(t) for t in trace_ids):
        res = evaluate_checks_for_trace(
            target_db,
            tid,
            workspace_root=workspace_root,
            loaded=checks_bundle,
            per_check_timeout=per_check_timeout,
        )
        total_written += res.issues_written
        checks_run += res.checks_run
        checks_skipped = max(checks_skipped, res.checks_skipped)
        for w in res.warnings:
            if w not in all_warnings:
                all_warnings.append(w)
        all_issues.extend(res.issues)

    return CheckRunResult(
        issues_written=total_written,
        traces_checked=len(set(trace_ids)),
        full_recompute=False,
        fingerprint=checks_bundle.fingerprint,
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
            trace_path, db_path=target_db, traces_root=traces_root, run_checks=False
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
            resolved, db_path=tmp_db, traces_root=resolved.parent, run_checks=False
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
    if not events:
        return []
    with tempfile.TemporaryDirectory(prefix="mel_checks_ev_") as tmp:
        fname = Path(trace_label).name or "trace.jsonl"
        if not fname.endswith(".jsonl"):
            fname += ".jsonl"
        tmp_trace = Path(tmp) / fname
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
