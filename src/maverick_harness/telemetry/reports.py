"""Telemetry report queries over ~/.maverick/telemetry.db (M32 Phase 1)."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from maverick_harness.harness.timefmt import utc_iso_to_local_day
from maverick_harness.telemetry.store import (
    VALID_TELEMETRY_SURFACES,
    default_telemetry_db_path,
    get_telemetry_status,
)

REPORT_NAMES: tuple[str, ...] = (
    "overview",
    "tools",
    "shell",
    "approvals",
    "failures",
    "cost",
    "cache",
    "issues",
)

_DURATION_RE = re.compile(r"^(\d+)([dh])$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOCAL_MODEL_PREFIXES = ("ollama:", "lmstudio:")


@dataclass(frozen=True)
class ReportFilters:
    """Validated filters shared across all telemetry reports."""

    since: str = "30d"
    since_iso: str | None = None
    surface: str | None = None
    model: str | None = None
    include_evals: bool = False


def parse_since(since: str | None, *, now: datetime | None = None) -> str | None:
    """Validate and convert `--since` (`30d`, `24h`, `YYYY-MM-DD`, ISO timestamp, or `all`).

    Returns an ISO-8601 UTC cutoff string, or `None` when `since == 'all'`.
    Raises `ValueError` on invalid ranges/formats (surfaced as HTTP 422 in Web API).
    """
    raw = (since if since is not None else "30d").strip()
    if not raw:
        raise ValueError("Invalid 'since' range: value cannot be empty.")
    lower = raw.lower()
    if lower == "all":
        return None

    ref_now = now if now is not None else datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)

    m = _DURATION_RE.match(lower)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if amount <= 0 or amount > 36500:
            raise ValueError(
                f"Invalid 'since' range '{raw}': duration must be between 1 and 36500."
            )
        delta = timedelta(days=amount) if unit == "d" else timedelta(hours=amount)
        return (ref_now - delta).isoformat()

    if _ISO_DATE_RE.match(raw):
        try:
            # F186: treat a plain date as local midnight (DST-aware for that date),
            # then convert to UTC for comparing against stored UTC timestamps.
            dt = datetime.strptime(raw, "%Y-%m-%d").astimezone().astimezone(UTC)
        except ValueError as exc:
            raise ValueError(f"Invalid 'since' date '{raw}'.") from exc
        if dt > ref_now + timedelta(days=1):
            raise ValueError(f"Invalid 'since' date '{raw}': date is in the future.")
        return dt.isoformat()

    try:
        iso_raw = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(iso_raw)
        if dt.tzinfo is None:
            # F186: treat a timestamp without a zone as local time.
            dt = dt.astimezone()
        dt_utc = dt.astimezone(UTC)
        if dt_utc > ref_now + timedelta(days=1):
            raise ValueError(
                f"Invalid 'since' timestamp '{raw}': timestamp is in the future."
            )
        return dt_utc.isoformat()
    except ValueError as exc:
        raise ValueError(
            f"Invalid 'since' range '{raw}'. Use e.g. '7d', '30d', '24h', 'YYYY-MM-DD', or 'all'."
        ) from exc


def validate_filters(
    *,
    since: str = "30d",
    surface: str | None = None,
    model: str | None = None,
    include_evals: bool = False,
    now: datetime | None = None,
) -> ReportFilters:
    """Validate report filters, raising ValueError on bad ranges or surfaces."""
    since_iso = parse_since(since, now=now)
    norm_surface: str | None = None
    if surface is not None and surface.strip():
        s = surface.strip().lower()
        if s == "all":
            norm_surface = None
        elif s in VALID_TELEMETRY_SURFACES:
            norm_surface = s
        else:
            valid = ", ".join((*VALID_TELEMETRY_SURFACES, "all"))
            raise ValueError(f"Invalid surface '{surface}'. Must be one of: {valid}.")
    norm_model = model.strip() if model and model.strip() else None
    effective_include_evals = include_evals or (norm_surface == "eval")
    return ReportFilters(
        since=since.strip() if since else "30d",
        since_iso=since_iso,
        surface=norm_surface,
        model=norm_model,
        include_evals=effective_include_evals,
    )


def _open_ro_conn(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.expanduser().resolve()
    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _percentile(sorted_vals: list[int], pct: float) -> int | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return int(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return int(sorted_vals[lo])
    frac = rank - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _is_local_model(model_spec: str) -> bool:
    return (model_spec or "").strip().lower().startswith(_LOCAL_MODEL_PREFIXES)


def _trace_where(
    filters: ReportFilters,
    *,
    trace_alias: str = "tr",
    ts_expr: str | None = None,
    model_expr: str | None = None,
    surface_expr: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = ["1 = 1"]
    params: list[Any] = []
    s_col = surface_expr or f"{trace_alias}.surface"
    m_col = model_expr or f"{trace_alias}.model_spec"
    t_col = (
        ts_expr
        or f"COALESCE(NULLIF({trace_alias}.started_at, ''), {trace_alias}.indexed_at)"
    )

    if not filters.include_evals:
        clauses.append(f"{s_col} != 'eval'")
    if filters.surface is not None:
        clauses.append(f"{s_col} = ?")
        params.append(filters.surface)
    if filters.model is not None:
        clauses.append(f"LOWER({m_col}) LIKE ?")
        params.append(f"%{filters.model.lower()}%")
    if filters.since_iso is not None:
        clauses.append(f"{t_col} >= ?")
        params.append(filters.since_iso)
    return " AND ".join(clauses), params


def _report_meta(db_path: Path, filters: ReportFilters) -> dict[str, Any]:
    st = get_telemetry_status(db_path)
    return {
        "since": filters.since,
        "surface": filters.surface,
        "model": filters.model,
        "include_evals": filters.include_evals,
        "db_path": str(st.db_path),
        "last_updated_at": st.last_updated_at,
        "indexed_traces": st.trace_count,
        "indexed_turns": st.turn_count,
        "broken_lines": st.broken_lines,
    }


def _build_overview(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    tr_where, tr_params = _trace_where(filters)
    tu_where, tu_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
        model_expr="COALESCE(NULLIF(tu.model_spec, ''), tr.model_spec)",
        surface_expr="tu.surface",
    )
    tc_where, tc_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tc.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    er_where, er_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(e.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    cp_where, cp_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(c.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    vr_where, vr_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(v.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    rc_where, rc_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(r.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    st_where, st_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(st.ts_queued, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )

    tr_row = conn.execute(
        f"""
        SELECT COUNT(*) AS traces,
               COUNT(DISTINCT tr.session_id) AS sessions,
               COALESCE(SUM(tr.broken_lines), 0) AS broken_lines
        FROM traces tr
        WHERE {tr_where}
        """,
        tr_params,
    ).fetchone()
    tu_row = conn.execute(
        f"""
        SELECT COUNT(*) AS turns,
               COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
               COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
               COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
               SUM(tu.cost_usd) AS cost_usd
        FROM turns tu
        JOIN traces tr ON tr.trace_id = tu.trace_id
        WHERE {tu_where}
        """,
        tu_params,
    ).fetchone()
    tc_cnt = int(
        conn.execute(
            f"SELECT COUNT(*) FROM tool_calls tc JOIN traces tr ON tr.trace_id = tc.trace_id WHERE {tc_where}",
            tc_params,
        ).fetchone()[0]
    )
    er_cnt = int(
        conn.execute(
            f"SELECT COUNT(*) FROM errors e JOIN traces tr ON tr.trace_id = e.trace_id WHERE {er_where}",
            er_params,
        ).fetchone()[0]
    )
    cp_cnt = int(
        conn.execute(
            f"SELECT COUNT(*) FROM compactions c JOIN traces tr ON tr.trace_id = c.trace_id WHERE {cp_where}",
            cp_params,
        ).fetchone()[0]
    )
    vr_cnt = int(
        conn.execute(
            f"SELECT COUNT(*) FROM verify_runs v JOIN traces tr ON tr.trace_id = v.trace_id WHERE {vr_where}",
            vr_params,
        ).fetchone()[0]
    )
    rc_cnt = int(
        conn.execute(
            f"SELECT COUNT(*) FROM repeated_calls r JOIN traces tr ON tr.trace_id = r.trace_id WHERE {rc_where}",
            rc_params,
        ).fetchone()[0]
    )
    st_row = conn.execute(
        f"""
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN st.outcome = 'delivered' THEN 1 ELSE 0 END) AS delivered,
               SUM(CASE WHEN st.outcome = 'returned' THEN 1 ELSE 0 END) AS returned,
               AVG(CASE WHEN st.outcome = 'delivered' AND st.wait_ms IS NOT NULL THEN st.wait_ms END) AS avg_wait_ms
        FROM steers st
        JOIN traces tr ON tr.trace_id = st.trace_id
        WHERE {st_where}
        """,
        st_params,
    ).fetchone()
    steers_total = int(st_row["total"] or 0) if st_row else 0
    steers_delivered = int(st_row["delivered"] or 0) if st_row else 0
    steers_returned = int(st_row["returned"] or 0) if st_row else 0
    steers_avg_wait_ms = (
        round(float(st_row["avg_wait_ms"]))
        if st_row and st_row["avg_wait_ms"] is not None
        else None
    )

    # Aggregate daily breakdown
    days: dict[str, dict[str, Any]] = {}

    def _day_bucket(day: str) -> dict[str, Any]:
        if day not in days:
            days[day] = {
                "day": day,
                "runs": 0,
                "turns": 0,
                "tool_calls": 0,
                "errors": 0,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "output_tokens": 0,
                "cost_usd": None,
            }
        return days[day]

    for row in conn.execute(
        f"""
        SELECT COALESCE(NULLIF(tr.started_at, ''), tr.indexed_at) AS ts
        FROM traces tr
        WHERE {tr_where}
        """,
        tr_params,
    ).fetchall():
        d = utc_iso_to_local_day(row["ts"])
        _day_bucket(d)["runs"] += 1

    for row in conn.execute(
        f"""
        SELECT COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at) AS ts,
               COALESCE(tu.input_tokens, 0) AS input_tokens,
               COALESCE(tu.cache_read_tokens, 0) AS cache_read_tokens,
               COALESCE(tu.output_tokens, 0) AS output_tokens,
               tu.cost_usd AS cost_usd
        FROM turns tu
        JOIN traces tr ON tr.trace_id = tu.trace_id
        WHERE {tu_where}
        """,
        tu_params,
    ).fetchall():
        b = _day_bucket(utc_iso_to_local_day(row["ts"]))
        b["turns"] += 1
        b["input_tokens"] += int(row["input_tokens"])
        b["cache_read_tokens"] += int(row["cache_read_tokens"])
        b["output_tokens"] += int(row["output_tokens"])
        if row["cost_usd"] is not None:
            prev_cost = b["cost_usd"]
            b["cost_usd"] = round(
                (float(prev_cost) if prev_cost is not None else 0.0)
                + float(row["cost_usd"]),
                6,
            )

    for row in conn.execute(
        f"""
        SELECT COALESCE(NULLIF(tc.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at) AS ts
        FROM tool_calls tc
        JOIN traces tr ON tr.trace_id = tc.trace_id
        WHERE {tc_where}
        """,
        tc_params,
    ).fetchall():
        _day_bucket(utc_iso_to_local_day(row["ts"]))["tool_calls"] += 1

    for row in conn.execute(
        f"""
        SELECT COALESCE(NULLIF(e.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at) AS ts
        FROM errors e
        JOIN traces tr ON tr.trace_id = e.trace_id
        WHERE {er_where}
        """,
        er_params,
    ).fetchall():
        _day_bucket(utc_iso_to_local_day(row["ts"]))["errors"] += 1

    by_day = sorted(days.values(), key=lambda x: x["day"], reverse=True)

    recent_traces = [
        {
            "rel_path": str(row["rel_path"]),
            "surface": str(row["surface"]),
            "session_id": str(row["session_id"]),
            "agent_name": str(row["agent_name"]),
            "model_spec": str(row["model_spec"]),
            "started_at": str(row["started_at"]),
            "turns": int(row["turns"]),
            "tool_calls": int(row["tool_calls"]),
            "errors": int(row["errors"]),
        }
        for row in conn.execute(
            f"""
            SELECT tr.rel_path, tr.surface, tr.session_id, tr.agent_name,
                   tr.model_spec, tr.started_at,
                   (SELECT COUNT(*) FROM turns t WHERE t.trace_id = tr.trace_id) AS turns,
                   (SELECT COUNT(*) FROM tool_calls tc WHERE tc.trace_id = tr.trace_id) AS tool_calls,
                   (SELECT COUNT(*) FROM errors e WHERE e.trace_id = tr.trace_id) AS errors
            FROM traces tr
            WHERE {tr_where}
            ORDER BY COALESCE(NULLIF(tr.started_at, ''), tr.indexed_at) DESC
            LIMIT 25
            """,
            tr_params,
        ).fetchall()
    ]

    total_cost = (
        round(float(tu_row["cost_usd"]), 6)
        if tu_row and tu_row["cost_usd"] is not None
        else None
    )
    return {
        "summary": {
            "runs": int(tr_row["traces"]) if tr_row else 0,
            "sessions": int(tr_row["sessions"]) if tr_row else 0,
            "turns": int(tu_row["turns"]) if tu_row else 0,
            "tool_calls": tc_cnt,
            "errors": er_cnt,
            "compactions": cp_cnt,
            "verify_runs": vr_cnt,
            "repeated_calls": rc_cnt,
            "input_tokens": int(tu_row["input_tokens"]) if tu_row else 0,
            "cache_read_tokens": int(tu_row["cache_read_tokens"]) if tu_row else 0,
            "output_tokens": int(tu_row["output_tokens"]) if tu_row else 0,
            "cost_usd": total_cost,
            "broken_lines": int(tr_row["broken_lines"]) if tr_row else 0,
            "steers": {
                "total": steers_total,
                "delivered": steers_delivered,
                "returned": steers_returned,
                "avg_wait_ms": steers_avg_wait_ms,
            },
        },
        "by_day": by_day,
        "recent_traces": recent_traces,
    }


def _build_tools(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    tc_where, tc_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tc.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    rows = conn.execute(
        f"""
        SELECT tc.tool_name, tc.is_error, tc.duration_ms, tc.output_size_bytes,
               tr.rel_path, tc.ts_start
        FROM tool_calls tc
        JOIN traces tr ON tr.trace_id = tc.trace_id
        WHERE {tc_where}
        ORDER BY tc.ts_start DESC
        """,
        tc_params,
    ).fetchall()

    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = str(row["tool_name"])
        bucket = grouped.get(name)
        if bucket is None:
            bucket = {
                "tool_name": name,
                "calls": 0,
                "errors": 0,
                "durations": [],
                "total_output_bytes": 0,
                "sample_trace": str(row["rel_path"]),
            }
            grouped[name] = bucket
        bucket["calls"] += 1
        bucket["errors"] += int(row["is_error"] or 0)
        bucket["total_output_bytes"] += int(row["output_size_bytes"] or 0)
        if row["duration_ms"] is not None:
            bucket["durations"].append(int(row["duration_ms"]))

    tools_out: list[dict[str, Any]] = []
    for b in grouped.values():
        durs = sorted(b["durations"])
        calls = int(b["calls"])
        errs = int(b["errors"])
        tools_out.append(
            {
                "tool_name": b["tool_name"],
                "calls": calls,
                "errors": errs,
                "error_rate": round(errs / calls, 4) if calls > 0 else 0.0,
                "p50_duration_ms": _percentile(durs, 50),
                "p95_duration_ms": _percentile(durs, 95),
                "total_output_bytes": int(b["total_output_bytes"]),
                "sample_trace": b["sample_trace"],
            }
        )
    tools_out.sort(key=lambda x: (-x["calls"], x["tool_name"]))
    total_calls = sum(t["calls"] for t in tools_out)
    total_errors = sum(t["errors"] for t in tools_out)
    return {
        "summary": {
            "unique_tools": len(tools_out),
            "total_calls": total_calls,
            "total_errors": total_errors,
            "error_rate": round(total_errors / total_calls, 4)
            if total_calls > 0
            else 0.0,
        },
        "tools": tools_out,
    }


def _build_shell(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    tc_where, tc_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tc.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    rows = conn.execute(
        f"""
        SELECT sc.command_key, sc.raw_part, sc.tool_call_row_id,
               tc.shell_command, tc.is_error, tr.session_id,
               tr.rel_path, tc.ts_start
        FROM shell_commands sc
        JOIN tool_calls tc ON tc.id = sc.tool_call_row_id
        JOIN traces tr ON tr.trace_id = sc.trace_id
        WHERE {tc_where}
          AND sc.command_key != ''
        ORDER BY tc.ts_start DESC, sc.part_index ASC
        """,
        tc_params,
    ).fetchall()

    grouped: dict[str, dict[str, Any]] = {}
    distinct_calls: set[int] = set()
    for row in rows:
        distinct_calls.add(int(row["tool_call_row_id"]))
        key = str(row["command_key"])
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {
                "command_key": key,
                "uses": 0,
                "sessions": set(),
                "errors": 0,
                "example_command": str(row["raw_part"] or row["shell_command"]),
                "sample_trace": str(row["rel_path"]),
            }
            grouped[key] = bucket
        bucket["uses"] += 1
        bucket["sessions"].add(str(row["session_id"]))
        bucket["errors"] += int(row["is_error"] or 0)

    commands_out: list[dict[str, Any]] = []
    for b in grouped.values():
        uses = int(b["uses"])
        sess_count = len(b["sessions"])
        candidate = uses >= 3 and sess_count >= 2
        commands_out.append(
            {
                "command_key": b["command_key"],
                "uses": uses,
                "sessions": sess_count,
                "errors": int(b["errors"]),
                "tool_candidate": candidate,
                "example_command": b["example_command"],
                "sample_trace": b["sample_trace"],
            }
        )
    commands_out.sort(
        key=lambda x: (
            not x["tool_candidate"],
            -x["uses"],
            -x["sessions"],
            x["command_key"],
        )
    )
    candidates_count = sum(1 for c in commands_out if c["tool_candidate"])
    return {
        "summary": {
            "total_shell_calls": len(distinct_calls),
            "unique_commands": len(commands_out),
            "tool_candidates": candidates_count,
        },
        "commands": commands_out,
    }


def _build_approvals(
    conn: sqlite3.Connection, filters: ReportFilters
) -> dict[str, Any]:
    pd_where, pd_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(pd.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    rows = conn.execute(
        f"""
        SELECT pd.tool_name, pd.risk_class, pd.outcome, pd.source, tr.rel_path, pd.ts
        FROM permission_decisions pd
        JOIN traces tr ON tr.trace_id = pd.trace_id
        WHERE {pd_where}
        ORDER BY pd.ts DESC
        """,
        pd_params,
    ).fetchall()

    totals = {
        "total": 0,
        "allowed_auto": 0,
        "asked": 0,
        "approved_once": 0,
        "approved_session": 0,
        "rejected": 0,
        "denied_rule": 0,
        "denied_unattended": 0,
    }
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    by_source: dict[str, dict[str, Any]] = {}

    for row in rows:
        tname = str(row["tool_name"])
        rclass = str(row["risk_class"] or "unknown")
        outcome = str(row["outcome"])
        source = str(row["source"] or "unknown")
        rel = str(row["rel_path"])

        totals["total"] += 1
        if outcome in totals:
            totals[outcome] += 1
        is_asked = outcome in {
            "approved_once",
            "approved_session",
            "rejected",
            "denied_unattended",
        }
        if is_asked:
            totals["asked"] += 1

        pair = (tname, rclass)
        pb = by_pair.get(pair)
        if pb is None:
            pb = {
                "tool_name": tname,
                "risk_class": rclass,
                "total": 0,
                "allowed_auto": 0,
                "asked": 0,
                "approved": 0,
                "rejected": 0,
                "denied_rule": 0,
                "denied_unattended": 0,
                "sample_trace": rel,
            }
            by_pair[pair] = pb
        pb["total"] += 1
        if outcome == "allowed_auto":
            pb["allowed_auto"] += 1
        if is_asked:
            pb["asked"] += 1
        if outcome in {"approved_once", "approved_session"}:
            pb["approved"] += 1
        elif outcome == "rejected":
            pb["rejected"] += 1
        elif outcome == "denied_rule":
            pb["denied_rule"] += 1
        elif outcome == "denied_unattended":
            pb["denied_unattended"] += 1

        sb = by_source.get(source)
        if sb is None:
            sb = {"source": source, "count": 0, "denied_or_rejected": 0}
            by_source[source] = sb
        sb["count"] += 1
        if outcome in {"rejected", "denied_rule", "denied_unattended"}:
            sb["denied_or_rejected"] += 1

    pair_list = sorted(
        by_pair.values(),
        key=lambda x: (
            -(x["rejected"] + x["denied_rule"] + x["denied_unattended"]),
            -x["asked"],
            -x["total"],
            x["tool_name"],
        ),
    )
    source_list = sorted(by_source.values(), key=lambda x: (-x["count"], x["source"]))

    int_where, int_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(i.ts_answered, ''), NULLIF(i.ts_asked, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    int_rows = conn.execute(
        f"""
        SELECT i.kind, i.question, i.plan_decision, i.answered_by, i.status,
               i.cancelled, COALESCE(NULLIF(i.ts_answered, ''), i.ts_asked) AS ts,
               tr.rel_path
        FROM interactions i
        JOIN traces tr ON tr.trace_id = i.trace_id
        WHERE {int_where}
        ORDER BY ts DESC, i.id DESC
        """,
        int_params,
    ).fetchall()

    int_totals = {
        "total": 0,
        "questions": 0,
        "plan_approvals": 0,
        "answered": 0,
        "unanswered": 0,
        "cancelled": 0,
    }
    by_decider: dict[str, dict[str, Any]] = {}
    by_plan_decision: dict[str, int] = {}
    recent_interactions: list[dict[str, Any]] = []

    for row in int_rows:
        kind = str(row["kind"] or "question")
        status = str(row["status"] or "asked")
        ans_by = str(row["answered_by"] or "")
        pdec = str(row["plan_decision"] or "")
        int_totals["total"] += 1
        if kind == "plan_approval":
            int_totals["plan_approvals"] += 1
        else:
            int_totals["questions"] += 1
        if status == "answered":
            int_totals["answered"] += 1
        elif status == "cancelled" or int(row["cancelled"] or 0):
            int_totals["cancelled"] += 1
        else:
            int_totals["unanswered"] += 1

        if ans_by:
            db = by_decider.get(ans_by)
            if db is None:
                db = {
                    "answered_by": ans_by,
                    "count": 0,
                    "questions": 0,
                    "plan_approvals": 0,
                }
                by_decider[ans_by] = db
            db["count"] += 1
            if kind == "plan_approval":
                db["plan_approvals"] += 1
            else:
                db["questions"] += 1

        if pdec:
            by_plan_decision[pdec] = by_plan_decision.get(pdec, 0) + 1

        if len(recent_interactions) < 25:
            recent_interactions.append(
                {
                    "ts": str(row["ts"] or ""),
                    "kind": kind,
                    "question": str(row["question"] or "")[:160],
                    "plan_decision": pdec,
                    "answered_by": ans_by,
                    "status": status,
                    "rel_path": str(row["rel_path"]),
                }
            )

    decider_list = sorted(
        by_decider.values(), key=lambda x: (-x["count"], x["answered_by"])
    )
    plan_dec_list = [
        {"decision": k, "count": v}
        for k, v in sorted(by_plan_decision.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "summary": totals,
        "by_tool_risk": pair_list,
        "by_source": source_list,
        "interactions": {
            "summary": int_totals,
            "by_decider": decider_list,
            "by_plan_decision": plan_dec_list,
            "recent": recent_interactions,
        },
    }


def _build_failures(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    er_where, er_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(e.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    vr_where, vr_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(v.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )
    tc_where, tc_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tc.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
    )

    err_rows = conn.execute(
        f"""
        SELECT e.kind, e.message, e.ts, tr.surface, tr.model_spec, tr.rel_path
        FROM errors e
        JOIN traces tr ON tr.trace_id = e.trace_id
        WHERE {er_where}
        ORDER BY e.ts DESC
        """,
        er_params,
    ).fetchall()

    kind_map: dict[str, dict[str, Any]] = {}
    recent_errors: list[dict[str, Any]] = []
    for row in err_rows:
        k = str(row["kind"] or "runtime_error")
        if k not in kind_map:
            kind_map[k] = {
                "kind": k,
                "count": 0,
                "sample_message": str(row["message"])[:160],
                "sample_trace": str(row["rel_path"]),
            }
        kind_map[k]["count"] += 1
        if len(recent_errors) < 25:
            recent_errors.append(
                {
                    "ts": str(row["ts"]),
                    "kind": k,
                    "message": str(row["message"])[:200],
                    "surface": str(row["surface"]),
                    "model_spec": str(row["model_spec"]),
                    "rel_path": str(row["rel_path"]),
                }
            )
    error_kinds = sorted(kind_map.values(), key=lambda x: (-x["count"], x["kind"]))

    vf_rows = conn.execute(
        f"""
        SELECT v.command, v.status, v.ts, tr.rel_path
        FROM verify_runs v
        JOIN traces tr ON tr.trace_id = v.trace_id
        WHERE {vr_where}
          AND v.status IN ('failed', 'timeout')
        ORDER BY v.ts DESC
        """,
        vr_params,
    ).fetchall()
    vf_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in vf_rows:
        pair = (str(row["command"]), str(row["status"]))
        if pair not in vf_map:
            vf_map[pair] = {
                "command": pair[0],
                "status": pair[1],
                "count": 0,
                "sample_trace": str(row["rel_path"]),
            }
        vf_map[pair]["count"] += 1
    verify_failures = sorted(vf_map.values(), key=lambda x: (-x["count"], x["command"]))

    miss_rows = conn.execute(
        f"""
        SELECT tr.rel_path, COUNT(*) AS misses
        FROM tool_calls tc
        JOIN traces tr ON tr.trace_id = tc.trace_id
        WHERE {tc_where}
          AND tc.is_recall_miss = 1
        GROUP BY tr.rel_path
        ORDER BY misses DESC, tr.rel_path ASC
        """,
        tc_params,
    ).fetchall()
    recall_miss_traces = [
        {"rel_path": str(r["rel_path"]), "misses": int(r["misses"])} for r in miss_rows
    ]
    total_recall_misses = sum(r["misses"] for r in recall_miss_traces)

    return {
        "summary": {
            "total_errors": len(err_rows),
            "verify_failures": len(vf_rows),
            "recall_misses": total_recall_misses,
        },
        "error_kinds": error_kinds,
        "verify_failures": verify_failures,
        "recall_miss_traces": recall_miss_traces,
        "recent_errors": recent_errors,
    }


def _build_cost(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    tu_where, tu_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
        model_expr="COALESCE(NULLIF(tu.model_spec, ''), tr.model_spec)",
        surface_expr="tu.surface",
    )
    rows = conn.execute(
        f"""
        SELECT substr(COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at), 1, 10) AS day,
               COALESCE(NULLIF(tu.model_spec, ''), NULLIF(tr.model_spec, ''), 'unknown') AS eff_model,
               COUNT(*) AS turns,
               COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
               COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
               COALESCE(SUM(tu.output_tokens), 0) AS output_tokens,
               SUM(tu.cost_usd) AS cost_usd,
               COUNT(tu.cost_usd) AS priced_turns
        FROM turns tu
        JOIN traces tr ON tr.trace_id = tu.trace_id
        WHERE {tu_where}
        GROUP BY day, eff_model
        ORDER BY day DESC, eff_model ASC
        """,
        tu_params,
    ).fetchall()

    by_model_day: list[dict[str, Any]] = []
    by_model_map: dict[str, dict[str, Any]] = {}
    total_in = 0
    total_cache = 0
    total_out = 0
    total_cost: float | None = None
    priced_turns = 0
    unpriced_turns = 0

    for row in rows:
        day = str(row["day"] or "unknown")
        model_spec = str(row["eff_model"])
        turns = int(row["turns"])
        in_t = int(row["input_tokens"])
        cache_t = int(row["cache_read_tokens"])
        out_t = int(row["output_tokens"])
        is_local = _is_local_model(model_spec)
        p_turns = int(row["priced_turns"] or 0)
        cost = (
            None
            if (is_local or row["cost_usd"] is None or p_turns == 0)
            else round(float(row["cost_usd"]), 6)
        )

        total_in += in_t
        total_cache += cache_t
        total_out += out_t
        priced_turns += p_turns if not is_local else 0
        unpriced_turns += turns - (p_turns if not is_local else 0)
        if cost is not None:
            total_cost = round((total_cost or 0.0) + cost, 6)

        by_model_day.append(
            {
                "day": day,
                "model_spec": model_spec,
                "turns": turns,
                "input_tokens": in_t,
                "cache_read_tokens": cache_t,
                "output_tokens": out_t,
                "cost_usd": cost,
                "is_local": is_local,
            }
        )

        mb = by_model_map.get(model_spec)
        if mb is None:
            mb = {
                "model_spec": model_spec,
                "turns": 0,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "output_tokens": 0,
                "cost_usd": None,
                "is_local": is_local,
            }
            by_model_map[model_spec] = mb
        mb["turns"] += turns
        mb["input_tokens"] += in_t
        mb["cache_read_tokens"] += cache_t
        mb["output_tokens"] += out_t
        if cost is not None:
            mb["cost_usd"] = round((mb["cost_usd"] or 0.0) + cost, 6)

    by_model = sorted(
        by_model_map.values(),
        key=lambda x: (
            -(x["cost_usd"] or 0.0),
            -(x["input_tokens"] + x["output_tokens"]),
            x["model_spec"],
        ),
    )

    return {
        "summary": {
            "input_tokens": total_in,
            "cache_read_tokens": total_cache,
            "output_tokens": total_out,
            "cost_usd": total_cost,
            "priced_turns": priced_turns,
            "local_or_unpriced_turns": unpriced_turns,
        },
        "by_model_day": by_model_day,
        "by_model": by_model,
    }


def _build_issues(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    iss_where, iss_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
        model_expr="COALESCE(NULLIF(tu.model_spec, ''), tr.model_spec)",
        surface_expr="COALESCE(NULLIF(tu.surface, ''), tr.surface)",
    )
    sum_row = conn.execute(
        f"""
        SELECT COUNT(*) AS total_issues,
               SUM(CASE WHEN i.severity = 'error' THEN 1 ELSE 0 END) AS error_count,
               SUM(CASE WHEN i.severity = 'warn' THEN 1 ELSE 0 END) AS warn_count,
               SUM(CASE WHEN i.severity = 'info' THEN 1 ELSE 0 END) AS info_count,
               COUNT(DISTINCT i.trace_id) AS affected_traces,
               COUNT(DISTINCT i.check_id) AS unique_checks
        FROM issues i
        JOIN traces tr ON tr.trace_id = i.trace_id
        LEFT JOIN turns tu ON tu.trace_id = i.trace_id AND tu.turn_index = i.turn_index
        WHERE {iss_where}
        """,
        iss_params,
    ).fetchone()

    by_check_rows = conn.execute(
        f"""
        SELECT i.check_id,
               MAX(i.title) AS title,
               i.severity,
               MAX(i.source) AS source,
               COUNT(*) AS count,
               COUNT(DISTINCT i.trace_id) AS traces
        FROM issues i
        JOIN traces tr ON tr.trace_id = i.trace_id
        LEFT JOIN turns tu ON tu.trace_id = i.trace_id AND tu.turn_index = i.turn_index
        WHERE {iss_where}
        GROUP BY i.check_id, i.severity
        ORDER BY
            CASE i.severity WHEN 'error' THEN 0 WHEN 'warn' THEN 1 ELSE 2 END,
            count DESC,
            i.check_id ASC
        """,
        iss_params,
    ).fetchall()

    recent_rows = conn.execute(
        f"""
        SELECT i.id, i.check_id, i.title, i.severity, i.source,
               i.detail, i.evidence_json, i.trace_id, i.turn_index,
               tr.rel_path,
               COALESCE(NULLIF(tu.surface, ''), tr.surface) AS surface,
               COALESCE(NULLIF(tu.model_spec, ''), tr.model_spec) AS model_spec,
               COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at) AS ts
        FROM issues i
        JOIN traces tr ON tr.trace_id = i.trace_id
        LEFT JOIN turns tu ON tu.trace_id = i.trace_id AND tu.turn_index = i.turn_index
        WHERE {iss_where}
        ORDER BY ts DESC,
                 CASE i.severity WHEN 'error' THEN 0 WHEN 'warn' THEN 1 ELSE 2 END,
                 i.id DESC
        LIMIT 100
        """,
        iss_params,
    ).fetchall()

    error_cnt = int(sum_row["error_count"] or 0) if sum_row else 0
    warn_cnt = int(sum_row["warn_count"] or 0) if sum_row else 0
    info_cnt = int(sum_row["info_count"] or 0) if sum_row else 0
    total_cnt = int(sum_row["total_issues"] or 0) if sum_row else 0

    by_check = [
        {
            "check_id": str(r["check_id"]),
            "title": str(r["title"] or ""),
            "severity": str(r["severity"]),
            "source": str(r["source"] or "builtin"),
            "count": int(r["count"]),
            "traces": int(r["traces"]),
        }
        for r in by_check_rows
    ]

    recent: list[dict[str, Any]] = []
    for r in recent_rows:
        try:
            ev = json.loads(str(r["evidence_json"] or "{}"))
        except ValueError:
            ev = {}
        recent.append(
            {
                "id": int(r["id"]),
                "check_id": str(r["check_id"]),
                "title": str(r["title"] or ""),
                "severity": str(r["severity"]),
                "source": str(r["source"] or "builtin"),
                "detail": str(r["detail"] or ""),
                "evidence": ev if isinstance(ev, dict) else {},
                "trace_id": int(r["trace_id"]),
                "turn_index": int(r["turn_index"]),
                "rel_path": str(r["rel_path"] or ""),
                "surface": str(r["surface"] or ""),
                "model_spec": str(r["model_spec"] or ""),
                "ts": str(r["ts"] or ""),
            }
        )

    return {
        "summary": {
            "total_issues": total_cnt,
            "error_count": error_cnt,
            "warn_count": warn_cnt,
            "info_count": info_cnt,
            "affected_traces": int(sum_row["affected_traces"] or 0) if sum_row else 0,
            "unique_checks": int(sum_row["unique_checks"] or 0) if sum_row else 0,
        },
        "by_severity": {"error": error_cnt, "warn": warn_cnt, "info": info_cnt},
        "by_check": by_check,
        "recent": recent,
    }


def _build_cache(conn: sqlite3.Connection, filters: ReportFilters) -> dict[str, Any]:
    t_where, t_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(tu.ts_start, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
        model_expr="COALESCE(NULLIF(tu.model_spec, ''), tr.model_spec)",
    )
    sum_row = conn.execute(
        f"""
        SELECT
            COUNT(*) AS turns,
            COALESCE(SUM(tu.requests), 0) AS requests,
            COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
            COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
            COALESCE(SUM(tu.cache_write_tokens), 0) AS cache_write_tokens,
            COALESCE(SUM(tu.cache_write_1h_tokens), 0) AS cache_write_1h_tokens
        FROM turns tu
        JOIN traces tr ON tr.trace_id = tu.trace_id
        WHERE {t_where}
        """,
        t_params,
    ).fetchone()

    in_tok = int(sum_row["input_tokens"] or 0) if sum_row else 0
    cr_tok = int(sum_row["cache_read_tokens"] or 0) if sum_row else 0
    cw_tok = int(sum_row["cache_write_tokens"] or 0) if sum_row else 0
    cw_1h_tok = int(sum_row["cache_write_1h_tokens"] or 0) if sum_row else 0
    cw_5m_tok = max(0, cw_tok - cw_1h_tok)
    hit_rate = round(cr_tok / in_tok, 4) if in_tok > 0 else None

    model_rows = conn.execute(
        f"""
        SELECT
            COALESCE(NULLIF(tu.model_spec, ''), 'unknown') AS model_spec,
            COUNT(*) AS turns,
            COALESCE(SUM(tu.requests), 0) AS requests,
            COALESCE(SUM(tu.input_tokens), 0) AS input_tokens,
            COALESCE(SUM(tu.cache_read_tokens), 0) AS cache_read_tokens,
            COALESCE(SUM(tu.cache_write_tokens), 0) AS cache_write_tokens,
            COALESCE(SUM(tu.cache_write_1h_tokens), 0) AS cache_write_1h_tokens
        FROM turns tu
        JOIN traces tr ON tr.trace_id = tu.trace_id
        WHERE {t_where}
        GROUP BY COALESCE(NULLIF(tu.model_spec, ''), 'unknown')
        ORDER BY input_tokens DESC
        """,
        t_params,
    ).fetchall()
    by_model = []
    for r in model_rows:
        m_in = int(r["input_tokens"] or 0)
        m_cr = int(r["cache_read_tokens"] or 0)
        m_cw = int(r["cache_write_tokens"] or 0)
        m_cw1h = int(r["cache_write_1h_tokens"] or 0)
        m_spec = str(r["model_spec"])
        m_rate: float | None
        if m_cr > 0 and m_in > 0:
            m_rate = round(m_cr / m_in, 4)
        elif m_in > 0 and not _is_local_model(m_spec):
            m_rate = 0.0
        else:
            m_rate = None
        by_model.append(
            {
                "model_spec": m_spec,
                "turns": int(r["turns"] or 0),
                "requests": int(r["requests"] or 0),
                "input_tokens": m_in,
                "cache_read_tokens": m_cr,
                "cache_write_tokens": m_cw,
                "cache_write_5m_tokens": max(0, m_cw - m_cw1h),
                "cache_write_1h_tokens": m_cw1h,
                "hit_rate": m_rate,
            }
        )

    tr_where, tr_params = _trace_where(
        filters,
        ts_expr="COALESCE(NULLIF(cb.ts, ''), NULLIF(tr.started_at, ''), tr.indexed_at)",
        model_expr="COALESCE(NULLIF(cb.model_spec, ''), tr.model_spec)",
    )
    break_rows = conn.execute(
        f"""
        SELECT
            cb.reason,
            COUNT(*) AS count,
            COUNT(DISTINCT cb.trace_id) AS traces,
            COALESCE(SUM(cb.cache_write_tokens), 0) AS rewrite_tokens
        FROM cache_breaks cb
        JOIN traces tr ON tr.trace_id = cb.trace_id
        WHERE {tr_where}
        GROUP BY cb.reason
        ORDER BY count DESC, cb.reason ASC
        """,
        tr_params,
    ).fetchall()
    breaks_by_reason = [
        {
            "reason": str(r["reason"]),
            "count": int(r["count"] or 0),
            "traces": int(r["traces"] or 0),
            "rewrite_tokens": int(r["rewrite_tokens"] or 0),
        }
        for r in break_rows
    ]
    total_breaks = sum(b["count"] for b in breaks_by_reason)
    unknown_breaks = sum(
        b["count"] for b in breaks_by_reason if b["reason"] == "unknown"
    )

    recent_rows = conn.execute(
        f"""
        SELECT
            cb.id, cb.trace_id, cb.turn_index, cb.request_index, cb.ts,
            cb.reason, cb.model_spec, cb.agent_name, cb.cache_ttl,
            cb.prev_cache_read_tokens, cb.cache_read_tokens,
            cb.cache_write_tokens, cb.input_tokens, cb.elapsed_seconds,
            cb.detail, tr.rel_path, tr.surface
        FROM cache_breaks cb
        JOIN traces tr ON tr.trace_id = cb.trace_id
        WHERE {tr_where}
        ORDER BY cb.ts DESC, cb.id DESC
        LIMIT 50
        """,
        tr_params,
    ).fetchall()
    recent_breaks = [
        {
            "id": int(r["id"]),
            "trace_id": int(r["trace_id"]),
            "turn_index": int(r["turn_index"]),
            "request_index": int(r["request_index"]),
            "ts": str(r["ts"] or ""),
            "reason": str(r["reason"]),
            "model_spec": str(r["model_spec"] or ""),
            "agent_name": str(r["agent_name"] or ""),
            "cache_ttl": str(r["cache_ttl"] or ""),
            "prev_cache_read_tokens": int(r["prev_cache_read_tokens"] or 0),
            "cache_read_tokens": int(r["cache_read_tokens"] or 0),
            "cache_write_tokens": int(r["cache_write_tokens"] or 0),
            "input_tokens": int(r["input_tokens"] or 0),
            "elapsed_seconds": r["elapsed_seconds"],
            "detail": str(r["detail"] or ""),
            "rel_path": str(r["rel_path"] or ""),
            "surface": str(r["surface"] or ""),
        }
        for r in recent_rows
    ]

    return {
        "summary": {
            "turns": int(sum_row["turns"] or 0) if sum_row else 0,
            "requests": int(sum_row["requests"] or 0) if sum_row else 0,
            "input_tokens": in_tok,
            "cache_read_tokens": cr_tok,
            "cache_write_tokens": cw_tok,
            "cache_write_5m_tokens": cw_5m_tok,
            "cache_write_1h_tokens": cw_1h_tok,
            "hit_rate": hit_rate,
            "total_breaks": total_breaks,
            "unknown_breaks": unknown_breaks,
        },
        "by_model": by_model,
        "breaks_by_reason": breaks_by_reason,
        "recent_breaks": recent_breaks,
    }


def generate_report(
    report_name: str,
    *,
    db_path: Path | None = None,
    since: str = "30d",
    surface: str | None = None,
    model: str | None = None,
    include_evals: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Generate one of the telemetry reports from the SQLite index."""
    name = (report_name or "").strip().lower()
    if name not in REPORT_NAMES:
        raise KeyError(
            f"Unknown telemetry report '{report_name}'. Valid reports: {', '.join(REPORT_NAMES)}."
        )
    filters = validate_filters(
        since=since,
        surface=surface,
        model=model,
        include_evals=include_evals,
        now=now,
    )
    target_db = (db_path or default_telemetry_db_path()).expanduser().resolve()
    meta = _report_meta(target_db, filters)
    if not target_db.is_file():
        empty_builders: dict[str, dict[str, Any]] = {
            "overview": {
                "summary": {
                    "runs": 0,
                    "sessions": 0,
                    "turns": 0,
                    "tool_calls": 0,
                    "errors": 0,
                    "compactions": 0,
                    "verify_runs": 0,
                    "repeated_calls": 0,
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": None,
                    "broken_lines": 0,
                },
                "by_day": [],
                "recent_traces": [],
            },
            "tools": {
                "summary": {
                    "unique_tools": 0,
                    "total_calls": 0,
                    "total_errors": 0,
                    "error_rate": 0.0,
                },
                "tools": [],
            },
            "shell": {
                "summary": {
                    "total_shell_calls": 0,
                    "unique_commands": 0,
                    "tool_candidates": 0,
                },
                "commands": [],
            },
            "approvals": {
                "summary": {
                    "total": 0,
                    "allowed_auto": 0,
                    "asked": 0,
                    "approved_once": 0,
                    "approved_session": 0,
                    "rejected": 0,
                    "denied_rule": 0,
                    "denied_unattended": 0,
                },
                "by_tool_risk": [],
                "by_source": [],
            },
            "failures": {
                "summary": {
                    "total_errors": 0,
                    "verify_failures": 0,
                    "recall_misses": 0,
                },
                "error_kinds": [],
                "verify_failures": [],
                "recall_miss_traces": [],
                "recent_errors": [],
            },
            "cost": {
                "summary": {
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": None,
                    "priced_turns": 0,
                    "local_or_unpriced_turns": 0,
                },
                "by_model_day": [],
                "by_model": [],
            },
            "cache": {
                "summary": {
                    "turns": 0,
                    "requests": 0,
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_write_5m_tokens": 0,
                    "cache_write_1h_tokens": 0,
                    "hit_rate": None,
                    "total_breaks": 0,
                    "unknown_breaks": 0,
                },
                "by_model": [],
                "breaks_by_reason": [],
                "recent_breaks": [],
            },
            "issues": {
                "summary": {
                    "total_issues": 0,
                    "error_count": 0,
                    "warn_count": 0,
                    "info_count": 0,
                    "affected_traces": 0,
                    "unique_checks": 0,
                },
                "by_severity": {"error": 0, "warn": 0, "info": 0},
                "by_check": [],
                "recent": [],
            },
        }
        return {"report": name, "meta": meta, **empty_builders[name]}

    conn = _open_ro_conn(target_db)
    try:
        builders = {
            "overview": _build_overview,
            "tools": _build_tools,
            "shell": _build_shell,
            "approvals": _build_approvals,
            "failures": _build_failures,
            "cost": _build_cost,
            "cache": _build_cache,
            "issues": _build_issues,
        }
        payload = builders[name](conn, filters)
        return {"report": name, "meta": meta, **payload}
    finally:
        conn.close()
