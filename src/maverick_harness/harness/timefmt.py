"""Local-time display and local-day bucketing helpers for UTC ISO-8601 timestamps (F153).

All timestamps remain persisted in UTC/GMT ISO-8601 format; these helpers convert
for human-facing display and local-day aggregation without mutating stored data.
"""

from __future__ import annotations

from datetime import UTC, datetime, tzinfo


def parse_utc_timestamp(iso_ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime, or None if invalid."""
    if not iso_ts or not isinstance(iso_ts, str):
        return None
    raw = iso_ts.strip()
    if not raw:
        return None
    try:
        # Python 3.11+ fromisoformat handles trailing 'Z', offsets, and fractional seconds.
        dt = datetime.fromisoformat(raw.replace(" ", "T", 1))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def to_local_datetime(
    iso_ts: str | None, *, tz: tzinfo | None = None
) -> datetime | None:
    """Convert an ISO-8601 timestamp string to the local (or given) timezone.

    When ``tz`` is ``None``, uses ``utc_dt.astimezone()`` so each timestamp gets
    its own local DST offset rather than today's fixed offset (F183).
    """
    utc_dt = parse_utc_timestamp(iso_ts)
    if utc_dt is None:
        return None
    if tz is not None:
        return utc_dt.astimezone(tz)
    return utc_dt.astimezone()


def utc_iso_to_local_day(iso_ts: str | None, *, tz: tzinfo | None = None) -> str:
    """Return the local calendar date ``YYYY-MM-DD`` for a UTC timestamp (or ``'unknown'``)."""
    local_dt = to_local_datetime(iso_ts, tz=tz)
    if local_dt is None:
        raw = (iso_ts or "").strip()
        if len(raw) >= 10 and raw[4] == "-" and raw[7] == "-":
            return raw[:10]
        return "unknown"
    return local_dt.strftime("%Y-%m-%d")


def format_local_datetime(
    iso_ts: str | None, *, tz: tzinfo | None = None, include_tz: bool = True
) -> str:
    """Format an ISO-8601 timestamp as local ``YYYY-MM-DD HH:MM:SS [TZ]`` without crashing."""
    if not iso_ts:
        return ""
    local_dt = to_local_datetime(iso_ts, tz=tz)
    if local_dt is None:
        return iso_ts
    base = local_dt.strftime("%Y-%m-%d %H:%M:%S")
    if include_tz:
        tz_label = local_dt.tzname() or ""
        if tz_label:
            return f"{base} {tz_label}"
    return base


def format_local_time(
    iso_ts: str | None,
    *,
    now: datetime | None = None,
    tz: tzinfo | None = None,
    include_tz: bool = False,
) -> str:
    """Format an ISO-8601 timestamp in local time, including the date when not today."""
    if not iso_ts:
        return ""
    local_dt = to_local_datetime(iso_ts, tz=tz)
    if local_dt is None:
        return iso_ts
    if now is not None:
        ref_now = now.astimezone(tz) if tz is not None else now.astimezone()
    else:
        ref_now = datetime.now(tz=tz) if tz is not None else datetime.now().astimezone()
    if local_dt.date() == ref_now.date():
        base = local_dt.strftime("%H:%M:%S")
    else:
        base = local_dt.strftime("%Y-%m-%d %H:%M:%S")
    if include_tz:
        tz_label = local_dt.tzname() or ""
        if tz_label:
            return f"{base} {tz_label}"
    return base
