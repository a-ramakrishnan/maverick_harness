export function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

export function formatDuration(ms: number): string {
  const safe = Math.max(0, ms);
  if (safe >= 60_000) {
    let mins = Math.floor(safe / 60_000);
    let secs = Math.round((safe % 60_000) / 1000);
    if (secs === 60) {
      mins += 1;
      secs = 0;
    }
    return `${mins}m ${secs}s`;
  }
  return `${(safe / 1000).toFixed(1)}s`;
}

const SHORT_MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

/** Parse a saved UTC/ISO-8601 timestamp safely without throwing on broken input. */
export function parseIsoTimestamp(ts: string | null | undefined): Date | null {
  if (!ts || typeof ts !== "string") return null;
  const trimmed = ts.trim();
  if (!trimmed) return null;
  let normalized = trimmed.replace(" ", "T");
  // Treat timezone-less ISO timestamps (e.g. "2026-12-28T08:21:00") as UTC.
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/.test(normalized)) {
    normalized += "Z";
  }
  const d = new Date(normalized);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** Local HH:MM:SS for today, or local "Mon D, HH:MM:SS" (with year if different) when not today (F153). */
export function formatTime(ts: string, nowDate?: Date): string {
  if (!ts) return "";
  const d = parseIsoTimestamp(ts);
  if (!d) return ts;
  const ref = nowDate ?? new Date();
  const hhmmss = `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  const sameDay =
    d.getFullYear() === ref.getFullYear() &&
    d.getMonth() === ref.getMonth() &&
    d.getDate() === ref.getDate();
  if (sameDay) return hhmmss;
  const mon = SHORT_MONTHS[d.getMonth()] ?? "";
  const day = d.getDate();
  if (d.getFullYear() !== ref.getFullYear()) {
    return `${mon} ${day}, ${d.getFullYear()}, ${hhmmss}`;
  }
  return `${mon} ${day}, ${hhmmss}`;
}

function localTzLabel(d: Date): string {
  try {
    const parts = new Intl.DateTimeFormat(undefined, { timeZoneName: "short" }).formatToParts(d);
    const tzPart = parts.find((p) => p.type === "timeZoneName")?.value;
    if (tzPart) return tzPart;
  } catch {
    // Fall back to numeric offset below.
  }
  const offsetMin = -d.getTimezoneOffset();
  const sign = offsetMin >= 0 ? "+" : "-";
  const absMin = Math.abs(offsetMin);
  const h = Math.floor(absMin / 60);
  const m = absMin % 60;
  return m === 0 ? `UTC${sign}${h}` : `UTC${sign}${h}:${pad2(m)}`;
}

/** Full local date, time, and time zone for hover tooltips and detail labels (F153). */
export function formatDateTimeTooltip(ts: string | null | undefined): string {
  if (!ts) return "";
  const d = parseIsoTimestamp(ts);
  if (!d) return ts;
  const datePart = `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
  const timePart = `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  const tz = localTzLabel(d);
  return tz ? `${datePart} ${timePart} ${tz}` : `${datePart} ${timePart}`;
}

/** Full local date + time + time zone for inline displays such as telemetry status (F153). */
export function formatDateTime(ts: string | null | undefined): string {
  return formatDateTimeTooltip(ts);
}

function parseArgs(args: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(args);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

export function prettyJson(args: string): string {
  try {
    return JSON.stringify(JSON.parse(args), null, 2);
  } catch {
    return args;
  }
}

export function argString(args: string, key: string): string | null {
  const value = parseArgs(args)?.[key];
  return typeof value === "string" ? value : null;
}

const SUMMARY_KEYS = ["command", "path", "file_path", "pattern", "name", "task", "query"];

/** One-line summary of a tool call, from its most telling argument. */
export function summarizeArgs(args: string): string {
  const parsed = parseArgs(args);
  if (!parsed) return args.slice(0, 120);
  for (const key of SUMMARY_KEYS) {
    const value = parsed[key];
    if (typeof value === "string" && value) return value.split("\n")[0] ?? value;
  }
  const first = Object.values(parsed).find((v) => typeof v === "string");
  return typeof first === "string" ? first : "";
}
