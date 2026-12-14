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

/** HH:MM:SS in UTC, so server and browser render the same text. */
export function formatTime(ts: string): string {
  return ts.length >= 19 ? ts.slice(11, 19) : ts;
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
