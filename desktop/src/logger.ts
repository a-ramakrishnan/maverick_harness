import { redactToken, type ServerLogger } from "../../shared/mel-launcher";

export interface LogEntry {
  level: "info" | "error";
  ts: string;
  message: string;
}

const MAX_RING_ENTRIES = 500;

/**
 * Redacting logger for the Mel desktop app.
 *
 * Keeps a bounded in-memory ring buffer and writes to a sink (stderr by default)
 * while guaranteeing that any registered bearer token is replaced with `[REDACTED]`.
 */
export class DesktopLogger implements ServerLogger {
  private readonly entries: LogEntry[] = [];
  private readonly sink: (line: string) => void;
  private secretTokens = new Set<string>();

  constructor(options?: { sink?: (line: string) => void }) {
    this.sink =
      options?.sink ??
      ((line: string) => {
        process.stderr.write(`${line}\n`);
      });
  }

  registerSecret(token: string | null | undefined): void {
    const trimmed = token?.trim();
    if (trimmed) {
      this.secretTokens.add(trimmed);
    }
  }

  private sanitize(message: string): string {
    let out = message;
    for (const secret of this.secretTokens) {
      out = redactToken(out, secret);
    }
    return out;
  }

  private write(level: "info" | "error", message: string): void {
    const clean = this.sanitize(message);
    const ts = new Date().toISOString();
    this.entries.push({ level, ts, message: clean });
    if (this.entries.length > MAX_RING_ENTRIES) {
      this.entries.shift();
    }
    this.sink(`[${ts}] [${level}] ${clean}`);
  }

  info(message: string): void {
    this.write("info", message);
  }

  error(message: string): void {
    this.write("error", message);
  }

  getEntries(): readonly LogEntry[] {
    return [...this.entries];
  }
}
