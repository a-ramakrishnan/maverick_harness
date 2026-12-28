import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import { redactToken, type ServerLogger } from "../../shared/mel-launcher";

export interface LogEntry {
  level: "info" | "error";
  ts: string;
  message: string;
}

const MAX_RING_ENTRIES = 500;
const DEFAULT_MAX_FILE_BYTES = 1 * 1024 * 1024; // 1 MiB per file
const DEFAULT_MAX_TOTAL_BYTES = 5 * 1024 * 1024; // 5 MiB total across rotated logs
const CURRENT_LOG_FILENAME = "mel.log";

// F193: Uvicorn logs every routine polling GET request as `[mel] INFO: <addr> - "GET ... HTTP/1.1" 200 OK`.
// Skip successful GET access lines (2xx and 304) so an idle app never floods the log, while keeping
// failed requests (4xx/5xx), mutating requests (POST/PATCH/DELETE), warnings, errors, and Mel's own logs.
const ROUTINE_SUCCESSFUL_GET_RE =
  /^\[mel\]\s+INFO:\s+\S+\s+-\s+"GET\s+[^"]*\s+HTTP\/[0-9.]+"\s+(?:2\d\d|304)\b/;

export function isRoutineSuccessfulGetLog(message: string): boolean {
  return ROUTINE_SUCCESSFUL_GET_RE.test(message.trim());
}

export function defaultMacLogDir(
  homeDir: string = process.env["HOME"]?.trim() || os.homedir(),
  platform: NodeJS.Platform = process.platform,
  fallbackUserDataDir?: string,
): string {
  if (platform === "darwin") {
    return path.join(homeDir, "Library", "Logs", "Mel");
  }
  return path.join(fallbackUserDataDir ?? path.join(homeDir, ".maverick"), "logs");
}

export interface DesktopLoggerOptions {
  sink?: (line: string) => void;
  /** Directory where rotating user-only log files are written (e.g. `~/Library/Logs/Mel`). */
  logDir?: string;
  /** Maximum size in bytes of `mel.log` before rotating to an archive file. */
  maxFileBytes?: number;
  /** Maximum total bytes across all Mel log files in `logDir`; oldest files are deleted. */
  maxTotalBytes?: number;
  /** Reference epoch ms for startup step timings (defaults to logger construction time). */
  startTimeMs?: number;
}

/**
 * Redacting logger for the Mel desktop app (M46 Phase 5 / F164).
 *
 * - Keeps a bounded in-memory ring buffer and writes to stderr (or a custom sink).
 * - Optionally writes to user-readable-only (`0600` files in `0700` dir) rotating
 *   log files under `~/Library/Logs/Mel/` with an enforced total size limit.
 * - Guarantees registered bearer tokens and inline token URL/header patterns are
 *   replaced with `[REDACTED]`.
 * - Any filesystem error disables file logging cleanly and NEVER stops Mel from starting.
 */
export class DesktopLogger implements ServerLogger {
  private readonly entries: LogEntry[] = [];
  private readonly sink: (line: string) => void;
  private readonly logDir: string | null;
  private readonly maxFileBytes: number;
  private readonly maxTotalBytes: number;
  private readonly startTimeMs: number;
  private lastStepTimeMs: number;
  private readonly recordedSteps = new Set<string>();
  private fileLoggingDisabled = false;
  private rotateSeq = 0;
  private secretTokens = new Set<string>();

  constructor(options?: DesktopLoggerOptions) {
    this.sink =
      options?.sink ??
      ((line: string) => {
        process.stderr.write(`${line}\n`);
      });
    this.logDir = options?.logDir ? path.resolve(options.logDir) : null;
    this.maxFileBytes = Math.max(256, options?.maxFileBytes ?? DEFAULT_MAX_FILE_BYTES);
    this.maxTotalBytes = Math.max(
      this.maxFileBytes,
      options?.maxTotalBytes ?? DEFAULT_MAX_TOTAL_BYTES,
    );
    this.startTimeMs = options?.startTimeMs ?? Date.now();
    this.lastStepTimeMs = this.startTimeMs;
  }

  getLogDir(): string | null {
    return this.logDir;
  }

  getCurrentLogPath(): string | null {
    return this.logDir ? path.join(this.logDir, CURRENT_LOG_FILENAME) : null;
  }

  isFileLoggingEnabled(): boolean {
    return this.logDir !== null && !this.fileLoggingDisabled;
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
    // Defensive redaction of inline bearer/query/hash token patterns even before registration.
    out = out.replace(/([#?&]token=)[^&\s"'<>]+/gi, "$1[REDACTED]");
    out = out.replace(/(Authorization:\s*Bearer\s+)\S+/gi, "$1[REDACTED]");
    return out;
  }

  private ensureLogDir(): boolean {
    if (!this.logDir || this.fileLoggingDisabled) return false;
    try {
      fs.mkdirSync(this.logDir, { recursive: true, mode: 0o700 });
      try {
        fs.chmodSync(this.logDir, 0o700);
      } catch {
        // Ignore chmod failure on platforms/filesystems that don't support POSIX modes.
      }
      return true;
    } catch {
      this.fileLoggingDisabled = true;
      return false;
    }
  }

  private rotateAndPruneIfNeeded(incomingBytes: number): void {
    if (!this.logDir || this.fileLoggingDisabled) return;
    const currentPath = path.join(this.logDir, CURRENT_LOG_FILENAME);
    try {
      let currentSize = 0;
      if (fs.existsSync(currentPath)) {
        currentSize = fs.statSync(currentPath).size;
      }
      if (currentSize > 0 && currentSize + incomingBytes > this.maxFileBytes) {
        this.rotateSeq += 1;
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        const archived = path.join(this.logDir, `mel-${stamp}-${this.rotateSeq}.log`);
        fs.renameSync(currentPath, archived);
        try {
          fs.chmodSync(archived, 0o600);
        } catch {
          // ignore
        }
      }
      this.pruneOldLogs(incomingBytes);
    } catch {
      this.fileLoggingDisabled = true;
    }
  }

  private pruneOldLogs(incomingBytes: number): void {
    if (!this.logDir) return;
    const entries = fs.readdirSync(this.logDir);
    const files: Array<{ fullPath: string; name: string; size: number; mtimeMs: number }> = [];
    let totalBytes = incomingBytes;

    for (const name of entries) {
      if (!name.startsWith("mel") || !name.endsWith(".log")) continue;
      const fullPath = path.join(this.logDir, name);
      try {
        const st = fs.statSync(fullPath);
        if (!st.isFile()) continue;
        totalBytes += st.size;
        files.push({ fullPath, name, size: st.size, mtimeMs: st.mtimeMs });
      } catch {
        // Ignore vanishing files.
      }
    }

    if (totalBytes <= this.maxTotalBytes) return;

    // Delete oldest rotated archives first; keep `mel.log` if possible.
    const archives = files
      .filter((f) => f.name !== CURRENT_LOG_FILENAME)
      .sort((a, b) => a.mtimeMs - b.mtimeMs || a.name.localeCompare(b.name));

    for (const f of archives) {
      if (totalBytes <= this.maxTotalBytes) break;
      try {
        fs.unlinkSync(f.fullPath);
        totalBytes -= f.size;
      } catch {
        // Ignore individual deletion failure.
      }
    }

    // If still over the total budget and only `mel.log` remains, truncate it cleanly.
    if (totalBytes > this.maxTotalBytes) {
      const currentPath = path.join(this.logDir, CURRENT_LOG_FILENAME);
      try {
        if (fs.existsSync(currentPath)) {
          fs.truncateSync(currentPath, 0);
        }
      } catch {
        // ignore
      }
    }
  }

  private writeToFile(formattedLine: string): void {
    if (!this.ensureLogDir() || !this.logDir) return;
    const payload = `${formattedLine}\n`;
    const byteLen = Buffer.byteLength(payload, "utf-8");
    this.rotateAndPruneIfNeeded(byteLen);
    if (this.fileLoggingDisabled) return;
    const currentPath = path.join(this.logDir, CURRENT_LOG_FILENAME);
    try {
      fs.appendFileSync(currentPath, payload, { encoding: "utf-8", mode: 0o600 });
      try {
        fs.chmodSync(currentPath, 0o600);
      } catch {
        // ignore
      }
    } catch {
      this.fileLoggingDisabled = true;
    }
  }

  private write(level: "info" | "error", message: string): void {
    const clean = this.sanitize(message);
    const ts = new Date().toISOString();
    this.entries.push({ level, ts, message: clean });
    if (this.entries.length > MAX_RING_ENTRIES) {
      this.entries.shift();
    }
    const formatted = `[${ts}] [${level}] ${clean}`;
    try {
      this.sink(formatted);
    } catch {
      // Never let stderr/sink errors crash Mel.
    }
    this.writeToFile(formatted);
  }

  info(message: string): void {
    if (isRoutineSuccessfulGetLog(message)) return;
    this.write("info", message);
  }

  error(message: string): void {
    this.write("error", message);
  }

  /**
   * Record elapsed time for a named startup milestone (once per launch).
   * Example steps: `app_ready`, `folder_chosen`, `mel_found`, `server_healthy`, `page_loaded`.
   */
  recordStartupStep(step: string, nowMs: number = Date.now()): void {
    if (this.recordedSteps.has(step)) return;
    this.recordedSteps.add(step);
    const deltaMs = Math.max(0, Math.round(nowMs - this.lastStepTimeMs));
    const totalMs = Math.max(0, Math.round(nowMs - this.startTimeMs));
    this.lastStepTimeMs = nowMs;
    this.info(`Startup step [${step}]: +${deltaMs}ms (total ${totalMs}ms)`);
  }

  getEntries(): readonly LogEntry[] {
    return [...this.entries];
  }
}
