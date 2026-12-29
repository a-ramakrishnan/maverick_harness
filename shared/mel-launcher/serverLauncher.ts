import * as childProcess from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import {
  FetchLike,
  HealthCheckResponse,
  LauncherErrorKind,
  ReadyPayload,
  ServerLogger,
  ServerManagerConfig,
  ServerStateSnapshot,
  SUPPORTED_API_VERSION,
} from "./types";
import { normalizeLocalServerUrl, redactToken } from "./url";

export type SpawnFn = typeof childProcess.spawn;

export class NonRetryableServerError extends Error {
  readonly kind?: LauncherErrorKind;

  constructor(message: string, kind?: LauncherErrorKind) {
    super(message);
    this.name = "NonRetryableServerError";
    this.kind = kind;
  }
}

class PortInUseRetryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PortInUseRetryError";
  }
}

const READY_TIMEOUT_MS = 30_000;
const HEALTH_POLL_INTERVAL_MS = 15_000;
const HEALTH_FAILURE_THRESHOLD = 3;
const MAX_RESTART_ATTEMPTS = 5;
const BASE_BACKOFF_MS = 1_000;
const MAX_BACKOFF_MS = 30_000;

/**
 * Parse and validate the single JSON readiness line emitted by `mel --serve --ready-json`.
 * Returns `null` if the line is not a JSON ready event.
 */
export function parseReadyLine(line: string): ReadyPayload | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("{")) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  const obj = parsed as Record<string, unknown>;
  if (obj["event"] !== "ready") return null;
  if (
    typeof obj["host"] !== "string" ||
    typeof obj["port"] !== "number" ||
    !Number.isInteger(obj["port"]) ||
    obj["port"] <= 0 ||
    typeof obj["pid"] !== "number" ||
    typeof obj["version"] !== "string" ||
    typeof obj["api_version"] !== "number"
  ) {
    return null;
  }
  return {
    event: "ready",
    host: obj["host"],
    port: obj["port"],
    pid: obj["pid"],
    version: obj["version"],
    api_version: obj["api_version"],
  };
}

/**
 * Compute exponential backoff delay (1s, 2s, 4s, 8s, 16s, capped at 30s).
 */
export function computeBackoffMs(attempt: number): number {
  const exp = Math.max(0, attempt);
  return Math.min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * Math.pow(2, exp));
}

function isExecutableFile(candidate: string): boolean {
  try {
    const stat = fs.statSync(candidate);
    if (!stat.isFile()) return false;
    if (process.platform === "win32") return true;
    fs.accessSync(candidate, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function searchPathForBinary(name: string, env: NodeJS.ProcessEnv): string | null {
  const rawPath = env["PATH"] ?? "";
  for (const dir of rawPath.split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, name);
    if (isExecutableFile(candidate)) return candidate;
  }
  return null;
}

/**
 * Locate the `mel` CLI binary. Checks explicit configuration first, then PATH,
 * then common uv/pipx/Homebrew user bin locations.
 */
export function findMelExecutable(
  configuredPath: string,
  env: NodeJS.ProcessEnv = process.env,
): string | null {
  const home = env["HOME"]?.trim() || os.homedir();
  const trimmed = configuredPath.trim();
  if (trimmed) {
    const expanded = trimmed.startsWith("~/") ? path.join(home, trimmed.slice(2)) : trimmed;
    if (isExecutableFile(expanded)) return expanded;
    if (!expanded.includes(path.sep) && !expanded.includes("/")) {
      const fromPath = searchPathForBinary(expanded, env);
      if (fromPath) return fromPath;
    }
    return null;
  }

  const binName = process.platform === "win32" ? "mel.exe" : "mel";
  const fromPath = searchPathForBinary(binName, env);
  if (fromPath) return fromPath;

  const fallbacks: string[] = [];
  const uvToolBinDir = env["UV_TOOL_BIN_DIR"]?.trim();
  if (uvToolBinDir) {
    fallbacks.push(path.join(uvToolBinDir, binName));
  }
  const uvToolDir = env["UV_TOOL_DIR"]?.trim();
  if (uvToolDir) {
    fallbacks.push(path.join(uvToolDir, "maverick-harness", "bin", binName));
  }
  fallbacks.push(
    path.join(home, ".local", "bin", binName),
    path.join(home, ".local", "share", "uv", "tools", "maverick-harness", "bin", binName),
    "/opt/homebrew/bin/mel",
    "/usr/local/bin/mel",
  );
  for (const candidate of fallbacks) {
    if (isExecutableFile(candidate)) return candidate;
  }
  return null;
}

export function detectOutdatedMelStderr(stderrTail: string): boolean {
  return (
    /no such option:?\s*['"]?--(?:ready-json|session-locks|parent-pid)['"]?/i.test(stderrTail) ||
    /unrecognized arguments:.*--(?:ready-json|session-locks|parent-pid)/i.test(stderrTail)
  );
}

export function detectDatabaseLockedStderr(stderrTail: string): string | null {
  const match = /Another Mel server is already using[^\r\n]*/i.exec(stderrTail);
  return match ? match[0].trim() : null;
}

export function detectNewerDatabaseSchemaStderr(stderrTail: string): string | null {
  const match =
    /(?:Update Mel:\s*)?[^\r\n]*was created by a newer(?:\s+version of)? Mel[^\r\n]*/i.exec(
      stderrTail,
    );
  return match ? match[0].trim() : null;
}

export function detectPortInUseStderr(stderrTail: string): boolean {
  return /port\s+\d+\s+is\s+already\s+in\s+use|address already in use|EADDRINUSE/i.test(stderrTail);
}

export interface ActiveSessionsProbe {
  activeCount: number;
  latestWorkspaceRoot: string | null;
}

/**
 * Query `GET /api/sessions` with a short timeout to count active sessions and
 * inspect the most recently used session's workspace folder.
 * Returns `null` if the server could not be reached.
 */
export async function fetchActiveSessionsSummary(
  baseUrl: string,
  token: string,
  fetchImpl: FetchLike = globalThis.fetch.bind(globalThis),
  timeoutMs = 3_000,
): Promise<ActiveSessionsProbe | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    const resp = await fetchImpl(`${baseUrl.replace(/\/+$/, "")}/api/sessions`, {
      method: "GET",
      headers,
      signal: controller.signal,
    });
    if (!resp.ok) return null;
    const data = (await resp.json()) as unknown;
    if (!Array.isArray(data)) return null;
    let activeCount = 0;
    let latestWorkspaceRoot: string | null = null;
    for (const item of data) {
      const obj = item as { status?: unknown; workspace_root?: unknown };
      if (
        latestWorkspaceRoot === null &&
        typeof obj?.workspace_root === "string" &&
        obj.workspace_root.trim()
      ) {
        latestWorkspaceRoot = obj.workspace_root.trim();
      }
      const status = obj?.status;
      if (status === "running" || status === "awaiting_approval" || status === "awaiting_input") {
        activeCount += 1;
      }
    }
    return { activeCount, latestWorkspaceRoot };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Query `GET /api/health` with a short timeout to read the server's active work count
 * (chats + swarm runs + eval runs). Returns `null` if the server could not be reached.
 */
export async function fetchActiveHealthTasksCount(
  baseUrl: string,
  token: string,
  fetchImpl: FetchLike = globalThis.fetch.bind(globalThis),
  timeoutMs = 3_000,
): Promise<number | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    const resp = await fetchImpl(`${baseUrl.replace(/\/+$/, "")}/api/health`, {
      method: "GET",
      headers,
      signal: controller.signal,
    });
    if (!resp.ok) return null;
    const data = (await resp.json()) as HealthCheckResponse;
    const fromTotal =
      typeof data.active_turns === "number" && Number.isFinite(data.active_turns)
        ? Math.max(0, data.active_turns)
        : 0;
    const swarm =
      typeof data.active_swarm_runs === "number" && Number.isFinite(data.active_swarm_runs)
        ? Math.max(0, data.active_swarm_runs)
        : 0;
    const evals =
      typeof data.active_eval_runs === "number" && Number.isFinite(data.active_eval_runs)
        ? Math.max(0, data.active_eval_runs)
        : 0;
    return Math.max(fromTotal, swarm + evals);
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Query `GET /api/sessions` and count sessions currently running or waiting on user input/approval.
 * Returns `null` if the server could not be reached.
 */
export async function fetchActiveSessionsCount(
  baseUrl: string,
  token: string,
  fetchImpl: FetchLike = globalThis.fetch.bind(globalThis),
): Promise<number | null> {
  const summary = await fetchActiveSessionsSummary(baseUrl, token, fetchImpl);
  return summary ? summary.activeCount : null;
}

/**
 * Lightweight `/api/health` probe used by hosts (such as the Electron desktop app)
 * that do not need the full VS Code REST client.
 */
export async function fetchMelHealth(
  baseUrl: string,
  token: string,
  fetchImpl: FetchLike = globalThis.fetch.bind(globalThis),
): Promise<HealthCheckResponse> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const resp = await fetchImpl(`${baseUrl.replace(/\/+$/, "")}/api/health`, {
    method: "GET",
    headers,
  });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} ${resp.statusText || "error"}`);
  }
  return (await resp.json()) as HealthCheckResponse;
}

export interface SimpleHealthClient {
  readonly baseUrl: string;
  getHealth(): Promise<HealthCheckResponse>;
}

export function createSimpleHealthClient(
  baseUrl: string,
  token: string,
  fetchImpl?: FetchLike,
): SimpleHealthClient {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  return {
    baseUrl: cleanUrl,
    getHealth: () => fetchMelHealth(cleanUrl, token, fetchImpl),
  };
}

export interface MelServerLauncherOptions<
  TClient,
  THealth extends HealthCheckResponse = HealthCheckResponse,
> {
  getConfig: () => Promise<ServerManagerConfig>;
  logger: ServerLogger;
  createClient: (baseUrl: string, token: string, fetchImpl?: FetchLike) => TClient;
  checkHealth: (client: TClient) => Promise<THealth>;
  /** Friendly label used in error messages (e.g. "VS Code extension" or "Mel desktop app"). */
  clientLabel?: string;
  /** Setting name hint shown when executable is missing (e.g. "mel.executablePath"). */
  executableSettingHint?: string;
  /** Command hint shown when max restart attempts are exceeded. */
  restartHint?: string;
  spawnFn?: SpawnFn;
  fetchImpl?: FetchLike;
  readyTimeoutMs?: number;
  healthPollMs?: number;
  healthFailureThreshold?: number;
  maxRestartAttempts?: number;
  isTurnActive?: () => boolean | Promise<boolean>;
}

/**
 * Host-agnostic lifecycle manager for a managed `mel --serve` child process (or attach mode).
 * Shared between the VS Code extension (`editors/vscode`) and the Electron desktop app (`desktop/`).
 *
 * - Passes the bearer token exclusively via `MAVERICK_API_TOKEN` env var (never argv or logs).
 * - Redacts the active bearer token from every emitted log line and error message.
 * - Starts with `--serve --port 0 --ready-json --session-locks --parent-pid <pid>` in `cwd`.
 * - Verifies `/api/health` and `api_version` compatibility before transitioning to `"ready"`.
 * - Requires consecutive health failures (default 3) before restarting, and never restarts
 *   while a turn is actively running.
 */
export class MelServerLauncher<
  TClient = SimpleHealthClient,
  THealth extends HealthCheckResponse = HealthCheckResponse,
> {
  private readonly getConfig: () => Promise<ServerManagerConfig>;
  private readonly rawLogger: ServerLogger;
  private readonly createClient: (
    baseUrl: string,
    token: string,
    fetchImpl?: FetchLike,
  ) => TClient;
  private readonly checkHealth: (client: TClient) => Promise<THealth>;
  private readonly clientLabel: string;
  private readonly executableSettingHint: string;
  private readonly restartHint: string;
  private readonly spawnFn: SpawnFn;
  private readonly fetchImpl?: FetchLike;
  private readonly readyTimeoutMs: number;
  private readonly healthPollMs: number;
  private readonly healthFailureThreshold: number;
  private readonly maxRestartAttempts: number;
  private readonly onStateChangeListeners = new Set<(snap: ServerStateSnapshot) => void>();

  private isTurnActive: () => boolean | Promise<boolean>;
  private child: childProcess.ChildProcess | null = null;
  private client: TClient | null = null;
  private activeToken: string | null = null;
  private healthInfo: THealth | null = null;
  private healthTimer: ReturnType<typeof setInterval> | null = null;
  private restartTimer: ReturnType<typeof setTimeout> | null = null;
  private restartAttempts = 0;
  private consecutiveHealthFailures = 0;
  private stopping = false;
  private startPromise: Promise<TClient> | null = null;

  private snapshot: ServerStateSnapshot = {
    state: "stopped",
    error: null,
    errorKind: null,
    version: null,
    apiVersion: null,
    attachMode: false,
    baseUrl: null,
    pid: null,
  };

  constructor(options: MelServerLauncherOptions<TClient, THealth>) {
    this.getConfig = options.getConfig;
    this.rawLogger = options.logger;
    this.createClient = options.createClient;
    this.checkHealth = options.checkHealth;
    this.clientLabel = options.clientLabel ?? "Mel";
    this.executableSettingHint = options.executableSettingHint ?? "mel.executablePath";
    this.restartHint = options.restartHint ?? 'Run "Mel: Restart Server" to try again.';
    this.spawnFn = options.spawnFn ?? childProcess.spawn;
    this.fetchImpl = options.fetchImpl;
    this.readyTimeoutMs = options.readyTimeoutMs ?? READY_TIMEOUT_MS;
    this.healthPollMs = options.healthPollMs ?? HEALTH_POLL_INTERVAL_MS;
    this.healthFailureThreshold = options.healthFailureThreshold ?? HEALTH_FAILURE_THRESHOLD;
    this.maxRestartAttempts = options.maxRestartAttempts ?? MAX_RESTART_ATTEMPTS;
    this.isTurnActive = options.isTurnActive ?? (() => false);
  }

  private logInfo(message: string): void {
    this.rawLogger.info(redactToken(message, this.activeToken));
  }

  private logError(message: string): void {
    this.rawLogger.error(redactToken(message, this.activeToken));
  }

  setTurnActiveChecker(checker: () => boolean | Promise<boolean>): void {
    this.isTurnActive = checker;
  }

  onStateChange(listener: (snap: ServerStateSnapshot) => void): () => void {
    this.onStateChangeListeners.add(listener);
    return () => {
      this.onStateChangeListeners.delete(listener);
    };
  }

  getState(): ServerStateSnapshot {
    return { ...this.snapshot };
  }

  getClient(): TClient | null {
    return this.client;
  }

  /**
   * Return the in-memory bearer token for the currently running server (or null).
   * Never logged or included in `ServerStateSnapshot`.
   */
  getToken(): string | null {
    return this.activeToken;
  }

  getLastHealth(): THealth | null {
    return this.healthInfo;
  }

  private setState(partial: Partial<ServerStateSnapshot>): void {
    const nextError =
      partial.error !== undefined && partial.error !== null
        ? redactToken(partial.error, this.activeToken)
        : partial.error;
    this.snapshot = {
      ...this.snapshot,
      ...partial,
      ...(partial.error !== undefined ? { error: nextError } : {}),
    };
    const snap = this.getState();
    for (const listener of this.onStateChangeListeners) {
      try {
        listener(snap);
      } catch {
        // ignore listener errors
      }
    }
  }

  async start(): Promise<TClient> {
    if (this.client && this.snapshot.state === "ready") {
      return this.client;
    }
    if (this.startPromise) {
      return this.startPromise;
    }
    this.stopping = false;
    this.clearTimers();
    this.startPromise = this.doStart().finally(() => {
      this.startPromise = null;
    });
    return this.startPromise;
  }

  async restart(): Promise<TClient> {
    this.restartAttempts = 0;
    this.consecutiveHealthFailures = 0;
    await this.stop();
    return this.start();
  }

  private async doStart(): Promise<TClient> {
    const cfg = await this.getConfig();
    if (cfg.attachUrl.trim()) {
      return this.connectAttachMode(cfg);
    }
    return this.startManagedServer(cfg);
  }

  private async connectAttachMode(cfg: ServerManagerConfig): Promise<TClient> {
    this.activeToken = cfg.attachToken || null;
    let baseUrl: string;
    try {
      baseUrl = normalizeLocalServerUrl(cfg.attachUrl);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setState({
        state: "error",
        error: msg,
        errorKind: "invalid_url",
        attachMode: true,
        baseUrl: null,
      });
      throw new NonRetryableServerError(msg, "invalid_url");
    }

    this.setState({
      state: "starting",
      error: null,
      errorKind: null,
      attachMode: true,
      baseUrl,
      pid: null,
    });
    this.logInfo(`Attaching to Mel server at ${baseUrl}`);

    const client = this.createClient(baseUrl, cfg.attachToken, this.fetchImpl);
    try {
      const health = await this.verifyHealthAndCompatibility(client);
      if (this.stopping) {
        throw new Error("Server start cancelled.");
      }
      this.client = client;
      this.healthInfo = health;
      this.restartAttempts = 0;
      this.consecutiveHealthFailures = 0;
      this.setState({
        state: "ready",
        error: null,
        errorKind: null,
        version: health.version ?? null,
        apiVersion: health.api_version ?? null,
        attachMode: true,
        baseUrl,
      });
      this.startHealthPolling();
      return client;
    } catch (err) {
      const msg = redactToken(err instanceof Error ? err.message : String(err), this.activeToken);
      const kind = err instanceof NonRetryableServerError ? (err.kind ?? null) : "health_failed";
      this.logError(`Attach failed (${baseUrl}): ${msg}`);
      this.client = null;
      this.setState({ state: "error", error: msg, errorKind: kind, attachMode: true, baseUrl });
      throw err;
    }
  }

  private async startManagedServer(cfg: ServerManagerConfig): Promise<TClient> {
    const spawnEnvBase: NodeJS.ProcessEnv = {
      ...process.env,
      ...(cfg.extraEnv ?? {}),
    };
    const melPath = findMelExecutable(cfg.executablePath, spawnEnvBase);
    if (!melPath) {
      const msg = cfg.executablePath.trim()
        ? `Mel executable not found at "${cfg.executablePath}". Check the ${this.executableSettingHint} setting.`
        : `Could not find the \`mel\` executable on PATH or in ~/.local/bin. Install Mel or set ${this.executableSettingHint}.`;
      this.logError(msg);
      this.setState({
        state: "error",
        error: msg,
        errorKind: "missing_mel",
        attachMode: false,
        baseUrl: null,
      });
      throw new NonRetryableServerError(msg, "missing_mel");
    }

    this.setState({
      state: this.restartAttempts > 0 ? "restarting" : "starting",
      error: null,
      errorKind: null,
      attachMode: false,
      baseUrl: null,
      pid: null,
    });

    const token = crypto.randomBytes(32).toString("hex");
    this.activeToken = token;

    const preferredPort =
      typeof cfg.preferredPort === "number" &&
      Number.isInteger(cfg.preferredPort) &&
      cfg.preferredPort >= 1024 &&
      cfg.preferredPort <= 65535
        ? cfg.preferredPort
        : null;

    const spawnAndAwaitReady = async (
      portToUse: number,
    ): Promise<{ proc: childProcess.ChildProcess; ready: ReadyPayload }> => {
      const args: string[] = [
        "--serve",
        "--port",
        String(portToUse),
        "--ready-json",
        "--session-locks",
        "--parent-pid",
        String(process.pid),
      ];
      if (cfg.allowApiAutoApprove) {
        args.push("--allow-api-auto-approve");
      }
      for (const extra of cfg.extraArgs) {
        if (extra.trim()) args.push(extra.trim());
      }

      // Never log the bearer token; only log the binary and non-secret CLI args.
      this.logInfo(
        `Starting Mel server: ${melPath} ${args.join(" ")}` +
          (cfg.workspaceRoot ? ` (cwd=${cfg.workspaceRoot})` : ""),
      );

      const env: NodeJS.ProcessEnv = {
        ...spawnEnvBase,
        MAVERICK_API_TOKEN: token,
      };

      const proc = this.spawnFn(melPath, args, {
        cwd: cfg.workspaceRoot ?? undefined,
        env,
        stdio: ["ignore", "pipe", "pipe"],
      });
      this.child = proc;

      const ready = await this.waitForReadyJson(proc, {
        allowPortBusyRetry: portToUse !== 0,
      });
      return { proc, ready };
    };

    let proc: childProcess.ChildProcess;
    let ready: ReadyPayload;
    if (preferredPort !== null) {
      try {
        ({ proc, ready } = await spawnAndAwaitReady(preferredPort));
      } catch (err) {
        if (err instanceof PortInUseRetryError && !this.stopping) {
          this.logInfo(
            `Preferred port ${preferredPort} is in use; falling back to an ephemeral port.`,
          );
          ({ proc, ready } = await spawnAndAwaitReady(0));
        } else {
          throw err;
        }
      }
    } else {
      ({ proc, ready } = await spawnAndAwaitReady(0));
    }
    if (this.stopping) {
      await this.terminateChild(proc);
      if (this.child === proc) this.child = null;
      throw new Error("Server start cancelled.");
    }
    if (ready.api_version !== SUPPORTED_API_VERSION) {
      await this.terminateChild(proc);
      if (this.child === proc) this.child = null;
      const msg =
        `Incompatible Mel server api_version ${ready.api_version} ` +
        `(extension expects ${SUPPORTED_API_VERSION}; server version ${ready.version}). ` +
        `Update Mel or the ${this.clientLabel}.`;
      this.logError(msg);
      this.setState({
        state: "error",
        error: msg,
        errorKind: "incompatible_api",
        version: ready.version,
        apiVersion: ready.api_version,
        pid: null,
      });
      throw new NonRetryableServerError(msg, "incompatible_api");
    }

    const baseUrl = `http://${ready.host}:${ready.port}`;
    const client = this.createClient(baseUrl, token, this.fetchImpl);

    let health: THealth;
    try {
      health = await this.verifyHealthAndCompatibility(client);
    } catch (err) {
      const msg = redactToken(err instanceof Error ? err.message : String(err), token);
      this.logError(`Initial health check failed (${baseUrl}): ${msg}`);
      await this.terminateChild(proc);
      if (this.child === proc) this.child = null;
      this.client = null;
      this.setState({
        state: "error",
        error: `Mel server failed initial health check: ${msg}`,
        errorKind: err instanceof NonRetryableServerError ? (err.kind ?? null) : "health_failed",
        version: ready.version,
        apiVersion: ready.api_version,
        baseUrl: null,
        pid: null,
      });
      throw err;
    }

    if (this.stopping) {
      await this.terminateChild(proc);
      if (this.child === proc) this.child = null;
      throw new Error("Server start cancelled.");
    }

    this.client = client;
    this.healthInfo = health;
    this.restartAttempts = 0;
    this.consecutiveHealthFailures = 0;
    this.setState({
      state: "ready",
      error: null,
      errorKind: null,
      version: ready.version,
      apiVersion: ready.api_version,
      attachMode: false,
      baseUrl,
      pid: ready.pid,
    });
    this.logInfo(
      `Mel server ready at ${baseUrl} (pid=${ready.pid}, version=${ready.version}, api_version=${ready.api_version})`,
    );

    proc.once("exit", (code, signal) => {
      if (this.child === proc) {
        this.child = null;
      }
      if (this.stopping) return;
      const reason = `Mel server exited unexpectedly (code=${code ?? "null"}, signal=${signal ?? "null"}).`;
      this.logError(reason);
      this.client = null;
      this.scheduleBackoffRestart(reason);
    });

    this.startHealthPolling();
    return client;
  }

  private waitForReadyJson(
    proc: childProcess.ChildProcess,
    options?: { allowPortBusyRetry?: boolean },
  ): Promise<ReadyPayload> {
    return new Promise<ReadyPayload>((resolve, reject) => {
      let settled = false;
      let stdoutBuf = "";
      let stderrTail = "";

      const finish = (fn: () => void) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        proc.stdout?.off("data", onStdout);
        proc.off("error", onError);
        proc.off("exit", onExit);
        fn();
      };

      const onStdout = (chunk: Buffer | string) => {
        stdoutBuf += typeof chunk === "string" ? chunk : chunk.toString("utf-8");
        let idx = stdoutBuf.indexOf("\n");
        while (idx !== -1) {
          const line = stdoutBuf.slice(0, idx);
          stdoutBuf = stdoutBuf.slice(idx + 1);
          const parsed = parseReadyLine(line);
          if (parsed) {
            finish(() => resolve(parsed));
            return;
          }
          if (line.trim()) {
            this.logInfo(`[mel stdout] ${line.trim()}`);
          }
          idx = stdoutBuf.indexOf("\n");
        }
      };

      const onStderr = (chunk: Buffer | string) => {
        const text = typeof chunk === "string" ? chunk : chunk.toString("utf-8");
        stderrTail = (stderrTail + text).slice(-4000);
        for (const line of text.split(/\r?\n/)) {
          if (line.trim()) {
            this.logInfo(`[mel] ${line}`);
          }
        }
      };

      const onError = (err: Error) => {
        finish(() => {
          if (this.child === proc) this.child = null;
          this.setState({
            state: "error",
            error: `Failed to spawn Mel server: ${err.message}`,
            errorKind: "exited",
          });
          reject(err);
        });
      };

      const onExit = (code: number | null, signal: NodeJS.Signals | null) => {
        finish(() => {
          if (this.child === proc) this.child = null;
          if (this.stopping) {
            reject(new Error("Server start cancelled."));
            return;
          }
          const tail = redactToken(stderrTail.trim(), this.activeToken);
          if (options?.allowPortBusyRetry && detectPortInUseStderr(tail)) {
            reject(new PortInUseRetryError(tail));
            return;
          }
          const newerSchemaMsg = detectNewerDatabaseSchemaStderr(tail);
          if (newerSchemaMsg) {
            this.logError(newerSchemaMsg);
            this.setState({ state: "error", error: newerSchemaMsg, errorKind: "newer_db_schema" });
            reject(new NonRetryableServerError(newerSchemaMsg, "newer_db_schema"));
            return;
          }
          if (detectOutdatedMelStderr(tail)) {
            const msg = `Your installed \`mel\` is too old for the ${this.clientLabel} (missing --ready-json / --session-locks). Update Mel and retry.`;
            this.logError(msg);
            this.setState({ state: "error", error: msg, errorKind: "outdated_mel" });
            reject(new NonRetryableServerError(msg, "outdated_mel"));
            return;
          }
          const dbLockedMsg = detectDatabaseLockedStderr(tail);
          if (dbLockedMsg) {
            this.logError(dbLockedMsg);
            this.setState({ state: "error", error: dbLockedMsg, errorKind: "db_locked" });
            reject(new NonRetryableServerError(dbLockedMsg, "db_locked"));
            return;
          }
          const msg =
            `Mel server exited before ready (code=${code ?? "null"}, signal=${signal ?? "null"})` +
            (tail ? `: ${tail.split(/\r?\n/).slice(-3).join(" | ")}` : ".");
          this.logError(msg);
          this.setState({ state: "error", error: msg, errorKind: "exited" });
          reject(new Error(msg));
        });
      };

      const timer = setTimeout(() => {
        finish(() => {
          const msg = `Timed out waiting ${Math.round(this.readyTimeoutMs / 1000)}s for Mel server ready line.`;
          this.logError(msg);
          if (this.child === proc) this.child = null;
          void this.terminateChild(proc);
          this.setState({ state: "error", error: msg, errorKind: "timeout" });
          reject(new Error(msg));
        });
      }, this.readyTimeoutMs);

      proc.stdout?.on("data", onStdout);
      proc.stderr?.on("data", onStderr);
      proc.once("error", onError);
      proc.once("exit", onExit);
    });
  }

  private async verifyHealthAndCompatibility(client: TClient): Promise<THealth> {
    const health = await this.checkHealth(client);
    if (health.status !== "ok") {
      throw new Error(`Mel server health check returned status "${health.status}".`);
    }
    if (
      typeof health.api_version === "number" &&
      health.api_version !== SUPPORTED_API_VERSION
    ) {
      throw new NonRetryableServerError(
        `Incompatible Mel server api_version ${health.api_version} (extension expects ${SUPPORTED_API_VERSION}). Update Mel or the ${this.clientLabel}.`,
        "incompatible_api",
      );
    }
    return health;
  }

  private startHealthPolling(): void {
    this.clearHealthTimer();
    if (this.healthPollMs <= 0) return;
    this.healthTimer = setInterval(() => {
      void this.checkHealthOnce();
    }, this.healthPollMs);
  }

  /**
   * Perform one health poll. Exposed for testing.
   *
   * Requires `healthFailureThreshold` (default 3) consecutive failures before
   * restarting, and never kills/restarts the server while a turn is active.
   */
  async checkHealthOnce(): Promise<void> {
    if (this.stopping || !this.client || this.snapshot.state !== "ready") return;
    if (await this.isTurnActive()) {
      // Never kill a working server while a turn is actively running.
      this.consecutiveHealthFailures = 0;
      return;
    }
    try {
      this.healthInfo = await this.verifyHealthAndCompatibility(this.client);
      this.consecutiveHealthFailures = 0;
    } catch (err) {
      if (this.stopping) return;
      if (await this.isTurnActive()) {
        // A turn started while this probe was in flight; do not interrupt it.
        this.consecutiveHealthFailures = 0;
        return;
      }
      const msg = redactToken(err instanceof Error ? err.message : String(err), this.activeToken);
      this.consecutiveHealthFailures += 1;
      this.logError(
        `Health check failed (${this.consecutiveHealthFailures}/${this.healthFailureThreshold}): ${msg}`,
      );
      if (this.consecutiveHealthFailures < this.healthFailureThreshold) {
        return;
      }
      this.consecutiveHealthFailures = 0;
      if (this.snapshot.attachMode) {
        this.client = null;
        this.setState({
          state: "error",
          error: `Lost connection to attached Mel server: ${msg}`,
          errorKind: "health_failed",
        });
        this.clearHealthTimer();
      } else {
        const proc = this.child;
        this.child = null;
        this.client = null;
        if (proc) {
          void this.terminateChild(proc);
        }
        this.scheduleBackoffRestart(`Mel server health check failed: ${msg}`);
      }
    }
  }

  private scheduleBackoffRestart(reason: string): void {
    this.clearTimers();
    if (this.stopping) return;
    if (this.restartAttempts >= this.maxRestartAttempts) {
      const msg = `${reason} Stopped retrying after ${this.maxRestartAttempts} attempts. ${this.restartHint}`;
      this.logError(msg);
      this.setState({ state: "error", error: msg, errorKind: "exited", pid: null });
      return;
    }
    const delayMs = computeBackoffMs(this.restartAttempts);
    this.restartAttempts += 1;
    this.logInfo(
      `Restarting Mel server in ${delayMs}ms (attempt ${this.restartAttempts}/${this.maxRestartAttempts})`,
    );
    this.setState({
      state: "restarting",
      error: `${reason} Reconnecting in ${Math.round(delayMs / 1000)}s…`,
      errorKind: null,
      pid: null,
    });
    this.restartTimer = setTimeout(() => {
      this.restartTimer = null;
      if (this.stopping) return;
      void this.start().catch((err) => {
        if (err instanceof NonRetryableServerError) {
          // Do not retry permanent configuration or version errors.
          return;
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (!this.stopping && !this.snapshot.attachMode) {
          this.scheduleBackoffRestart(msg);
        }
      });
    }, delayMs);
  }

  private clearHealthTimer(): void {
    if (this.healthTimer !== null) {
      clearInterval(this.healthTimer);
      this.healthTimer = null;
    }
  }

  private clearTimers(): void {
    this.clearHealthTimer();
    if (this.restartTimer !== null) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
  }

  private terminateChild(proc: childProcess.ChildProcess): Promise<void> {
    return new Promise<void>((resolve) => {
      if (proc.exitCode !== null || proc.killed) {
        resolve();
        return;
      }
      const killTimer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // ignore
        }
        resolve();
      }, 3_000);
      proc.once("exit", () => {
        clearTimeout(killTimer);
        resolve();
      });
      try {
        proc.kill("SIGTERM");
      } catch {
        clearTimeout(killTimer);
        resolve();
      }
    });
  }

  async stop(): Promise<void> {
    this.stopping = true;
    this.clearTimers();
    this.client = null;
    const proc = this.child;
    this.child = null;
    if (proc) {
      this.logInfo("Stopping managed Mel server.");
      await this.terminateChild(proc);
    }
    const inflight = this.startPromise;
    if (inflight) {
      await inflight.catch(() => {});
    }
    this.activeToken = null;
    this.setState({ state: "stopped", error: null, errorKind: null, pid: null });
  }
}
