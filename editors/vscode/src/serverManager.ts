import * as childProcess from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import { FetchLike, MelApiClient } from "./apiClient";
import {
  HealthInfo,
  ReadyPayload,
  ServerStateKind,
  SUPPORTED_API_VERSION,
} from "./types";
import { normalizeLocalServerUrl } from "./workspace";

export interface ServerLogger {
  info(message: string): void;
  error(message: string): void;
}

export interface ServerManagerConfig {
  executablePath: string;
  attachUrl: string;
  attachToken: string;
  extraArgs: string[];
  allowApiAutoApprove: boolean;
  workspaceRoot: string | null;
}

export interface ServerStateSnapshot {
  state: ServerStateKind;
  error: string | null;
  version: string | null;
  apiVersion: number | null;
  attachMode: boolean;
  baseUrl: string | null;
  pid: number | null;
}

export type SpawnFn = typeof childProcess.spawn;

const READY_TIMEOUT_MS = 30_000;
const HEALTH_POLL_INTERVAL_MS = 15_000;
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

/**
 * Locate the `mel` CLI binary. Checks explicit configuration first, then PATH,
 * then common uv/pipx user bin locations.
 */
export function findMelExecutable(
  configuredPath: string,
  env: NodeJS.ProcessEnv = process.env,
): string | null {
  const trimmed = configuredPath.trim();
  if (trimmed) {
    const expanded = trimmed.startsWith("~/")
      ? path.join(os.homedir(), trimmed.slice(2))
      : trimmed;
    if (isExecutableFile(expanded)) return expanded;
    // Allow bare command names configured by the user if on PATH
    if (!expanded.includes(path.sep) && !expanded.includes("/")) {
      const fromPath = searchPathForBinary(expanded, env);
      if (fromPath) return fromPath;
    }
    return null;
  }

  const binName = process.platform === "win32" ? "mel.exe" : "mel";
  const fromPath = searchPathForBinary(binName, env);
  if (fromPath) return fromPath;

  const home = os.homedir();
  const fallbacks = [
    path.join(home, ".local", "bin", binName),
    path.join(home, ".local", "share", "uv", "tools", "maverick-harness", "bin", binName),
    "/opt/homebrew/bin/mel",
    "/usr/local/bin/mel",
  ];
  for (const candidate of fallbacks) {
    if (isExecutableFile(candidate)) return candidate;
  }
  return null;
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
 * Manages the lifecycle of a per-window `mel --serve` server (or attach mode).
 *
 * - Passes the bearer token exclusively via `MAVERICK_API_TOKEN` env var (never argv or logs).
 * - Uses `--port 0 --ready-json --session-locks --parent-pid <pid>`.
 * - Checks `/api/health` and `api_version` compatibility on connect.
 * - Restarts managed servers on unexpected exit with exponential backoff.
 */
export class MelServerManager {
  private readonly getConfig: () => Promise<ServerManagerConfig>;
  private readonly logger: ServerLogger;
  private readonly spawnFn: SpawnFn;
  private readonly fetchImpl?: FetchLike;
  private readonly readyTimeoutMs: number;
  private readonly healthPollMs: number;
  private readonly maxRestartAttempts: number;
  private readonly onStateChangeListeners = new Set<(snap: ServerStateSnapshot) => void>();

  private child: childProcess.ChildProcess | null = null;
  private client: MelApiClient | null = null;
  private healthInfo: HealthInfo | null = null;
  private healthTimer: ReturnType<typeof setInterval> | null = null;
  private restartTimer: ReturnType<typeof setTimeout> | null = null;
  private restartAttempts = 0;
  private stopping = false;
  private startPromise: Promise<MelApiClient> | null = null;

  private snapshot: ServerStateSnapshot = {
    state: "stopped",
    error: null,
    version: null,
    apiVersion: null,
    attachMode: false,
    baseUrl: null,
    pid: null,
  };

  constructor(options: {
    getConfig: () => Promise<ServerManagerConfig>;
    logger: ServerLogger;
    spawnFn?: SpawnFn;
    fetchImpl?: FetchLike;
    readyTimeoutMs?: number;
    healthPollMs?: number;
    maxRestartAttempts?: number;
  }) {
    this.getConfig = options.getConfig;
    this.logger = options.logger;
    this.spawnFn = options.spawnFn ?? childProcess.spawn;
    this.fetchImpl = options.fetchImpl;
    this.readyTimeoutMs = options.readyTimeoutMs ?? READY_TIMEOUT_MS;
    this.healthPollMs = options.healthPollMs ?? HEALTH_POLL_INTERVAL_MS;
    this.maxRestartAttempts = options.maxRestartAttempts ?? MAX_RESTART_ATTEMPTS;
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

  getClient(): MelApiClient | null {
    return this.client;
  }

  getLastHealth(): HealthInfo | null {
    return this.healthInfo;
  }

  private setState(partial: Partial<ServerStateSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...partial };
    const snap = this.getState();
    for (const listener of this.onStateChangeListeners) {
      try {
        listener(snap);
      } catch {
        // ignore listener errors
      }
    }
  }

  async start(): Promise<MelApiClient> {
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

  async restart(): Promise<MelApiClient> {
    this.restartAttempts = 0;
    await this.stop();
    return this.start();
  }

  private async doStart(): Promise<MelApiClient> {
    const cfg = await this.getConfig();
    if (cfg.attachUrl.trim()) {
      return this.connectAttachMode(cfg);
    }
    return this.startManagedServer(cfg);
  }

  private async connectAttachMode(cfg: ServerManagerConfig): Promise<MelApiClient> {
    let baseUrl: string;
    try {
      baseUrl = normalizeLocalServerUrl(cfg.attachUrl);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setState({ state: "error", error: msg, attachMode: true, baseUrl: null });
      throw err;
    }

    this.setState({
      state: "starting",
      error: null,
      attachMode: true,
      baseUrl,
      pid: null,
    });
    this.logger.info(`Attaching to Mel server at ${baseUrl}`);

    const client = new MelApiClient(baseUrl, cfg.attachToken, this.fetchImpl);
    try {
      const health = await this.verifyHealthAndCompatibility(client);
      this.client = client;
      this.healthInfo = health;
      this.restartAttempts = 0;
      this.setState({
        state: "ready",
        error: null,
        version: health.version ?? null,
        apiVersion: health.api_version ?? null,
        attachMode: true,
        baseUrl,
      });
      this.startHealthPolling();
      return client;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error(`Attach failed (${baseUrl}): ${msg}`);
      this.client = null;
      this.setState({ state: "error", error: msg, attachMode: true, baseUrl });
      throw err;
    }
  }

  private async startManagedServer(cfg: ServerManagerConfig): Promise<MelApiClient> {
    const melPath = findMelExecutable(cfg.executablePath);
    if (!melPath) {
      const msg = cfg.executablePath.trim()
        ? `Mel executable not found at "${cfg.executablePath}". Check the mel.executablePath setting.`
        : "Could not find the `mel` executable on PATH or in ~/.local/bin. Install Mel or set mel.executablePath.";
      this.logger.error(msg);
      this.setState({ state: "error", error: msg, attachMode: false, baseUrl: null });
      throw new Error(msg);
    }

    this.setState({
      state: this.restartAttempts > 0 ? "restarting" : "starting",
      error: null,
      attachMode: false,
      baseUrl: null,
      pid: null,
    });

    const token = crypto.randomBytes(32).toString("hex");
    const args: string[] = [
      "--serve",
      "--port",
      "0",
      "--ready-json",
      "--session-locks",
      "--parent-pid",
      String(process.pid),
    ];
    if (cfg.workspaceRoot) {
      args.push("--workspace", cfg.workspaceRoot);
    }
    if (cfg.allowApiAutoApprove) {
      args.push("--allow-api-auto-approve");
    }
    for (const extra of cfg.extraArgs) {
      if (extra.trim()) args.push(extra.trim());
    }

    // Never log the bearer token; only log the binary and non-secret CLI args.
    this.logger.info(`Starting Mel server: ${melPath} ${args.join(" ")}`);

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      MAVERICK_API_TOKEN: token,
    };

    const proc = this.spawnFn(melPath, args, {
      cwd: cfg.workspaceRoot ?? undefined,
      env,
      stdio: ["ignore", "pipe", "pipe"],
    });
    this.child = proc;

    const ready = await this.waitForReadyJson(proc);
    if (ready.api_version !== SUPPORTED_API_VERSION) {
      await this.terminateChild(proc);
      const msg =
        `Incompatible Mel server api_version ${ready.api_version} ` +
        `(extension expects ${SUPPORTED_API_VERSION}; server version ${ready.version}). ` +
        "Update Mel or the VS Code extension.";
      this.logger.error(msg);
      this.setState({ state: "error", error: msg, version: ready.version, apiVersion: ready.api_version });
      throw new Error(msg);
    }

    const baseUrl = `http://${ready.host}:${ready.port}`;
    const client = new MelApiClient(baseUrl, token, this.fetchImpl);
    const health = await this.verifyHealthAndCompatibility(client);

    this.client = client;
    this.healthInfo = health;
    this.restartAttempts = 0;
    this.setState({
      state: "ready",
      error: null,
      version: ready.version,
      apiVersion: ready.api_version,
      attachMode: false,
      baseUrl,
      pid: ready.pid,
    });
    this.logger.info(
      `Mel server ready at ${baseUrl} (pid=${ready.pid}, version=${ready.version}, api_version=${ready.api_version})`,
    );

    proc.once("exit", (code, signal) => {
      if (this.child === proc) {
        this.child = null;
      }
      if (this.stopping) return;
      const reason = `Mel server exited unexpectedly (code=${code ?? "null"}, signal=${signal ?? "null"}).`;
      this.logger.error(reason);
      this.client = null;
      this.scheduleBackoffRestart(reason);
    });

    this.startHealthPolling();
    return client;
  }

  private waitForReadyJson(proc: childProcess.ChildProcess): Promise<ReadyPayload> {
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
            this.logger.info(`[mel stdout] ${line.trim()}`);
          }
          idx = stdoutBuf.indexOf("\n");
        }
      };

      const onStderr = (chunk: Buffer | string) => {
        const text = typeof chunk === "string" ? chunk : chunk.toString("utf-8");
        stderrTail = (stderrTail + text).slice(-4000);
        for (const line of text.split(/\r?\n/)) {
          if (line.trim()) {
            this.logger.info(`[mel] ${line}`);
          }
        }
      };

      const onError = (err: Error) => {
        finish(() => {
          this.setState({ state: "error", error: `Failed to spawn Mel server: ${err.message}` });
          reject(err);
        });
      };

      const onExit = (code: number | null, signal: NodeJS.Signals | null) => {
        finish(() => {
          const tail = stderrTail.trim();
          const msg =
            `Mel server exited before ready (code=${code ?? "null"}, signal=${signal ?? "null"})` +
            (tail ? `: ${tail.split(/\r?\n/).slice(-3).join(" | ")}` : ".");
          this.logger.error(msg);
          this.setState({ state: "error", error: msg });
          reject(new Error(msg));
        });
      };

      const timer = setTimeout(() => {
        finish(() => {
          const msg = `Timed out waiting ${Math.round(this.readyTimeoutMs / 1000)}s for Mel server ready line.`;
          this.logger.error(msg);
          void this.terminateChild(proc);
          this.setState({ state: "error", error: msg });
          reject(new Error(msg));
        });
      }, this.readyTimeoutMs);

      proc.stdout?.on("data", onStdout);
      proc.stderr?.on("data", onStderr);
      proc.once("error", onError);
      proc.once("exit", onExit);
    });
  }

  private async verifyHealthAndCompatibility(client: MelApiClient): Promise<HealthInfo> {
    const health = await client.getHealth();
    if (health.status !== "ok") {
      throw new Error(`Mel server health check returned status "${health.status}".`);
    }
    if (
      typeof health.api_version === "number" &&
      health.api_version !== SUPPORTED_API_VERSION
    ) {
      throw new Error(
        `Incompatible Mel server api_version ${health.api_version} (extension expects ${SUPPORTED_API_VERSION}).`,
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

  private async checkHealthOnce(): Promise<void> {
    if (this.stopping || !this.client || this.snapshot.state !== "ready") return;
    try {
      this.healthInfo = await this.verifyHealthAndCompatibility(this.client);
    } catch (err) {
      if (this.stopping) return;
      const msg = err instanceof Error ? err.message : String(err);
      this.logger.error(`Health check failed: ${msg}`);
      if (this.snapshot.attachMode) {
        this.client = null;
        this.setState({ state: "error", error: `Lost connection to attached Mel server: ${msg}` });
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
      const msg = `${reason} Stopped retrying after ${this.maxRestartAttempts} attempts. Run "Mel: Restart Server" to try again.`;
      this.logger.error(msg);
      this.setState({ state: "error", error: msg, pid: null });
      return;
    }
    const delayMs = computeBackoffMs(this.restartAttempts);
    this.restartAttempts += 1;
    this.logger.info(
      `Restarting Mel server in ${delayMs}ms (attempt ${this.restartAttempts}/${this.maxRestartAttempts})`,
    );
    this.setState({
      state: "restarting",
      error: `${reason} Reconnecting in ${Math.round(delayMs / 1000)}s…`,
      pid: null,
    });
    this.restartTimer = setTimeout(() => {
      this.restartTimer = null;
      if (this.stopping) return;
      void this.start().catch((err) => {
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
      this.logger.info("Stopping managed Mel server.");
      await this.terminateChild(proc);
    }
    this.setState({ state: "stopped", error: null, pid: null });
  }
}
