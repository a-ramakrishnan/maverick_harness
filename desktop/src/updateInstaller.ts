import * as childProcess from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import type { FetchLike, ServerLogger } from "../../shared/mel-launcher";
import { compareSemver } from "./appVersion";
import {
  isAllowedGitHubDownloadUrl,
  MEL_IS_REHEARSAL_BUILD,
  UPDATE_CHECK_USER_AGENT,
} from "./updateChecker";
import type { SignedUpdateManifest } from "./updateSigning";

declare const __MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR__: string | undefined;

export const EXPECTED_APP_BUNDLE_ID = "com.maverickharness.mel";
export const EXPECTED_APP_EXECUTABLE = "Mel";
export const DEFAULT_DOWNLOAD_STALL_TIMEOUT_MS = 25_000;
export const DEFAULT_BOOT_ACK_TIMEOUT_SEC = 25;
export const MAX_REDIRECTS = 5;

export const MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR: string =
  typeof __MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR__ === "string"
    ? __MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR__.trim()
    : "";

export type PendingUpdatePhase =
  | "downloading"
  | "replacing"
  | "awaiting_engine"
  | "rolling_back"
  | "failed";

export interface PendingUpdateState {
  schemaVersion: 1;
  id: string;
  phase: PendingUpdatePhase;
  fromVersion: string;
  toVersion: string;
  appPath: string;
  backupAppPath: string;
  stagingDir: string;
  stagedAppPath: string;
  bootAckPath: string;
  helperLogPath: string;
  startedAt: string;
  /** True ONLY while the previous Mel engine and ~/.maverick chats remain completely untouched. */
  canGoBack: boolean;
  /** True once a rollback has already been performed (guarantees no rollback/retry loop). */
  rolledBack?: boolean;
  rollbackReason?: string | null;
  /** Reason shown to the user when the swap or rollback helper had to abort and reopen Mel. */
  failureReason?: string | null;
}

export interface BootAckPayload {
  pid: number;
  version: string;
  ts: string;
}

export function pendingUpdateFilePath(userDataDir: string): string {
  return path.join(userDataDir, "pending-update.json");
}

export function updatesRootDir(userDataDir: string): string {
  return path.join(userDataDir, "updates");
}

export function loadPendingUpdate(userDataDir: string): PendingUpdateState | null {
  const filePath = pendingUpdateFilePath(userDataDir);
  try {
    const raw = fs.readFileSync(filePath, "utf-8");
    const parsed = JSON.parse(raw) as Partial<PendingUpdateState>;
    if (
      !parsed ||
      typeof parsed !== "object" ||
      parsed.schemaVersion !== 1 ||
      typeof parsed.id !== "string" ||
      typeof parsed.phase !== "string" ||
      typeof parsed.fromVersion !== "string" ||
      typeof parsed.toVersion !== "string" ||
      typeof parsed.appPath !== "string" ||
      typeof parsed.backupAppPath !== "string" ||
      typeof parsed.stagingDir !== "string" ||
      typeof parsed.stagedAppPath !== "string" ||
      typeof parsed.bootAckPath !== "string"
    ) {
      return null;
    }
    return {
      schemaVersion: 1,
      id: parsed.id,
      phase: parsed.phase as PendingUpdatePhase,
      fromVersion: parsed.fromVersion,
      toVersion: parsed.toVersion,
      appPath: parsed.appPath,
      backupAppPath: parsed.backupAppPath,
      stagingDir: parsed.stagingDir,
      stagedAppPath: parsed.stagedAppPath,
      bootAckPath: parsed.bootAckPath,
      helperLogPath:
        typeof parsed.helperLogPath === "string"
          ? parsed.helperLogPath
          : path.join(updatesRootDir(userDataDir), `helper-${parsed.id}.log`),
      startedAt:
        typeof parsed.startedAt === "string" ? parsed.startedAt : new Date().toISOString(),
      canGoBack: Boolean(parsed.canGoBack),
      rolledBack: Boolean(parsed.rolledBack),
      rollbackReason: typeof parsed.rollbackReason === "string" ? parsed.rollbackReason : null,
      failureReason: typeof parsed.failureReason === "string" ? parsed.failureReason : null,
    };
  } catch {
    return null;
  }
}

/** Sibling path next to the installed Mel.app used for atomic same-volume replacement (F222). */
export function incomingAppPathForPending(
  pending: Pick<PendingUpdateState, "appPath" | "id">,
): string {
  return path.join(path.dirname(pending.appPath), `.Mel.app.new-${pending.id}`);
}

export function savePendingUpdate(userDataDir: string, state: PendingUpdateState): void {
  fs.mkdirSync(userDataDir, { recursive: true });
  const filePath = pendingUpdateFilePath(userDataDir);
  const tmpPath = `${filePath}.tmp-${process.pid}`;
  fs.writeFileSync(tmpPath, JSON.stringify(state, null, 2) + "\n", { mode: 0o600 });
  fs.renameSync(tmpPath, filePath);
}

export function clearPendingUpdate(userDataDir: string): void {
  try {
    fs.rmSync(pendingUpdateFilePath(userDataDir), { force: true });
  } catch {
    // ignore
  }
}

export function writeBootAck(bootAckPath: string, version: string, pid = process.pid): void {
  fs.mkdirSync(path.dirname(bootAckPath), { recursive: true });
  const payload: BootAckPayload = {
    pid,
    version,
    ts: new Date().toISOString(),
  };
  const tmpPath = `${bootAckPath}.tmp-${pid}`;
  fs.writeFileSync(tmpPath, JSON.stringify(payload) + "\n", { mode: 0o600 });
  fs.renameSync(tmpPath, bootAckPath);
}

export function readBootAck(bootAckPath: string): BootAckPayload | null {
  try {
    const parsed = JSON.parse(fs.readFileSync(bootAckPath, "utf-8")) as Partial<BootAckPayload>;
    if (typeof parsed.version === "string" && typeof parsed.pid === "number") {
      return {
        pid: parsed.pid,
        version: parsed.version,
        ts: typeof parsed.ts === "string" ? parsed.ts : "",
      };
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Derive the `.app` bundle path from an executable path such as
 * `/Applications/Mel.app/Contents/MacOS/Mel` -> `/Applications/Mel.app`.
 */
export function resolveAppBundlePathFromExec(execPath: string): string | null {
  const clean = execPath.trim();
  if (!clean) return null;
  const marker = ".app/Contents/MacOS/";
  const idx = clean.indexOf(marker);
  if (idx !== -1) {
    return clean.slice(0, idx + ".app".length);
  }
  if (clean.endsWith(".app")) {
    return clean;
  }
  return null;
}

export type AppLocationBlockReason =
  | "app_translocation"
  | "disk_image"
  | "outside_applications"
  | "not_writable"
  | "not_app_bundle";

export type AppLocationCheckResult =
  | { ok: true; appPath: string; parentDir: string }
  | {
      ok: false;
      reason: AppLocationBlockReason;
      heading: string;
      message: string;
      steps: string[];
    };

function safeRealpath(p: string): string {
  try {
    return fs.realpathSync(p);
  } catch {
    return path.resolve(p);
  }
}

function defaultCheckWritableDirAndBundle(parentDir: string, appPath: string): boolean {
  try {
    fs.accessSync(parentDir, fs.constants.W_OK);
    fs.accessSync(appPath, fs.constants.W_OK);
    const probe = path.join(parentDir, `.mel-update-write-test-${process.pid}-${Date.now()}`);
    const fd = fs.openSync(probe, "wx", 0o600);
    fs.closeSync(fd);
    fs.rmSync(probe, { force: true });
    return true;
  } catch {
    return false;
  }
}

/**
 * Verify that the currently running Mel.app is installed in a safe, replaceable
 * Applications folder (not App Translocated, not on a disk image, not in Downloads,
 * and writable by the current user).
 */
export function inspectAppInstallLocation(options: {
  execPath: string;
  homeDir?: string;
  allowedTestApplicationsDir?: string | null;
  checkWritableFn?: (parentDir: string, appPath: string) => boolean;
}): AppLocationCheckResult {
  const rawExec = options.execPath.trim();

  // 1. Check macOS App Translocation first (happens when an app is opened without dragging via Finder).
  if (rawExec.includes("/AppTranslocation/")) {
    return {
      ok: false,
      reason: "app_translocation",
      heading: "Move Mel to Applications first",
      message:
        "macOS is running Mel from a temporary read-only location (/AppTranslocation/), so Mel cannot replace itself here.",
      steps: [
        "Quit Mel (Cmd-Q).",
        "In Finder, drag Mel.app into your Applications folder.",
        "Open Mel from Applications and click Check for updates again, or download the update manually from GitHub Releases.",
      ],
    };
  }

  const appPath = resolveAppBundlePathFromExec(rawExec);
  if (!appPath) {
    return {
      ok: false,
      reason: "not_app_bundle",
      heading: "Automatic update is only available in Mel.app",
      message: "Mel is not running from an installed Mel.app bundle.",
      steps: [
        "Download the latest Mel.app archive manually from GitHub Releases.",
        "Move Mel.app into your Applications folder and open it from there.",
      ],
    };
  }

  const realAppPath = safeRealpath(appPath);
  const parentDir = path.dirname(realAppPath);

  // 2. Check disk image / mounted volume.
  if (appPath.startsWith("/Volumes/") || realAppPath.startsWith("/Volumes/")) {
    return {
      ok: false,
      reason: "disk_image",
      heading: "Mel is running from a disk image",
      message:
        "Mel cannot replace itself while running from a mounted disk image or external volume.",
      steps: [
        "Quit Mel (Cmd-Q).",
        "Copy Mel.app into /Applications (or ~/Applications).",
        "Eject the disk image, open Mel from Applications, and try again — or download the update manually from GitHub Releases.",
      ],
    };
  }

  // 3. Check Applications folder allowlist (/Applications, ~/Applications, and optional rehearsal dir).
  const homeDir = path.resolve(options.homeDir?.trim() || os.homedir());
  const allowedDirs = [
    safeRealpath("/Applications"),
    safeRealpath(path.join(homeDir, "Applications")),
  ];
  const extraTestDir =
    options.allowedTestApplicationsDir !== undefined
      ? (options.allowedTestApplicationsDir ?? "").trim()
      : MEL_BUILD_ALLOW_TEST_APPLICATIONS_DIR;
  if (extraTestDir) {
    allowedDirs.push(safeRealpath(extraTestDir));
  }

  const isInAllowedApplications = allowedDirs.some((dir) => dir === parentDir);
  if (!isInAllowedApplications) {
    return {
      ok: false,
      reason: "outside_applications",
      heading: "Move Mel into Applications to update automatically",
      message: `Mel is currently running from ${parentDir}, outside Applications, so it will not replace files there.`,
      steps: [
        "Quit Mel (Cmd-Q).",
        "Move Mel.app into /Applications (or ~/Applications).",
        "Open Mel from Applications and click Check for updates again, or download the update manually from GitHub Releases.",
      ],
    };
  }

  // 4. Check write permissions on both Applications folder and existing Mel.app.
  const checkWritable = options.checkWritableFn ?? defaultCheckWritableDirAndBundle;
  if (!checkWritable(parentDir, realAppPath)) {
    return {
      ok: false,
      reason: "not_writable",
      heading: "Mel does not have permission to replace itself",
      message: `Your user account cannot write to ${realAppPath} (for example, it may be owned by another user or read-only).`,
      steps: [
        "Download the new Mel archive manually from GitHub Releases.",
        "Quit Mel (Cmd-Q) and replace Mel.app in Applications in Finder (macOS will ask for your administrator password if needed).",
        "Open the new Mel.app to finish updating.",
      ],
    };
  }

  return { ok: true, appPath: realAppPath, parentDir };
}

export function requiredFreeBytesForUpdate(zipSize: number): number {
  // F226: Need room for the downloaded zip (~1x), unpacked app in staging (~2.5x),
  // and the sibling copy next to Mel.app before the atomic swap (~2.5x), plus safety buffer.
  return Math.max(zipSize * 6 + 64 * 1024 * 1024, 250 * 1024 * 1024);
}

export function formatMegabytes(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(1)} GB`;
  }
  return `${Math.max(1, Math.round(mb))} MB`;
}

export type FreeSpaceCheckResult =
  | { ok: true; freeBytes: number }
  | { ok: false; freeBytes: number; requiredBytes: number; message: string };

export function defaultGetFreeBytes(dirPath: string): number {
  fs.mkdirSync(dirPath, { recursive: true });
  const stats = fs.statfsSync(dirPath);
  return Number(stats.bavail) * Number(stats.bsize);
}

export function checkFreeSpaceForUpdate(options: {
  dirs: string[];
  zipSize: number;
  requiredBytesOverride?: number;
  getFreeBytesFn?: (dirPath: string) => number;
}): FreeSpaceCheckResult {
  const requiredBytes = options.requiredBytesOverride ?? requiredFreeBytesForUpdate(options.zipSize);
  const getFree = options.getFreeBytesFn ?? defaultGetFreeBytes;
  let minFree = Number.POSITIVE_INFINITY;
  for (const dir of options.dirs) {
    if (!dir) continue;
    try {
      const free = getFree(dir);
      if (free < minFree) minFree = free;
      if (free < requiredBytes) {
        return {
          ok: false,
          freeBytes: free,
          requiredBytes,
          message: `Not enough free disk space to download and unpack the update. Need about ${formatMegabytes(requiredBytes)} free, but only ${formatMegabytes(free)} is available.`,
        };
      }
    } catch {
      // If statfs fails on a non-existent or virtual path, continue checking remaining dirs.
    }
  }
  return { ok: true, freeBytes: Number.isFinite(minFree) ? minFree : requiredBytes };
}

export type UpdateDownloadStage =
  | "checking_space"
  | "downloading"
  | "verifying_checksum"
  | "extracting"
  | "verifying_app";

export interface UpdateDownloadProgress {
  stage: UpdateDownloadStage;
  headline: string;
  detail: string;
  downloadedBytes: number;
  totalBytes: number;
  percent: number | null;
}

export type UpdateDownloadFailureCode =
  | "cancelled"
  | "disk_full"
  | "no_internet"
  | "stalled"
  | "disallowed_redirect"
  | "size_exceeded"
  | "checksum_mismatch"
  | "bad_signature"
  | "bad_identity"
  | "bad_version"
  | "extract_failed";

export type UpdateDownloadOutcome =
  | {
      ok: true;
      stagingDir: string;
      zipPath: string;
      stagedAppPath: string;
      version: string;
    }
  | {
      ok: false;
      code: UpdateDownloadFailureCode;
      message: string;
      detail?: string;
    };

export interface VerifiedAppBundleResult {
  ok: true;
  version: string;
  bundleId: string;
}

export type VerifyAppBundleOutcome =
  | VerifiedAppBundleResult
  | {
      ok: false;
      code: "bad_signature" | "bad_identity" | "bad_version";
      message: string;
      detail: string;
    };

interface AsyncCommandResult {
  status: number | null;
  stdout: string;
  stderr: string;
  aborted: boolean;
  timedOut: boolean;
  error: Error | null;
}

/**
 * Run a child command asynchronously without blocking the Electron main-process event loop,
 * honouring `AbortSignal` and `timeoutMs` by terminating the subprocess promptly (F221).
 */
export function runCommandAsync(
  command: string,
  args: string[],
  options: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<AsyncCommandResult> {
  return new Promise((resolve) => {
    if (options.signal?.aborted) {
      resolve({
        status: null,
        stdout: "",
        stderr: "",
        aborted: true,
        timedOut: false,
        error: null,
      });
      return;
    }

    let child: childProcess.ChildProcess;
    try {
      child = childProcess.spawn(command, args, {
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch (err) {
      resolve({
        status: null,
        stdout: "",
        stderr: "",
        aborted: false,
        timedOut: false,
        error: err instanceof Error ? err : new Error(String(err)),
      });
      return;
    }

    let stdout = "";
    let stderr = "";
    let settled = false;
    let aborted = false;
    let timedOut = false;
    let killTimer: ReturnType<typeof setTimeout> | null = null;
    let timeoutTimer: ReturnType<typeof setTimeout> | null = null;

    const killChild = () => {
      try {
        child.kill("SIGTERM");
      } catch {
        // ignore
      }
      if (!killTimer) {
        killTimer = setTimeout(() => {
          try {
            child.kill("SIGKILL");
          } catch {
            // ignore
          }
        }, 400);
        killTimer.unref?.();
      }
    };

    const cleanup = () => {
      if (timeoutTimer) {
        clearTimeout(timeoutTimer);
        timeoutTimer = null;
      }
      if (killTimer) {
        clearTimeout(killTimer);
        killTimer = null;
      }
      if (options.signal) {
        options.signal.removeEventListener("abort", onAbort);
      }
    };

    const finish = (res: AsyncCommandResult) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(res);
    };

    const onAbort = () => {
      aborted = true;
      killChild();
    };

    if (options.signal) {
      options.signal.addEventListener("abort", onAbort, { once: true });
    }
    if (options.timeoutMs && options.timeoutMs > 0) {
      timeoutTimer = setTimeout(() => {
        timedOut = true;
        killChild();
      }, options.timeoutMs);
      timeoutTimer.unref?.();
    }

    child.stdout?.setEncoding("utf-8");
    child.stderr?.setEncoding("utf-8");
    child.stdout?.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr?.on("data", (chunk: string) => {
      stderr += chunk;
    });

    child.once("error", (err) => {
      finish({ status: null, stdout, stderr, aborted, timedOut, error: err });
    });
    child.once("close", (code) => {
      finish({ status: code, stdout, stderr, aborted, timedOut, error: null });
    });
  });
}

function readPlistString(plistPath: string, key: string): string | null {
  try {
    const out = childProcess.execFileSync(
      "/usr/libexec/PlistBuddy",
      ["-c", `Print :${key}`, plistPath],
      { encoding: "utf-8", stdio: ["ignore", "pipe", "pipe"], timeout: 5_000 },
    );
    return out.trim() || null;
  } catch {
    return null;
  }
}

async function readPlistStringAsync(
  plistPath: string,
  key: string,
  signal?: AbortSignal,
): Promise<string | null> {
  const res = await runCommandAsync(
    "/usr/libexec/PlistBuddy",
    ["-c", `Print :${key}`, plistPath],
    { signal, timeoutMs: 5_000 },
  );
  if (res.aborted) {
    const err = new Error("Verification cancelled.");
    err.name = "AbortError";
    throw err;
  }
  if (res.error || res.timedOut || res.status !== 0) return null;
  return res.stdout.trim() || null;
}

function verifyBundledInstallerManifestVersion(
  stagedAppPath: string,
  expectedVersion: string,
): VerifyAppBundleOutcome | null {
  const instManifestPath = path.join(
    stagedAppPath,
    "Contents",
    "Resources",
    "installer",
    "manifest.json",
  );
  let instRaw: string | null = null;
  try {
    instRaw = fs.readFileSync(instManifestPath, "utf-8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      return {
        ok: false,
        code: "bad_identity",
        message: "Update refused — the bundled installer manifest is unreadable.",
        detail: `Could not read ${instManifestPath}.`,
      };
    }
  }
  if (instRaw !== null) {
    try {
      const parsed = JSON.parse(instRaw) as { version?: unknown };
      if (parsed.version !== expectedVersion) {
        return {
          ok: false,
          code: "bad_version",
          message:
            "Update refused — the bundled Mel engine version does not match the app version.",
          detail: `Expected installer version ${expectedVersion}, got ${String(parsed.version ?? "missing")}.`,
        };
      }
    } catch {
      return {
        ok: false,
        code: "bad_identity",
        message: "Update refused — the bundled installer manifest is unreadable.",
        detail: `Could not parse ${instManifestPath}.`,
      };
    }
  }
  return null;
}

/**
 * Asynchronous version of `verifyExtractedAppBundle` (F221): runs `codesign` and
 * `PlistBuddy` asynchronously without blocking the Electron main process, and aborts
 * promptly if the user cancels or closes the update window.
 */
export async function verifyExtractedAppBundleAsync(options: {
  stagedAppPath: string;
  expectedVersion: string;
  currentVersion: string;
  expectedBundleId?: string;
  signal?: AbortSignal;
}): Promise<VerifyAppBundleOutcome> {
  const expectedBundleId = options.expectedBundleId ?? EXPECTED_APP_BUNDLE_ID;

  if (options.signal?.aborted) {
    const err = new Error("Verification cancelled.");
    err.name = "AbortError";
    throw err;
  }

  let stat: fs.Stats;
  try {
    stat = fs.lstatSync(options.stagedAppPath);
  } catch {
    return {
      ok: false,
      code: "bad_identity",
      message: "Downloaded archive does not contain Mel.app.",
      detail: `Missing app bundle at ${options.stagedAppPath}.`,
    };
  }
  if (!stat.isDirectory() || stat.isSymbolicLink()) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Downloaded Mel.app is not a valid application bundle.",
      detail: "Expected a real Mel.app directory (symlinks are refused).",
    };
  }

  const infoPlist = path.join(options.stagedAppPath, "Contents", "Info.plist");
  if (!fs.existsSync(infoPlist)) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Downloaded Mel.app is missing Info.plist.",
      detail: `Missing ${infoPlist}.`,
    };
  }

  // 1. Check macOS app code signature asynchronously (F221).
  const csRes = await runCommandAsync(
    "codesign",
    ["--verify", "--deep", "--strict", options.stagedAppPath],
    { signal: options.signal, timeoutMs: 30_000 },
  );
  if (csRes.aborted) {
    const err = new Error("Signature verification cancelled.");
    err.name = "AbortError";
    throw err;
  }
  if (csRes.error || csRes.timedOut || csRes.status !== 0) {
    const detail = (
      csRes.stderr ||
      csRes.stdout ||
      csRes.error?.message ||
      (csRes.timedOut ? "codesign timed out" : "codesign failed")
    ).trim();
    return {
      ok: false,
      code: "bad_signature",
      message: "Update refused — the downloaded app's signature is invalid.",
      detail,
    };
  }

  // 2. Check app identity (bundle ID + main executable).
  const bundleId = await readPlistStringAsync(infoPlist, "CFBundleIdentifier", options.signal);
  if (bundleId !== expectedBundleId) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Update refused — the downloaded app is not Mel.",
      detail: `Expected bundle identifier ${expectedBundleId}, got ${bundleId ?? "missing"}.`,
    };
  }

  const bundleExec = await readPlistStringAsync(infoPlist, "CFBundleExecutable", options.signal);
  const execFile = path.join(
    options.stagedAppPath,
    "Contents",
    "MacOS",
    bundleExec || EXPECTED_APP_EXECUTABLE,
  );
  if (bundleExec !== EXPECTED_APP_EXECUTABLE || !fs.existsSync(execFile)) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Update refused — the downloaded app is missing the Mel executable.",
      detail: `Expected executable ${EXPECTED_APP_EXECUTABLE}, got ${bundleExec ?? "missing"}.`,
    };
  }

  // 3. Check app version matches the signed manifest and is strictly newer than currentVersion.
  const bundleVersion = await readPlistStringAsync(
    infoPlist,
    "CFBundleShortVersionString",
    options.signal,
  );
  if (!bundleVersion || bundleVersion !== options.expectedVersion) {
    return {
      ok: false,
      code: "bad_version",
      message: "Update refused — the downloaded app's version does not match the signed release.",
      detail: `Expected version ${options.expectedVersion}, got ${bundleVersion ?? "missing"}.`,
    };
  }

  const cmp = compareSemver(bundleVersion, options.currentVersion);
  if (cmp === null || cmp <= 0) {
    return {
      ok: false,
      code: "bad_version",
      message: "Update refused — Mel will not replace itself with an older or same version.",
      detail: `Downloaded version ${bundleVersion} is not newer than current version ${options.currentVersion}.`,
    };
  }

  // 4. Cross-check bundled installer manifest version if present.
  const instErr = verifyBundledInstallerManifestVersion(
    options.stagedAppPath,
    options.expectedVersion,
  );
  if (instErr) return instErr;

  return { ok: true, version: bundleVersion, bundleId };
}

/**
 * Verify an extracted `Mel.app` bundle before replacing anything:
 * 1. Real `.app` directory (not a symlink) with `Contents/Info.plist`.
 * 2. Valid `codesign --verify --deep --strict`.
 * 3. `CFBundleIdentifier === "com.maverickharness.mel"` and `CFBundleExecutable === "Mel"`.
 * 4. `CFBundleShortVersionString === manifest.version` and strictly newer than `currentVersion`.
 * 5. If bundled installer manifest exists, its version matches `manifest.version`.
 */
export function verifyExtractedAppBundle(options: {
  stagedAppPath: string;
  expectedVersion: string;
  currentVersion: string;
  expectedBundleId?: string;
}): VerifyAppBundleOutcome {
  const expectedBundleId = options.expectedBundleId ?? EXPECTED_APP_BUNDLE_ID;

  let stat: fs.Stats;
  try {
    stat = fs.lstatSync(options.stagedAppPath);
  } catch {
    return {
      ok: false,
      code: "bad_identity",
      message: "Downloaded archive does not contain Mel.app.",
      detail: `Missing app bundle at ${options.stagedAppPath}.`,
    };
  }
  if (!stat.isDirectory() || stat.isSymbolicLink()) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Downloaded Mel.app is not a valid application bundle.",
      detail: "Expected a real Mel.app directory (symlinks are refused).",
    };
  }

  const infoPlist = path.join(options.stagedAppPath, "Contents", "Info.plist");
  if (!fs.existsSync(infoPlist)) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Downloaded Mel.app is missing Info.plist.",
      detail: `Missing ${infoPlist}.`,
    };
  }

  // 1. Check macOS app code signature.
  const csRes = childProcess.spawnSync(
    "codesign",
    ["--verify", "--deep", "--strict", options.stagedAppPath],
    { encoding: "utf-8", timeout: 30_000 },
  );
  if (csRes.error || csRes.status !== 0) {
    const detail = (csRes.stderr || csRes.stdout || csRes.error?.message || "codesign failed").trim();
    return {
      ok: false,
      code: "bad_signature",
      message: "Update refused — the downloaded app's signature is invalid.",
      detail,
    };
  }

  // 2. Check app identity (bundle ID + main executable).
  const bundleId = readPlistString(infoPlist, "CFBundleIdentifier");
  if (bundleId !== expectedBundleId) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Update refused — the downloaded app is not Mel.",
      detail: `Expected bundle identifier ${expectedBundleId}, got ${bundleId ?? "missing"}.`,
    };
  }

  const bundleExec = readPlistString(infoPlist, "CFBundleExecutable");
  const execFile = path.join(
    options.stagedAppPath,
    "Contents",
    "MacOS",
    bundleExec || EXPECTED_APP_EXECUTABLE,
  );
  if (bundleExec !== EXPECTED_APP_EXECUTABLE || !fs.existsSync(execFile)) {
    return {
      ok: false,
      code: "bad_identity",
      message: "Update refused — the downloaded app is missing the Mel executable.",
      detail: `Expected executable ${EXPECTED_APP_EXECUTABLE}, got ${bundleExec ?? "missing"}.`,
    };
  }

  // 3. Check app version matches the signed manifest and is strictly newer than currentVersion.
  const bundleVersion = readPlistString(infoPlist, "CFBundleShortVersionString");
  if (!bundleVersion || bundleVersion !== options.expectedVersion) {
    return {
      ok: false,
      code: "bad_version",
      message: "Update refused — the downloaded app's version does not match the signed release.",
      detail: `Expected version ${options.expectedVersion}, got ${bundleVersion ?? "missing"}.`,
    };
  }

  const cmp = compareSemver(bundleVersion, options.currentVersion);
  if (cmp === null || cmp <= 0) {
    return {
      ok: false,
      code: "bad_version",
      message: "Update refused — Mel will not replace itself with an older or same version.",
      detail: `Downloaded version ${bundleVersion} is not newer than current version ${options.currentVersion}.`,
    };
  }

  // 4. Cross-check bundled installer manifest version if present (avoid existsSync+readFileSync race).
  const instManifestPath = path.join(
    options.stagedAppPath,
    "Contents",
    "Resources",
    "installer",
    "manifest.json",
  );
  let instRaw: string | null = null;
  try {
    instRaw = fs.readFileSync(instManifestPath, "utf-8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      return {
        ok: false,
        code: "bad_identity",
        message: "Update refused — the bundled installer manifest is unreadable.",
        detail: `Could not read ${instManifestPath}.`,
      };
    }
  }
  if (instRaw !== null) {
    try {
      const parsed = JSON.parse(instRaw) as { version?: unknown };
      if (parsed.version !== options.expectedVersion) {
        return {
          ok: false,
          code: "bad_version",
          message:
            "Update refused — the bundled Mel engine version does not match the app version.",
          detail: `Expected installer version ${options.expectedVersion}, got ${String(parsed.version ?? "missing")}.`,
        };
      }
    } catch {
      return {
        ok: false,
        code: "bad_identity",
        message: "Update refused — the bundled installer manifest is unreadable.",
        detail: `Could not parse ${instManifestPath}.`,
      };
    }
  }

  return { ok: true, version: bundleVersion, bundleId };
}

export function extractZipWithDitto(zipPath: string, extractDir: string): void {
  fs.mkdirSync(extractDir, { recursive: true });
  const res = childProcess.spawnSync("ditto", ["-x", "-k", zipPath, extractDir], {
    encoding: "utf-8",
    timeout: 120_000,
  });
  if (res.error || res.status !== 0) {
    const detail = (res.stderr || res.stdout || res.error?.message || "ditto failed").trim();
    throw new Error(`Could not unpack downloaded zip: ${detail}`);
  }
}

/**
 * Unpack the downloaded zip asynchronously with `ditto` so the Electron main process
 * stays responsive and honours Cancel / window close immediately (F221).
 */
export async function extractZipWithDittoAsync(
  zipPath: string,
  extractDir: string,
  signal?: AbortSignal,
): Promise<void> {
  if (signal?.aborted) {
    const err = new Error("Extraction cancelled.");
    err.name = "AbortError";
    throw err;
  }
  fs.mkdirSync(extractDir, { recursive: true });
  const res = await runCommandAsync("ditto", ["-x", "-k", zipPath, extractDir], {
    signal,
    timeoutMs: 120_000,
  });
  if (res.aborted) {
    const err = new Error("Extraction cancelled.");
    err.name = "AbortError";
    throw err;
  }
  if (res.error || res.timedOut || res.status !== 0) {
    const detail = (
      res.stderr ||
      res.stdout ||
      res.error?.message ||
      (res.timedOut ? "ditto timed out" : "ditto failed")
    ).trim();
    throw new Error(`Could not unpack downloaded zip: ${detail}`);
  }
}

export interface DownloadAndVerifyHandle {
  promise: Promise<UpdateDownloadOutcome>;
  cancel: () => void;
}

export interface DownloadAndVerifyOptions {
  manifest: SignedUpdateManifest;
  downloadUrl: string;
  allowCustomHost: boolean;
  currentVersion: string;
  stagingDir: string;
  targetParentDir?: string;
  requiredFreeBytesOverride?: number;
  stallTimeoutMs?: number;
  fetchImpl?: FetchLike;
  getFreeBytesFn?: (dirPath: string) => number;
  extractZipFn?: (
    zipPath: string,
    extractDir: string,
    signal?: AbortSignal,
  ) => void | Promise<void>;
  verifyAppBundleFn?: (opts: {
    stagedAppPath: string;
    expectedVersion: string;
    currentVersion: string;
    signal?: AbortSignal;
  }) => VerifyAppBundleOutcome | Promise<VerifyAppBundleOutcome>;
  onProgress?: (ev: UpdateDownloadProgress) => void;
  logger?: ServerLogger;
}

/**
 * Download the signed release zip into `stagingDir`, enforcing:
 * - Free disk space check before downloading
 * - GitHub-only HTTPS URLs across all manual redirects (max 5 hops)
 * - Inactivity/stall timeout across headers and body chunks
 * - Strict byte cap (stops immediately if response exceeds `manifest.size`)
 * - Exact file size and SHA-256 checksum match
 * - Extraction + `codesign`, `CFBundleIdentifier`, `CFBundleExecutable`, and version checks
 * - Full deletion of partial/staging files on cancel or any failure
 */
export function startDownloadAndVerifyUpdate(
  options: DownloadAndVerifyOptions,
): DownloadAndVerifyHandle {
  const controller = new AbortController();
  let cancelled = false;
  let stallTimedOut = false;

  const cancel = () => {
    cancelled = true;
    controller.abort();
  };

  const cleanupStaging = () => {
    try {
      fs.rmSync(options.stagingDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  };

  const promise = (async (): Promise<UpdateDownloadOutcome> => {
    const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    const stallTimeoutMs = options.stallTimeoutMs ?? DEFAULT_DOWNLOAD_STALL_TIMEOUT_MS;
    const { manifest } = options;

    // 1. Check free disk space BEFORE downloading anything.
    options.onProgress?.({
      stage: "checking_space",
      headline: `Updating Mel to v${manifest.version}…`,
      detail: "Checking available disk space…",
      downloadedBytes: 0,
      totalBytes: manifest.size,
      percent: 0,
    });

    const dirsToCheck = [path.dirname(options.stagingDir)];
    if (options.targetParentDir) dirsToCheck.push(options.targetParentDir);
    const spaceCheck = checkFreeSpaceForUpdate({
      dirs: dirsToCheck,
      zipSize: manifest.size,
      requiredBytesOverride: options.requiredFreeBytesOverride,
      getFreeBytesFn: options.getFreeBytesFn,
    });
    if (!spaceCheck.ok) {
      cleanupStaging();
      return {
        ok: false,
        code: "disk_full",
        message: spaceCheck.message,
      };
    }

    // 2. Validate initial download URL.
    if (!isAllowedGitHubDownloadUrl(options.downloadUrl, options.allowCustomHost)) {
      cleanupStaging();
      return {
        ok: false,
        code: "disallowed_redirect",
        message: "Update refused — download address is not a trusted GitHub HTTPS URL.",
        detail: options.downloadUrl,
      };
    }

    // Reject older/equal versions before downloading anything.
    const verCmp = compareSemver(manifest.version, options.currentVersion);
    if (verCmp === null || verCmp <= 0) {
      cleanupStaging();
      return {
        ok: false,
        code: "bad_version",
        message: "Update refused — Mel will not download an older or same version.",
      };
    }

    fs.mkdirSync(options.stagingDir, { recursive: true, mode: 0o700 });
    const partPath = path.join(options.stagingDir, `${manifest.filename}.part`);
    const zipPath = path.join(options.stagingDir, manifest.filename);
    const extractDir = path.join(options.stagingDir, "extracted");

    let stallTimer: ReturnType<typeof setTimeout> | null = null;
    const armStallTimer = () => {
      if (stallTimer) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => {
        stallTimedOut = true;
        controller.abort();
      }, stallTimeoutMs);
    };
    const clearStallTimer = () => {
      if (stallTimer) {
        clearTimeout(stallTimer);
        stallTimer = null;
      }
    };

    let onAbortListener: (() => void) | null = null;
    const abortPromise = new Promise<never>((_resolve, reject) => {
      if (controller.signal.aborted) {
        reject(new Error("aborted"));
        return;
      }
      onAbortListener = () => reject(new Error("aborted"));
      controller.signal.addEventListener("abort", onAbortListener, { once: true });
    });
    abortPromise.catch(() => {});

    let outFd: number | null = null;
    try {
      // 3. Follow redirects manually, verifying EVERY hop stays on allowed GitHub hosts.
      let currentUrl = options.downloadUrl;
      let resp: Response | null = null;

      for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
        if (cancelled) {
          cleanupStaging();
          return { ok: false, code: "cancelled", message: "Update download cancelled." };
        }
        armStallTimer();
        let hopResp: Response;
        try {
          hopResp = await Promise.race([
            fetchImpl(currentUrl, {
              method: "GET",
              headers: {
                Accept: "application/octet-stream",
                "User-Agent": UPDATE_CHECK_USER_AGENT,
              },
              credentials: "omit",
              redirect: "manual",
              signal: controller.signal,
            }),
            abortPromise,
          ]);
        } catch {
          clearStallTimer();
          cleanupStaging();
          if (cancelled) {
            return { ok: false, code: "cancelled", message: "Update download cancelled." };
          }
          if (stallTimedOut) {
            return {
              ok: false,
              code: "stalled",
              message: "The download stalled before GitHub responded. Try again.",
            };
          }
          return {
            ok: false,
            code: "no_internet",
            message: "Could not reach GitHub to download the update. Check your internet connection.",
          };
        }

        if (
          hopResp.status === 301 ||
          hopResp.status === 302 ||
          hopResp.status === 303 ||
          hopResp.status === 307 ||
          hopResp.status === 308
        ) {
          await hopResp.body?.cancel().catch(() => {});
          const loc = hopResp.headers.get("location")?.trim();
          if (!loc || hop === MAX_REDIRECTS) {
            clearStallTimer();
            cleanupStaging();
            return {
              ok: false,
              code: "disallowed_redirect",
              message: "Update refused — invalid or excessive redirect from GitHub.",
            };
          }
          let resolvedNext: string;
          try {
            resolvedNext = new URL(loc, currentUrl).toString();
          } catch {
            clearStallTimer();
            cleanupStaging();
            return {
              ok: false,
              code: "disallowed_redirect",
              message: "Update refused — malformed redirect URL.",
            };
          }
          if (!isAllowedGitHubDownloadUrl(resolvedNext, options.allowCustomHost)) {
            clearStallTimer();
            cleanupStaging();
            return {
              ok: false,
              code: "disallowed_redirect",
              message: "Update refused — download redirected away from GitHub.",
              detail: resolvedNext,
            };
          }
          currentUrl = resolvedNext;
          continue;
        }

        resp = hopResp;
        break;
      }

      if (!resp || !resp.ok) {
        clearStallTimer();
        await resp?.body?.cancel().catch(() => {});
        cleanupStaging();
        return {
          ok: false,
          code: "no_internet",
          message: resp
            ? `GitHub returned HTTP ${resp.status} while downloading the update.`
            : "Could not download the update from GitHub.",
        };
      }

      // Check Content-Length upfront if provided.
      const contentLenHeader = resp.headers.get("content-length");
      if (contentLenHeader) {
        const declaredLen = Number(contentLenHeader);
        if (Number.isFinite(declaredLen) && declaredLen > manifest.size) {
          clearStallTimer();
          await resp.body?.cancel().catch(() => {});
          cleanupStaging();
          return {
            ok: false,
            code: "size_exceeded",
            message: "Update refused — download is larger than the signed release size.",
            detail: `Declared size ${declaredLen} bytes exceeds signed size ${manifest.size} bytes.`,
          };
        }
      }

      // 4. Stream response body to `.part`, enforcing exact byte cap and stall timeout.
      options.logger?.info(
        `Downloading Mel v${manifest.version} (${manifest.filename}, ${manifest.size} bytes).`,
      );
      outFd = fs.openSync(partPath, "wx", 0o600);
      const hash = crypto.createHash("sha256");
      let downloadedBytes = 0;
      let lastProgressAt = 0;

      const emitDownloadProgress = (force = false) => {
        const now = Date.now();
        if (!force && now - lastProgressAt < 150) return;
        lastProgressAt = now;
        const pct = Math.min(100, Math.round((downloadedBytes / manifest.size) * 100));
        options.onProgress?.({
          stage: "downloading",
          headline: `Downloading Mel v${manifest.version}…`,
          detail: `${formatMegabytes(downloadedBytes)} of ${formatMegabytes(manifest.size)} (${pct}%)`,
          downloadedBytes,
          totalBytes: manifest.size,
          percent: pct,
        });
      };
      emitDownloadProgress(true);

      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        try {
          while (true) {
            armStallTimer();
            const readRes = await Promise.race([reader.read(), abortPromise]);
            if (readRes.done) break;
            const chunk = readRes.value;
            if (!chunk || chunk.byteLength === 0) continue;

            downloadedBytes += chunk.byteLength;
            if (downloadedBytes > manifest.size) {
              clearStallTimer();
              await reader.cancel().catch(() => {});
              controller.abort();
              fs.closeSync(outFd);
              outFd = null;
              cleanupStaging();
              return {
                ok: false,
                code: "size_exceeded",
                message: "Update refused — download exceeded the signed release size.",
                detail: `Received more than ${manifest.size} bytes.`,
              };
            }

            const buf = Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength);
            fs.writeSync(outFd, buf);
            hash.update(buf);
            emitDownloadProgress();
          }
        } catch (err) {
          clearStallTimer();
          await reader.cancel().catch(() => {});
          if (outFd !== null) {
            fs.closeSync(outFd);
            outFd = null;
          }
          cleanupStaging();
          if (cancelled) {
            return { ok: false, code: "cancelled", message: "Update download cancelled." };
          }
          if (stallTimedOut) {
            return {
              ok: false,
              code: "stalled",
              message: "The download stalled before finishing. Partial files were deleted.",
            };
          }
          const msg = err instanceof Error ? err.message : String(err);
          if (/ENOSPC/i.test(msg)) {
            return {
              ok: false,
              code: "disk_full",
              message: "Ran out of disk space while downloading the update.",
            };
          }
          return {
            ok: false,
            code: "no_internet",
            message: "Download interrupted before finishing. Check your connection and try again.",
          };
        } finally {
          try {
            reader.releaseLock();
          } catch {
            // ignore
          }
        }
      } else {
        // Fallback for mock Responses without a ReadableStream body.
        armStallTimer();
        let arrBuf: ArrayBuffer;
        try {
          arrBuf = await Promise.race([resp.arrayBuffer(), abortPromise]);
        } catch {
          clearStallTimer();
          if (outFd !== null) {
            fs.closeSync(outFd);
            outFd = null;
          }
          cleanupStaging();
          if (cancelled) {
            return { ok: false, code: "cancelled", message: "Update download cancelled." };
          }
          if (stallTimedOut) {
            return {
              ok: false,
              code: "stalled",
              message: "The download stalled before finishing. Partial files were deleted.",
            };
          }
          return {
            ok: false,
            code: "no_internet",
            message: "Download interrupted before finishing. Check your connection and try again.",
          };
        }
        const buf = Buffer.from(arrBuf);
        downloadedBytes = buf.byteLength;
        if (downloadedBytes > manifest.size) {
          clearStallTimer();
          fs.closeSync(outFd);
          outFd = null;
          cleanupStaging();
          return {
            ok: false,
            code: "size_exceeded",
            message: "Update refused — download exceeded the signed release size.",
            detail: `Received ${downloadedBytes} bytes (signed size: ${manifest.size} bytes).`,
          };
        }
        fs.writeSync(outFd, buf);
        hash.update(buf);
      }

      clearStallTimer();
      fs.closeSync(outFd);
      outFd = null;

      if (cancelled) {
        cleanupStaging();
        return { ok: false, code: "cancelled", message: "Update download cancelled." };
      }

      // 5. Verify exact file size and SHA-256 checksum.
      options.onProgress?.({
        stage: "verifying_checksum",
        headline: `Verifying Mel v${manifest.version}…`,
        detail: "Checking file size and SHA-256 checksum…",
        downloadedBytes,
        totalBytes: manifest.size,
        percent: 100,
      });

      if (downloadedBytes !== manifest.size) {
        cleanupStaging();
        return {
          ok: false,
          code: "checksum_mismatch",
          message: "Update refused — downloaded file size does not match the signed release.",
          detail: `Expected ${manifest.size} bytes, got ${downloadedBytes} bytes.`,
        };
      }

      const actualSha = hash.digest("hex").toLowerCase();
      if (actualSha !== manifest.sha256.toLowerCase()) {
        cleanupStaging();
        return {
          ok: false,
          code: "checksum_mismatch",
          message: "Update refused — downloaded file checksum does not match the signed release.",
          detail: `Expected ${manifest.sha256.slice(0, 12)}…, got ${actualSha.slice(0, 12)}….`,
        };
      }

      fs.renameSync(partPath, zipPath);
      options.logger?.info(`Verified zip size and SHA-256 for Mel v${manifest.version}.`);

      if (cancelled) {
        cleanupStaging();
        return { ok: false, code: "cancelled", message: "Update download cancelled." };
      }

      // 6. Extract archive into staging directory asynchronously (F221).
      options.onProgress?.({
        stage: "extracting",
        headline: `Unpacking Mel v${manifest.version}…`,
        detail: "Extracting application bundle…",
        downloadedBytes,
        totalBytes: manifest.size,
        percent: 100,
      });

      try {
        const extractFn = options.extractZipFn ?? extractZipWithDittoAsync;
        await extractFn(zipPath, extractDir, controller.signal);
      } catch (err) {
        cleanupStaging();
        if (cancelled || (err instanceof Error && err.name === "AbortError")) {
          return { ok: false, code: "cancelled", message: "Update download cancelled." };
        }
        return {
          ok: false,
          code: "extract_failed",
          message: "Could not unpack the downloaded update archive.",
          detail: err instanceof Error ? err.message : String(err),
        };
      }

      if (cancelled) {
        cleanupStaging();
        return { ok: false, code: "cancelled", message: "Update download cancelled." };
      }

      // 7. Verify app signature, identity, and version asynchronously BEFORE touching the installed app (F221).
      options.onProgress?.({
        stage: "verifying_app",
        headline: `Verifying Mel v${manifest.version}…`,
        detail: "Checking app signature, identity, and version…",
        downloadedBytes,
        totalBytes: manifest.size,
        percent: 100,
      });

      const stagedAppPath = path.join(extractDir, "Mel.app");
      const verifyFn = options.verifyAppBundleFn ?? verifyExtractedAppBundleAsync;
      let appCheck: VerifyAppBundleOutcome;
      try {
        appCheck = await verifyFn({
          stagedAppPath,
          expectedVersion: manifest.version,
          currentVersion: options.currentVersion,
          signal: controller.signal,
        });
      } catch (err) {
        cleanupStaging();
        if (cancelled || (err instanceof Error && err.name === "AbortError")) {
          return { ok: false, code: "cancelled", message: "Update download cancelled." };
        }
        return {
          ok: false,
          code: "bad_signature",
          message: "Update refused — could not verify the downloaded app.",
          detail: err instanceof Error ? err.message : String(err),
        };
      }
      if (cancelled) {
        cleanupStaging();
        return { ok: false, code: "cancelled", message: "Update download cancelled." };
      }
      if (!appCheck.ok) {
        cleanupStaging();
        return {
          ok: false,
          code: appCheck.code,
          message: appCheck.message,
          detail: appCheck.detail,
        };
      }

      options.logger?.info(
        `Verified extracted Mel.app v${appCheck.version} (${appCheck.bundleId}) signature and identity.`,
      );

      return {
        ok: true,
        stagingDir: options.stagingDir,
        zipPath,
        stagedAppPath,
        version: appCheck.version,
      };
    } catch (err) {
      clearStallTimer();
      if (outFd !== null) {
        try {
          fs.closeSync(outFd);
        } catch {
          // ignore
        }
      }
      cleanupStaging();
      if (cancelled) {
        return { ok: false, code: "cancelled", message: "Update download cancelled." };
      }
      return {
        ok: false,
        code: "no_internet",
        message: "Update download failed unexpectedly.",
        detail: err instanceof Error ? err.message : String(err),
      };
    } finally {
      clearStallTimer();
      if (onAbortListener) {
        controller.signal.removeEventListener("abort", onAbortListener);
      }
    }
  })();

  return { promise, cancel };
}

function shQuote(value: string): string {
  return `'${value.replaceAll("'", `'\\''`)}'`;
}

/**
 * Env vars propagated to `open -n --env ...` ONLY during local rehearsal builds
 * (so a rehearsal stays strictly inside its scratch HOME / userData / uv dirs).
 */
export const REHEARSAL_PASSTHROUGH_ENV_KEYS = [
  "HOME",
  "PATH",
  "MEL_DESKTOP_USER_DATA",
  "MEL_DESKTOP_LOG_DIR",
  "MEL_EXECUTABLE",
  "MEL_WORKSPACE",
  "UV_TOOL_DIR",
  "UV_TOOL_BIN_DIR",
  "UV_PYTHON_INSTALL_DIR",
  "UV_CACHE_DIR",
  "OPENAI_API_KEY",
  "ANTHROPIC_API_KEY",
  "OPENROUTER_API_KEY",
  "OLLAMA_BASE_URL",
  "LMSTUDIO_BASE_URL",
] as const;

export function buildOpenAppCommandLine(options: {
  appPathVar: string;
  rehearsalEnv?: NodeJS.ProcessEnv | null;
}): string {
  const envFlags: string[] = [];
  if (options.rehearsalEnv) {
    for (const key of REHEARSAL_PASSTHROUGH_ENV_KEYS) {
      const val = options.rehearsalEnv[key];
      if (typeof val === "string" && val.length > 0) {
        envFlags.push(`--env ${shQuote(`${key}=${val}`)}`);
      }
    }
  }
  const envPart = envFlags.length > 0 ? ` ${envFlags.join(" ")}` : "";
  return `/usr/bin/open -n${envPart} "$${options.appPathVar}"`;
}

export interface SwapHelperOptions {
  oldPid: number;
  pending: PendingUpdateState;
  pendingJsonPath: string;
  bootTimeoutSec?: number;
  exitTimeoutSec?: number;
  /** Max extra seconds to wait after exitTimeoutSec for the old process to finish quitting before reopening Mel once. */
  postTimeoutWaitSec?: number;
  /** Only set during local rehearsal builds or unit tests. */
  rehearsalEnv?: NodeJS.ProcessEnv | null;
  /** Optional custom launch command override for unit tests. */
  launchCmdOverride?: string;
}

/** Shared `/bin/sh` helper function that terminates any running processes under `$1/` (F220). */
function buildStopProcessesFromPathShellFn(): string {
  return `stop_processes_from_path() {
  TARGET_DIR="$1"
  [ -n "$TARGET_DIR" ] || return 0
  PIDS=$(ps -axww -o pid=,command= 2>/dev/null | MEL_STOP_PREFIX="${"${TARGET_DIR}"}/" awk -v self="$$" -v parent="$PPID" '
    BEGIN { pfx = ENVIRON["MEL_STOP_PREFIX"] }
    {
      pid = $1
      if (pid == self || pid == parent) next
      sub(/^[[:space:]]*[0-9]+[[:space:]]+/, "")
      if (index($0, pfx) == 1 || index($0, " " pfx) > 0 || index($0, "\\t" pfx) > 0 || index($0, "\\"" pfx) > 0 || index($0, "\\047" pfx) > 0) {
        print pid
      }
    }
  ')
  [ -n "$PIDS" ] || return 0
  log "Stopping process(es) running from $TARGET_DIR: $(echo "$PIDS" | tr '\\n' ' ')"
  for p in $PIDS; do
    kill -TERM "$p" 2>/dev/null || true
  done
  STOP_TICKS=0
  while [ "$STOP_TICKS" -lt 30 ]; do
    STILL=""
    for p in $PIDS; do
      if kill -0 "$p" 2>/dev/null; then
        STILL="$STILL $p"
      fi
    done
    [ -n "$STILL" ] || return 0
    sleep 0.1
    STOP_TICKS=$((STOP_TICKS + 1))
  done
  for p in $PIDS; do
    if kill -0 "$p" 2>/dev/null; then
      log "Force-killing lingering process $p under $TARGET_DIR"
      kill -KILL "$p" 2>/dev/null || true
    fi
  done
  KILL_TICKS=0
  while [ "$KILL_TICKS" -lt 15 ]; do
    STILL=""
    for p in $PIDS; do
      if kill -0 "$p" 2>/dev/null; then
        STILL="$STILL $p"
      fi
    done
    [ -n "$STILL" ] || return 0
    sleep 0.1
    KILL_TICKS=$((KILL_TICKS + 1))
  done
}`;
}

/**
 * Build the small detached `/bin/sh` helper script that:
 * 1. Waits for the old Mel process to exit cleanly. If it times out, aborts without modifying
 *    Mel.app, records why, waits until the old process is actually gone, and reopens Mel once.
 * 2. Verifies the staged app exists; if missing, records why and reopens the installed old app once.
 * 3. Copies the verified new Mel.app next to the old one first (F222) while old Mel.app stays untouched.
 * 4. Performs two quick atomic same-directory renames (`Mel.app -> backup`, `incoming -> Mel.app`).
 *    If moving the old app fails, cleans up incoming, records why, and reopens the old app once.
 * 5. Launches the new Mel.app and waits for `bootAckPath` to confirm it opened.
 * 6. If the new app fails/crashes before confirming, stops any process running from the new app's
 *    path first (F220), restores `backupAppPath`, marks `pending-update.json` as `rolledBack: true`,
 *    and reopens the old app ONCE (no loop).
 */
export function buildSwapHelperScript(options: SwapHelperOptions): string {
  const { pending, pendingJsonPath } = options;
  const bootTimeoutSec = options.bootTimeoutSec ?? DEFAULT_BOOT_ACK_TIMEOUT_SEC;
  const exitTimeoutSec = options.exitTimeoutSec ?? 20;
  const postTimeoutWaitSec = options.postTimeoutWaitSec ?? 60;
  const incomingAppPath = incomingAppPathForPending(pending);
  const launchNew =
    options.launchCmdOverride ??
    buildOpenAppCommandLine({
      appPathVar: "APP_PATH",
      rehearsalEnv: options.rehearsalEnv,
    });
  const launchOld =
    options.launchCmdOverride ??
    buildOpenAppCommandLine({
      appPathVar: "APP_PATH",
      rehearsalEnv: options.rehearsalEnv,
    });

  const makeFailedStateJson = (reason: string) =>
    JSON.stringify(
      {
        ...pending,
        phase: "failed",
        rolledBack: false,
        failureReason: reason,
      },
      null,
      2,
    );

  const timeoutFailedJson = makeFailedStateJson(
    `Mel v${pending.fromVersion} did not finish quitting in time, so the update to v${pending.toVersion} did not run.`,
  );
  const missingStagedJson = makeFailedStateJson(
    `The downloaded Mel v${pending.toVersion} bundle was missing before installation, so Mel stayed on v${pending.fromVersion}.`,
  );
  const copyIncomingFailedJson = makeFailedStateJson(
    `Could not copy Mel v${pending.toVersion} into Applications before replacing, so Mel stayed on v${pending.fromVersion}.`,
  );
  const moveOldFailedJson = makeFailedStateJson(
    `Could not move the existing Mel.app aside in Applications, so Mel stayed on v${pending.fromVersion}.`,
  );
  const rolledBackJson = JSON.stringify(
    {
      ...pending,
      phase: "rolling_back",
      rolledBack: true,
      rollbackReason: `Mel v${pending.toVersion} did not open cleanly, so Mel restored v${pending.fromVersion}.`,
      failureReason: null,
    },
    null,
    2,
  );

  return `#!/bin/sh
set -u

OLD_PID=${options.oldPid}
APP_PATH=${shQuote(pending.appPath)}
BACKUP_PATH=${shQuote(pending.backupAppPath)}
INCOMING_PATH=${shQuote(incomingAppPath)}
STAGED_APP=${shQuote(pending.stagedAppPath)}
BOOT_ACK=${shQuote(pending.bootAckPath)}
PENDING_JSON=${shQuote(pendingJsonPath)}
LOG_FILE=${shQuote(pending.helperLogPath)}
TO_VERSION=${shQuote(pending.toVersion)}

mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true

log() {
  printf '[%s] [update-helper] %s\\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >> "$LOG_FILE" 2>/dev/null || true
}

${buildStopProcessesFromPathShellFn()}

write_json_state() {
  cat > "${"${PENDING_JSON}"}.tmp-$$"
  mv "${"${PENDING_JSON}"}.tmp-$$" "$PENDING_JSON" 2>/dev/null || true
}

reopen_old_once() {
  if [ -d "$APP_PATH" ]; then
    log "Reopening installed Mel.app once."
    { ${launchOld}; } >> "$LOG_FILE" 2>&1 || true
  else
    log "ERROR: Installed app not found at $APP_PATH; cannot reopen."
  fi
}

write_rollback_state() {
  write_json_state <<'MEL_ROLLBACK_EOF'
${rolledBackJson}
MEL_ROLLBACK_EOF
}

rollback_once() {
  REASON="$1"
  log "Rollback triggered: $REASON"
  # F220: stop any late-starting process running from the new app's path BEFORE restoring.
  stop_processes_from_path "$APP_PATH"
  rm -f "$BOOT_ACK" 2>/dev/null || true
  if [ -d "$BACKUP_PATH" ]; then
    FAILED_TMP="${"${APP_PATH}"}.failed-$$"
    if [ -e "$APP_PATH" ]; then
      mv "$APP_PATH" "$FAILED_TMP" 2>/dev/null || rm -rf "$APP_PATH" 2>/dev/null || true
    fi
    if mv "$BACKUP_PATH" "$APP_PATH" 2>/dev/null; then
      rm -rf "$FAILED_TMP" 2>/dev/null || true
      # Stop any straggler that spawned just before rename.
      stop_processes_from_path "$FAILED_TMP"
      write_rollback_state
      log "Restored previous Mel.app from backup; launching once."
      { ${launchOld}; } >> "$LOG_FILE" 2>&1 || true
    else
      log "ERROR: Failed to move backup back into $APP_PATH."
      if [ -d "$FAILED_TMP" ]; then
        mv "$FAILED_TMP" "$APP_PATH" 2>/dev/null || true
      fi
      reopen_old_once
    fi
  else
    log "ERROR: Backup app not found at $BACKUP_PATH; cannot roll back."
    reopen_old_once
  fi
}

log "Started swap helper (old_pid=$OLD_PID, target=$APP_PATH, to=$TO_VERSION)"

# 1. Wait for old Mel process to exit cleanly.
WAITED=0
MAX_WAIT_TICKS=$((${exitTimeoutSec} * 10))
while kill -0 "$OLD_PID" 2>/dev/null; do
  if [ "$WAITED" -ge "$MAX_WAIT_TICKS" ]; then
    log "Timed out waiting for old Mel process ($OLD_PID) to exit; aborting without modifying Mel.app."
    write_json_state <<'MEL_TIMEOUT_EOF'
${timeoutFailedJson}
MEL_TIMEOUT_EOF
    # Wait until the old process is actually gone before reopening Mel once.
    POST_TICKS=0
    MAX_POST_TICKS=$((${postTimeoutWaitSec} * 10))
    while kill -0 "$OLD_PID" 2>/dev/null; do
      if [ "$POST_TICKS" -ge "$MAX_POST_TICKS" ]; then
        log "Old Mel process ($OLD_PID) remained running; not opening a second copy."
        exit 1
      fi
      sleep 0.1
      POST_TICKS=$((POST_TICKS + 1))
    done
    log "Old Mel process ($OLD_PID) exited after timeout; reopening installed Mel once."
    reopen_old_once
    exit 1
  fi
  sleep 0.1
  WAITED=$((WAITED + 1))
done
log "Old Mel process ($OLD_PID) exited."

# 2. Verify staged app exists before touching the installed app.
if [ ! -d "$STAGED_APP" ]; then
  log "Staged app missing at $STAGED_APP; aborting and reopening installed Mel once."
  write_json_state <<'MEL_MISSING_STAGED_EOF'
${missingStagedJson}
MEL_MISSING_STAGED_EOF
  reopen_old_once
  exit 1
fi

# 3. F222: Copy the new app next to the old one FIRST while Mel.app remains untouched.
rm -rf "$INCOMING_PATH" 2>/dev/null || true
if ! /usr/bin/ditto "$STAGED_APP" "$INCOMING_PATH" 2>>"$LOG_FILE"; then
  log "Failed to copy new Mel.app next to existing app at $INCOMING_PATH; aborting."
  rm -rf "$INCOMING_PATH" 2>/dev/null || true
  write_json_state <<'MEL_COPY_FAILED_EOF'
${copyIncomingFailedJson}
MEL_COPY_FAILED_EOF
  reopen_old_once
  exit 1
fi
log "Copied staged Mel.app v$TO_VERSION next to existing app at $INCOMING_PATH."

# 4. F222: Perform two quick atomic same-directory renames.
rm -rf "$BACKUP_PATH" 2>/dev/null || true
if ! mv "$APP_PATH" "$BACKUP_PATH" 2>>"$LOG_FILE"; then
  log "Failed to move existing app aside to $BACKUP_PATH; cleaning incoming copy and reopening old app."
  rm -rf "$INCOMING_PATH" 2>/dev/null || true
  write_json_state <<'MEL_MOVE_OLD_FAILED_EOF'
${moveOldFailedJson}
MEL_MOVE_OLD_FAILED_EOF
  reopen_old_once
  exit 1
fi
log "Moved previous Mel.app to $BACKUP_PATH."

if ! mv "$INCOMING_PATH" "$APP_PATH" 2>>"$LOG_FILE"; then
  log "Failed atomic rename from $INCOMING_PATH to $APP_PATH; restoring previous app."
  rm -rf "$INCOMING_PATH" 2>/dev/null || true
  rollback_once "Could not move Mel v$TO_VERSION into place."
  exit 1
fi
rm -rf "$STAGED_APP" 2>/dev/null || true
log "Placed new Mel.app v$TO_VERSION at $APP_PATH."

# 5. Remove stale boot ack and open new Mel.app.
rm -f "$BOOT_ACK" 2>/dev/null || true
if ! { ${launchNew}; } >> "$LOG_FILE" 2>&1; then
  log "open command failed for new Mel.app."
  rollback_once "macOS could not launch the new Mel.app."
  exit 1
fi
log "Launched new Mel.app; waiting up to ${bootTimeoutSec}s for startup confirmation."

# 6. Wait for the new app to confirm it opened (bootAckPath).
ACK_TICKS=0
MAX_ACK_TICKS=$((${bootTimeoutSec} * 10))
while [ "$ACK_TICKS" -lt "$MAX_ACK_TICKS" ]; do
  if [ -f "$BOOT_ACK" ] && grep -Fq "$TO_VERSION" "$BOOT_ACK" 2>/dev/null; then
    log "New Mel.app v$TO_VERSION confirmed startup. Swap helper finished."
    exit 0
  fi
  sleep 0.1
  ACK_TICKS=$((ACK_TICKS + 1))
done

# 7. New app did not confirm opening -> stop new process (F220), restore old app, open ONCE.
rollback_once "New Mel.app v$TO_VERSION did not report startup within ${bootTimeoutSec}s."
exit 1
`;
}

/**
 * Write and spawn the detached swap helper script. Returns the script path.
 */
export function spawnSwapHelper(options: SwapHelperOptions): string {
  fs.mkdirSync(options.pending.stagingDir, { recursive: true, mode: 0o700 });
  const scriptPath = path.join(options.pending.stagingDir, "swap-helper.sh");
  const script = buildSwapHelperScript(options);
  fs.writeFileSync(scriptPath, script, { encoding: "utf-8", mode: 0o700 });
  const child = childProcess.spawn("/bin/sh", [scriptPath], {
    detached: true,
    stdio: "ignore",
  });
  child.unref();
  return scriptPath;
}

export interface RollbackHelperOptions {
  currentPid: number;
  pending: PendingUpdateState;
  pendingJsonPath: string;
  exitTimeoutSec?: number;
  postTimeoutWaitSec?: number;
  rehearsalEnv?: NodeJS.ProcessEnv | null;
  launchCmdOverride?: string;
}

/**
 * Build a small detached helper for the user-initiated "Go Back" button when
 * the engine update fails while the old engine and chats are still untouched.
 * If rollback cannot proceed (timeout, missing backup, move failed), records why
 * and reopens the installed app once (waiting for CUR_PID to exit on timeout).
 */
export function buildRollbackHelperScript(options: RollbackHelperOptions): string {
  const { pending, pendingJsonPath } = options;
  const exitTimeoutSec = options.exitTimeoutSec ?? 20;
  const postTimeoutWaitSec = options.postTimeoutWaitSec ?? 60;
  const launchApp =
    options.launchCmdOverride ??
    buildOpenAppCommandLine({
      appPathVar: "APP_PATH",
      rehearsalEnv: options.rehearsalEnv,
    });
  const rolledBackJson = JSON.stringify(
    {
      ...pending,
      phase: "rolling_back",
      rolledBack: true,
      rollbackReason: `Restored Mel v${pending.fromVersion} after the Mel engine update did not complete.`,
      failureReason: null,
    },
    null,
    2,
  );
  const timeoutRollbackJson = JSON.stringify(
    {
      ...pending,
      phase: "awaiting_engine",
      rolledBack: false,
      failureReason: `Mel v${pending.toVersion} did not finish quitting in time, so Mel could not switch back to v${pending.fromVersion}.`,
    },
    null,
    2,
  );
  const missingBackupJson = JSON.stringify(
    {
      ...pending,
      phase: "awaiting_engine",
      canGoBack: false,
      rolledBack: false,
      failureReason: `The backup of Mel v${pending.fromVersion} was missing, so Mel could not go back.`,
    },
    null,
    2,
  );
  const moveFailedJson = JSON.stringify(
    {
      ...pending,
      phase: "awaiting_engine",
      rolledBack: false,
      failureReason: `Could not restore Mel v${pending.fromVersion} in Applications, so Mel kept v${pending.toVersion}.`,
    },
    null,
    2,
  );

  return `#!/bin/sh
set -u

CUR_PID=${options.currentPid}
APP_PATH=${shQuote(pending.appPath)}
BACKUP_PATH=${shQuote(pending.backupAppPath)}
PENDING_JSON=${shQuote(pendingJsonPath)}
LOG_FILE=${shQuote(pending.helperLogPath)}

mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true

log() {
  printf '[%s] [rollback-helper] %s\\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >> "$LOG_FILE" 2>/dev/null || true
}

${buildStopProcessesFromPathShellFn()}

write_json_state() {
  cat > "${"${PENDING_JSON}"}.tmp-$$"
  mv "${"${PENDING_JSON}"}.tmp-$$" "$PENDING_JSON" 2>/dev/null || true
}

reopen_installed_once() {
  if [ -d "$APP_PATH" ]; then
    log "Reopening installed Mel.app once."
    { ${launchApp}; } >> "$LOG_FILE" 2>&1 || true
  else
    log "ERROR: Installed app not found at $APP_PATH; cannot reopen."
  fi
}

log "Started Go-Back rollback helper (current_pid=$CUR_PID, target=$APP_PATH)"

WAITED=0
MAX_WAIT_TICKS=$((${exitTimeoutSec} * 10))
while kill -0 "$CUR_PID" 2>/dev/null; do
  if [ "$WAITED" -ge "$MAX_WAIT_TICKS" ]; then
    log "Timed out waiting for Mel ($CUR_PID) to exit; aborting rollback."
    write_json_state <<'MEL_RB_TIMEOUT_EOF'
${timeoutRollbackJson}
MEL_RB_TIMEOUT_EOF
    POST_TICKS=0
    MAX_POST_TICKS=$((${postTimeoutWaitSec} * 10))
    while kill -0 "$CUR_PID" 2>/dev/null; do
      if [ "$POST_TICKS" -ge "$MAX_POST_TICKS" ]; then
        log "Mel ($CUR_PID) remained running; not opening a second copy."
        exit 1
      fi
      sleep 0.1
      POST_TICKS=$((POST_TICKS + 1))
    done
    log "Mel ($CUR_PID) exited after rollback timeout; reopening installed Mel once."
    reopen_installed_once
    exit 1
  fi
  sleep 0.1
  WAITED=$((WAITED + 1))
done

if [ ! -d "$BACKUP_PATH" ]; then
  log "ERROR: Backup app missing at $BACKUP_PATH; reopening installed Mel once."
  write_json_state <<'MEL_RB_MISSING_EOF'
${missingBackupJson}
MEL_RB_MISSING_EOF
  reopen_installed_once
  exit 1
fi

# F220: stop any remaining processes running from the new app's path before restoring backup.
stop_processes_from_path "$APP_PATH"

FAILED_TMP="${"${APP_PATH}"}.rollback-$$"
if [ -e "$APP_PATH" ]; then
  if ! mv "$APP_PATH" "$FAILED_TMP" 2>>"$LOG_FILE"; then
    log "ERROR: Failed to move current app aside to $FAILED_TMP; reopening installed Mel once."
    write_json_state <<'MEL_RB_MOVE_FAILED_EOF'
${moveFailedJson}
MEL_RB_MOVE_FAILED_EOF
    reopen_installed_once
    exit 1
  fi
fi

if ! mv "$BACKUP_PATH" "$APP_PATH" 2>>"$LOG_FILE"; then
  log "ERROR: Failed to move backup back to $APP_PATH; restoring previous location and reopening."
  if [ -d "$FAILED_TMP" ]; then
    mv "$FAILED_TMP" "$APP_PATH" 2>/dev/null || true
  fi
  write_json_state <<'MEL_RB_MOVE_FAILED2_EOF'
${moveFailedJson}
MEL_RB_MOVE_FAILED2_EOF
  reopen_installed_once
  exit 1
fi
rm -rf "$FAILED_TMP" 2>/dev/null || true

write_json_state <<'MEL_GOBACK_EOF'
${rolledBackJson}
MEL_GOBACK_EOF

log "Restored previous Mel.app; opening once."
{ ${launchApp}; } >> "$LOG_FILE" 2>&1 || true
exit 0
`;
}

export function spawnRollbackHelper(options: RollbackHelperOptions): string {
  const dir = path.join(path.dirname(options.pendingJsonPath), "updates");
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  const scriptPath = path.join(dir, `rollback-helper-${options.pending.id}.sh`);
  fs.writeFileSync(scriptPath, buildRollbackHelperScript(options), {
    encoding: "utf-8",
    mode: 0o700,
  });
  const child = childProcess.spawn("/bin/sh", [scriptPath], {
    detached: true,
    stdio: "ignore",
  });
  child.unref();
  return scriptPath;
}

export function buildRehearsalPassthroughEnv(
  env: NodeJS.ProcessEnv = process.env,
  isRehearsal = MEL_IS_REHEARSAL_BUILD,
): NodeJS.ProcessEnv | null {
  if (!isRehearsal) return null;
  return env;
}

/**
 * Clean up any leftover staging directory and backup app bundle safely.
 */
export function removeDirectorySafe(dirPath: string | null | undefined): void {
  if (!dirPath) return;
  try {
    fs.rmSync(dirPath, { recursive: true, force: true });
  } catch {
    // ignore
  }
}

export interface StartupUpdateRecoveryPlan {
  action:
    | "none"
    | "cleaned_interrupted_download"
    | "continue_engine_update"
    | "rollback_completed"
    | "update_failed"
    | "abort_late_new_version"
    | "cleaned_stale_replace";
  pending?: PendingUpdateState;
  notice?: string;
}

/**
 * Inspect `pending-update.json` at app startup and decide how to recover cleanly
 * after a normal swap, a rollback, a failed swap/rollback, or a crash/power loss at any point.
 */
export function reconcilePendingUpdateOnStartup(options: {
  userDataDir: string;
  currentVersion: string;
  logger?: ServerLogger;
}): StartupUpdateRecoveryPlan {
  const pending = loadPendingUpdate(options.userDataDir);
  if (!pending) {
    const root = updatesRootDir(options.userDataDir);
    try {
      for (const entry of fs.readdirSync(root)) {
        if (entry.startsWith("stage-")) {
          removeDirectorySafe(path.join(root, entry));
        }
      }
    } catch {
      // ignore if directory does not exist
    }
    return { action: "none" };
  }

  const incomingPath = incomingAppPathForPending(pending);

  // Case 1: Crash or power loss during download -> delete partial files and start normally.
  if (pending.phase === "downloading") {
    options.logger?.info(
      `Recovered from interrupted update download (v${pending.toVersion}); removing partial staging files.`,
    );
    removeDirectorySafe(pending.stagingDir);
    removeDirectorySafe(incomingPath);
    clearPendingUpdate(options.userDataDir);
    return { action: "cleaned_interrupted_download" };
  }

  // Case 2: Rollback completed (helper or user Go Back restored the previous app).
  if (pending.phase === "rolling_back" || pending.rolledBack) {
    // F220: A late-starting new version must NEVER overwrite or clear pending-update.json
    // once rollback has already been triggered!
    if (options.currentVersion === pending.toVersion) {
      options.logger?.error(
        `Late-starting Mel v${options.currentVersion} detected after rollback; leaving pending-update.json untouched and aborting.`,
      );
      return { action: "abort_late_new_version", pending };
    }
    const notice =
      pending.rollbackReason ||
      `Restored Mel v${pending.fromVersion} after updating to v${pending.toVersion} did not complete.`;
    options.logger?.info(`Post-rollback startup: ${notice}`);
    removeDirectorySafe(pending.stagingDir);
    removeDirectorySafe(incomingPath);
    try {
      fs.rmSync(pending.bootAckPath, { force: true });
    } catch {
      // ignore
    }
    clearPendingUpdate(options.userDataDir);
    return { action: "rollback_completed", pending, notice };
  }

  // Case 2b: Swap helper aborted before replacing Mel.app and reopened the installed old app.
  if (pending.phase === "failed") {
    if (options.currentVersion === pending.toVersion) {
      options.logger?.error(
        `Late-starting Mel v${options.currentVersion} detected after failed swap; leaving pending-update.json untouched and aborting.`,
      );
      return { action: "abort_late_new_version", pending };
    }
    const notice =
      pending.failureReason ||
      `Mel could not install v${pending.toVersion}, so Mel stayed on v${pending.fromVersion}.`;
    options.logger?.info(`Post-failed-update startup: ${notice}`);
    removeDirectorySafe(pending.stagingDir);
    removeDirectorySafe(incomingPath);
    try {
      fs.rmSync(pending.bootAckPath, { force: true });
    } catch {
      // ignore
    }
    clearPendingUpdate(options.userDataDir);
    return { action: "update_failed", pending, notice };
  }

  // Case 3: New app launched after replace OR restarted after crash during engine update!
  if (
    (pending.phase === "replacing" || pending.phase === "awaiting_engine") &&
    options.currentVersion === pending.toVersion
  ) {
    // F220: Verify the installed app bundle on disk wasn't already rolled back to another version
    // and that pending-update.json wasn't flipped to rolling_back/failed by the swap helper.
    const installedPlist = path.join(pending.appPath, "Contents", "Info.plist");
    const diskVer = readPlistString(installedPlist, "CFBundleShortVersionString");
    if (diskVer && diskVer !== options.currentVersion) {
      options.logger?.error(
        `Late-starting Mel v${options.currentVersion} noticed ${pending.appPath} is now v${diskVer}; refusing to overwrite pending-update.json.`,
      );
      return { action: "abort_late_new_version", pending };
    }
    const latestPending = loadPendingUpdate(options.userDataDir);
    if (
      !latestPending ||
      latestPending.id !== pending.id ||
      latestPending.rolledBack ||
      latestPending.phase === "rolling_back" ||
      latestPending.phase === "failed"
    ) {
      options.logger?.error(
        `Late-starting Mel v${options.currentVersion} detected rollback/failure state on disk; refusing to overwrite pending-update.json.`,
      );
      return { action: "abort_late_new_version", pending: latestPending ?? pending };
    }

    // Confirm startup immediately so the swap helper knows we opened cleanly!
    try {
      writeBootAck(pending.bootAckPath, options.currentVersion);
    } catch (err) {
      options.logger?.error(
        `Could not write update boot confirmation: ${err instanceof Error ? err.message : String(err)}`,
      );
    }

    // Staging zip/extract folder is no longer needed once the new app is running.
    removeDirectorySafe(pending.stagingDir);
    removeDirectorySafe(incomingPath);

    const rollbackFailureNotice = pending.failureReason ?? undefined;
    const updated: PendingUpdateState = {
      ...pending,
      phase: "awaiting_engine",
      failureReason: null,
    };
    savePendingUpdate(options.userDataDir, updated);
    options.logger?.info(
      `New Mel v${options.currentVersion} opened after update (phase=${pending.phase} -> awaiting_engine, backup=${pending.backupAppPath}).`,
    );
    return {
      action: "continue_engine_update",
      pending: updated,
      ...(rollbackFailureNotice ? { notice: rollbackFailureNotice } : {}),
    };
  }

  // Case 4: Another version (old fromVersion or a third manually installed version) started
  // while phase was "replacing" or "awaiting_engine".
  options.logger?.info(
    `Recovered stale update state (phase=${pending.phase}, current=v${options.currentVersion}, target=v${pending.toVersion}); cleaning staging files.`,
  );
  removeDirectorySafe(pending.stagingDir);
  removeDirectorySafe(incomingPath);
  try {
    fs.rmSync(pending.bootAckPath, { force: true });
  } catch {
    // ignore
  }
  // F224: Delete any orphaned backup whenever Mel.app exists (both for fromVersion and when
  // the running version is neither fromVersion nor toVersion).
  if (fs.existsSync(pending.appPath) && fs.existsSync(pending.backupAppPath)) {
    removeDirectorySafe(pending.backupAppPath);
  }
  clearPendingUpdate(options.userDataDir);
  return { action: "cleaned_stale_replace", pending };
}
