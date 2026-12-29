import * as childProcess from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import { findMelExecutable, type ServerLogger } from "../../shared/mel-launcher";
import { compareSemver, MEL_APP_VERSION, parseSemver } from "./appVersion";

export const MANUAL_INSTALL_COMMAND =
  "uv tool install --compile-bytecode git+https://github.com/a-ramakrishnan/maverick_harness";
export const MANUAL_UPDATE_COMMAND =
  "uv tool install --force --compile-bytecode git+https://github.com/a-ramakrishnan/maverick_harness";

/** Default timeout for `mel --version` probes (cold v0.12.0 startup can exceed 5s). */
export const DEFAULT_VERSION_PROBE_TIMEOUT_MS = 20_000;

export interface BundledInstallerManifest {
  version: string;
  wheelFilename: string;
  wheelSha256: string;
  constraintsFilename: string;
  constraintsSha256: string;
  uvVersion: string;
  uvFilename: string;
  uvSha256: string;
}

export interface BundledInstallerPayload {
  dir: string;
  manifest: BundledInstallerManifest;
  uvPath: string;
  wheelPath: string;
  constraintsPath: string;
}

export interface ResolvedUvDirs {
  homeDir: string;
  toolBinDir: string;
  toolDir: string;
  /**
   * Explicit `UV_CACHE_DIR` override when set in env; `null` otherwise so the
   * bundled `uv` uses its own native default (`~/.cache/uv`) (F196).
   */
  cacheDir: string | null;
  pythonInstallDir: string;
}

export type MelInstallSource = "uv_tool" | "custom" | "developer" | "external";

export type MelInspectionStatus =
  | "ok"
  | "newer"
  | "missing"
  | "custom_missing"
  | "outdated"
  | "unknown_version";

export interface MelInspectionResult {
  status: MelInspectionStatus;
  melPath: string | null;
  installedVersion: string | null;
  requiredVersion: string;
  installSource: MelInstallSource | null;
  canAutoInstall: boolean;
  mode: "install" | "update" | null;
  manualReason: string | null;
  bundledPayload: BundledInstallerPayload | null;
  uvDirs: ResolvedUvDirs;
}

export interface RunningMelProcess {
  pid: number;
  command: string;
}

export type RunningMelProcessCheckResult =
  | { ok: true; processes: RunningMelProcess[] }
  | { ok: false; error: string };

export type InstallProgressStage =
  | "verifying"
  | "checking_processes"
  | "downloading"
  | "installing"
  | "verifying_install";

export interface InstallProgressEvent {
  stage: InstallProgressStage;
  headline: string;
  detail: string;
  recentLines: string[];
}

export type InstallFailureCode =
  | "cancelled"
  | "mel_running"
  | "no_internet"
  | "disk_full"
  | "constraint_error"
  | "checksum_mismatch"
  | "install_failed";

export interface InstallOutcome {
  ok: boolean;
  installedPath?: string;
  installedVersion?: string;
  failureCode?: InstallFailureCode;
  message?: string;
  detail?: string;
  runningProcesses?: RunningMelProcess[];
}

export interface InstallHandle {
  promise: Promise<InstallOutcome>;
  cancel: () => void;
}

export interface InstallDisclosure {
  mode: "install" | "update";
  heading: string;
  subtitle: string;
  whatInstalled: string;
  whereInstalled: string;
  whatDownloaded: string;
  actionLabel: string;
  lines: string[];
}

export interface VersionProbeResult {
  version: string | null;
  rawOutput: string;
  fromCache?: boolean;
  timedOut?: boolean;
}

interface CachedVersionEntry {
  mtimeMs: number;
  size: number;
  version: string;
  rawOutput: string;
}

const memoryVersionCache = new Map<string, CachedVersionEntry>();
const VERSION_CACHE_FILENAME = "mel-version-cache.json";

export function clearMelVersionCache(): void {
  memoryVersionCache.clear();
}

export function computeFileSha256(filePath: string): string {
  const hash = crypto.createHash("sha256");
  const data = fs.readFileSync(filePath);
  hash.update(data);
  return hash.digest("hex");
}

function safeRealpath(p: string): string {
  try {
    return fs.realpathSync(p);
  } catch {
    return path.resolve(p);
  }
}

function pathExistsIncludingBrokenSymlink(target: string): boolean {
  try {
    fs.lstatSync(target);
    return true;
  } catch {
    return false;
  }
}

export function resolveUvDirs(
  env: NodeJS.ProcessEnv = process.env,
  homeDirOverride?: string,
): ResolvedUvDirs {
  const homeDir = path.resolve(homeDirOverride?.trim() || env["HOME"]?.trim() || os.homedir());
  const toolBinDir = path.resolve(
    env["UV_TOOL_BIN_DIR"]?.trim() || path.join(homeDir, ".local", "bin"),
  );
  const toolDir = path.resolve(
    env["UV_TOOL_DIR"]?.trim() || path.join(homeDir, ".local", "share", "uv", "tools"),
  );
  // F196: Do NOT override UV_CACHE_DIR to ~/Library/Caches/uv; leave null unless explicitly
  // set in env so bundled uv uses its own native default (~/.cache/uv).
  const explicitCache = env["UV_CACHE_DIR"]?.trim();
  const cacheDir = explicitCache ? path.resolve(explicitCache) : null;
  const pythonInstallDir = path.resolve(
    env["UV_PYTHON_INSTALL_DIR"]?.trim() || path.join(homeDir, ".local", "share", "uv", "python"),
  );
  return {
    homeDir,
    toolBinDir,
    toolDir,
    cacheDir,
    pythonInstallDir,
  };
}

/**
 * Locate the bundled installer payload inside `Mel.app/Contents/Resources/installer`
 * (or an explicit `overrideDir` used by unpackaged tests).
 */
export function findBundledInstallerPayload(options?: {
  resourcesPath?: string | null;
  overrideDir?: string | null;
}): BundledInstallerPayload | null {
  const candidates: string[] = [];
  if (options?.overrideDir?.trim()) {
    candidates.push(path.resolve(options.overrideDir.trim()));
  }
  if (options?.resourcesPath?.trim()) {
    candidates.push(path.join(path.resolve(options.resourcesPath.trim()), "installer"));
  }

  for (const dir of candidates) {
    const manifestPath = path.join(dir, "manifest.json");
    if (!fs.existsSync(manifestPath)) continue;
    try {
      const parsed = JSON.parse(
        fs.readFileSync(manifestPath, "utf-8"),
      ) as Partial<BundledInstallerManifest>;
      if (
        typeof parsed.version !== "string" ||
        typeof parsed.wheelFilename !== "string" ||
        typeof parsed.wheelSha256 !== "string" ||
        typeof parsed.constraintsFilename !== "string" ||
        typeof parsed.constraintsSha256 !== "string" ||
        typeof parsed.uvVersion !== "string" ||
        typeof parsed.uvFilename !== "string" ||
        typeof parsed.uvSha256 !== "string"
      ) {
        continue;
      }
      // Reject any path traversal in manifest filenames.
      const filenames = [parsed.wheelFilename, parsed.constraintsFilename, parsed.uvFilename];
      if (filenames.some((f) => !f || path.basename(f) !== f || f.includes(".."))) {
        continue;
      }
      const manifest: BundledInstallerManifest = {
        version: parsed.version.trim(),
        wheelFilename: parsed.wheelFilename,
        wheelSha256: parsed.wheelSha256.toLowerCase(),
        constraintsFilename: parsed.constraintsFilename,
        constraintsSha256: parsed.constraintsSha256.toLowerCase(),
        uvVersion: parsed.uvVersion.trim(),
        uvFilename: parsed.uvFilename,
        uvSha256: parsed.uvSha256.toLowerCase(),
      };
      return {
        dir,
        manifest,
        uvPath: path.join(dir, manifest.uvFilename),
        wheelPath: path.join(dir, manifest.wheelFilename),
        constraintsPath: path.join(dir, manifest.constraintsFilename),
      };
    } catch {
      continue;
    }
  }
  return null;
}

/**
 * Verify every bundled file exists and matches its SHA-256 digest in `manifest.json`.
 */
export function verifyBundledInstallerPayload(
  payload: BundledInstallerPayload,
): { ok: true } | { ok: false; reason: string } {
  const checks: Array<{ label: string; filePath: string; expected: string }> = [
    { label: "bundled uv binary", filePath: payload.uvPath, expected: payload.manifest.uvSha256 },
    {
      label: "bundled Mel package",
      filePath: payload.wheelPath,
      expected: payload.manifest.wheelSha256,
    },
    {
      label: "tested library constraints",
      filePath: payload.constraintsPath,
      expected: payload.manifest.constraintsSha256,
    },
  ];

  for (const item of checks) {
    if (!fs.existsSync(item.filePath)) {
      return { ok: false, reason: `Missing ${item.label} (${path.basename(item.filePath)}).` };
    }
    try {
      const actual = computeFileSha256(item.filePath).toLowerCase();
      if (actual !== item.expected.toLowerCase()) {
        return {
          ok: false,
          reason: `Checksum mismatch for ${item.label} (expected ${item.expected.slice(0, 12)}…, got ${actual.slice(0, 12)}…).`,
        };
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return { ok: false, reason: `Could not verify ${item.label}: ${msg}` };
    }
  }

  try {
    fs.accessSync(payload.uvPath, fs.constants.X_OK);
  } catch {
    return { ok: false, reason: "Bundled uv binary is not executable." };
  }

  return { ok: true };
}

function readVersionCacheFromDisk(cacheDir: string | null | undefined): Record<string, CachedVersionEntry> {
  if (!cacheDir) return {};
  const filePath = path.join(cacheDir, VERSION_CACHE_FILENAME);
  try {
    if (!fs.existsSync(filePath)) return {};
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf-8")) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return parsed as Record<string, CachedVersionEntry>;
  } catch {
    return {};
  }
}

function writeVersionCacheToDisk(
  cacheDir: string | null | undefined,
  realMel: string,
  entry: CachedVersionEntry,
): void {
  if (!cacheDir) return;
  try {
    fs.mkdirSync(cacheDir, { recursive: true });
    const existing = readVersionCacheFromDisk(cacheDir);
    existing[realMel] = entry;
    // Keep cache bounded.
    const keys = Object.keys(existing);
    if (keys.length > 24) {
      for (const k of keys.slice(0, keys.length - 24)) {
        delete existing[k];
      }
    }
    const filePath = path.join(cacheDir, VERSION_CACHE_FILENAME);
    const tmpPath = `${filePath}.tmp-${process.pid}`;
    fs.writeFileSync(tmpPath, JSON.stringify(existing, null, 2) + "\n", { mode: 0o600 });
    fs.renameSync(tmpPath, filePath);
  } catch {
    // Cache write failure is non-fatal.
  }
}

function lookupCachedVersion(
  melPath: string,
  cacheDir?: string | null,
): { realMel: string; stat: { mtimeMs: number; size: number } | null; hit: VersionProbeResult | null } {
  const realMel = safeRealpath(melPath);
  let stat: { mtimeMs: number; size: number } | null = null;
  try {
    const st = fs.statSync(realMel);
    if (st.isFile()) {
      stat = { mtimeMs: st.mtimeMs, size: st.size };
    }
  } catch {
    return { realMel, stat: null, hit: null };
  }
  if (!stat) return { realMel, stat: null, hit: null };

  const mem = memoryVersionCache.get(realMel);
  if (mem && mem.mtimeMs === stat.mtimeMs && mem.size === stat.size) {
    return {
      realMel,
      stat,
      hit: { version: mem.version, rawOutput: mem.rawOutput, fromCache: true },
    };
  }

  const disk = readVersionCacheFromDisk(cacheDir)[realMel];
  if (
    disk &&
    typeof disk.version === "string" &&
    disk.mtimeMs === stat.mtimeMs &&
    disk.size === stat.size
  ) {
    memoryVersionCache.set(realMel, disk);
    return {
      realMel,
      stat,
      hit: { version: disk.version, rawOutput: disk.rawOutput ?? "", fromCache: true },
    };
  }

  return { realMel, stat, hit: null };
}

function parseNormalizedVersion(combined: string): string | null {
  const parsed = parseSemver(combined);
  if (!parsed) return null;
  return parsed.prerelease
    ? `${parsed.major}.${parsed.minor}.${parsed.patch}-${parsed.prerelease}`
    : `${parsed.major}.${parsed.minor}.${parsed.patch}`;
}

/**
 * Probe `mel --version` asynchronously without blocking the Electron main thread (F200),
 * with a 20s default timeout (so cold v0.12.0 startup does not time out) and an
 * mtime+size cache keyed by real path.
 */
export async function probeMelVersionAsync(
  melPath: string,
  env: NodeJS.ProcessEnv = process.env,
  options?: {
    timeoutMs?: number;
    cacheDir?: string | null;
    bypassCache?: boolean;
  },
): Promise<VersionProbeResult> {
  const timeoutMs = options?.timeoutMs ?? DEFAULT_VERSION_PROBE_TIMEOUT_MS;
  const cached = options?.bypassCache
    ? { realMel: safeRealpath(melPath), stat: null, hit: null }
    : lookupCachedVersion(melPath, options?.cacheDir);
  if (cached.hit) {
    return cached.hit;
  }

  const result = await new Promise<VersionProbeResult>((resolve) => {
    let settled = false;
    let stdout = "";
    let stderr = "";
    let timedOut = false;

    let proc: childProcess.ChildProcess;
    try {
      proc = childProcess.spawn(melPath, ["--version"], {
        env,
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch {
      resolve({ version: null, rawOutput: "" });
      return;
    }

    const done = (val: VersionProbeResult) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(val);
    };

    const timer = setTimeout(() => {
      timedOut = true;
      try {
        proc.kill("SIGTERM");
      } catch {
        // ignore
      }
      setTimeout(() => {
        if (proc.exitCode === null) {
          try {
            proc.kill("SIGKILL");
          } catch {
            // ignore
          }
        }
      }, 1_000);
      done({ version: null, rawOutput: `${stdout}\n${stderr}`.trim(), timedOut: true });
    }, timeoutMs);

    proc.stdout?.on("data", (chunk: Buffer | string) => {
      stdout += typeof chunk === "string" ? chunk : chunk.toString("utf-8");
    });
    proc.stderr?.on("data", (chunk: Buffer | string) => {
      stderr += typeof chunk === "string" ? chunk : chunk.toString("utf-8");
    });

    proc.once("error", () => {
      done({ version: null, rawOutput: `${stdout}\n${stderr}`.trim() });
    });

    proc.once("exit", (code) => {
      const combined = `${stdout}\n${stderr}`.trim();
      if (timedOut || (code !== 0 && !combined)) {
        done({ version: null, rawOutput: combined, timedOut });
        return;
      }
      const version = parseNormalizedVersion(combined);
      done({ version, rawOutput: combined, fromCache: false });
    });
  });

  if (result.version) {
    let stat = cached.stat;
    if (!stat) {
      try {
        const st = fs.statSync(cached.realMel);
        if (st.isFile()) stat = { mtimeMs: st.mtimeMs, size: st.size };
      } catch {
        stat = null;
      }
    }
    if (stat) {
      const entry: CachedVersionEntry = {
        mtimeMs: stat.mtimeMs,
        size: stat.size,
        version: result.version,
        rawOutput: result.rawOutput,
      };
      memoryVersionCache.set(cached.realMel, entry);
      writeVersionCacheToDisk(options?.cacheDir, cached.realMel, entry);
    }
  }

  return result;
}

/**
 * Synchronous `mel --version` probe (20s default timeout). Prefer `probeMelVersionAsync`
 * on the Electron main thread so the window never freezes.
 */
export function probeMelVersion(
  melPath: string,
  env: NodeJS.ProcessEnv = process.env,
  timeoutMs: number = DEFAULT_VERSION_PROBE_TIMEOUT_MS,
): VersionProbeResult {
  try {
    const res = childProcess.spawnSync(melPath, ["--version"], {
      env,
      encoding: "utf-8",
      timeout: timeoutMs,
    });
    const combined = `${res.stdout ?? ""}\n${res.stderr ?? ""}`.trim();
    const timedOut = Boolean(res.error && (res.error as NodeJS.ErrnoException).code === "ETIMEDOUT");
    if (timedOut || (res.status !== 0 && !combined)) {
      return { version: null, rawOutput: combined, timedOut };
    }
    return { version: parseNormalizedVersion(combined), rawOutput: combined };
  } catch {
    return { version: null, rawOutput: "" };
  }
}

/**
 * Extract ONLY the `requirements = [ ... ]` value from a `uv-receipt.toml` file,
 * ignoring `entrypoints` (which contain `install-path = "..."` on every uv install).
 */
export function extractUvReceiptRequirementsBlock(receiptText: string): string | null {
  // Match `requirements = [` as a standalone TOML key (at start of line, optionally indented).
  const keyMatch = /^[ \t]*requirements[ \t]*=[ \t]*\[/m.exec(receiptText);
  if (!keyMatch) return null;

  const openIdx = keyMatch.index + keyMatch[0].length - 1;
  let depth = 0;
  let quote: '"' | "'" | null = null;
  let escaped = false;
  let inComment = false;

  for (let i = openIdx; i < receiptText.length; i += 1) {
    const ch = receiptText[i]!;
    if (inComment) {
      if (ch === "\n") inComment = false;
      continue;
    }
    if (quote !== null) {
      if (escaped) {
        escaped = false;
      } else if (quote === '"' && ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === "#") {
      inComment = true;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (ch === "[") {
      depth += 1;
    } else if (ch === "]") {
      depth -= 1;
      if (depth === 0) {
        return receiptText.slice(openIdx, i + 1);
      }
    }
  }
  return null;
}

/**
 * Determine whether `melPath` is a standard `uv tool install` installation that Mel.app
 * is allowed to update, vs. a custom path, editable/developer install, or non-uv install
 * (Homebrew, pipx, `.venv`, etc.) that Mel.app must NEVER replace.
 */
export function classifyMelInstallation(options: {
  melPath: string;
  configuredExecutablePath: string;
  uvDirs: ResolvedUvDirs;
}): { source: MelInstallSource; reason: string } {
  if (options.configuredExecutablePath.trim()) {
    return {
      source: "custom",
      reason: `Mel is configured to use a custom path (${options.configuredExecutablePath.trim()}).`,
    };
  }

  const realMel = safeRealpath(options.melPath);
  const expectedToolRoot = path.join(options.uvDirs.toolDir, "maverick-harness");
  const realExpectedToolRoot = safeRealpath(expectedToolRoot);
  const expectedToolBin = path.join(realExpectedToolRoot, "bin", "mel");
  const expectedSymlink = path.join(options.uvDirs.toolBinDir, "mel");

  const resolvedMatchesUvTool =
    realMel === expectedToolBin || realMel === safeRealpath(expectedToolBin);
  const entryMatchesUvLocation =
    path.resolve(options.melPath) === path.resolve(expectedSymlink) ||
    path.resolve(options.melPath) === path.resolve(path.join(expectedToolRoot, "bin", "mel")) ||
    resolvedMatchesUvTool;

  if (resolvedMatchesUvTool && entryMatchesUvLocation) {
    const receiptPath = path.join(expectedToolRoot, "uv-receipt.toml");
    if (!fs.existsSync(receiptPath)) {
      return {
        source: "external",
        reason: `Mel at ${options.melPath} is missing its uv tool receipt and won't be replaced automatically.`,
      };
    }
    try {
      const receipt = fs.readFileSync(receiptPath, "utf-8");
      const reqBlock = extractUvReceiptRequirementsBlock(receipt);
      if (!reqBlock) {
        return {
          source: "external",
          reason: `Could not read requirements from uv-receipt.toml for ${options.melPath}; won't replace automatically.`,
        };
      }
      // Inspect ONLY the `requirements` block (never `entrypoints` / `install-path`).
      if (/(?:^|[\s,{])editable\s*=/i.test(reqBlock)) {
        return {
          source: "developer",
          reason: `Mel at ${options.melPath} is an editable developer install and won't be replaced automatically.`,
        };
      }
      // `uv tool install /local/folder` writes `directory = "/local/folder"` in uv-receipt.toml.
      if (/(?:^|[\s,{])directory\s*=/i.test(reqBlock)) {
        return {
          source: "developer",
          reason: `Mel at ${options.melPath} was installed from a local source folder and won't be replaced automatically.`,
        };
      }
      // A local `path = "..."` (or `'...'`) pointing to a source directory (not a `.whl` archive)
      // is a developer install from a local checkout — never overwrite it.
      const pathMatches = [
        ...reqBlock.matchAll(/(?:^|[\s,{])path\s*=\s*(?:"([^"]+)"|'([^']+)')/gi),
      ];
      for (const m of pathMatches) {
        const refPath = (m[1] ?? m[2] ?? "").trim();
        if (refPath && !refPath.toLowerCase().endsWith(".whl")) {
          return {
            source: "developer",
            reason: `Mel at ${options.melPath} was installed from a local source folder (${refPath}) and won't be replaced automatically.`,
          };
        }
      }
      return {
        source: "uv_tool",
        reason: "Standard uv tool installation.",
      };
    } catch {
      return {
        source: "external",
        reason: `Could not read uv tool receipt for ${options.melPath}.`,
      };
    }
  }

  if (
    realMel.includes(`${path.sep}.venv${path.sep}`) ||
    realMel.includes(`${path.sep}venv${path.sep}`) ||
    options.melPath.includes(`${path.sep}.venv${path.sep}`)
  ) {
    return {
      source: "developer",
      reason: `Mel at ${options.melPath} is inside a developer virtual environment and won't be replaced automatically.`,
    };
  }

  return {
    source: "external",
    reason: `Mel at ${options.melPath} wasn't installed the normal way with uv and won't be replaced automatically.`,
  };
}

function finalizeInspection(options: {
  melPath: string;
  configuredExecutablePath: string;
  requiredVersion: string;
  bundledPayload: BundledInstallerPayload | null;
  uvDirs: ResolvedUvDirs;
  probed: VersionProbeResult;
}): MelInspectionResult {
  const { melPath, configuredExecutablePath, requiredVersion, bundledPayload, uvDirs, probed } =
    options;
  const classification = classifyMelInstallation({
    melPath,
    configuredExecutablePath,
    uvDirs,
  });
  const installedVersion = probed.version;

  if (!installedVersion) {
    const why = probed.timedOut
      ? `Mel at ${melPath} took too long to answer \`--version\`.`
      : `Could not read the version of Mel at ${melPath}.`;
    return {
      status: "unknown_version",
      melPath,
      installedVersion: null,
      requiredVersion,
      installSource: classification.source,
      canAutoInstall: false,
      mode: null,
      manualReason: `${why} Check that Mel works in Terminal or update manually with:\n${MANUAL_UPDATE_COMMAND}`,
      bundledPayload,
      uvDirs,
    };
  }

  const cmp = compareSemver(installedVersion, requiredVersion);
  if (cmp === null) {
    return {
      status: "unknown_version",
      melPath,
      installedVersion,
      requiredVersion,
      installSource: classification.source,
      canAutoInstall: false,
      mode: null,
      manualReason: `Could not compare Mel version "${installedVersion}" with ${requiredVersion}.`,
      bundledPayload,
      uvDirs,
    };
  }

  if (cmp > 0) {
    // NEVER replace a newer `mel` — start it normally.
    return {
      status: "newer",
      melPath,
      installedVersion,
      requiredVersion,
      installSource: classification.source,
      canAutoInstall: false,
      mode: null,
      manualReason: null,
      bundledPayload,
      uvDirs,
    };
  }

  if (cmp === 0) {
    return {
      status: "ok",
      melPath,
      installedVersion,
      requiredVersion,
      installSource: classification.source,
      canAutoInstall: false,
      mode: null,
      manualReason: null,
      bundledPayload,
      uvDirs,
    };
  }

  // Installed version is older than what Mel.app needs (e.g. 0.12.0 < 0.13.0).
  const isNormalUv =
    classification.source === "uv_tool" && !configuredExecutablePath.trim();
  const canAutoInstall = Boolean(bundledPayload && isNormalUv);
  let manualReason: string | null = null;
  if (!isNormalUv) {
    manualReason =
      `${classification.reason} ` +
      `Update it yourself to Mel ${requiredVersion} or newer (for example: ${MANUAL_UPDATE_COMMAND}), then click Retry.`;
  } else if (!bundledPayload) {
    manualReason =
      `Installed Mel ${installedVersion} is older than ${requiredVersion}. ` +
      `Update manually with:\n${MANUAL_UPDATE_COMMAND}`;
  }

  return {
    status: "outdated",
    melPath,
    installedVersion,
    requiredVersion,
    installSource: classification.source,
    canAutoInstall,
    mode: "update",
    manualReason,
    bundledPayload,
    uvDirs,
  };
}

/**
 * Inspect installed `mel` asynchronously (non-blocking, with 20s timeout and mtime/size cache).
 */
export async function inspectInstalledMelAsync(options: {
  configuredExecutablePath: string;
  env?: NodeJS.ProcessEnv;
  homeDir?: string;
  requiredVersion?: string;
  bundledPayload?: BundledInstallerPayload | null;
  cacheDir?: string | null;
  versionTimeoutMs?: number;
  probeVersionAsyncFn?: (
    melPath: string,
    env: NodeJS.ProcessEnv,
  ) => Promise<VersionProbeResult>;
}): Promise<MelInspectionResult> {
  const env = options.env ?? process.env;
  const requiredVersion = (options.requiredVersion ?? MEL_APP_VERSION).trim();
  const uvDirs = resolveUvDirs(env, options.homeDir);
  const bundledPayload = options.bundledPayload ?? null;

  const searchEnv: NodeJS.ProcessEnv = {
    ...env,
    HOME: uvDirs.homeDir,
  };
  const melPath = findMelExecutable(options.configuredExecutablePath, searchEnv);

  if (!melPath) {
    if (options.configuredExecutablePath.trim()) {
      return {
        status: "custom_missing",
        melPath: null,
        installedVersion: null,
        requiredVersion,
        installSource: "custom",
        canAutoInstall: false,
        mode: null,
        manualReason: `Mel was not found at your custom path "${options.configuredExecutablePath.trim()}". Fix or clear executablePath in settings.json (or MEL_EXECUTABLE), then click Retry.`,
        bundledPayload,
        uvDirs,
      };
    }
    return {
      status: "missing",
      melPath: null,
      installedVersion: null,
      requiredVersion,
      installSource: null,
      canAutoInstall: Boolean(bundledPayload),
      mode: "install",
      manualReason: bundledPayload ? null : `Install Mel manually with:\n${MANUAL_INSTALL_COMMAND}`,
      bundledPayload,
      uvDirs,
    };
  }

  const probed = options.probeVersionAsyncFn
    ? await options.probeVersionAsyncFn(melPath, searchEnv)
    : await probeMelVersionAsync(melPath, searchEnv, {
        timeoutMs: options.versionTimeoutMs ?? DEFAULT_VERSION_PROBE_TIMEOUT_MS,
        cacheDir: options.cacheDir,
      });

  return finalizeInspection({
    melPath,
    configuredExecutablePath: options.configuredExecutablePath,
    requiredVersion,
    bundledPayload,
    uvDirs,
    probed,
  });
}

/**
 * Synchronous wrapper around Mel inspection (kept for tests/callers that don't need async).
 */
export function inspectInstalledMel(options: {
  configuredExecutablePath: string;
  env?: NodeJS.ProcessEnv;
  homeDir?: string;
  requiredVersion?: string;
  bundledPayload?: BundledInstallerPayload | null;
  probeVersionFn?: (melPath: string, env: NodeJS.ProcessEnv) => VersionProbeResult;
}): MelInspectionResult {
  const env = options.env ?? process.env;
  const requiredVersion = (options.requiredVersion ?? MEL_APP_VERSION).trim();
  const uvDirs = resolveUvDirs(env, options.homeDir);
  const bundledPayload = options.bundledPayload ?? null;
  const probe = options.probeVersionFn ?? probeMelVersion;

  const searchEnv: NodeJS.ProcessEnv = {
    ...env,
    HOME: uvDirs.homeDir,
  };
  const melPath = findMelExecutable(options.configuredExecutablePath, searchEnv);

  if (!melPath) {
    if (options.configuredExecutablePath.trim()) {
      return {
        status: "custom_missing",
        melPath: null,
        installedVersion: null,
        requiredVersion,
        installSource: "custom",
        canAutoInstall: false,
        mode: null,
        manualReason: `Mel was not found at your custom path "${options.configuredExecutablePath.trim()}". Fix or clear executablePath in settings.json (or MEL_EXECUTABLE), then click Retry.`,
        bundledPayload,
        uvDirs,
      };
    }
    return {
      status: "missing",
      melPath: null,
      installedVersion: null,
      requiredVersion,
      installSource: null,
      canAutoInstall: Boolean(bundledPayload),
      mode: "install",
      manualReason: bundledPayload ? null : `Install Mel manually with:\n${MANUAL_INSTALL_COMMAND}`,
      bundledPayload,
      uvDirs,
    };
  }

  const probed = probe(melPath, searchEnv);
  return finalizeInspection({
    melPath,
    configuredExecutablePath: options.configuredExecutablePath,
    requiredVersion,
    bundledPayload,
    uvDirs,
    probed,
  });
}

function listMatchingEntriesNewestFirst(dir: string, prefix: string): string[] {
  try {
    if (!fs.existsSync(dir)) return [];
    const names = fs.readdirSync(dir).filter((name) => name.startsWith(prefix));
    const entries = names.map((name) => {
      const fullPath = path.join(dir, name);
      let mtimeMs = 0;
      try {
        mtimeMs = fs.lstatSync(fullPath).mtimeMs;
      } catch {
        // ignore
      }
      return { fullPath, name, mtimeMs };
    });
    entries.sort((a, b) => b.mtimeMs - a.mtimeMs || b.name.localeCompare(a.name));
    return entries.map((e) => e.fullPath);
  } catch {
    return [];
  }
}

const INSTALLER_UV_PID_FILENAME = ".mel-install-uv.pid";

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function waitForPidExit(pid: number, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) return true;
    await new Promise((r) => setTimeout(r, 50));
  }
  return !isPidAlive(pid);
}

function findLeftoverInstallerUvPids(uvDirs: ResolvedUvDirs): number[] {
  const pids = new Set<number>();
  const pidFile = path.join(uvDirs.toolDir, INSTALLER_UV_PID_FILENAME);

  // 1. Check recorded installer uv PID file (verify PID is alive and not recycled for an unrelated process).
  try {
    if (fs.existsSync(pidFile)) {
      const raw = JSON.parse(fs.readFileSync(pidFile, "utf-8")) as { pid?: unknown };
      const pid = typeof raw?.pid === "number" ? raw.pid : NaN;
      if (Number.isInteger(pid) && pid > 0 && pid !== process.pid && isPidAlive(pid)) {
        const psCheck = childProcess.spawnSync("ps", ["-p", String(pid), "-o", "args="], {
          encoding: "utf-8",
          timeout: 2_000,
        });
        const cmd = (psCheck.stdout ?? "").trim();
        // Match real uv (`tool install`) or test fake-uv scripts referencing our installer/wheel/uv.
        if (
          cmd &&
          (/\buv\b/i.test(cmd) ||
            cmd.includes("tool install") ||
            cmd.includes("maverick_harness") ||
            cmd.includes("maverick-harness") ||
            cmd.includes(uvDirs.toolDir))
        ) {
          pids.add(pid);
        }
      }
    }
  } catch {
    // Ignore malformed PID file.
  }

  // 2. Also scan user processes for any leftover `uv tool install ... maverick_harness` targeting this install.
  try {
    const args =
      typeof process.getuid === "function"
        ? ["-u", String(process.getuid()), "-o", "pid=,args="]
        : ["-ax", "-o", "pid=,args="];
    const res = childProcess.spawnSync("ps", args, {
      encoding: "utf-8",
      timeout: 3_000,
    });
    if (res.status === 0 && res.stdout) {
      const realToolDir = safeRealpath(uvDirs.toolDir);
      for (const rawLine of res.stdout.split(/\r?\n/)) {
        const line = rawLine.trim();
        const m = /^(\d+)\s+(.+)$/.exec(line);
        if (!m) continue;
        const pid = Number(m[1]);
        const cmd = (m[2] ?? "").trim();
        if (!Number.isInteger(pid) || pid <= 0 || pid === process.pid) continue;
        const isBundledUvSwap =
          cmd.includes("tool install") &&
          (cmd.includes("maverick_harness") || cmd.includes("maverick-harness")) &&
          (cmd.includes("installer/uv") ||
            cmd.includes(uvDirs.toolDir) ||
            cmd.includes(realToolDir));
        if (isBundledUvSwap) {
          pids.add(pid);
        }
      }
    }
  } catch {
    // Best-effort scan.
  }

  return [...pids];
}

/**
 * F202: Stop and wait for any leftover bundled `uv` child process that kept running
 * briefly after a force-kill (SIGKILL) during a Phase 2 swap.
 */
export async function stopLeftoverInstallerUv(
  uvDirs: ResolvedUvDirs,
  logger?: ServerLogger,
): Promise<number[]> {
  const pids = findLeftoverInstallerUvPids(uvDirs);
  for (const pid of pids) {
    logger?.info(`Stopping leftover installer uv process (PID ${pid}) before restoring backup.`);
    try {
      process.kill(pid, "SIGTERM");
    } catch {
      // already exited
    }
    const exitedAfterTerm = await waitForPidExit(pid, 1_500);
    if (!exitedAfterTerm) {
      try {
        process.kill(pid, "SIGKILL");
      } catch {
        // ignore
      }
      await waitForPidExit(pid, 2_000);
    }
  }
  safeRemove(path.join(uvDirs.toolDir, INSTALLER_UV_PID_FILENAME));
  return pids;
}

async function renameWithEmptyRetry(
  src: string,
  dst: string,
  maxAttempts = 5,
): Promise<void> {
  let lastErr: unknown = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      safeRemove(dst);
      fs.renameSync(src, dst);
      return;
    } catch (err) {
      lastErr = err;
      const code = (err as NodeJS.ErrnoException)?.code;
      if ((code === "ENOTEMPTY" || code === "EEXIST" || code === "EBUSY") && attempt < maxAttempts) {
        await new Promise((r) => setTimeout(r, 100));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

/**
 * F198 & F202: Async recovery/cleanup on startup and Retry:
 * - Stops and waits for any leftover bundled `uv` from a force-killed Phase 2 swap (F202).
 * - Always deletes leftover `.mel-install-stage-*` staging directories.
 * - If `mel` is missing and a leftover backup exists, restores the newest backup (retrying
 *   if a lingering writer briefly causes `ENOTEMPTY`, and keeping backups intact on failure so
 *   Retry can try again).
 * - Otherwise (when `mel` is present, or after a successful restore), deletes all leftover
 *   `.bak-*` files and directories.
 */
export async function recoverOrCleanupLeftoverInstallArtifactsAsync(
  uvDirs: ResolvedUvDirs,
  logger?: ServerLogger,
): Promise<{ restored: boolean; cleaned: string[]; stoppedPids: number[] }> {
  const stoppedPids = await stopLeftoverInstallerUv(uvDirs, logger);
  const cleaned: string[] = [];
  let restored = false;

  // 1. Always remove leftover staging directories.
  for (const stagePath of listMatchingEntriesNewestFirst(uvDirs.toolDir, ".mel-install-stage-")) {
    safeRemove(stagePath);
    cleaned.push(stagePath);
  }

  const toolBackups = listMatchingEntriesNewestFirst(uvDirs.toolDir, ".maverick-harness.bak-");
  const melBinBackups = listMatchingEntriesNewestFirst(uvDirs.toolBinDir, ".mel.bak-");
  const mavBinBackups = listMatchingEntriesNewestFirst(uvDirs.toolBinDir, ".maverick-harness.bak-");

  const realToolEnvDir = path.join(uvDirs.toolDir, "maverick-harness");
  const realToolMelBin = path.join(realToolEnvDir, "bin", "mel");
  const realMelBin = path.join(uvDirs.toolBinDir, "mel");
  const realMavBin = path.join(uvDirs.toolBinDir, "maverick-harness");

  const melWorking = fs.existsSync(realMelBin) && fs.existsSync(realToolMelBin);

  // 2. If mel is missing/broken and a leftover backup exists, restore the newest backup.
  let restoreFailed = false;
  if (!melWorking && (toolBackups.length > 0 || melBinBackups.length > 0)) {
    const newestToolBak = toolBackups[0];
    const newestMelBak = melBinBackups[0];
    const newestMavBak = mavBinBackups[0];

    try {
      if (newestToolBak) {
        await renameWithEmptyRetry(newestToolBak, realToolEnvDir);
        toolBackups.shift();
        restored = true;
      }
      if (newestMelBak) {
        await renameWithEmptyRetry(newestMelBak, realMelBin);
        melBinBackups.shift();
        restored = true;
      } else if (newestToolBak && fs.existsSync(realToolMelBin)) {
        safeRemove(realMelBin);
        fs.mkdirSync(uvDirs.toolBinDir, { recursive: true });
        fs.symlinkSync(realToolMelBin, realMelBin);
        restored = true;
      }
      if (newestMavBak) {
        await renameWithEmptyRetry(newestMavBak, realMavBin);
        mavBinBackups.shift();
      }
      if (restored) {
        logger?.info(
          "Recovered previous Mel installation from leftover update backup after interrupted install.",
        );
      }
    } catch (err) {
      restoreFailed = true;
      logger?.error(
        `Failed to restore leftover Mel backup: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  // 3. Delete remaining leftover backups ONLY when we didn't fail a needed restore.
  if (!restoreFailed) {
    for (const leftover of [...toolBackups, ...melBinBackups, ...mavBinBackups]) {
      safeRemove(leftover);
      cleaned.push(leftover);
    }
  }

  if (cleaned.length > 0) {
    logger?.info(`Cleaned up ${cleaned.length} leftover Mel installer file(s).`);
  }

  return { restored, cleaned, stoppedPids };
}

/**
 * Synchronous wrapper for unit tests that don't have a live leftover `uv` process.
 */
export function recoverOrCleanupLeftoverInstallArtifacts(
  uvDirs: ResolvedUvDirs,
  logger?: ServerLogger,
): { restored: boolean; cleaned: string[] } {
  const cleaned: string[] = [];
  let restored = false;

  for (const stagePath of listMatchingEntriesNewestFirst(uvDirs.toolDir, ".mel-install-stage-")) {
    safeRemove(stagePath);
    cleaned.push(stagePath);
  }
  safeRemove(path.join(uvDirs.toolDir, INSTALLER_UV_PID_FILENAME));

  const toolBackups = listMatchingEntriesNewestFirst(uvDirs.toolDir, ".maverick-harness.bak-");
  const melBinBackups = listMatchingEntriesNewestFirst(uvDirs.toolBinDir, ".mel.bak-");
  const mavBinBackups = listMatchingEntriesNewestFirst(uvDirs.toolBinDir, ".maverick-harness.bak-");

  const realToolEnvDir = path.join(uvDirs.toolDir, "maverick-harness");
  const realToolMelBin = path.join(realToolEnvDir, "bin", "mel");
  const realMelBin = path.join(uvDirs.toolBinDir, "mel");
  const realMavBin = path.join(uvDirs.toolBinDir, "maverick-harness");

  const melWorking = fs.existsSync(realMelBin) && fs.existsSync(realToolMelBin);

  let restoreFailed = false;
  if (!melWorking && (toolBackups.length > 0 || melBinBackups.length > 0)) {
    const newestToolBak = toolBackups[0];
    const newestMelBak = melBinBackups[0];
    const newestMavBak = mavBinBackups[0];

    try {
      if (newestToolBak) {
        safeRemove(realToolEnvDir);
        fs.renameSync(newestToolBak, realToolEnvDir);
        toolBackups.shift();
        restored = true;
      }
      if (newestMelBak) {
        safeRemove(realMelBin);
        fs.renameSync(newestMelBak, realMelBin);
        melBinBackups.shift();
        restored = true;
      } else if (newestToolBak && fs.existsSync(realToolMelBin)) {
        safeRemove(realMelBin);
        fs.mkdirSync(uvDirs.toolBinDir, { recursive: true });
        fs.symlinkSync(realToolMelBin, realMelBin);
        restored = true;
      }
      if (newestMavBak) {
        safeRemove(realMavBin);
        fs.renameSync(newestMavBak, realMavBin);
        mavBinBackups.shift();
      }
      if (restored) {
        logger?.info(
          "Recovered previous Mel installation from leftover update backup after interrupted install.",
        );
      }
    } catch (err) {
      restoreFailed = true;
      logger?.error(
        `Failed to restore leftover Mel backup: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  if (!restoreFailed) {
    for (const leftover of [...toolBackups, ...melBinBackups, ...mavBinBackups]) {
      safeRemove(leftover);
      cleaned.push(leftover);
    }
  }

  if (cleaned.length > 0) {
    logger?.info(`Cleaned up ${cleaned.length} leftover Mel installer file(s).`);
  }

  return { restored, cleaned };
}

/**
 * Parse `ps -o pid=,args=` output to find any other running `mel` / `maverick-harness` process.
 */
export function parseRunningMelProcesses(
  psOutput: string,
  options: {
    ignorePids?: ReadonlySet<number>;
    uvDirs: ResolvedUvDirs;
    scopeToTargetPaths: boolean;
  },
): RunningMelProcess[] {
  const ignore = options.ignorePids ?? new Set<number>([process.pid]);
  const realHome = safeRealpath(options.uvDirs.homeDir);
  const realToolRoot = safeRealpath(path.join(options.uvDirs.toolDir, "maverick-harness"));
  const realToolBin = safeRealpath(path.join(options.uvDirs.toolBinDir, "mel"));
  const rawToolRoot = path.join(options.uvDirs.toolDir, "maverick-harness");
  const rawToolBin = path.join(options.uvDirs.toolBinDir, "mel");

  const results: RunningMelProcess[] = [];
  for (const rawLine of psOutput.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const match = /^(\d+)\s+(.+)$/.exec(line);
    if (!match) continue;
    const pid = Number(match[1]);
    const command = (match[2] ?? "").trim();
    if (!Number.isInteger(pid) || pid <= 0 || ignore.has(pid)) continue;

    // Skip ps/pgrep/grep/test-runner executables themselves (inspect executable basename, not arbitrary paths).
    const firstToken = command.split(/\s+/)[0] ?? "";
    const execBase = path.basename(firstToken).toLowerCase();
    if (
      execBase === "ps" ||
      execBase === "pgrep" ||
      execBase === "grep" ||
      execBase === "vitest" ||
      execBase === "jest" ||
      execBase === "pytest"
    ) {
      continue;
    }

    const referencesTargetInstall =
      command.includes(rawToolRoot) ||
      command.includes(realToolRoot) ||
      command.includes(rawToolBin) ||
      command.includes(realToolBin);

    const referencesHome =
      command.includes(options.uvDirs.homeDir) || command.includes(realHome);

    const looksLikeMelProcess =
      referencesTargetInstall ||
      /(?:^|[\s/])mel(?:\s+--serve|\s+acp|\s+--|\s*$)/.test(command) ||
      /(?:^|[\s/])maverick[-_]harness(?:\s|$)/.test(command);

    if (!looksLikeMelProcess) continue;

    if (options.scopeToTargetPaths && !referencesTargetInstall && !referencesHome) {
      continue;
    }

    results.push({ pid, command });
  }
  return results;
}

/**
 * Check whether another Mel server or CLI process is currently running.
 * Fail-closed: if `ps` fails, returns `{ ok: false, error }` instead of assuming nothing is running.
 */
export function findRunningMelProcessesSafe(options: {
  uvDirs: ResolvedUvDirs;
  ignorePids?: ReadonlySet<number>;
  scopeToTargetPaths?: boolean;
  listProcessesFn?: () => { ok: true; stdout: string } | { ok: false; error: string };
}): RunningMelProcessCheckResult {
  let loginHome = os.homedir();
  try {
    const infoHome = os.userInfo().homedir;
    if (infoHome) loginHome = infoHome;
  } catch {
    // Fall back to os.homedir() if userInfo() is unavailable.
  }
  const realUserHome = safeRealpath(loginHome);
  const targetHome = safeRealpath(options.uvDirs.homeDir);
  const scopeToTargetPaths =
    options.scopeToTargetPaths ?? targetHome !== realUserHome;

  const ignore = new Set<number>([process.pid, ...(options.ignorePids ?? [])]);
  let psOut = "";
  if (options.listProcessesFn) {
    const res = options.listProcessesFn();
    if (!res.ok) {
      return { ok: false, error: res.error };
    }
    psOut = res.stdout;
  } else {
    try {
      const args =
        typeof process.getuid === "function"
          ? ["-u", String(process.getuid()), "-o", "pid=,args="]
          : ["-ax", "-o", "pid=,args="];
      const res = childProcess.spawnSync("ps", args, {
        encoding: "utf-8",
        timeout: 3_000,
      });
      if (res.error) {
        return { ok: false, error: `ps failed: ${res.error.message}` };
      }
      if (res.status !== 0) {
        const detail = (res.stderr ?? "").trim() || `exit code ${res.status ?? "null"}`;
        return { ok: false, error: `ps failed (${detail})` };
      }
      psOut = res.stdout ?? "";
    } catch (err) {
      return {
        ok: false,
        error: `ps failed: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }
  return {
    ok: true,
    processes: parseRunningMelProcesses(psOut, {
      ignorePids: ignore,
      uvDirs: options.uvDirs,
      scopeToTargetPaths,
    }),
  };
}

/**
 * Convenience wrapper returning running Mel processes (throws if `ps` failed).
 */
export function findRunningMelProcesses(options: {
  uvDirs: ResolvedUvDirs;
  ignorePids?: ReadonlySet<number>;
  scopeToTargetPaths?: boolean;
  listProcessesFn?: () => string;
}): RunningMelProcess[] {
  const res = findRunningMelProcessesSafe({
    uvDirs: options.uvDirs,
    ignorePids: options.ignorePids,
    scopeToTargetPaths: options.scopeToTargetPaths,
    listProcessesFn: options.listProcessesFn
      ? () => ({ ok: true, stdout: options.listProcessesFn!() })
      : undefined,
  });
  if (!res.ok) {
    throw new Error(res.error);
  }
  return res.processes;
}

/**
 * Build the user-facing disclosure shown BEFORE starting an install or update:
 * clearly states what will be installed, where, and what will be downloaded.
 */
export function buildInstallDisclosure(options: {
  mode: "install" | "update";
  installedVersion?: string | null;
  payload: BundledInstallerPayload;
  uvDirs: ResolvedUvDirs;
}): InstallDisclosure {
  const targetBin = path.join(options.uvDirs.toolBinDir, "mel");
  const targetTool = path.join(options.uvDirs.toolDir, "maverick-harness");
  const ver = options.payload.manifest.version;
  const uvVer = options.payload.manifest.uvVersion;

  const whatInstalled =
    options.mode === "update" && options.installedVersion
      ? `Mel ${ver} (updating from ${options.installedVersion}), using bundled uv ${uvVer}.`
      : `Mel ${ver} (maverick-harness), using bundled uv ${uvVer}.`;
  const whereInstalled = `${targetBin} (tool environment in ${targetTool}). Terminal, VS Code, and Zed also use this mel command.`;
  const whatDownloaded =
    "Python 3.12 (if not already installed) and the tested Python libraries from PyPI. Mel itself and uv are already inside Mel.app.";

  return {
    mode: options.mode,
    heading: options.mode === "update" ? `Update Mel to ${ver}` : `Install Mel ${ver}`,
    subtitle:
      options.mode === "update"
        ? `Your installed Mel (${options.installedVersion ?? "older version"}) is too old for this app.`
        : "Mel's engine isn't installed on this Mac yet. Mel.app can install it for you now.",
    whatInstalled,
    whereInstalled,
    whatDownloaded,
    actionLabel: options.mode === "update" ? `Update to Mel ${ver}` : `Install Mel ${ver}`,
    lines: [
      `What will be installed: ${whatInstalled}`,
      `Where it goes: ${whereInstalled}`,
      `What will be downloaded: ${whatDownloaded}`,
    ],
  };
}

export function classifyInstallFailure(
  combinedOutput: string,
  cancelled: boolean,
): { code: InstallFailureCode; message: string } {
  if (cancelled) {
    return {
      code: "cancelled",
      message: "Installation was cancelled. Your previous Mel installation (if any) was not changed.",
    };
  }
  const low = combinedOutput.toLowerCase();
  if (
    low.includes("no space left on device") ||
    low.includes("enospc") ||
    low.includes("disk full")
  ) {
    return {
      code: "disk_full",
      message:
        "Not enough free disk space to install Mel. Free some space on your Mac and click Retry. Your previous Mel installation (if any) still works.",
    };
  }
  if (
    low.includes("failed to fetch") ||
    low.includes("dns error") ||
    low.includes("temporary failure in name resolution") ||
    low.includes("nodename nor servname provided") ||
    low.includes("could not resolve host") ||
    low.includes("network is unreachable") ||
    low.includes("error sending request") ||
    low.includes("connection refused") ||
    low.includes("timed out") ||
    low.includes("offline")
  ) {
    return {
      code: "no_internet",
      message:
        "Could not download Python or required libraries. Check your internet connection and click Retry. Your previous Mel installation (if any) still works.",
    };
  }
  if (
    low.includes("no solution found") ||
    low.includes("unsatisfiable") ||
    low.includes("yanked") ||
    low.includes("no matching distribution") ||
    low.includes("was not found in the package registry")
  ) {
    return {
      code: "constraint_error",
      message:
        `Could not download one of the tested library versions. You can retry or install manually with: ${MANUAL_INSTALL_COMMAND}`,
    };
  }
  return {
    code: "install_failed",
    message:
      `Mel installation failed. Your previous Mel installation (if any) still works. Click Retry or install manually with: ${MANUAL_INSTALL_COMMAND}`,
  };
}

function runUvCommand(options: {
  uvPath: string;
  args: string[];
  env: NodeJS.ProcessEnv;
  spawnFn: typeof childProcess.spawn;
  onLine: (line: string) => void;
  setActiveChild: (proc: childProcess.ChildProcess | null) => void;
  isCancelled: () => boolean;
  pidFilePath?: string | null;
}): Promise<{ code: number | null; signal: NodeJS.Signals | null; output: string }> {
  return new Promise((resolve, reject) => {
    if (options.isCancelled()) {
      resolve({ code: null, signal: "SIGTERM", output: "" });
      return;
    }

    let proc: childProcess.ChildProcess;
    try {
      proc = options.spawnFn(options.uvPath, options.args, {
        env: options.env,
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch (err) {
      reject(err);
      return;
    }

    options.setActiveChild(proc);
    if (options.pidFilePath && typeof proc.pid === "number" && proc.pid > 0) {
      try {
        fs.mkdirSync(path.dirname(options.pidFilePath), { recursive: true });
        fs.writeFileSync(
          options.pidFilePath,
          JSON.stringify({ pid: proc.pid, startedAt: Date.now() }) + "\n",
          { mode: 0o600 },
        );
      } catch {
        // Non-fatal.
      }
    }
    const clearPidFile = () => {
      if (options.pidFilePath) {
        safeRemove(options.pidFilePath);
      }
    };

    let output = "";
    let buf = "";

    const handleChunk = (chunk: Buffer | string) => {
      const text = typeof chunk === "string" ? chunk : chunk.toString("utf-8");
      output = (output + text).slice(-16_000);
      buf += text;
      const parts = buf.split(/\r?\n/);
      buf = parts.pop() ?? "";
      for (const line of parts) {
        const clean = line.trim();
        if (clean) options.onLine(clean);
      }
    };

    proc.stdout?.on("data", handleChunk);
    proc.stderr?.on("data", handleChunk);

    proc.once("error", (err) => {
      clearPidFile();
      options.setActiveChild(null);
      reject(err);
    });

    proc.once("exit", (code, signal) => {
      clearPidFile();
      options.setActiveChild(null);
      if (buf.trim()) {
        options.onLine(buf.trim());
      }
      resolve({ code, signal, output });
    });
  });
}

function safeMoveIfExists(
  src: string,
  dst: string,
  renameSyncFn: typeof fs.renameSync = fs.renameSync,
): boolean {
  if (!pathExistsIncludingBrokenSymlink(src)) {
    return false;
  }
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  renameSyncFn(src, dst);
  return true;
}

function safeRemove(target: string): void {
  try {
    fs.rmSync(target, { recursive: true, force: true });
  } catch {
    // ignore
  }
}

function normalizeProcessCheck(
  raw: RunningMelProcess[] | RunningMelProcessCheckResult,
): RunningMelProcessCheckResult {
  if (Array.isArray(raw)) {
    return { ok: true, processes: raw };
  }
  return raw;
}

/**
 * Safely install or update `mel` using the bundled, checksum-verified `uv` binary,
 * Mel wheel, and tested constraints file.
 *
 * Two-phase transactional safety:
 * 1. Stage/prefetch into a temporary tool directory on the same filesystem so all
 *    downloads (Python + PyPI wheels) and disk-space checks finish WITHOUT touching
 *    any existing `mel` installation.
 * 2. Re-check running Mel processes right before swapping, back up any existing
 *    `maverick-harness` tool dir & entrypoints, perform an `--offline` install into
 *    the real `UV_TOOL_DIR` / `UV_TOOL_BIN_DIR`, verify `mel --version`, and roll back
 *    (removing partial fresh files when there was no earlier Mel — F195) if anything
 *    fails or is cancelled.
 */
export function startMelInstall(options: {
  payload: BundledInstallerPayload;
  uvDirs: ResolvedUvDirs;
  env?: NodeJS.ProcessEnv;
  logger: ServerLogger;
  onProgress?: (ev: InstallProgressEvent) => void;
  checkRunningProcessesFn?: () => RunningMelProcess[] | RunningMelProcessCheckResult;
  spawnFn?: typeof childProcess.spawn;
  probeVersionFn?: (
    melPath: string,
    env: NodeJS.ProcessEnv,
  ) => VersionProbeResult | Promise<VersionProbeResult>;
  /** Optional rename override for testing backup move failures cleanly. */
  renameSyncFn?: typeof fs.renameSync;
  /** Internal test seam: simulate an error during Phase 2 swap to verify rollback. */
  simulatePhase2Failure?: boolean;
}): InstallHandle {
  let cancelled = false;
  let activeChild: childProcess.ChildProcess | null = null;
  const recentLines: string[] = [];

  const pushLine = (line: string) => {
    recentLines.push(line);
    if (recentLines.length > 8) {
      recentLines.shift();
    }
  };

  const emitProgress = (stage: InstallProgressStage, headline: string, detail: string) => {
    options.onProgress?.({
      stage,
      headline,
      detail,
      recentLines: [...recentLines],
    });
  };

  const cancel = () => {
    if (cancelled) return;
    cancelled = true;
    options.logger.info("User cancelled Mel installation.");
    const proc = activeChild;
    if (proc && proc.exitCode === null && !proc.killed) {
      try {
        proc.kill("SIGTERM");
      } catch {
        // ignore
      }
      setTimeout(() => {
        if (proc.exitCode === null) {
          try {
            proc.kill("SIGKILL");
          } catch {
            // ignore
          }
        }
      }, 2_000);
    }
  };

  const checkNotRunning = (phaseLabel: string): InstallOutcome | null => {
    const check = options.checkRunningProcessesFn
      ? normalizeProcessCheck(options.checkRunningProcessesFn())
      : findRunningMelProcessesSafe({ uvDirs: options.uvDirs });

    if (!check.ok) {
      options.logger.error(
        `Refusing to install/update mel (${phaseLabel}): could not check running processes (${check.error}).`,
      );
      return {
        ok: false,
        failureCode: "mel_running",
        message:
          "Could not verify whether another Mel window or server is running. Close all other Mel windows and servers, then click Retry.",
        detail: check.error,
      };
    }

    if (check.processes.length > 0) {
      const summary = check.processes
        .slice(0, 3)
        .map((p) => `PID ${p.pid}`)
        .join(", ");
      options.logger.error(
        `Refusing to update mel (${phaseLabel}) while other Mel process(es) are running: ${summary}`,
      );
      return {
        ok: false,
        failureCode: "mel_running",
        message:
          "Another Mel window or server is currently running. Close all other Mel windows, VS Code panels, Zed sessions, or terminal `mel` servers, then click Retry.",
        detail: `Running Mel process(es): ${summary}`,
        runningProcesses: check.processes,
      };
    }

    return null;
  };

  const run = async (): Promise<InstallOutcome> => {
    const baseEnv = options.env ?? process.env;
    const spawnFn = options.spawnFn ?? childProcess.spawn;
    const probeFn =
      options.probeVersionFn ??
      ((p: string, e: NodeJS.ProcessEnv) =>
        probeMelVersionAsync(p, e, { bypassCache: true }));
    const { payload, uvDirs } = options;

    emitProgress("verifying", "Verifying installer files…", "Checking bundled package checksums.");
    const verified = verifyBundledInstallerPayload(payload);
    if (!verified.ok) {
      options.logger.error(`Installer verification failed: ${verified.reason}`);
      return {
        ok: false,
        failureCode: "checksum_mismatch",
        message:
          "The bundled installer files failed integrity verification. Re-download Mel.app from GitHub Releases.",
        detail: verified.reason,
      };
    }

    emitProgress(
      "checking_processes",
      "Checking for running Mel instances…",
      "Making sure no other Mel window or server is using mel.",
    );
    const blockedBeforeStage = checkNotRunning("before Phase 1");
    if (blockedBeforeStage) return blockedBeforeStage;

    // Ensure target parent directories exist before staging on the same filesystem.
    try {
      fs.mkdirSync(uvDirs.toolDir, { recursive: true });
      fs.mkdirSync(uvDirs.toolBinDir, { recursive: true });
      if (uvDirs.cacheDir) {
        fs.mkdirSync(uvDirs.cacheDir, { recursive: true });
      }
      fs.mkdirSync(uvDirs.pythonInstallDir, { recursive: true });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const classified = classifyInstallFailure(msg, cancelled);
      options.logger.error(`Failed to create install directories: ${msg}`);
      return { ok: false, failureCode: classified.code, message: classified.message, detail: msg };
    }

    const nonce = `${Date.now()}-${crypto.randomBytes(4).toString("hex")}`;
    const stagingDir = path.join(uvDirs.toolDir, `.mel-install-stage-${nonce}`);
    const stageToolDir = path.join(stagingDir, "tools");
    const stageBinDir = path.join(stagingDir, "bin");

    // F196: Only pass UV_CACHE_DIR when explicitly configured; otherwise let bundled uv
    // use its own native default (~/.cache/uv).
    const commonUvEnv: NodeJS.ProcessEnv = {
      ...baseEnv,
      HOME: uvDirs.homeDir,
      UV_PYTHON_INSTALL_DIR: uvDirs.pythonInstallDir,
      UV_NO_PROGRESS: "1",
    };
    if (uvDirs.cacheDir) {
      commonUvEnv["UV_CACHE_DIR"] = uvDirs.cacheDir;
    } else {
      delete commonUvEnv["UV_CACHE_DIR"];
    }

    const baseArgs = [
      "tool",
      "install",
      "--force",
      "--compile-bytecode",
      "--python",
      "3.12",
      "-c",
      payload.constraintsPath,
      payload.wheelPath,
    ];

    try {
      // Phase 1: Stage into temp dir (downloads Python + wheels, compiles bytecode,
      // checks disk space — NEVER touches existing ~/.local/bin/mel).
      fs.mkdirSync(stageToolDir, { recursive: true });
      fs.mkdirSync(stageBinDir, { recursive: true });

      options.logger.info(
        `Starting Mel ${payload.manifest.version} install (Phase 1: staging downloads with bundled uv ${payload.manifest.uvVersion}).`,
      );
      emitProgress(
        "downloading",
        `Downloading Python & libraries for Mel ${payload.manifest.version}…`,
        "Existing Mel (if any) will not be changed until downloads succeed.",
      );

      const stageResult = await runUvCommand({
        uvPath: payload.uvPath,
        args: baseArgs,
        env: {
          ...commonUvEnv,
          UV_TOOL_DIR: stageToolDir,
          UV_TOOL_BIN_DIR: stageBinDir,
        },
        spawnFn,
        onLine: (line) => {
          options.logger.info(`[uv] ${line}`);
          pushLine(line);
          emitProgress(
            "downloading",
            `Downloading Python & libraries for Mel ${payload.manifest.version}…`,
            line,
          );
        },
        setActiveChild: (proc) => {
          activeChild = proc;
        },
        isCancelled: () => cancelled,
      });

      if (cancelled || stageResult.code !== 0) {
        const classified = classifyInstallFailure(stageResult.output, cancelled);
        options.logger.error(`Mel install Phase 1 failed (${classified.code}): ${classified.message}`);
        return {
          ok: false,
          failureCode: classified.code,
          message: classified.message,
          detail: stageResult.output.trim().split(/\r?\n/).slice(-6).join("\n") || undefined,
        };
      }

      // Fix 3: Re-check for running Mel processes right before moving old files!
      emitProgress(
        "checking_processes",
        "Checking for running Mel instances…",
        "Verifying no Mel process started during download before swapping.",
      );
      const blockedBeforeSwap = checkNotRunning("before Phase 2 swap");
      if (blockedBeforeSwap) return blockedBeforeSwap;

      if (cancelled) {
        const classified = classifyInstallFailure("", true);
        return { ok: false, failureCode: classified.code, message: classified.message };
      }

      // Phase 2: Back up any existing installation, install offline from cache into
      // real UV_TOOL_DIR / UV_TOOL_BIN_DIR, verify `mel --version`, and roll back on any failure.
      const realToolEnvDir = path.join(uvDirs.toolDir, "maverick-harness");
      const realMelBin = path.join(uvDirs.toolBinDir, "mel");
      const realMavBin = path.join(uvDirs.toolBinDir, "maverick-harness");

      const backupToolEnvDir = path.join(uvDirs.toolDir, `.maverick-harness.bak-${nonce}`);
      const backupMelBin = path.join(uvDirs.toolBinDir, `.mel.bak-${nonce}`);
      const backupMavBin = path.join(uvDirs.toolBinDir, `.maverick-harness.bak-${nonce}`);
      const renameFn = options.renameSyncFn ?? fs.renameSync;

      // Record which paths originally existed BEFORE moving anything so rollback NEVER
      // deletes an original Mel that failed to move to a backup!
      const hadOriginalTool = pathExistsIncludingBrokenSymlink(realToolEnvDir);
      const hadOriginalMel = pathExistsIncludingBrokenSymlink(realMelBin);
      const hadOriginalMav = pathExistsIncludingBrokenSymlink(realMavBin);

      let backedUpTool = false;
      let backedUpMel = false;
      let backedUpMav = false;

      // Fix 1 & F195: Remove a target path ONLY if its original was moved to a backup OR
      // nothing existed there before Phase 2; then restore every backup that was made.
      const rollbackPhase2 = () => {
        if (backedUpTool || !hadOriginalTool) {
          safeRemove(realToolEnvDir);
        }
        if (backedUpMel || !hadOriginalMel) {
          safeRemove(realMelBin);
        }
        if (backedUpMav || !hadOriginalMav) {
          safeRemove(realMavBin);
        }

        if (backedUpTool) {
          try {
            fs.renameSync(backupToolEnvDir, realToolEnvDir);
          } catch (err) {
            options.logger.error(
              `Failed to restore tool backup: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        }
        if (backedUpMel) {
          try {
            fs.renameSync(backupMelBin, realMelBin);
          } catch {
            // ignore
          }
        }
        if (backedUpMav) {
          try {
            fs.renameSync(backupMavBin, realMavBin);
          } catch {
            // ignore
          }
        }
      };

      const cleanupBackups = () => {
        if (backedUpTool) safeRemove(backupToolEnvDir);
        if (backedUpMel) safeRemove(backupMelBin);
        if (backedUpMav) safeRemove(backupMavBin);
      };

      emitProgress(
        "installing",
        `Installing Mel ${payload.manifest.version}…`,
        `Placing mel into ${uvDirs.toolBinDir}`,
      );
      options.logger.info("Starting Mel install Phase 2 (offline swap into target tool directory).");

      try {
        backedUpTool = safeMoveIfExists(realToolEnvDir, backupToolEnvDir, renameFn);
        backedUpMel = safeMoveIfExists(realMelBin, backupMelBin, renameFn);
        backedUpMav = safeMoveIfExists(realMavBin, backupMavBin, renameFn);

        if (options.simulatePhase2Failure) {
          throw new Error("Simulated Phase 2 failure (ENOSPC: no space left on device)");
        }

        const offlineArgs = [
          "tool",
          "install",
          "--offline",
          "--force",
          "--compile-bytecode",
          "--python",
          "3.12",
          "-c",
          payload.constraintsPath,
          payload.wheelPath,
        ];

        const swapResult = await runUvCommand({
          uvPath: payload.uvPath,
          args: offlineArgs,
          env: {
            ...commonUvEnv,
            UV_TOOL_DIR: uvDirs.toolDir,
            UV_TOOL_BIN_DIR: uvDirs.toolBinDir,
          },
          spawnFn,
          pidFilePath: path.join(uvDirs.toolDir, INSTALLER_UV_PID_FILENAME),
          onLine: (line) => {
            options.logger.info(`[uv] ${line}`);
            pushLine(line);
            emitProgress("installing", `Installing Mel ${payload.manifest.version}…`, line);
          },
          setActiveChild: (proc) => {
            activeChild = proc;
          },
          isCancelled: () => cancelled,
        });

        if (cancelled || swapResult.code !== 0) {
          rollbackPhase2();
          const classified = classifyInstallFailure(swapResult.output, cancelled);
          options.logger.error(
            `Mel install Phase 2 failed (${classified.code}); rolled back cleanly.`,
          );
          return {
            ok: false,
            failureCode: classified.code,
            message: classified.message,
            detail: swapResult.output.trim().split(/\r?\n/).slice(-6).join("\n") || undefined,
          };
        }

        emitProgress(
          "verifying_install",
          "Verifying installed Mel…",
          `Checking ${realMelBin} --version`,
        );
        const verifyEnv: NodeJS.ProcessEnv = { ...baseEnv, HOME: uvDirs.homeDir };
        const probed = await probeFn(realMelBin, verifyEnv);
        if (
          !probed.version ||
          compareSemver(probed.version, payload.manifest.version) !== 0
        ) {
          rollbackPhase2();
          const detail = `Expected Mel ${payload.manifest.version}, got ${probed.version ?? "unreadable version"} (${probed.rawOutput || "no output"}).`;
          options.logger.error(`Installed Mel verification failed: ${detail}; rolled back cleanly.`);
          return {
            ok: false,
            failureCode: "install_failed",
            message:
              "Installed Mel did not pass version verification. Your previous installation (if any) was restored.",
            detail,
          };
        }

        cleanupBackups();
        clearMelVersionCache();
        options.logger.info(`Successfully installed Mel ${probed.version} at ${realMelBin}.`);
        return {
          ok: true,
          installedPath: realMelBin,
          installedVersion: probed.version,
        };
      } catch (err) {
        rollbackPhase2();
        const msg = err instanceof Error ? err.message : String(err);
        const classified = classifyInstallFailure(msg, cancelled);
        options.logger.error(`Mel install Phase 2 error: ${msg}; rolled back cleanly.`);
        return {
          ok: false,
          failureCode: classified.code,
          message: classified.message,
          detail: msg,
        };
      }
    } finally {
      safeRemove(stagingDir);
    }
  };

  return {
    promise: run(),
    cancel,
  };
}
