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
  cacheDir: string;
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
  const defaultCache =
    process.platform === "darwin"
      ? path.join(homeDir, "Library", "Caches", "uv")
      : path.join(homeDir, ".cache", "uv");
  const cacheDir = path.resolve(env["UV_CACHE_DIR"]?.trim() || defaultCache);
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
    { label: "bundled Mel package", filePath: payload.wheelPath, expected: payload.manifest.wheelSha256 },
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

/**
 * Probe `mel --version` with a short timeout and return the parsed semver string.
 */
export function probeMelVersion(
  melPath: string,
  env: NodeJS.ProcessEnv = process.env,
): { version: string | null; rawOutput: string } {
  try {
    const res = childProcess.spawnSync(melPath, ["--version"], {
      env,
      encoding: "utf-8",
      timeout: 5_000,
    });
    const combined = `${res.stdout ?? ""}\n${res.stderr ?? ""}`.trim();
    if (res.status !== 0 && !combined) {
      return { version: null, rawOutput: combined };
    }
    const parsed = parseSemver(combined);
    if (!parsed) return { version: null, rawOutput: combined };
    const normalized = parsed.prerelease
      ? `${parsed.major}.${parsed.minor}.${parsed.patch}-${parsed.prerelease}`
      : `${parsed.major}.${parsed.minor}.${parsed.patch}`;
    return { version: normalized, rawOutput: combined };
  } catch {
    return { version: null, rawOutput: "" };
  }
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
    realMel === expectedToolBin ||
    realMel === safeRealpath(expectedToolBin);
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
      if (/\beditable\s*=/i.test(receipt)) {
        return {
          source: "developer",
          reason: `Mel at ${options.melPath} is an editable developer install and won't be replaced automatically.`,
        };
      }
      // A local `path = "..."` pointing to a source directory (not a `.whl` archive)
      // is a developer install from a local checkout — never overwrite it.
      const pathMatches = [...receipt.matchAll(/\bpath\s*=\s*"([^"]+)"/gi)];
      for (const m of pathMatches) {
        const refPath = (m[1] ?? "").trim();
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

/**
 * Inspect the currently installed `mel` executable (if any) and decide whether Mel.app
 * can start it normally, offer one-click Install/Update, or show manual steps.
 */
export function inspectInstalledMel(options: {
  configuredExecutablePath: string;
  env?: NodeJS.ProcessEnv;
  homeDir?: string;
  requiredVersion?: string;
  bundledPayload?: BundledInstallerPayload | null;
  probeVersionFn?: (melPath: string, env: NodeJS.ProcessEnv) => { version: string | null; rawOutput: string };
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
      manualReason: bundledPayload
        ? null
        : `Install Mel manually with:\n${MANUAL_INSTALL_COMMAND}`,
      bundledPayload,
      uvDirs,
    };
  }

  const classification = classifyMelInstallation({
    melPath,
    configuredExecutablePath: options.configuredExecutablePath,
    uvDirs,
  });
  const probed = probe(melPath, searchEnv);
  const installedVersion = probed.version;

  if (!installedVersion) {
    return {
      status: "unknown_version",
      melPath,
      installedVersion: null,
      requiredVersion,
      installSource: classification.source,
      canAutoInstall: false,
      mode: null,
      manualReason: `Could not read the version of Mel at ${melPath}. Update manually with:\n${MANUAL_UPDATE_COMMAND}`,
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
    classification.source === "uv_tool" && !options.configuredExecutablePath.trim();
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
 * Used before installing/updating so we never replace `mel` while it is in use.
 */
export function findRunningMelProcesses(options: {
  uvDirs: ResolvedUvDirs;
  ignorePids?: ReadonlySet<number>;
  scopeToTargetPaths?: boolean;
  listProcessesFn?: () => string;
}): RunningMelProcess[] {
  const realUserHome = safeRealpath(os.homedir());
  const targetHome = safeRealpath(options.uvDirs.homeDir);
  const scopeToTargetPaths =
    options.scopeToTargetPaths ?? targetHome !== realUserHome;

  const ignore = new Set<number>([process.pid, ...(options.ignorePids ?? [])]);
  let psOut = "";
  if (options.listProcessesFn) {
    psOut = options.listProcessesFn();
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
      psOut = res.stdout ?? "";
    } catch {
      return [];
    }
  }
  return parseRunningMelProcesses(psOut, {
    ignorePids: ignore,
    uvDirs: options.uvDirs,
    scopeToTargetPaths,
  });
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
      options.setActiveChild(null);
      reject(err);
    });

    proc.once("exit", (code, signal) => {
      options.setActiveChild(null);
      if (buf.trim()) {
        options.onLine(buf.trim());
      }
      resolve({ code, signal, output });
    });
  });
}

function safeMoveIfExists(src: string, dst: string): boolean {
  try {
    fs.lstatSync(src);
  } catch {
    return false;
  }
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.renameSync(src, dst);
  return true;
}

function safeRemove(target: string): void {
  try {
    fs.rmSync(target, { recursive: true, force: true });
  } catch {
    // ignore
  }
}

/**
 * Safely install or update `mel` using the bundled, checksum-verified `uv` binary,
 * Mel wheel, and tested constraints file.
 *
 * Two-phase transactional safety:
 * 1. Stage/prefetch into a temporary tool directory on the same filesystem so all
 *    downloads (Python + PyPI wheels) and disk-space checks finish WITHOUT touching
 *    any existing `mel` installation.
 * 2. Back up any existing `maverick-harness` tool dir & entrypoints, perform an
 *    `--offline` install into the real `UV_TOOL_DIR` / `UV_TOOL_BIN_DIR`, verify
 *    `mel --version`, and restore the backup automatically if anything fails or is
 *    cancelled.
 */
export function startMelInstall(options: {
  payload: BundledInstallerPayload;
  uvDirs: ResolvedUvDirs;
  env?: NodeJS.ProcessEnv;
  logger: ServerLogger;
  onProgress?: (ev: InstallProgressEvent) => void;
  checkRunningProcessesFn?: () => RunningMelProcess[];
  spawnFn?: typeof childProcess.spawn;
  probeVersionFn?: (melPath: string, env: NodeJS.ProcessEnv) => { version: string | null; rawOutput: string };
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

  const run = async (): Promise<InstallOutcome> => {
    const baseEnv = options.env ?? process.env;
    const spawnFn = options.spawnFn ?? childProcess.spawn;
    const probeFn = options.probeVersionFn ?? probeMelVersion;
    const { payload, uvDirs } = options;

    emitProgress("verifying", "Verifying installer files…", "Checking bundled package checksums.");
    const verified = verifyBundledInstallerPayload(payload);
    if (!verified.ok) {
      options.logger.error(`Installer verification failed: ${verified.reason}`);
      return {
        ok: false,
        failureCode: "checksum_mismatch",
        message: "The bundled installer files failed integrity verification. Re-download Mel.app from GitHub Releases.",
        detail: verified.reason,
      };
    }

    emitProgress(
      "checking_processes",
      "Checking for running Mel instances…",
      "Making sure no other Mel window or server is using mel.",
    );
    const running = options.checkRunningProcessesFn
      ? options.checkRunningProcessesFn()
      : findRunningMelProcesses({ uvDirs });
    if (running.length > 0) {
      const summary = running
        .slice(0, 3)
        .map((p) => `PID ${p.pid}`)
        .join(", ");
      options.logger.error(`Refusing to update mel while other Mel process(es) are running: ${summary}`);
      return {
        ok: false,
        failureCode: "mel_running",
        message:
          "Another Mel window or server is currently running. Close all other Mel windows, VS Code panels, Zed sessions, or terminal `mel` servers, then click Retry.",
        detail: `Running Mel process(es): ${summary}`,
        runningProcesses: running,
      };
    }

    // Ensure target parent directories exist before staging on the same filesystem.
    try {
      fs.mkdirSync(uvDirs.toolDir, { recursive: true });
      fs.mkdirSync(uvDirs.toolBinDir, { recursive: true });
      fs.mkdirSync(uvDirs.cacheDir, { recursive: true });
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

    const commonUvEnv: NodeJS.ProcessEnv = {
      ...baseEnv,
      HOME: uvDirs.homeDir,
      UV_CACHE_DIR: uvDirs.cacheDir,
      UV_PYTHON_INSTALL_DIR: uvDirs.pythonInstallDir,
      UV_NO_PROGRESS: "1",
    };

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

      // Phase 2: Back up any existing installation, install offline from cache into
      // real UV_TOOL_DIR / UV_TOOL_BIN_DIR, verify `mel --version`, and roll back on any failure.
      const realToolEnvDir = path.join(uvDirs.toolDir, "maverick-harness");
      const realMelBin = path.join(uvDirs.toolBinDir, "mel");
      const realMavBin = path.join(uvDirs.toolBinDir, "maverick-harness");

      const backupToolEnvDir = path.join(uvDirs.toolDir, `.maverick-harness.bak-${nonce}`);
      const backupMelBin = path.join(uvDirs.toolBinDir, `.mel.bak-${nonce}`);
      const backupMavBin = path.join(uvDirs.toolBinDir, `.maverick-harness.bak-${nonce}`);

      let backedUpTool = false;
      let backedUpMel = false;
      let backedUpMav = false;

      const restoreBackups = () => {
        if (backedUpTool) {
          safeRemove(realToolEnvDir);
          try {
            fs.renameSync(backupToolEnvDir, realToolEnvDir);
          } catch (err) {
            options.logger.error(
              `Failed to restore tool backup: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        }
        if (backedUpMel) {
          safeRemove(realMelBin);
          try {
            fs.renameSync(backupMelBin, realMelBin);
          } catch {
            // ignore
          }
        }
        if (backedUpMav) {
          safeRemove(realMavBin);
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
        backedUpTool = safeMoveIfExists(realToolEnvDir, backupToolEnvDir);
        backedUpMel = safeMoveIfExists(realMelBin, backupMelBin);
        backedUpMav = safeMoveIfExists(realMavBin, backupMavBin);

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
          restoreBackups();
          const classified = classifyInstallFailure(swapResult.output, cancelled);
          options.logger.error(
            `Mel install Phase 2 failed (${classified.code}); previous installation restored.`,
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
        const probed = probeFn(realMelBin, verifyEnv);
        if (
          !probed.version ||
          compareSemver(probed.version, payload.manifest.version) !== 0
        ) {
          restoreBackups();
          const detail = `Expected Mel ${payload.manifest.version}, got ${probed.version ?? "unreadable version"} (${probed.rawOutput || "no output"}).`;
          options.logger.error(`Installed Mel verification failed: ${detail}; restored backup.`);
          return {
            ok: false,
            failureCode: "install_failed",
            message:
              "Installed Mel did not pass version verification. Your previous installation (if any) was restored.",
            detail,
          };
        }

        cleanupBackups();
        options.logger.info(
          `Successfully installed Mel ${probed.version} at ${realMelBin}.`,
        );
        return {
          ok: true,
          installedPath: realMelBin,
          installedVersion: probed.version,
        };
      } catch (err) {
        restoreBackups();
        const msg = err instanceof Error ? err.message : String(err);
        const classified = classifyInstallFailure(msg, cancelled);
        options.logger.error(`Mel install Phase 2 error: ${msg}; previous installation restored.`);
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
