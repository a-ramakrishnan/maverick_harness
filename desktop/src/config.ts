import * as fs from "node:fs";
import * as path from "node:path";

import {
  resolveWorkspaceRealPath,
  type ServerManagerConfig,
} from "../../shared/mel-launcher";

export interface DesktopSettings {
  /** Optional override for the `mel` binary. Empty string uses the installed `mel` on PATH / ~/.local/bin. */
  executablePath: string;
  /** Optional extra CLI flags passed to `mel --serve`. */
  extraArgs: string[];
  /** Pass `--allow-api-auto-approve` ("Allow everything"). Always false by default. */
  allowApiAutoApprove: boolean;
  /** Optional starting workspace directory. */
  workspaceRoot: string | null;
  /** Show native macOS notifications when Mel needs attention or finishes (default true). */
  notifications: boolean;
}

export const DEFAULT_DESKTOP_SETTINGS: DesktopSettings = {
  executablePath: "",
  extraArgs: [],
  allowApiAutoApprove: false,
  workspaceRoot: null,
  notifications: true,
};

export function settingsFilePath(userDataDir: string): string {
  return path.join(userDataDir, "settings.json");
}

function parseBooleanFlag(raw: string | undefined): boolean | null {
  if (raw === undefined) return null;
  const low = raw.trim().toLowerCase();
  if (low === "1" || low === "true" || low === "yes") return true;
  if (low === "0" || low === "false" || low === "no") return false;
  return null;
}

function parseExtraArgsEnv(raw: string | undefined): string[] | null {
  if (raw === undefined) return null;
  const trimmed = raw.trim();
  if (!trimmed) return [];
  if (trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        return parsed.filter((x): x is string => typeof x === "string" && x.trim().length > 0);
      }
    } catch {
      // fall through to whitespace split
    }
  }
  return trimmed.split(/\s+/).filter(Boolean);
}

/**
 * Load desktop settings from `<userDataDir>/settings.json`, layered with
 * CLI/environment overrides (useful for running against a repo `.venv/bin/mel`
 * in development or isolated tests without touching `~/.maverick`).
 */
export function loadDesktopSettings(options: {
  userDataDir: string;
  env?: NodeJS.ProcessEnv;
  argv?: readonly string[];
}): DesktopSettings {
  const env = options.env ?? process.env;
  const argv = options.argv ?? [];
  let fileData: Partial<DesktopSettings> = {};

  const filePath = settingsFilePath(options.userDataDir);
  try {
    if (fs.existsSync(filePath)) {
      const raw = fs.readFileSync(filePath, "utf-8");
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        fileData = parsed as Partial<DesktopSettings>;
      }
    }
  } catch {
    // Malformed settings file falls back cleanly to defaults.
  }

  let cliExecutable: string | null = null;
  let cliWorkspace: string | null = null;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] ?? "";
    if (arg.startsWith("--mel-executable=")) {
      cliExecutable = arg.slice("--mel-executable=".length).trim();
    } else if (arg === "--mel-executable" && i + 1 < argv.length) {
      cliExecutable = (argv[i + 1] ?? "").trim();
      i += 1;
    } else if (arg.startsWith("--workspace=")) {
      cliWorkspace = arg.slice("--workspace=".length).trim();
    } else if (arg === "--workspace" && i + 1 < argv.length) {
      cliWorkspace = (argv[i + 1] ?? "").trim();
      i += 1;
    }
  }

  const executablePath =
    cliExecutable ??
    env["MEL_EXECUTABLE"]?.trim() ??
    (typeof fileData.executablePath === "string" ? fileData.executablePath.trim() : "");

  const extraArgsFromEnv = parseExtraArgsEnv(env["MEL_EXTRA_ARGS"]);
  const extraArgsFromFile = Array.isArray(fileData.extraArgs)
    ? fileData.extraArgs.filter((x): x is string => typeof x === "string" && x.trim().length > 0)
    : [];
  const extraArgs = extraArgsFromEnv ?? extraArgsFromFile;

  // "Allow everything" stays off by default unless explicitly opted in.
  const allowFromEnv = parseBooleanFlag(env["MEL_ALLOW_API_AUTO_APPROVE"]);
  const allowFromFile =
    typeof fileData.allowApiAutoApprove === "boolean" ? fileData.allowApiAutoApprove : false;
  const allowApiAutoApprove = allowFromEnv ?? allowFromFile;

  const notifFromEnv = parseBooleanFlag(env["MEL_NOTIFICATIONS"]);
  const notifFromFile =
    typeof fileData.notifications === "boolean" ? fileData.notifications : true;
  const notifications = notifFromEnv ?? notifFromFile;

  const rawWorkspace =
    cliWorkspace ??
    env["MEL_WORKSPACE"]?.trim() ??
    (typeof fileData.workspaceRoot === "string" ? fileData.workspaceRoot.trim() : "");
  const workspaceRoot = rawWorkspace ? resolveWorkspaceRealPath(rawWorkspace) : null;

  return {
    executablePath,
    extraArgs,
    allowApiAutoApprove,
    workspaceRoot,
    notifications,
  };
}

/**
 * Merge a partial settings update into `<userDataDir>/settings.json` atomically (`0600`).
 */
export function saveDesktopSettingsPatch(
  userDataDir: string,
  patch: Partial<DesktopSettings>,
): void {
  fs.mkdirSync(userDataDir, { recursive: true });
  const filePath = settingsFilePath(userDataDir);
  let existing: Record<string, unknown> = {};
  try {
    if (fs.existsSync(filePath)) {
      const parsed = JSON.parse(fs.readFileSync(filePath, "utf-8"));
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        existing = parsed as Record<string, unknown>;
      }
    }
  } catch {
    existing = {};
  }
  const merged: Record<string, unknown> = { ...existing, ...patch };
  const tmpPath = `${filePath}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(merged, null, 2) + "\n", { mode: 0o600 });
  fs.renameSync(tmpPath, filePath);
}

export function buildServerManagerConfig(
  settings: DesktopSettings,
  extraEnv?: NodeJS.ProcessEnv,
): ServerManagerConfig {
  return {
    executablePath: settings.executablePath,
    attachUrl: "",
    attachToken: "",
    extraArgs: settings.extraArgs,
    allowApiAutoApprove: settings.allowApiAutoApprove,
    workspaceRoot: settings.workspaceRoot,
    ...(extraEnv ? { extraEnv } : {}),
  };
}
