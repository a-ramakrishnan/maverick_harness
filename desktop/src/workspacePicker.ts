import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import { resolveWorkspaceRealPath } from "../../shared/mel-launcher";

export type WorkspaceValidationResult =
  | { ok: true; path: string }
  | { ok: false; reason: string };

/**
 * Validate a candidate starting folder for Mel (M46 Phase 4):
 * - Must exist and be a directory.
 * - Never `/` (filesystem root) or the user's home folder.
 */
export function validateProjectFolder(
  rawPath: string | null | undefined,
  homeDir: string = process.env["HOME"]?.trim() || os.homedir(),
): WorkspaceValidationResult {
  const trimmed = rawPath?.trim() ?? "";
  if (!trimmed) {
    return { ok: false, reason: "Please choose a project folder." };
  }

  let resolved: string;
  try {
    resolved = resolveWorkspaceRealPath(trimmed);
  } catch {
    return { ok: false, reason: `Folder does not exist: ${trimmed}` };
  }

  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolved);
  } catch {
    return { ok: false, reason: `Folder does not exist: ${resolved}` };
  }
  if (!stat.isDirectory()) {
    return { ok: false, reason: `Path is not a folder: ${resolved}` };
  }

  const parsedRoot = path.parse(resolved).root;
  if (resolved === parsedRoot || resolved === "/") {
    return {
      ok: false,
      reason: "Mel cannot start in the filesystem root (/). Choose a project folder instead.",
    };
  }

  const resolvedHome = homeDir ? resolveWorkspaceRealPath(homeDir) : "";
  if (resolvedHome && resolved === resolvedHome) {
    return {
      ok: false,
      reason:
        "Mel cannot start in your home folder. Choose a specific project folder instead.",
    };
  }

  return { ok: true, path: resolved };
}

export type InitialWorkspaceOutcome =
  | { status: "ready"; workspaceRoot: string; picked: boolean }
  | { status: "needs_folder"; reason: string };

/**
 * Resolve the starting project folder on desktop launch:
 * 1. Explicit CLI/env/settings folder (if valid).
 * 2. Last saved project folder (if it still exists and is valid).
 * 3. First launch (or saved folder deleted/invalid): prompt user via `pickFolder`.
 */
export async function resolveInitialWorkspace(options: {
  configuredWorkspace: string | null;
  savedLastWorkspace: string | null;
  homeDir?: string;
  pickFolder: (message: string) => Promise<string | null>;
}): Promise<InitialWorkspaceOutcome> {
  const home = options.homeDir ?? (process.env["HOME"]?.trim() || os.homedir());

  if (options.configuredWorkspace) {
    const check = validateProjectFolder(options.configuredWorkspace, home);
    if (check.ok) {
      return { status: "ready", workspaceRoot: check.path, picked: false };
    }
  }

  if (options.savedLastWorkspace) {
    const check = validateProjectFolder(options.savedLastWorkspace, home);
    if (check.ok) {
      return { status: "ready", workspaceRoot: check.path, picked: false };
    }
  }

  // First time (or saved folder was deleted): ask user to pick a valid project folder.
  let promptMessage = "Choose a project folder for Mel";
  for (let attempt = 0; attempt < 5; attempt += 1) {
    const chosen = await options.pickFolder(promptMessage);
    if (!chosen) {
      return {
        status: "needs_folder",
        reason: "Choose a project folder to start Mel (not / or your home folder).",
      };
    }
    const check = validateProjectFolder(chosen, home);
    if (check.ok) {
      return { status: "ready", workspaceRoot: check.path, picked: true };
    }
    promptMessage = check.reason;
  }

  return {
    status: "needs_folder",
    reason: "Choose a project folder to start Mel (not / or your home folder).",
  };
}
