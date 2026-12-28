import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

/**
 * macOS apps launched from the Dock inherit a minimal PATH (`/usr/bin:/bin:/usr/sbin:/sbin`).
 * Append standard Homebrew, uv, Node, and language-server directories AFTER the existing PATH
 * entries so user-configured entries still win while `mel`, `pyright`, `node`, and `uv` are found.
 */
export function buildDockAugmentedPath(options?: {
  basePath?: string;
  homeDir?: string;
  extraDirs?: readonly string[];
  existsSyncFn?: (p: string) => boolean;
  readdirSyncFn?: (p: string) => string[];
}): string {
  const basePath = options?.basePath ?? process.env["PATH"] ?? "";
  const home = options?.homeDir ?? process.env["HOME"]?.trim() ?? os.homedir();
  const exists = options?.existsSyncFn ?? ((p: string) => fs.existsSync(p));
  const readdir = options?.readdirSyncFn ?? ((p: string) => fs.readdirSync(p));

  const seen = new Set<string>();
  const result: string[] = [];

  const add = (dir: string) => {
    const trimmed = dir.trim();
    if (!trimmed || seen.has(trimmed)) return;
    seen.add(trimmed);
    result.push(trimmed);
  };

  // 1. Preserve every existing PATH entry first in exact order.
  for (const dir of basePath.split(path.delimiter)) {
    add(dir);
  }

  // 2. Append standard macOS tool directories (Homebrew, uv, pipx, Node version managers, Cargo).
  const candidateDirs: string[] = [
    "/opt/homebrew/bin",
    "/opt/homebrew/sbin",
    "/usr/local/bin",
    "/usr/local/sbin",
    path.join(home, ".local", "bin"),
    path.join(home, ".local", "share", "uv", "tools", "maverick-harness", "bin"),
    path.join(home, ".volta", "bin"),
    path.join(home, ".fnm", "current", "bin"),
    path.join(home, ".nvm", "current", "bin"),
    path.join(home, ".asdf", "shims"),
    path.join(home, ".cargo", "bin"),
  ];

  // Also include the newest installed nvm Node bin directory if present.
  const nvmVersionsDir = path.join(home, ".nvm", "versions", "node");
  try {
    if (exists(nvmVersionsDir)) {
      const entries = readdir(nvmVersionsDir)
        .filter((name) => name.startsWith("v"))
        .sort()
        .reverse();
      for (const ver of entries) {
        candidateDirs.push(path.join(nvmVersionsDir, ver, "bin"));
      }
    }
  } catch {
    // Ignore unreadable nvm directory.
  }

  if (options?.extraDirs) {
    candidateDirs.push(...options.extraDirs);
  }

  for (const dir of candidateDirs) {
    // Always append standard Homebrew & ~/.local/bin even if not yet present on disk;
    // append optional version-manager dirs when they exist on disk.
    const isAlwaysIncluded =
      dir === "/opt/homebrew/bin" ||
      dir === "/opt/homebrew/sbin" ||
      dir === "/usr/local/bin" ||
      dir === "/usr/local/sbin" ||
      dir === path.join(home, ".local", "bin");
    if (isAlwaysIncluded || exists(dir)) {
      add(dir);
    }
  }

  return result.join(path.delimiter);
}

/**
 * Search `pathStr` for an executable binary named `toolName` (e.g. `pyright-langserver`, `node`, `uv`).
 */
export function findToolOnPath(toolName: string, pathStr: string): string | null {
  for (const dir of pathStr.split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, toolName);
    try {
      const st = fs.statSync(candidate);
      if (!st.isFile()) continue;
      if (process.platform !== "win32") {
        fs.accessSync(candidate, fs.constants.X_OK);
      }
      return candidate;
    } catch {
      // continue searching
    }
  }
  return null;
}
