import * as fs from "node:fs";
import * as path from "node:path";

export interface DesktopPersistedState {
  lastPort: number | null;
  lastWorkspace: string | null;
  /** Non-secret Web UI localStorage snapshot (e.g. `maverick-theme`), restored if port changes. */
  pageStorage: Record<string, string>;
}

export const EMPTY_DESKTOP_STATE: DesktopPersistedState = {
  lastPort: null,
  lastWorkspace: null,
  pageStorage: {},
};

export function stateFilePath(userDataDir: string): string {
  return path.join(userDataDir, "state.json");
}

/**
 * Strip any secret/token-like keys before persisting browser localStorage entries.
 */
export function sanitizePageStorage(
  raw: Record<string, unknown> | null | undefined,
): Record<string, string> {
  if (!raw || typeof raw !== "object") return {};
  const clean: Record<string, string> = {};
  for (const [key, val] of Object.entries(raw)) {
    if (typeof val !== "string") continue;
    if (/token|secret|password|api[_-]?key|auth/i.test(key)) continue;
    if (key.length > 200 || val.length > 10_000) continue;
    clean[key] = val;
  }
  return clean;
}

export function loadDesktopState(userDataDir: string): DesktopPersistedState {
  const filePath = stateFilePath(userDataDir);
  try {
    if (!fs.existsSync(filePath)) {
      return { ...EMPTY_DESKTOP_STATE, pageStorage: {} };
    }
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf-8")) as Record<string, unknown>;
    const lastPort =
      typeof parsed["lastPort"] === "number" &&
      Number.isInteger(parsed["lastPort"]) &&
      parsed["lastPort"] >= 1024 &&
      parsed["lastPort"] <= 65535
        ? parsed["lastPort"]
        : null;
    const lastWorkspace =
      typeof parsed["lastWorkspace"] === "string" && parsed["lastWorkspace"].trim()
        ? parsed["lastWorkspace"].trim()
        : null;
    const pageStorage = sanitizePageStorage(
      parsed["pageStorage"] as Record<string, unknown> | undefined,
    );
    return { lastPort, lastWorkspace, pageStorage };
  } catch {
    return { ...EMPTY_DESKTOP_STATE, pageStorage: {} };
  }
}

export function saveDesktopState(userDataDir: string, state: DesktopPersistedState): void {
  fs.mkdirSync(userDataDir, { recursive: true });
  const filePath = stateFilePath(userDataDir);
  const payload: DesktopPersistedState = {
    lastPort: state.lastPort,
    lastWorkspace: state.lastWorkspace,
    pageStorage: sanitizePageStorage(state.pageStorage),
  };
  const tmpPath = `${filePath}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2) + "\n", { mode: 0o600 });
  fs.renameSync(tmpPath, filePath);
}
