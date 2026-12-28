import * as fs from "node:fs";
import * as path from "node:path";

export interface WindowBounds {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DesktopPersistedState {
  lastPort: number | null;
  lastWorkspace: string | null;
  /** Last open chat session ID (M46 Phase 7). */
  lastSessionId: string | null;
  /** Last window bounds (M46 Phase 7). */
  windowBounds: WindowBounds | null;
  /** Non-secret Web UI localStorage snapshot (e.g. `maverick-theme`), restored if port changes. */
  pageStorage: Record<string, string>;
}

export const EMPTY_DESKTOP_STATE: DesktopPersistedState = {
  lastPort: null,
  lastWorkspace: null,
  lastSessionId: null,
  windowBounds: null,
  pageStorage: {},
};

export function stateFilePath(userDataDir: string): string {
  return path.join(userDataDir, "state.json");
}

export function sanitizeWindowBounds(raw: unknown): WindowBounds | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  const x = obj["x"];
  const y = obj["y"];
  const width = obj["width"];
  const height = obj["height"];
  if (
    typeof x !== "number" ||
    typeof y !== "number" ||
    typeof width !== "number" ||
    typeof height !== "number"
  ) {
    return null;
  }
  if (
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(width) ||
    !Number.isFinite(height)
  ) {
    return null;
  }
  if (width < 400 || height < 300 || width > 10_000 || height > 10_000) {
    return null;
  }
  return {
    x: Math.round(x),
    y: Math.round(y),
    width: Math.round(width),
    height: Math.round(height),
  };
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

/**
 * Load persisted desktop state from `state.json`.
 * Older `state.json` files without `lastSessionId` or `windowBounds` load cleanly.
 */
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
    const lastSessionId =
      typeof parsed["lastSessionId"] === "string" && parsed["lastSessionId"].trim()
        ? parsed["lastSessionId"].trim()
        : null;
    const windowBounds = sanitizeWindowBounds(parsed["windowBounds"]);
    const pageStorage = sanitizePageStorage(
      parsed["pageStorage"] as Record<string, unknown> | undefined,
    );
    return { lastPort, lastWorkspace, lastSessionId, windowBounds, pageStorage };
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
    lastSessionId: state.lastSessionId?.trim() || null,
    windowBounds: sanitizeWindowBounds(state.windowBounds),
    pageStorage: sanitizePageStorage(state.pageStorage),
  };
  const tmpPath = `${filePath}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2) + "\n", { mode: 0o600 });
  fs.renameSync(tmpPath, filePath);
}
