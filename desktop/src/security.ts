import { isAllowedLocalOrigin } from "../../shared/mel-launcher";

export const STARTING_PAGE_DATA_PREFIX = "data:text/html;charset=utf-8,";
export const MEL_ACTION_PREFIX = "mel-action://";

/**
 * Locked-down Electron BrowserWindow webPreferences (M46 Phase 3):
 * - Sandbox ON
 * - Context isolation ON
 * - No Node integration in page, workers, or subframes
 * - Web security ON, no insecure content, no <webview> tag
 */
export const DESKTOP_WEB_PREFERENCES = {
  sandbox: true,
  contextIsolation: true,
  nodeIntegration: false,
  nodeIntegrationInWorker: false,
  nodeIntegrationInSubFrames: false,
  webSecurity: true,
  allowRunningInsecureContent: false,
  webviewTag: false,
} as const;

export type NavigationAction = "allow" | "external" | "block";

/**
 * Decide how to handle a top-level navigation or `window.open` request:
 * - `"allow"`: Mel's own loopback origin (`http://127.0.0.1:<port>`) or our inline starting page.
 * - `"external"`: any other `http:` / `https:` URL — opened in the user's normal browser.
 * - `"block"`: every other scheme (`file:`, `javascript:`, `chrome:`, `ftp:`, etc.).
 */
export function classifyNavigation(
  targetUrl: string,
  allowedOrigin: string | null,
): NavigationAction {
  if (!targetUrl) return "block";
  if (targetUrl.startsWith(STARTING_PAGE_DATA_PREFIX)) {
    return "allow";
  }
  if (isAllowedLocalOrigin(targetUrl, allowedOrigin)) {
    return "allow";
  }
  try {
    const parsed = new URL(targetUrl);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return "external";
    }
  } catch {
    return "block";
  }
  return "block";
}

/**
 * Allow ONLY `clipboard-sanitized-write` (e.g. "Copy JSON"), and ONLY from Mel's own
 * loopback origin. Keep clipboard reading (`clipboard-read`) and every other permission denied.
 */
export function isAllowedPermissionRequest(
  permission: string,
  requestingUrl: string,
  allowedOrigin: string | null,
): boolean {
  if (permission !== "clipboard-sanitized-write") {
    return false;
  }
  return isAllowedLocalOrigin(requestingUrl, allowedOrigin);
}

/**
 * Decide whether a subresource / XHR / fetch / WebSocket request from the page
 * may proceed inside the Electron session.
 *
 * Allows ONLY Mel's own local origin (`http://127.0.0.1:<port>`, plus `ws:`/`wss:`
 * on the same host:port if ever needed) and inline `data:` / `blob:` URIs.
 * Every external network request is cancelled.
 */
export function isAllowedNetworkRequest(
  requestUrl: string,
  allowedOrigin: string | null,
): boolean {
  if (!requestUrl) return false;
  if (requestUrl.startsWith("data:") || requestUrl.startsWith("devtools:")) {
    return true;
  }
  if (!allowedOrigin) return false;
  if (requestUrl.startsWith(`blob:${allowedOrigin}/`)) {
    return true;
  }
  try {
    const parsed = new URL(requestUrl);
    const allowed = new URL(allowedOrigin);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.origin === allowed.origin;
    }
    if (parsed.protocol === "ws:" || parsed.protocol === "wss:") {
      return parsed.host === allowed.host;
    }
  } catch {
    return false;
  }
  return false;
}

/**
 * Build the local Web UI entry URL with an optional `?session=<id>` query parameter
 * and the bearer token in the URL hash fragment.
 * The Web UI (`ui/src/api/client.ts`) reads `#token=...` into sessionStorage and
 * immediately strips it from the URL via `history.replaceState` while preserving `?session=`.
 *
 * NEVER log the returned URL.
 */
export function buildWebUiUrl(
  baseUrl: string,
  token: string,
  sessionId?: string | null,
): string {
  const origin = new URL(baseUrl).origin;
  const query = sessionId?.trim() ? `?session=${encodeURIComponent(sessionId.trim())}` : "";
  if (!token) return `${origin}/${query}`;
  return `${origin}/${query}#token=${encodeURIComponent(token)}`;
}

/**
 * Extract the active `?session=<id>` query parameter from a local Web UI URL.
 * Returns `null` if the URL does not belong to `allowedOrigin` or has no session param.
 */
export function extractSessionIdFromUrl(
  rawUrl: string,
  allowedOrigin: string | null,
): string | null {
  if (!rawUrl || !allowedOrigin || !isAllowedLocalOrigin(rawUrl, allowedOrigin)) {
    return null;
  }
  try {
    const parsed = new URL(rawUrl);
    const sid = parsed.searchParams.get("session")?.trim();
    return sid ? sid : null;
  } catch {
    return null;
  }
}
