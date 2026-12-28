import * as fs from "node:fs";
import * as path from "node:path";

/**
 * Resolve the canonical real path of a workspace folder (F75).
 *
 * macOS symlinks such as `/tmp` -> `/private/tmp` or `/var` -> `/private/var`
 * cause `GET /api/sessions?workspace_root=...` to miss stored sessions unless
 * the client sends the resolved real path.
 */
export function resolveWorkspaceRealPath(fsPath: string): string {
  const trimmed = fsPath.trim();
  if (!trimmed) return "";
  try {
    return fs.realpathSync(trimmed);
  } catch {
    return path.resolve(trimmed);
  }
}

const LOCALHOST_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

/**
 * Validate and normalize an attach-mode server URL (localhost / loopback only).
 * Throws an Error if the URL is invalid or points to a non-localhost host.
 */
export function normalizeLocalServerUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid Mel server URL: "${rawUrl}"`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(
      `Unsupported Mel server protocol: "${parsed.protocol}" (expected http or https).`,
    );
  }
  const host = parsed.hostname.toLowerCase();
  if (!LOCALHOST_HOSTS.has(host)) {
    throw new Error(
      `Refusing non-localhost Mel server URL "${rawUrl}". Only localhost / 127.0.0.1 / [::1] are allowed.`,
    );
  }
  return parsed.origin;
}

/**
 * Return true iff `rawUrl` is a valid HTTP(S) URL whose origin matches `allowedOrigin`.
 */
export function isAllowedLocalOrigin(rawUrl: string, allowedOrigin: string | null): boolean {
  if (!allowedOrigin) return false;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
    return parsed.origin === allowedOrigin;
  } catch {
    return false;
  }
}

/**
 * Replace any occurrences of `token` (and its URL-encoded form) in `text` so
 * bearer tokens can never leak into logs or error banners.
 */
export function redactToken(text: string, token: string | null | undefined): string {
  if (!text || !token) return text;
  let out = text.split(token).join("[REDACTED]");
  const encoded = encodeURIComponent(token);
  if (encoded !== token) {
    out = out.split(encoded).join("[REDACTED]");
  }
  return out;
}
