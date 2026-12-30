import * as childProcess from "node:child_process";
import * as fs from "node:fs";

import type { FetchLike } from "../../shared/mel-launcher";
import { compareSemver, MEL_APP_VERSION, MEL_RELEASES_URL } from "./appVersion";
import {
  MEL_UPDATE_PUBLIC_KEY,
  UPDATE_MANIFEST_FILENAME,
  verifySignedUpdateManifest,
  type SignedUpdateManifest,
} from "./updateSigning";

declare const __MEL_BUILD_UPDATE_API_URL__: string | undefined;
declare const __MEL_IS_REHEARSAL_BUILD__: boolean | undefined;

export const DEFAULT_UPDATE_API_URL =
  "https://api.github.com/repos/a-ramakrishnan/maverick_harness/releases/latest";

export const MEL_BUILD_UPDATE_API_URL: string =
  typeof __MEL_BUILD_UPDATE_API_URL__ === "string" ? __MEL_BUILD_UPDATE_API_URL__.trim() : "";

export const MEL_IS_REHEARSAL_BUILD: boolean =
  typeof __MEL_IS_REHEARSAL_BUILD__ === "boolean" ? __MEL_IS_REHEARSAL_BUILD__ : false;

const DEFAULT_TIMEOUT_MS = 15_000;
const MAX_RELEASE_JSON_BYTES = 2 * 1024 * 1024;
const MAX_MANIFEST_BYTES = 64 * 1024;
const MAX_WHATS_NEW_CHARS = 8_000;

/**
 * Minimal static headers — send nothing about the user, OS, machine, or current Mel version.
 */
export const UPDATE_CHECK_USER_AGENT = "Mel-Desktop";

export interface UpdateFeedConfig {
  apiUrl: string;
  publicKeyPem: string;
  allowCustomAssetHost: boolean;
}

/**
 * Resolve the update API endpoint and Ed25519 public key.
 *
 * Security rule (M51 PR 1 & PR 2): In the packaged/released Mel.app (`isPackaged === true`),
 * environment overrides (`MEL_UPDATE_API_URL`, `MEL_UPDATE_PUBLIC_KEY_FILE`) are STRICTLY
 * ignored so a test server address or alternate key can never be injected at runtime.
 * Local rehearsal builds may embed a build-time feed URL & key via `desktop/esbuild.mjs`,
 * which `.github/workflows/release.yml` strictly refuses to publish.
 */
export function resolveUpdateFeedConfig(options: {
  isPackaged: boolean;
  env?: NodeJS.ProcessEnv;
  buildApiUrlOverride?: string;
}): UpdateFeedConfig {
  const buildApiUrl = (options.buildApiUrlOverride ?? MEL_BUILD_UPDATE_API_URL).trim();
  if (options.isPackaged) {
    return {
      apiUrl: buildApiUrl || DEFAULT_UPDATE_API_URL,
      publicKeyPem: MEL_UPDATE_PUBLIC_KEY,
      allowCustomAssetHost: Boolean(buildApiUrl),
    };
  }
  const env = options.env ?? {};
  const customApiUrl = env["MEL_UPDATE_API_URL"]?.trim() || buildApiUrl;
  let publicKeyPem = MEL_UPDATE_PUBLIC_KEY;
  const customKeyFile = env["MEL_UPDATE_PUBLIC_KEY_FILE"]?.trim() || "";
  if (customKeyFile) {
    try {
      publicKeyPem = fs.readFileSync(customKeyFile, "utf-8").trim();
    } catch {
      publicKeyPem = "";
    }
  }
  return {
    apiUrl: customApiUrl || DEFAULT_UPDATE_API_URL,
    publicKeyPem,
    allowCustomAssetHost: Boolean(customApiUrl),
  };
}

/**
 * Parse and compare dot-separated macOS version strings (e.g. `13.5`, `14.0.1`, `15`).
 * Returns -1 if `a < b`, 0 if equal, 1 if `a > b`, or `null` if either is unreadable (F214).
 */
export function compareMacOSVersion(a: string, b: string): number | null {
  const parse = (raw: string): number[] | null => {
    const clean = raw.trim();
    if (!/^\d+(?:\.\d+){0,2}$/.test(clean)) return null;
    const parts = clean.split(".").map((n) => Number.parseInt(n, 10));
    if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
    while (parts.length < 3) parts.push(0);
    return parts;
  };
  const pa = parse(a);
  const pb = parse(b);
  if (!pa || !pb) return null;
  for (let i = 0; i < 3; i += 1) {
    if (pa[i]! < pb[i]!) return -1;
    if (pa[i]! > pb[i]!) return 1;
  }
  return 0;
}

/**
 * Detect the running macOS product version (e.g. `14.6.1`). Returns `null` off macOS.
 */
export function detectCurrentMacOSVersion(): string | null {
  if (process.platform !== "darwin") return null;
  try {
    const out = childProcess.execFileSync("/usr/bin/sw_vers", ["-productVersion"], {
      encoding: "utf-8",
      timeout: 3_000,
    });
    const clean = out.trim();
    if (/^\d+(?:\.\d+){0,2}$/.test(clean)) {
      return clean;
    }
  } catch {
    // ignore
  }
  return null;
}

export type UpdateCheckResult =
  | {
      status: "up_to_date";
      currentVersion: string;
      latestVersion: string;
      olderRefused: boolean;
      manifest: SignedUpdateManifest;
    }
  | {
      status: "macos_too_old";
      currentVersion: string;
      latestVersion: string;
      currentMacOS: string;
      requiredMacOS: string;
      manifest: SignedUpdateManifest;
      whatsNew: string;
    }
  | {
      status: "update_available";
      currentVersion: string;
      latestVersion: string;
      manifest: SignedUpdateManifest;
      downloadUrl: string;
      allowCustomHost: boolean;
      releaseUrl: string;
      whatsNew: string;
    }
  | {
      status: "no_internet";
      currentVersion: string;
      message: string;
    }
  | {
      status: "github_busy";
      currentVersion: string;
      message: string;
    }
  | {
      status: "bad_signature";
      currentVersion: string;
      message: string;
      detail: string;
    };

export interface CheckForMelUpdateOptions {
  currentVersion?: string;
  currentMacOSVersion?: string | null;
  isPackaged: boolean;
  env?: NodeJS.ProcessEnv;
  fetchImpl?: FetchLike;
  timeoutMs?: number;
}

interface GitHubReleaseAsset {
  name?: unknown;
  size?: unknown;
  browser_download_url?: unknown;
}

interface GitHubReleasePayload {
  tag_name?: unknown;
  html_url?: unknown;
  body?: unknown;
  assets?: unknown;
}

export function isAllowedGitHubDownloadUrl(url: string, allowCustomHost: boolean): boolean {
  try {
    const parsed = new URL(url);
    if (allowCustomHost) {
      return parsed.protocol === "http:" || parsed.protocol === "https:";
    }
    if (parsed.protocol !== "https:") return false;
    const host = parsed.hostname.toLowerCase();
    return (
      host === "github.com" ||
      host === "api.github.com" ||
      host === "objects.githubusercontent.com" ||
      host === "release-assets.githubusercontent.com" ||
      host === "github-releases.githubusercontent.com"
    );
  } catch {
    return false;
  }
}

function isAllowedManifestDownloadUrl(url: string, allowCustomHost: boolean): boolean {
  return isAllowedGitHubDownloadUrl(url, allowCustomHost);
}

export function sanitizeReleasePageUrl(raw: unknown): string {
  if (typeof raw !== "string" || !raw.trim()) return MEL_RELEASES_URL;
  try {
    const parsed = new URL(raw.trim());
    if (
      parsed.protocol === "https:" &&
      parsed.hostname.toLowerCase() === "github.com" &&
      parsed.pathname.startsWith("/a-ramakrishnan/maverick_harness/releases")
    ) {
      return parsed.toString();
    }
  } catch {
    // fallback below
  }
  return MEL_RELEASES_URL;
}

function isBusyStatus(status: number, headers?: Headers): boolean {
  if (status === 429 || status === 500 || status === 502 || status === 503 || status === 504) {
    return true;
  }
  if (status === 403) {
    const remaining = headers?.get("x-ratelimit-remaining");
    if (remaining === "0") return true;
    return true;
  }
  return false;
}

type FetchTextResult =
  | { ok: true; text: string }
  | { ok: false; kind: "network_or_timeout" }
  | { ok: false; kind: "too_large" }
  | { ok: false; kind: "http_error"; status: number; headers: Headers };

async function readResponseTextBounded(
  resp: Response,
  maxBytes: number,
  controller: AbortController,
): Promise<{ ok: true; text: string } | { ok: false; kind: "too_large" }> {
  const signal = controller.signal;
  let onAbort: (() => void) | null = null;
  const abortPromise = new Promise<never>((_resolve, reject) => {
    if (signal.aborted) {
      reject(new Error("Request timed out"));
      return;
    }
    onAbort = () => reject(new Error("Request timed out"));
    signal.addEventListener("abort", onAbort, { once: true });
  });
  // Avoid unhandled rejection if the stream completes or errors before abort fires.
  abortPromise.catch(() => {});

  try {
    if (resp.body && typeof resp.body.getReader === "function") {
      const reader = resp.body.getReader();
      const chunks: Buffer[] = [];
      let totalBytes = 0;
      try {
        while (true) {
          const readRes = await Promise.race([reader.read(), abortPromise]);
          if (readRes.done) break;
          const chunk = readRes.value;
          if (!chunk || chunk.byteLength === 0) continue;
          totalBytes += chunk.byteLength;
          if (totalBytes > maxBytes) {
            await reader.cancel().catch(() => {});
            controller.abort();
            return { ok: false, kind: "too_large" };
          }
          chunks.push(Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength));
        }
      } catch (err) {
        await reader.cancel().catch(() => {});
        throw err;
      } finally {
        try {
          reader.releaseLock();
        } catch {
          // ignore
        }
      }
      return { ok: true, text: Buffer.concat(chunks).toString("utf-8") };
    }

    const text = await Promise.race([resp.text(), abortPromise]);
    if (Buffer.byteLength(text, "utf-8") > maxBytes) {
      return { ok: false, kind: "too_large" };
    }
    return { ok: true, text };
  } finally {
    if (onAbort) {
      signal.removeEventListener("abort", onAbort);
    }
  }
}

/**
 * Fetch a URL and read its full text body under a single end-to-end timeout and
 * strict byte cap. The timeout is NEVER cleared until the body has finished reading
 * (or aborted), so a stalled mid-body reply always times out cleanly.
 */
async function fetchTextWithTimeout(
  fetchImpl: FetchLike,
  url: string,
  accept: string,
  timeoutMs: number,
  maxBytes: number,
): Promise<FetchTextResult> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    let resp: Response;
    try {
      resp = await fetchImpl(url, {
        method: "GET",
        headers: {
          Accept: accept,
          "User-Agent": UPDATE_CHECK_USER_AGENT,
        },
        credentials: "omit",
        signal: controller.signal,
      });
    } catch {
      return { ok: false, kind: "network_or_timeout" };
    }

    if (!resp.ok) {
      await resp.body?.cancel().catch(() => {});
      return { ok: false, kind: "http_error", status: resp.status, headers: resp.headers };
    }

    try {
      return await readResponseTextBounded(resp, maxBytes, controller);
    } catch {
      return { ok: false, kind: "network_or_timeout" };
    }
  } finally {
    clearTimeout(timer);
  }
}

function formatWhatsNew(rawBody: unknown): string {
  if (typeof rawBody !== "string") return "";
  const cleaned = rawBody.replace(/\r\n/g, "\n").trim();
  if (!cleaned) return "";
  if (cleaned.length <= MAX_WHATS_NEW_CHARS) return cleaned;
  return `${cleaned.slice(0, MAX_WHATS_NEW_CHARS).trimEnd()}\n…`;
}

/**
 * Contact GitHub Releases (ONLY when called explicitly on user click), download
 * `mel-update-macos-arm64.json`, verify its Ed25519 signature against Mel.app's
 * bundled public key, and return a strictly classified result.
 */
export async function checkForMelUpdate(
  options: CheckForMelUpdateOptions,
): Promise<UpdateCheckResult> {
  const currentVersion = (options.currentVersion ?? MEL_APP_VERSION).trim().replace(/^v/, "");
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const feed = resolveUpdateFeedConfig({
    isPackaged: options.isPackaged,
    env: options.env,
  });

  // 1. Fetch latest release metadata (sending no user/machine/version info).
  const releaseRes = await fetchTextWithTimeout(
    fetchImpl,
    feed.apiUrl,
    "application/vnd.github+json",
    timeoutMs,
    MAX_RELEASE_JSON_BYTES,
  );
  if (!releaseRes.ok) {
    if (releaseRes.kind === "network_or_timeout") {
      return {
        status: "no_internet",
        currentVersion,
        message: "Could not reach GitHub. Check your internet connection and try again.",
      };
    }
    if (releaseRes.kind === "too_large") {
      return {
        status: "github_busy",
        currentVersion,
        message: "GitHub returned an unexpectedly large response. Try again later.",
      };
    }
    if (isBusyStatus(releaseRes.status, releaseRes.headers)) {
      return {
        status: "github_busy",
        currentVersion,
        message: "GitHub is temporarily busy or rate-limiting requests. Try again in a few minutes.",
      };
    }
    return {
      status: "github_busy",
      currentVersion,
      message: `GitHub returned HTTP ${releaseRes.status}. Try again later.`,
    };
  }

  let releaseJson: GitHubReleasePayload;
  try {
    releaseJson = JSON.parse(releaseRes.text) as GitHubReleasePayload;
  } catch {
    return {
      status: "github_busy",
      currentVersion,
      message: "GitHub returned an unreadable response. Try again later.",
    };
  }

  const assets: GitHubReleaseAsset[] = Array.isArray(releaseJson.assets)
    ? (releaseJson.assets as GitHubReleaseAsset[])
    : [];
  const manifestAsset = assets.find((a) => a && a.name === UPDATE_MANIFEST_FILENAME);
  if (
    !manifestAsset ||
    typeof manifestAsset.browser_download_url !== "string" ||
    !manifestAsset.browser_download_url.trim()
  ) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — missing signature.",
      detail: `The latest release does not include a signed ${UPDATE_MANIFEST_FILENAME} file.`,
    };
  }

  const manifestUrl = manifestAsset.browser_download_url.trim();
  if (!isAllowedManifestDownloadUrl(manifestUrl, feed.allowCustomAssetHost)) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — invalid download address.",
      detail: "The signed update manifest URL is not a trusted GitHub HTTPS address.",
    };
  }

  // 2. Fetch the signed manifest file under the same end-to-end timeout and strict 64 KB cap.
  const manifestRes = await fetchTextWithTimeout(
    fetchImpl,
    manifestUrl,
    "application/json",
    timeoutMs,
    MAX_MANIFEST_BYTES,
  );
  if (!manifestRes.ok) {
    if (manifestRes.kind === "network_or_timeout") {
      return {
        status: "no_internet",
        currentVersion,
        message: "Could not reach GitHub. Check your internet connection and try again.",
      };
    }
    if (manifestRes.kind === "too_large") {
      return {
        status: "bad_signature",
        currentVersion,
        message: "Update refused — invalid manifest.",
        detail: `${UPDATE_MANIFEST_FILENAME} exceeded the maximum allowed size.`,
      };
    }
    if (isBusyStatus(manifestRes.status, manifestRes.headers)) {
      return {
        status: "github_busy",
        currentVersion,
        message: "GitHub is temporarily busy while fetching update details. Try again shortly.",
      };
    }
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — could not read signature.",
      detail: `Fetching ${UPDATE_MANIFEST_FILENAME} returned HTTP ${manifestRes.status}.`,
    };
  }

  const manifestText = manifestRes.text;

  // 3. Verify the Ed25519 signature against Mel.app's bundled public key.
  const verified = verifySignedUpdateManifest(manifestText, feed.publicKeyPem);
  if (!verified.ok) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — bad signature.",
      detail: verified.reason,
    };
  }
  const { manifest } = verified;

  // 4. Cross-check release tag and app zip asset against the signed manifest.
  const rawTag = typeof releaseJson.tag_name === "string" ? releaseJson.tag_name.trim() : "";
  const tagVersion = rawTag.replace(/^v/, "");
  if (tagVersion && tagVersion !== manifest.version) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — version mismatch.",
      detail: `Release tag (${rawTag}) does not match signed version (${manifest.version}).`,
    };
  }

  const appAsset = assets.find((a) => a && a.name === manifest.filename);
  if (!appAsset) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — missing app archive.",
      detail: `Release does not contain the signed file ${manifest.filename}.`,
    };
  }
  if (typeof appAsset.size === "number" && appAsset.size !== manifest.size) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — file size mismatch.",
      detail: `Release asset size (${appAsset.size}) does not match signed size (${manifest.size}).`,
    };
  }

  // 5. Compare versions — NEVER offer an older version.
  const cmp = compareSemver(manifest.version, currentVersion);
  if (cmp === null) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — unreadable version.",
      detail: `Could not compare ${manifest.version} against ${currentVersion}.`,
    };
  }
  if (cmp <= 0) {
    return {
      status: "up_to_date",
      currentVersion,
      latestVersion: manifest.version,
      olderRefused: cmp < 0,
      manifest,
    };
  }

  // F214: Check whether this Mac meets the signed manifest's minimum macOS version.
  const currentMacOS =
    options.currentMacOSVersion !== undefined
      ? options.currentMacOSVersion
      : detectCurrentMacOSVersion();
  if (currentMacOS) {
    const osCmp = compareMacOSVersion(currentMacOS, manifest.minMacOS);
    if (osCmp !== null && osCmp < 0) {
      return {
        status: "macos_too_old",
        currentVersion,
        latestVersion: manifest.version,
        currentMacOS,
        requiredMacOS: manifest.minMacOS,
        manifest,
        whatsNew: formatWhatsNew(releaseJson.body),
      };
    }
  }

  const rawDownloadUrl =
    typeof appAsset.browser_download_url === "string" ? appAsset.browser_download_url.trim() : "";
  if (!rawDownloadUrl || !isAllowedGitHubDownloadUrl(rawDownloadUrl, feed.allowCustomAssetHost)) {
    return {
      status: "bad_signature",
      currentVersion,
      message: "Update refused — invalid app download address.",
      detail: `The download URL for ${manifest.filename} is missing or not a trusted GitHub HTTPS address.`,
    };
  }

  return {
    status: "update_available",
    currentVersion,
    latestVersion: manifest.version,
    manifest,
    downloadUrl: rawDownloadUrl,
    allowCustomHost: feed.allowCustomAssetHost,
    releaseUrl: sanitizeReleasePageUrl(releaseJson.html_url),
    whatsNew: formatWhatsNew(releaseJson.body),
  };
}
