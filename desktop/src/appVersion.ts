import * as fs from "node:fs";
import * as path from "node:path";

declare const __MEL_APP_VERSION__: string | undefined;

export const MEL_RELEASES_URL =
  "https://github.com/a-ramakrishnan/maverick_harness/releases";

function readPackageVersionFallback(): string {
  try {
    const pkgPath = path.resolve(__dirname, "..", "package.json");
    const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf-8")) as { version?: unknown };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    // ignore
  }
  return "0.13.0";
}

export const MEL_APP_VERSION: string =
  typeof __MEL_APP_VERSION__ === "string" && __MEL_APP_VERSION__.trim()
    ? __MEL_APP_VERSION__.trim()
    : readPackageVersionFallback();

export interface ParsedSemver {
  major: number;
  minor: number;
  patch: number;
  prerelease: string | null;
}

/**
 * Parse a semantic version string such as `"0.13.0"`, `"v0.12.0"`, or CLI output
 * like `"mel, version 0.12.0"`. Returns `null` if no version triple is found.
 */
export function parseSemver(raw: string | null | undefined): ParsedSemver | null {
  if (!raw) return null;
  const match = /\bv?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?/.exec(raw.trim());
  if (!match) return null;
  const major = Number(match[1]);
  const minor = Number(match[2]);
  const patch = Number(match[3]);
  if (!Number.isInteger(major) || !Number.isInteger(minor) || !Number.isInteger(patch)) {
    return null;
  }
  return {
    major,
    minor,
    patch,
    prerelease: match[4] ?? null,
  };
}

/**
 * Compare two semantic version strings.
 * Returns `-1` if `a < b`, `0` if `a == b`, `1` if `a > b`, or `null` if either is unparseable.
 * Pre-release versions sort lower than the corresponding stable release (`0.13.0-rc1 < 0.13.0`).
 */
export function compareSemver(a: string, b: string): -1 | 0 | 1 | null {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (!pa || !pb) return null;
  if (pa.major !== pb.major) return pa.major < pb.major ? -1 : 1;
  if (pa.minor !== pb.minor) return pa.minor < pb.minor ? -1 : 1;
  if (pa.patch !== pb.patch) return pa.patch < pb.patch ? -1 : 1;
  if (pa.prerelease === pb.prerelease) return 0;
  if (pa.prerelease === null) return 1;
  if (pb.prerelease === null) return -1;
  return pa.prerelease < pb.prerelease ? -1 : 1;
}
