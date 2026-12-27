import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";

import { buildDockAugmentedPath, findToolOnPath } from "../src/envPath";

describe("Dock PATH augmentation and tool discovery (M46 Phase 4)", () => {
  it("preserves existing PATH entries first and appends Homebrew, uv, and Node folders after them", () => {
    const fakeHome = "/Users/tester";
    const existingDirs = new Set([
      `${fakeHome}/.volta/bin`,
      `${fakeHome}/.nvm/versions/node`,
      `${fakeHome}/.nvm/versions/node/v22.14.0/bin`,
      `${fakeHome}/.nvm/versions/node/v20.11.0/bin`,
    ]);

    const result = buildDockAugmentedPath({
      basePath: "/usr/bin:/bin:/usr/sbin:/sbin",
      homeDir: fakeHome,
      existsSyncFn: (p) => existingDirs.has(p),
      readdirSyncFn: (p) =>
        p === `${fakeHome}/.nvm/versions/node` ? ["v20.11.0", "v22.14.0"] : [],
    });

    const parts = result.split(path.delimiter);
    // Original Dock PATH entries remain first in exact order.
    expect(parts.slice(0, 4)).toEqual(["/usr/bin", "/bin", "/usr/sbin", "/sbin"]);
    // Homebrew, ~/.local/bin, Volta, and newest nvm bin appear AFTER the original entries.
    expect(parts.indexOf("/opt/homebrew/bin")).toBeGreaterThan(3);
    expect(parts.indexOf("/usr/local/bin")).toBeGreaterThan(3);
    expect(parts.indexOf(`${fakeHome}/.local/bin`)).toBeGreaterThan(3);
    expect(parts.indexOf(`${fakeHome}/.volta/bin`)).toBeGreaterThan(3);
    expect(parts.indexOf(`${fakeHome}/.nvm/versions/node/v22.14.0/bin`)).toBeGreaterThan(3);
    // No duplicates.
    expect(new Set(parts).size).toBe(parts.length);
  });

  it("finds executable tools like pyright-langserver and node on the augmented PATH", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-desktop-path-"));
    const binDir = path.join(tmpDir, "bin");
    fs.mkdirSync(binDir);
    const fakeTool = path.join(binDir, "mel-fake-pyright-langserver");
    fs.writeFileSync(fakeTool, "#!/bin/sh\n", { mode: 0o755 });

    try {
      const augmented = buildDockAugmentedPath({
        basePath: "/usr/bin:/bin",
        homeDir: tmpDir,
        extraDirs: [binDir, path.dirname(process.execPath)],
      });
      expect(findToolOnPath("mel-fake-pyright-langserver", augmented)).toBe(fakeTool);
      expect(findToolOnPath("node", augmented)).toMatch(/\/node$/);
      expect(findToolOnPath("definitely-not-installed-xyz", augmented)).toBeNull();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
