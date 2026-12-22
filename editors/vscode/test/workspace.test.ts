import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";

import { normalizeLocalServerUrl, resolveWorkspaceRealPath } from "../src/workspace";

describe("workspace utilities", () => {
  it("resolves symlinks to canonical real paths (F75)", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mel-ws-test-"));
    const targetDir = path.join(tmpDir, "real-repo");
    const linkDir = path.join(tmpDir, "link-repo");
    fs.mkdirSync(targetDir);
    fs.symlinkSync(targetDir, linkDir);

    try {
      const resolved = resolveWorkspaceRealPath(linkDir);
      expect(resolved).toBe(fs.realpathSync(targetDir));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("allows localhost attach URLs and rejects remote hosts", () => {
    expect(normalizeLocalServerUrl("http://127.0.0.1:8420/")).toBe("http://127.0.0.1:8420");
    expect(normalizeLocalServerUrl("http://localhost:9000/api")).toBe("http://localhost:9000");
    expect(normalizeLocalServerUrl("http://[::1]:8420")).toBe("http://[::1]:8420");

    expect(() => normalizeLocalServerUrl("http://example.com:8420")).toThrow(/non-localhost/i);
    expect(() => normalizeLocalServerUrl("http://192.168.1.20:8420")).toThrow(/non-localhost/i);
    expect(() => normalizeLocalServerUrl("ws://127.0.0.1:8420")).toThrow(/protocol/i);
    expect(() => normalizeLocalServerUrl("not a url")).toThrow(/invalid/i);
  });
});
