import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

const tempDirs: string[] = [];

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("F161: build-mac-app.mjs downloads Electron when missing and reports actionable offline error", () => {
  it("invokes electron/install.js automatically and tells user to run npx install-electron if download fails", () => {
    if (process.platform !== "darwin") return;

    const tmpDesktop = fs.mkdtempSync(path.join(os.tmpdir(), "mel-f161-"));
    tempDirs.push(tmpDesktop);

    fs.mkdirSync(path.join(tmpDesktop, "scripts"), { recursive: true });
    fs.mkdirSync(path.join(tmpDesktop, "dist"), { recursive: true });
    fs.mkdirSync(path.join(tmpDesktop, "assets"), { recursive: true });
    fs.mkdirSync(path.join(tmpDesktop, "node_modules", "electron"), { recursive: true });

    const realScript = path.resolve(__dirname, "..", "scripts", "build-mac-app.mjs");
    const copiedScript = path.join(tmpDesktop, "scripts", "build-mac-app.mjs");
    fs.copyFileSync(realScript, copiedScript);
    fs.writeFileSync(
      path.join(tmpDesktop, "package.json"),
      JSON.stringify({ name: "mel-desktop", version: "0.12.0" }),
    );
    fs.writeFileSync(path.join(tmpDesktop, "dist", "main.js"), "// stub\n");
    fs.writeFileSync(path.join(tmpDesktop, "assets", "icon.icns"), "stub");

    // Simulate an offline failure in node_modules/electron/install.js
    const markerFile = path.join(tmpDesktop, "installer_ran.txt");
    fs.writeFileSync(
      path.join(tmpDesktop, "node_modules", "electron", "install.js"),
      `const fs = require("node:fs");\nfs.writeFileSync(${JSON.stringify(markerFile)}, "ran");\nconsole.error("ENOTFOUND github.com");\nprocess.exit(1);\n`,
    );

    const res = spawnSync(process.execPath, [copiedScript], {
      cwd: tmpDesktop,
      encoding: "utf-8",
    });

    expect(res.status).toBe(1);
    expect(fs.existsSync(markerFile)).toBe(true);
    expect(res.stderr).toContain("npx install-electron");
    expect(res.stderr).not.toContain("Run `npm install` inside desktop/ first.");
  });
});

describe("M46 Phase 8: build-mac-app.mjs declares public.folder before signing", () => {
  it("writes CFBundleDocumentTypes with public.folder in Info.plist before codesign", () => {
    const scriptPath = path.resolve(__dirname, "..", "scripts", "build-mac-app.mjs");
    const content = fs.readFileSync(scriptPath, "utf-8");

    const docTypesIdx = content.indexOf("CFBundleDocumentTypes");
    const publicFolderIdx = content.indexOf("public.folder");
    const codesignIdx = content.indexOf('execFileSync("codesign"');

    expect(docTypesIdx).toBeGreaterThan(-1);
    expect(publicFolderIdx).toBeGreaterThan(docTypesIdx);
    expect(codesignIdx).toBeGreaterThan(publicFolderIdx);
  });
});

describe("M46 PR 4B: build-mac-app.mjs bundles licences, pinned uv, and verifies codesign", () => {
  it("bundles Mel, Electron, Chromium, and uv licences and verifies signature & uv checksum", () => {
    const scriptPath = path.resolve(__dirname, "..", "scripts", "build-mac-app.mjs");
    const content = fs.readFileSync(scriptPath, "utf-8");

    expect(content).toContain("MEL-LICENSE");
    expect(content).toContain("ELECTRON-LICENSE");
    expect(content).toContain("LICENSES.chromium.html");
    expect(content).toContain("UV-LICENSE-MIT");
    expect(content).toContain("UV-LICENSE-APACHE");
    expect(content).toContain("uv-pin.json");
    expect(content).toContain("SHA-256 mismatch");
    expect(content).toContain("--verify");
    expect(content).toContain("--strict");
  });
});
